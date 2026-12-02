"""Деректерді жүктеу, сүзу және train/val/test бөлу.

Негізгі дереккөз — Last.fm-2k (HetRec 2011, GroupLens).
Деректер жоқ болса, құрылымы ұқсас синтетикалық жиын генерацияланады,
осылайша құбырды желіге қосылмай-ақ толық тексеруге болады.
"""
from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)

HETREC_URL = "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
PROC_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


@dataclass
class Dataset:
    """Бөлінген деректер жиыны және көмекші индекстер."""

    train: pd.DataFrame          # user, item, weight
    valid: pd.DataFrame          # user, item (әр пайдаланушыға бір жол)
    test: pd.DataFrame           # user, item (әр пайдаланушыға бір жол)
    item_features: np.ndarray    # (n_items, n_feat) — нормаланған контенттік белгілер
    n_users: int
    n_items: int
    cold_items: np.ndarray       # оқытудан толық алынған объектілер
    user_history: dict[int, set[int]]
    item_names: list[str]

    @property
    def n_features(self) -> int:
        return int(self.item_features.shape[1])


# --------------------------------------------------------------------------- #
# Жүктеу
# --------------------------------------------------------------------------- #
def download_hetrec(dest: Path = RAW_DIR) -> bool:
    """Last.fm-2k архивін жүктеп, ашады. Сәтсіз болса False қайтарады."""
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "user_artists.dat").exists():
        return True
    try:
        import ssl
        import urllib.request

        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()

        LOG.info("Last.fm-2k жүктелуде ...")
        with urllib.request.urlopen(HETREC_URL, timeout=120, context=ctx) as resp:
            blob = resp.read()
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            zf.extractall(dest)
        return True
    except Exception as exc:  # noqa: BLE001
        LOG.warning("Жүктеу сәтсіз (%s). Синтетикалық жиын қолданылады.", exc)
        return False


def _load_hetrec(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    inter = pd.read_csv(raw / "user_artists.dat", sep="\t")
    inter = inter.rename(columns={"userID": "user", "artistID": "item", "weight": "plays"})
    artists = pd.read_csv(raw / "artists.dat", sep="\t", usecols=["id", "name"])
    artists = artists.rename(columns={"id": "item"})
    tags = pd.read_csv(raw / "user_taggedartists.dat", sep="\t")
    tags = tags.rename(columns={"artistID": "item", "tagID": "tag"})[["item", "tag"]]
    return inter, artists, tags


def _synthetic(n_users: int = 1200, n_items: int = 3000, seed: int = 42):
    """Дәрежелік (power-law) таралуы бар жасанды жиын.

    Нақты деректің негізгі қасиеттерін қайталайды: сиректік, танымалдық
    ауытқуы және жасырын жанрлық құрылым.
    """
    rng = np.random.default_rng(seed)
    n_genres = 12
    item_genre = rng.integers(0, n_genres, size=n_items)
    user_genre = rng.integers(0, n_genres, size=n_users)

    pop = 1.0 / np.power(np.arange(1, n_items + 1), 0.9)   # Zipf
    pop /= pop.sum()
    perm = rng.permutation(n_items)
    pop = pop[np.argsort(perm)]

    rows = []
    for u in range(n_users):
        k = int(np.clip(rng.lognormal(3.0, 0.8), 5, 400))
        pref = pop.copy()
        pref[item_genre == user_genre[u]] *= 6.0          # жанрлық бейімділік
        pref /= pref.sum()
        items = rng.choice(n_items, size=min(k, n_items), replace=False, p=pref)
        plays = rng.lognormal(3.5, 1.1, size=items.size).astype(int) + 1
        rows.append(pd.DataFrame({"user": u, "item": items, "plays": plays}))
    inter = pd.concat(rows, ignore_index=True)

    artists = pd.DataFrame({"item": np.arange(n_items),
                            "name": [f"Artist-{i:05d}" for i in range(n_items)]})
    tag_rows = []
    for i in range(n_items):
        base = item_genre[i] * 7
        for t in rng.choice(np.arange(base, base + 7), size=3, replace=False):
            tag_rows.append((i, int(t)))
    tags = pd.DataFrame(tag_rows, columns=["item", "tag"])
    return inter, artists, tags


# --------------------------------------------------------------------------- #
# Өңдеу
# --------------------------------------------------------------------------- #
def _core_filter(df: pd.DataFrame, min_user: int = 5, min_item: int = 3) -> pd.DataFrame:
    """Итеративті k-core сүзу."""
    while True:
        ic = df.groupby("item")["user"].transform("size")
        df = df[ic >= min_item]
        uc = df.groupby("user")["item"].transform("size")
        df = df[uc >= min_user]
        if (df.groupby("item")["user"].size() >= min_item).all() and (
            df.groupby("user")["item"].size() >= min_user
        ).all():
            return df.reset_index(drop=True)


def _leave_one_out(df: pd.DataFrame, seed: int):
    """Әр пайдаланушының соңғы әрекеті — test, одан алдыңғысы — valid."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    # Нақты уақыт белгісі жоқ болғандықтан, тұрақты кездейсоқ рет қолданылады
    df["_ord"] = rng.random(len(df))
    df = df.sort_values(["user", "_ord"])
    grp = df.groupby("user", sort=False)
    test = grp.tail(1)
    rest = df.drop(test.index)
    valid = rest.groupby("user", sort=False).tail(1)
    train = rest.drop(valid.index)
    cols = ["user", "item", "plays"]
    return (train[cols].reset_index(drop=True),
            valid[cols].reset_index(drop=True),
            test[cols].reset_index(drop=True))


def build_dataset(
    seed: int = 42,
    cold_ratio: float = 0.10,
    n_tags: int = 300,
    alpha: float = 1.0,
    use_synthetic: bool | None = None,
) -> Dataset:
    """Толық құбыр: жүктеу → сүзу → бөлу → белгілерді есептеу."""
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    ok = False if use_synthetic else download_hetrec()
    if ok:
        inter, artists, tags = _load_hetrec(RAW_DIR)
        LOG.info("Last.fm-2k жүктелді: %d жол", len(inter))
    else:
        inter, artists, tags = _synthetic(seed=seed)
        LOG.info("Синтетикалық жиын: %d жол", len(inter))

    inter = inter.drop_duplicates(["user", "item"])
    inter = _core_filter(inter)

    # Қайта индекстеу
    uids = {u: k for k, u in enumerate(sorted(inter["user"].unique()))}
    iids = {i: k for k, i in enumerate(sorted(inter["item"].unique()))}
    inter["user"] = inter["user"].map(uids)
    inter["item"] = inter["item"].map(iids)
    n_users, n_items = len(uids), len(iids)

    train, valid, test = _leave_one_out(inter, seed)

    # Суық бастау жиыны: оқытудан толық алынған объектілер
    rng = np.random.default_rng(seed)
    cold = rng.choice(n_items, size=max(1, int(cold_ratio * n_items)), replace=False)
    cold_set = set(cold.tolist())
    train = train[~train["item"].isin(cold_set)].reset_index(drop=True)

    # Сенімділік салмағы: c = 1 + a*ln(1 + n/eps)  — (3) формуласы
    train["weight"] = 1.0 + alpha * np.log1p(train["plays"].to_numpy() / 1e-8)
    train["weight"] /= train["weight"].max()

    feats, names = _item_features(artists, tags, iids, n_items, n_tags, train)

    hist: dict[int, set[int]] = {u: set() for u in range(n_users)}
    for u, i in zip(train["user"].to_numpy(), train["item"].to_numpy()):
        hist[int(u)].add(int(i))

    return Dataset(train=train[["user", "item", "weight"]], valid=valid[["user", "item"]],
                   test=test[["user", "item"]], item_features=feats, n_users=n_users,
                   n_items=n_items, cold_items=cold, user_history=hist, item_names=names)


def _item_features(artists, tags, iids, n_items, n_tags, train) -> tuple[np.ndarray, list[str]]:
    """Контенттік белгілер: тег TF-IDF + туынды сандық белгілер.

    Нормалдау параметрлері ТЕК оқыту бөлігі бойынша есептеледі (data leakage жоқ).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    tags = tags[tags["item"].isin(iids)].copy()
    tags["item"] = tags["item"].map(iids)
    docs = (tags.groupby("item")["tag"]
                .apply(lambda s: " ".join(f"t{int(x)}" for x in s))
                .reindex(range(n_items), fill_value=""))
    tfidf = TfidfVectorizer(max_features=n_tags, token_pattern=r"\S+")
    tag_mat = tfidf.fit_transform(docs.tolist()).toarray().astype(np.float32)

    # Аудиобелгілер орнына — оқыту бөлігінен алынатын мінез-құлықтық сипаттамалар
    g = train.groupby("item")["plays"]
    cnt = g.size().reindex(range(n_items), fill_value=0).to_numpy(dtype=np.float32)
    mean = g.mean().reindex(range(n_items), fill_value=0.0).to_numpy(dtype=np.float32)
    std = g.std().reindex(range(n_items), fill_value=0.0).fillna(0.0).to_numpy(dtype=np.float32)
    num = np.stack([np.log1p(cnt), np.log1p(mean), np.log1p(std)], axis=1)

    seen = cnt > 0
    mu = num[seen].mean(axis=0) if seen.any() else num.mean(axis=0)
    sd = num[seen].std(axis=0) + 1e-6 if seen.any() else num.std(axis=0) + 1e-6
    num = np.clip((num - mu) / sd, -3.0, 3.0)

    missing = (~seen).astype(np.float32)[:, None]       # «белгі жоқ» индикаторы
    feats = np.concatenate([tag_mat, num, missing], axis=1).astype(np.float32)

    name_map = dict(zip(artists["item"].map(iids).dropna().astype(int),
                        artists["name"].astype(str)))
    names = [name_map.get(i, f"item-{i}") for i in range(n_items)]
    return feats, names


N_BEHAV = 4   # _item_features соңындағы мінез-құлықтық бағандар: log cnt, log mean, log std, missing


def content_only(feats: np.ndarray) -> np.ndarray:
    """Объект–объект ұқсастығына арналған белгілер: тек тегтер.

    Суық объектілердің мінез-құлықтық бөлігі бірдей тұрақты ([-2.36, -3, -3, 1],
    нормасы ~5, ал TF-IDF нормасы ~1), сондықтан ол энкодер шығысын басып,
    барлық суық объектілерді бір нүктеге «жабыстырады» (косинус ~0.96).
    Бағандарды оқыту орташасына (0) және missing=0 мәніне ауыстырамыз —
    бұл жылы объектілердің оқытудағы таралуына сәйкес келеді.
    """
    x = np.array(feats, dtype=np.float32, copy=True)
    x[:, -N_BEHAV:] = 0.0
    return x
