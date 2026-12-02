"""Веб-платформаның офлайн режиміне арналған демо-деректерді экспорттау.

Модельдің нақты шығысын (ұсыныстар, α_CF, контенттік ұқсастық) және
эксперимент нәтижелерін api/static/demo.js файлына жазады, сонда платформа
сервер іске қосылмаса да (index.html-ді жай ашқанда) жұмыс істейді.

    python export_demo.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data_loader import N_BEHAV, RAW_DIR, build_dataset, content_only
from src.models.neural import HyCoMus
from src.train import Config, train_neural

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "results" / "hycomus_full.pt"   # толық конфигурация (configs/hybrid.yaml)
OUT = ROOT / "api" / "static" / "demo.js"


def main() -> None:
    ds = build_dataset(seed=42)
    cfg = Config(model="hycomus")                  # 60 эпоха, SSL 20 эпоха
    model = HyCoMus(ds.n_users, ds.n_items, ds.n_features,
                    dim=cfg.dim, p_drop=cfg.p_drop, fusion=cfg.fusion)
    if CKPT.exists():
        model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    else:
        model, _, _ = train_neural(ds, cfg)
        CKPT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CKPT)
    model.eval()
    feats = torch.as_tensor(ds.item_features)

    # --- тегтер мен танымалдық (тек көрсету үшін) ---
    artists = pd.read_csv(RAW_DIR / "artists.dat", sep="\t")
    tag_names = pd.read_csv(RAW_DIR / "tags.dat", sep="\t", encoding="latin-1")
    tag_names = dict(zip(tag_names["tagID"], tag_names["tagValue"]))
    utags = pd.read_csv(RAW_DIR / "user_taggedartists.dat", sep="\t")
    name2aid = dict(zip(artists["name"], artists["id"]))
    tags_by_aid: dict[int, list[str]] = {}
    for aid, grp in utags.groupby("artistID"):
        top = Counter(grp["tagID"]).most_common(4)
        tags_by_aid[int(aid)] = [str(tag_names.get(t, t)) for t, _ in top]
    pop = Counter(ds.train["item"].tolist())

    cold = set(int(c) for c in ds.cold_items)
    used: set[int] = set()

    def item(i: int) -> dict:
        used.add(i)
        return {"id": i}

    # --- пайдаланушыларға ұсыныс ---
    rng = np.random.default_rng(7)
    lens = np.array([len(ds.user_history[u]) for u in range(ds.n_users)])
    cand = np.where((lens >= 15) & (lens <= 60))[0]
    users_out = []
    with torch.no_grad():
        content = torch.nn.functional.normalize(
            model.encode_content(torch.as_tensor(content_only(ds.item_features))), dim=-1)
        for u in rng.choice(cand, size=8, replace=False):
            u = int(u)
            items = torch.arange(ds.n_items)
            scores, alpha = model(torch.full_like(items, u), items, feats, return_alpha=True)
            scores = scores.numpy()
            hist = list(ds.user_history[u])
            scores[hist] = -np.inf
            top = np.argsort(-scores)[:12]
            hist_top = sorted(hist, key=lambda i: -pop.get(i, 0))[:8]
            users_out.append({
                "id": u,
                "history": [item(int(i))["id"] for i in hist_top],
                "n_history": len(hist),
                "recs": [{"id": item(int(i))["id"], "score": round(float(scores[i]), 4),
                          "cf": round(float(alpha[i, 0]), 4),
                          "content": round(float(alpha[i, 1]), 4)} for i in top],
            })

        # --- суық бастау: жаңа объектілерге контенттік ұқсастық ---
        cold_sorted = [c for c in ds.cold_items.tolist()
                       if ds.item_names[c] in name2aid
                       and len(tags_by_aid.get(name2aid[ds.item_names[c]], [])) >= 3]
        # демо үшін мысалдар: тегтері бойынша нәтижесі ең түсінікті 10 суық объект
        def tagset(i: int) -> set[str]:
            return set(tags_by_aid.get(name2aid.get(ds.item_names[i]), []))

        scored = []
        for c in cold_sorted[:150]:
            sim = (content @ content[c]).numpy()
            sim[c] = -np.inf
            top = np.argsort(-sim)[:8]
            overlap = sum(bool(tagset(int(i)) & tagset(c)) for i in top)
            scored.append((overlap, c, top, sim))
        scored.sort(key=lambda x: -x[0])
        cold_out = [{"id": item(int(c))["id"],
                     "similar": [{"id": item(int(i))["id"], "score": round(float(sim[i]), 4)}
                                 for i in top]}
                    for _, c, top, sim in scored[:10]]
        print("cold overlap (top-10 мысал / барлығы):",
              np.mean([x[0] for x in scored[:10]]), np.mean([x[0] for x in scored]))

        # --- суық объектілердегі α: q_i = 0 (cold=True) ---
        cold_alpha = []
        # feats барлық объект үшін беріледі, сондықтан толық каталогпен есептейміз
        items = torch.arange(ds.n_items)
        for u in users_out:
            _, aw = model(torch.full_like(items, u["id"]), items, feats, return_alpha=True)
            _, ac = model(torch.full_like(items, u["id"]), items, feats, cold=True, return_alpha=True)
            warm_mask = torch.ones(ds.n_items, dtype=torch.bool)
            warm_mask[torch.as_tensor(ds.cold_items)] = False
            cold_alpha.append((float(aw[warm_mask, 0].mean()), float(ac[ds.cold_items, 0].mean())))
        gate = {"warm": round(float(np.mean([w for w, _ in cold_alpha])), 4),
                "cold": round(float(np.mean([c for _, c in cold_alpha])), 4)}

    # --- «музыкалық галактика»: контенттік векторлардың 2D картасы (t-SNE) ---
    galaxy = build_galaxy(ds, content.numpy(), tags_by_aid, name2aid, pop)

    catalog = {}
    for i in sorted(used):
        name = ds.item_names[i]
        aid = name2aid.get(name)
        catalog[i] = {"name": name, "tags": tags_by_aid.get(aid, []) if aid else [],
                      "plays": int(pop.get(i, 0)), "cold": i in cold}

    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    metrics = {m: {k: v["mean"] for k, v in vals.items()} for m, vals in summary.items()}

    data = {"stats": {"users": ds.n_users, "items": ds.n_items,
                      "features": ds.n_features, "cold": len(cold),
                      "interactions": int(len(ds.train))},
            "gate": gate, "galaxy": galaxy, "catalog": catalog, "users": users_out, "cold": cold_out, "metrics": metrics}
    OUT.write_text("window.HYCOMUS_DEMO = " + json.dumps(data, ensure_ascii=False) + ";\n",
                   encoding="utf-8")
    print(f"жазылды: {OUT}  ({OUT.stat().st_size // 1024} KB)")


N_CLUSTERS = 12
JUNK_TAGS = {"seen live", "favorites", "favourite", "love", "awesome", "beautiful", "cool", "amazing", "buy this", "check out", "male vocalists", "female vocalists"}


def build_galaxy(ds, content: np.ndarray, tags_by_aid, name2aid, pop) -> dict:
    """Контенттік векторлардың 2D картасы.

    t-SNE (cosine) векторларды жазықтыққа түсіреді, KMeans картадағы аймақтарды
    табады, әр аймақ өзіне ғана тән тегтермен аталады (тег жиілігі аймақта /
    жалпы жиілік). Тегі жоқ объектілердің векторы бірдей, олар картаға
    жасанды сақина түрінде түсетіндіктен көрсетілмейді.
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    tags = [tags_by_aid.get(name2aid.get(n), []) for n in ds.item_names]
    # TF-IDF бөлігі нөл болса (тег жоқ немесе сөздікке кірмеген), вектор бірдей
    has = ds.item_features[:, :-N_BEHAV].sum(1) > 0
    idx = np.where(has)[0]
    z = PCA(n_components=30, random_state=42).fit_transform(content[idx])
    xy = TSNE(n_components=2, perplexity=35, init="pca", random_state=42,
              metric="cosine").fit_transform(z)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    lab = KMeans(N_CLUSTERS, n_init=10, random_state=42).fit_predict(xy)

    total = Counter(t for i in idx for t in tags[i][:3])
    n_tot = sum(total.values())
    names = []
    for c in range(N_CLUSTERS):
        cnt = Counter(t for i, l in zip(idx, lab) if l == c for t in tags[i][:3])
        size = sum(cnt.values())
        score = {t: (n / size) / (total[t] / n_tot) * min(1.0, n / 12) for t, n in cnt.items() if n >= 6}
        top = [t for t, _ in sorted(score.items(), key=lambda x: -x[1]) if t not in JUNK_TAGS]
        names.append(top[0] if top else "mix")

    X = [None] * ds.n_items
    Y = [None] * ds.n_items
    G = [-1] * ds.n_items
    for k, i in enumerate(idx):
        X[i] = round(float(xy[k, 0]), 4)
        Y[i] = round(float(xy[k, 1]), 4)
        G[i] = int(lab[k])
    centers = [[round(float(xy[lab == c, 0].mean()), 4), round(float(xy[lab == c, 1].mean()), 4)]
               for c in range(N_CLUSTERS)]
    print("galaxy clusters:", names)
    return {"x": X, "y": Y, "g": G, "clusters": names, "centers": centers,
            "n": list(ds.item_names), "p": [int(pop.get(i, 0)) for i in range(ds.n_items)]}


if __name__ == "__main__":
    main()
