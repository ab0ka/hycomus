"""Оқыту циклі, теріс іріктеу, бағалау және эксперимент драйвері."""
from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset

from .data_loader import Dataset, build_dataset
from .metrics import coverage, novelty, ranking_metrics
from .models.baselines import ItemKNN, Item2Vec, Popularity
from .models.neural import (BPRMF, HyCoMus, LightGCN, augment, bce_loss,
                            bpr_loss, info_nce)

LOG = logging.getLogger(__name__)
RESULTS = Path(__file__).resolve().parents[1] / "results"


# --------------------------------------------------------------------------- #
@dataclass
class Config:
    model: str = "hycomus"
    dim: int = 64
    p_drop: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 1024
    epochs: int = 60
    patience: int = 5
    n_neg: int = 4
    loss: str = "bpr"              # bpr | bce
    fusion: str = "attention"      # attention | concat
    use_cf: bool = True
    use_content: bool = True
    ssl_epochs: int = 20           # контрастивті алдын ала оқыту
    ssl_tau: float = 0.2
    grad_clip: float = 5.0
    n_layers: int = 3              # LightGCN
    k: int = 10
    n_candidates: int = 100        # sampled режимдегі кандидаттар саны
    eval_mode: str = "full"        # full | sampled
    seed: int = 42
    tag: str = ""
    extra: dict = field(default_factory=dict)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
class TripletSet(TorchDataset):
    """(u, i+, i-) үштіктері — әр эпохада теріс мысалдар қайта іріктеледі."""

    def __init__(self, ds: Dataset, n_neg: int, seed: int):
        self.u = ds.train["user"].to_numpy()
        self.i = ds.train["item"].to_numpy()
        self.n_items = ds.n_items
        self.hist = ds.user_history
        self.n_neg = n_neg
        self.cold = set(ds.cold_items.tolist())
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.u)

    def __getitem__(self, idx):
        u = int(self.u[idx])
        seen = self.hist[u]
        negs = np.empty(self.n_neg, dtype=np.int64)
        for t in range(self.n_neg):
            while True:
                j = int(self.rng.integers(self.n_items))
                if j not in seen and j not in self.cold:
                    negs[t] = j
                    break
        return u, int(self.i[idx]), negs


def _candidates(ds: Dataset, split, n_cand: int, seed: int, cold: bool = False):
    """Бағалауға арналған кандидаттар: 1 оң + (n_cand-1) теріс."""
    rng = np.random.default_rng(seed)
    pool = ds.cold_items if cold else np.setdiff1d(np.arange(ds.n_items), ds.cold_items)
    users, cands, pos_idx = [], [], []
    for u, pos in zip(split["user"].to_numpy(), split["item"].to_numpy()):
        if cold and pos not in set(ds.cold_items.tolist()):
            continue
        seen = ds.user_history[int(u)]
        neg = []
        while len(neg) < n_cand - 1:
            j = int(rng.choice(pool))
            if j not in seen and j != pos:
                neg.append(j)
        row = np.asarray([int(pos)] + neg)
        order = rng.permutation(row.size)      # тең ұпайларда жалған 1-орынды болдырмау
        users.append(int(u))
        cands.append(row[order])
        pos_idx.append(int(np.where(order == 0)[0][0]))
    return np.asarray(users), np.asarray(cands), np.asarray(pos_idx)


@torch.no_grad()
def score_all(model, ds: Dataset, users: np.ndarray, device="cpu",
              torch_model: bool = True) -> np.ndarray:
    """(len(users), n_items) ұпай матрицасы."""
    if not torch_model:
        allit = np.arange(ds.n_items)
        return np.stack([np.asarray(model.score(int(u), allit), dtype=np.float32)
                         for u in users])

    model.eval()
    feats = torch.as_tensor(ds.item_features, device=device)
    is_cold = torch.zeros(ds.n_items, dtype=torch.bool, device=device)
    is_cold[torch.as_tensor(ds.cold_items, device=device)] = True
    allit = torch.arange(ds.n_items, device=device)
    out = np.empty((len(users), ds.n_items), dtype=np.float32)

    for s in range(0, len(users), 64):
        chunk = users[s:s + 64]
        u = torch.as_tensor(chunk, device=device)
        uu = u[:, None].expand(-1, ds.n_items).reshape(-1)
        ii = allit.repeat(len(chunk))
        if getattr(model, "needs_features", False):
            sc = model(uu, ii, feats[ii])
            if model.use_cf and model.use_content:
                cm = is_cold[ii]
                if bool(cm.any()):
                    sc = sc.clone()
                    sc[cm] = model(uu[cm], ii[cm], feats[ii][cm], cold=True)
        else:
            sc = model(uu, ii)
        out[s:s + 64] = sc.view(len(chunk), ds.n_items).cpu().numpy()
    return out


def evaluate(model, ds: Dataset, split, cfg: Config, cold: bool = False,
             torch_model: bool = True, device="cpu", mode: str | None = None):
    """Бағалау.

    mode='full'    — толық каталог бойынша рейтингтеу (қорытынды тест үшін);
    mode='sampled' — 1 оң + (n_candidates-1) теріс (оқыту барысындағы валидация,
                     есептеуді жеделдету үшін).
    """
    mode = mode or cfg.eval_mode
    cold_set = set(ds.cold_items.tolist())
    rows = [(int(u), int(i)) for u, i in zip(split["user"].to_numpy(),
                                             split["item"].to_numpy())
            if (i in cold_set) == cold]
    if not rows:
        return {}
    users = np.asarray([u for u, _ in rows])
    pos = np.asarray([i for _, i in rows])

    scores = score_all(model, ds, users, device=device, torch_model=torch_model)

    # Оқытуда көрген объектілерді алып тастау
    for r, u in enumerate(users):
        seen = ds.user_history[u]
        if seen:
            scores[r, list(seen)] = -np.inf
    if cold:
        mask = np.ones(ds.n_items, dtype=bool)
        mask[ds.cold_items] = False
        scores[:, mask] = -np.inf          # тек суық объектілер арасында рейтингтеу
    else:
        scores[:, ds.cold_items] = -np.inf

    if mode == "sampled":
        rng = np.random.default_rng(cfg.seed + 7)
        pool = np.where(np.isfinite(scores[0]))[0]
        keep = rng.choice(pool, size=min(cfg.n_candidates - 1, pool.size), replace=False)
        m = np.full(ds.n_items, -np.inf, dtype=np.float32)
        m[keep] = 0.0
        sub = scores + m[None, :]
        sub[np.arange(len(pos)), pos] = scores[np.arange(len(pos)), pos]
        scores = sub

    # Тең ұпайларды әділ шешу үшін шамалы кездейсоқ шу
    rng = np.random.default_rng(cfg.seed + 99)
    scores = scores + rng.random(scores.shape).astype(np.float32) * 1e-6
    scores[~np.isfinite(scores)] = -np.inf

    pos_scores = scores[np.arange(len(pos)), pos]
    ranks = (scores > pos_scores[:, None]).sum(axis=1) + 1
    topk = np.argpartition(-scores, cfg.k, axis=1)[:, :cfg.k]

    item_pop = np.bincount(ds.train["item"].to_numpy(), minlength=ds.n_items).astype(np.float64)
    item_pop = (item_pop + 1.0) / (item_pop.sum() + ds.n_items)
    out = ranking_metrics(ranks, cfg.k)
    out["Coverage@%d" % cfg.k] = coverage(topk.ravel(), ds.n_items)
    out["Novelty@%d" % cfg.k] = novelty(topk.ravel(), item_pop)
    return out


# --------------------------------------------------------------------------- #
def pretrain_content(model, ds: Dataset, cfg: Config, device="cpu"):
    """Контенттік энкодерді InfoNCE шығынымен алдын ала оқыту (SimCLR)."""
    if cfg.ssl_epochs <= 0 or not getattr(model, "use_content", False):
        return 0.0
    feats = torch.as_tensor(ds.item_features, device=device)
    opt = torch.optim.Adam(model.content.parameters(), lr=cfg.lr)
    model.train()
    last = 0.0
    for _ in range(cfg.ssl_epochs):
        perm = torch.randperm(feats.size(0), device=device)
        tot, nb = 0.0, 0
        for s in range(0, perm.numel() - 1, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            if idx.numel() < 8:
                continue
            x = feats[idx]
            z1 = model.encode_content(augment(x))
            z2 = model.encode_content(augment(x))
            loss = info_nce(z1, z2, cfg.ssl_tau)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        last = tot / max(nb, 1)
    LOG.info("  SSL алдын ала оқыту аяқталды, соңғы InfoNCE = %.4f", last)
    return last


def train_neural(ds: Dataset, cfg: Config, device="cpu"):
    set_seed(cfg.seed)
    kw = dict(n_users=ds.n_users, n_items=ds.n_items, dim=cfg.dim)
    if cfg.model == "bprmf":
        model = BPRMF(**kw)
    elif cfg.model == "lightgcn":
        model = LightGCN(adj=LightGCN.build_adj(ds.train, ds.n_users, ds.n_items),
                         n_layers=cfg.n_layers, **kw)
    else:
        model = HyCoMus(n_feat=ds.n_features, p_drop=cfg.p_drop, fusion=cfg.fusion,
                        use_cf=cfg.use_cf, use_content=cfg.use_content, **kw)
    model.to(device)

    pretrain_content(model, ds, cfg, device)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = DataLoader(TripletSet(ds, cfg.n_neg, cfg.seed), batch_size=cfg.batch_size,
                        shuffle=True, num_workers=0, drop_last=True)
    feats = torch.as_tensor(ds.item_features, device=device)
    loss_fn = bpr_loss if cfg.loss == "bpr" else bce_loss

    best, best_state, bad, history = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(1, cfg.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for u, i, negs in loader:
            u, i, negs = u.to(device), i.to(device), negs.to(device)
            nn_ = negs.size(1)
            uu = u.repeat_interleave(nn_)
            jj = negs.reshape(-1)
            if getattr(model, "needs_features", False):
                pos = model(u, i, feats[i])
                neg = model(uu, jj, feats[jj])
            else:
                pos, neg = model(u, i), model(uu, jj)
            loss = loss_fn(pos.repeat_interleave(nn_), neg) if cfg.loss == "bpr" \
                else loss_fn(pos, neg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            tot += float(loss.detach())
            nb += 1

        val = evaluate(model, ds, ds.valid, cfg, device=device, mode="sampled")
        key = "NDCG@%d" % cfg.k
        history.append({"epoch": ep, "loss": tot / max(nb, 1), **val})
        LOG.info("  эпоха %2d | loss %.4f | val %s %.4f", ep, tot / max(nb, 1), key, val[key])
        if val[key] > best + 1e-5:
            best, bad = val[key], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                LOG.info("  early stopping (%d эпоха)", ep)
                break
    if best_state:
        model.load_state_dict(best_state)
    return model, history, time.time() - t0


# --------------------------------------------------------------------------- #
def run(cfg: Config, ds: Dataset | None = None, device="cpu") -> dict:
    ds = ds or build_dataset(seed=cfg.seed)
    name = cfg.tag or cfg.model
    LOG.info("=== %s (seed=%d) ===", name, cfg.seed)

    if cfg.model in {"popularity", "itemknn", "item2vec"}:
        set_seed(cfg.seed)
        m = {"popularity": Popularity(), "itemknn": ItemKNN(),
             "item2vec": Item2Vec(dim=cfg.dim, seed=cfg.seed)}[cfg.model]
        t0 = time.time()
        m.fit(ds.train, ds.n_users, ds.n_items)
        secs = time.time() - t0
        test = evaluate(m, ds, ds.test, cfg, torch_model=False)
        cold = evaluate(m, ds, ds.test, cfg, cold=True, torch_model=False)
        hist = []
    else:
        model, hist, secs = train_neural(ds, cfg, device)
        test = evaluate(model, ds, ds.test, cfg, device=device)
        cold = evaluate(model, ds, ds.test, cfg, cold=True, device=device)

    res = {"name": name, "config": asdict(cfg), "train_seconds": round(secs, 1),
           "test": test, "cold": cold, "history": hist}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}_seed{cfg.seed}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("  тест: %s", {k: round(v, 4) for k, v in test.items()})
    return res
