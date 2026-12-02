"""Курстық жұмысқа арналған нақты статистика және қателер талдауы."""
import json, sys, time
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, torch

ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT))
from src.data_loader import build_dataset, RAW_DIR, content_only, _core_filter
from src.models.neural import HyCoMus
from src.train import Config, evaluate, score_all

out = {}
raw = pd.read_csv(RAW_DIR / "user_artists.dat", sep="\t")
tags = pd.read_csv(RAW_DIR / "user_taggedartists.dat", sep="\t")
tagn = pd.read_csv(RAW_DIR / "tags.dat", sep="\t", encoding="latin-1")
out["raw"] = dict(rows=len(raw), users=raw.userID.nunique(), artists=raw.artistID.nunique(),
                  plays_sum=int(raw.weight.sum()), plays_median=float(raw.weight.median()),
                  plays_max=int(raw.weight.max()), tag_assign=len(tags), tags=len(tagn),
                  tagged_artists=tags.artistID.nunique(),
                  sparsity=1 - len(raw) / (raw.userID.nunique() * raw.artistID.nunique()))
ic = raw.groupby("artistID").size().sort_values(ascending=False)
out["raw"]["top5pct_share"] = float(ic.iloc[: int(0.05 * len(ic))].sum() / ic.sum())
out["raw"]["items_lt5"] = float((ic < 5).mean())
out["raw"]["items_eq1"] = float((ic == 1).mean())

ds = build_dataset(seed=42)
n_inter = len(ds.train) + len(ds.valid) + len(ds.test)
filt = raw.rename(columns={"userID": "user", "artistID": "item", "weight": "plays"})
filt = _core_filter(filt.drop_duplicates(["user", "item"]))
uc = filt.groupby("user").size(); icf = filt.groupby("item").size().sort_values(ascending=False)
cold = set(ds.cold_items.tolist())
out["filtered"] = dict(rows=len(filt), users=ds.n_users, items=ds.n_items, train=len(ds.train),
                       valid=len(ds.valid), test=len(ds.test), n_feat=ds.n_features,
                       cold_items=len(cold), sparsity=1 - len(filt) / (ds.n_users * ds.n_items),
                       user_med=float(uc.median()), user_mean=float(uc.mean()), user_min=int(uc.min()), user_max=int(uc.max()),
                       item_med=float(icf.median()), item_mean=float(icf.mean()), item_max=int(icf.max()),
                       top5pct_share=float(icf.iloc[: int(0.05 * len(icf))].sum() / icf.sum()),
                       cold_test=int(ds.test.item.isin(cold).sum()), cold_valid=int(ds.valid.item.isin(cold).sum()),
                       removed_train_cold=int(len(filt) - n_inter),
                       items_with_tags=float((ds.item_features[:, :300].sum(1) > 0).mean()))

cfg = Config(model="hycomus")
model = HyCoMus(ds.n_users, ds.n_items, ds.n_features, dim=64, p_drop=0.3, fusion="attention")
model.load_state_dict(torch.load(ROOT / "results" / "hycomus_full.pt", map_location="cpu"))
model.eval()
out["n_params"] = int(sum(p.numel() for p in model.parameters()))
out["n_params_parts"] = {n: int(sum(p.numel() for p in m.parameters())) for n, m in model.named_children()}
out["ckpt_test"] = evaluate(model, ds, ds.test, cfg)
out["ckpt_cold"] = evaluate(model, ds, ds.test, cfg, cold=True)

# --- пайдаланушы бойынша рангтер ---
warm = ds.test[~ds.test.item.isin(cold)]
users = warm.user.to_numpy(); pos = warm.item.to_numpy()
S = score_all(model, ds, users)
for r, u in enumerate(users):
    S[r, list(ds.user_history[u])] = -np.inf
S[:, ds.cold_items] = -np.inf
ranks = (S > S[np.arange(len(pos)), pos][:, None]).sum(1) + 1
act = np.array([len(ds.user_history[u]) for u in users])
pop = np.bincount(ds.train.item.to_numpy(), minlength=ds.n_items)
def m(mask):
    r = ranks[mask]; h = r <= 10
    return dict(n=int(mask.sum()), share=float(mask.mean()), HR=float(h.mean()),
                NDCG=float(np.where(h, 1 / np.log2(r + 1), 0).mean()))
out["by_activity"] = {f"{a}-{b}": m((act >= a) & (act <= b)) for a, b in [(1, 20), (21, 40), (41, 60), (61, 10**6)]}
q = np.quantile(pop[pos], [0.25, 0.5, 0.75])
pp = pop[pos]
out["pop_q"] = [float(x) for x in q]
out["by_item_pop"] = {"Q1": m(pp <= q[0]), "Q2": m((pp > q[0]) & (pp <= q[1])),
                      "Q3": m((pp > q[1]) & (pp <= q[2])), "Q4": m(pp > q[2])}
# ұсыныстардағы танымалдық
top = np.argsort(-S, axis=1)[:, :10]
tp = pop[top.ravel()]
allq = np.quantile(pop[pop > 0], [0.25, 0.5, 0.75])
out["rec_pop_quartile_share"] = [float(((tp <= allq[0])).mean()), float(((tp > allq[0]) & (tp <= allq[1])).mean()),
                                 float(((tp > allq[1]) & (tp <= allq[2])).mean()), float((tp > allq[2]).mean())]

# --- α статистикасы ---
feats = torch.as_tensor(ds.item_features)
with torch.no_grad():
    u_t = torch.as_tensor(users); i_t = torch.as_tensor(pos)
    _, a = model(u_t, i_t, feats[i_t], return_alpha=True)
    cw = ds.test[ds.test.item.isin(cold)]
    uc_t = torch.as_tensor(cw.user.to_numpy()); ic_t = torch.as_tensor(cw.item.to_numpy())
    _, ac = model(uc_t, ic_t, feats[ic_t], cold=True, return_alpha=True)
    # ұсынылған топ-10 үшін
    uu = torch.as_tensor(np.repeat(users[:300], 10)); ii = torch.as_tensor(top[:300].ravel())
    _, at = model(uu, ii, feats[ii], return_alpha=True)
out["alpha_cf"] = dict(warm_mean=float(a[:, 0].mean()), warm_std=float(a[:, 0].std()),
                       cold_mean=float(ac[:, 0].mean()), cold_std=float(ac[:, 0].std()),
                       top10_mean=float(at[:, 0].mean()))
out["alpha_corr_pop"] = float(np.corrcoef(a[:, 0].numpy(), np.log1p(pop[pos]))[0, 1])

# --- кешігу (latency) ---
items = torch.arange(ds.n_items)
ts = []
with torch.no_grad():
    for u in range(30):
        t0 = time.perf_counter()
        sc = model(torch.full_like(items, u), items, feats)
        torch.topk(sc, 10)
        ts.append(time.perf_counter() - t0)
out["latency_ms"] = dict(mean=1000 * float(np.mean(ts[5:])), p95=1000 * float(np.percentile(ts[5:], 95)))

# --- мысалдар ---
names = ds.item_names
u0 = int(users[np.argmin(np.abs(act - 35))])
hist = sorted(ds.user_history[u0], key=lambda i: -pop[i])[:6]
row = np.where(users == u0)[0][0]
out["example_user"] = dict(user=u0, history=[names[i] for i in hist], recs=[names[i] for i in top[row][:8]],
                           test=names[pos[row]], rank=int(ranks[row]))
with torch.no_grad():
    C = torch.nn.functional.normalize(model.encode_content(torch.as_tensor(content_only(ds.item_features))), dim=-1)
sims = []
for ci in list(ds.cold_items[:200]):
    if ds.item_features[ci, :300].sum() == 0: continue
    s = (C @ C[ci]).numpy(); s[ci] = -1
    nb = np.argsort(-s)[:5]
    sims.append(dict(item=names[ci], nb=[names[j] for j in nb], sim=[round(float(s[j]), 3) for j in nb]))
    if len(sims) >= 4: break
out["cold_examples"] = sims
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
