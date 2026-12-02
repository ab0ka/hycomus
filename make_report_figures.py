"""Курстық жұмыс есебіне арналған суреттер (ақ-қара баспаға ыңғайлы).

Барлық сандар results/ және деректер жиынынан алынады.

    python make_report_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).parent
RES = ROOT / "results"
OUT = ROOT / "figures" / "report"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 12, "axes.edgecolor": "black",
    "axes.linewidth": 0.8, "savefig.dpi": 200, "savefig.bbox": "tight",
})
S = json.loads((RES / "summary.json").read_text(encoding="utf-8"))


def hist(name):
    return json.loads((RES / f"{name}_seed42.json").read_text(encoding="utf-8"))["history"]


# 1 — архитектура сызбасы ------------------------------------------------------
def fig_arch():
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis("off")

    def box(x, y, w, h, txt, fill="white", bold=False, dash=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                           fc=fill, ec="black", lw=1.1, ls="--" if dash else "-")
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=11,
                fontweight="bold" if bold else "normal", linespacing=1.25)
        return (x, y, w, h)

    def arr(a, b, txt=None):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.0, color="black"))
        if txt:
            ax.text((a[0] + b[0]) / 2 + 0.8, (a[1] + b[1]) / 2, txt, fontsize=9, style="italic")

    box(2, 54, 16, 7, "Пайдаланушы u\n(ID)")
    box(26, 54, 16, 7, "Орындаушы i\n(ID)")
    box(66, 54, 30, 7, "Контент белгілері $x_i$\nTF-IDF (300 тег) + 4 белгі")

    box(2, 41, 16, 7, "Эмбеддинг\n$p_u \\in R^{64}$", "#eeeeee")
    box(26, 41, 16, 7, "Эмбеддинг\n$q_i \\in R^{64}$\n(суық: $q_i$ = 0)", "#eeeeee")
    box(66, 39, 30, 11, "Контенттік энкодер\nLinear(304→256) → LayerNorm\n→ ReLU → Dropout(0,3)\n→ Linear(256→64) = $c_i$", "#eeeeee")
    box(46, 54, 16, 7, "SSL алдын ала\nоқыту (InfoNCE)", dash=True)

    box(12, 27, 22, 7, "CF сигналы\n$v_{CF} = p_u \\odot q_i$")
    box(38, 27, 22, 7, "Контент сигналы\n$v_{CNT} = p_u \\odot c_i$")
    box(18, 14, 36, 7.5, "Қақпалы назар аудару (attention)\n$α = softmax(w^T tanh(W v_k))$,  h = Σ $α_k v_k$", "#dddddd", bold=False)
    box(58, 14, 26, 7.5, "MLP басы\n[h ‖ $c_i$] → 128 → 64 → 1")
    box(62, 2, 18, 6.5, "Ұпай $\\hat{y}_{ui}$\n→ top-10", bold=True)

    arr((10, 54), (10, 48.6)); arr((34, 54), (34, 48.6)); arr((81, 54), (81, 50.6))
    arr((62.6, 56), (68, 50.6))
    arr((10, 41), (20, 34.6)); arr((34, 41), (26, 34.6))
    arr((12, 41), (44, 34.6)); arr((66, 42), (54, 34.6))
    arr((23, 27), (30, 22.1)); arr((49, 27), (42, 22.1))
    arr((54, 17.7), (57.6, 17.7)); arr((76, 39), (76, 22.1), "$c_i$")
    arr((71, 14), (71, 9.1))
    ax.text(2, 4, "Шығын: BPR  $L = -\\ln σ(\\hat{y}_{ui^+} - \\hat{y}_{ui^-})$\nОптимизатор: Adam, lr = 1e-3", fontsize=10)
    fig.savefig(OUT / "fig1_architecture.png"); plt.close(fig)


# 2 — деректер таралуы ------------------------------------------------------------
def fig_data():
    raw = pd.read_csv(ROOT / "data" / "raw" / "user_artists.dat", sep="\t")
    ic = raw.groupby("artistID").size().sort_values(ascending=False).to_numpy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    a1.loglog(np.arange(1, ic.size + 1), ic, color="black", lw=1.2)
    a1.set_xlabel("Орындаушының танымалдық рангі (лог.)")
    a1.set_ylabel("Тыңдаушылар саны (лог.)")
    a1.set_title("а) Ұзын құйрық (power-law)")
    a1.grid(alpha=0.3, which="both", lw=0.4)
    a2.hist(np.log10(raw["weight"].to_numpy()), bins=40, color="#999999", edgecolor="black", lw=0.4)
    a2.set_xlabel("lg(тыңдалым саны) бір жұпта")
    a2.set_ylabel("Жұптар саны")
    a2.set_title("ә) Тыңдалым санының таралуы")
    fig.tight_layout(); fig.savefig(OUT / "fig2_data.png"); plt.close(fig)


# 3 — оқыту қисықтары ---------------------------------------------------------------
def fig_curves():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    styles = {"HyCoMus": ("black", "-", "o"), "BPR-MF": ("#555555", "--", "s"),
              "HyCoMus-noSSL": ("#888888", ":", "^")}
    for n, (c, ls, mk) in styles.items():
        h = hist(n)
        ep = [x["epoch"] for x in h]
        a1.plot(ep, [x["loss"] for x in h], color=c, ls=ls, marker=mk, ms=3, lw=1.1, label=n)
        a2.plot(ep, [x["NDCG@10"] for x in h], color=c, ls=ls, marker=mk, ms=3, lw=1.1, label=n)
    a1.set_xlabel("Эпоха"); a1.set_ylabel("BPR шығыны (оқыту)"); a1.set_title("а) Оқыту шығыны")
    a2.set_xlabel("Эпоха"); a2.set_ylabel("NDCG@10 (валидация, 1+99)"); a2.set_title("ә) Валидациялық сапа")
    for a in (a1, a2):
        a.grid(alpha=0.3, lw=0.4); a.legend(fontsize=9, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig3_curves.png"); plt.close(fig)


# 4 — модельдерді салыстыру (жылы vs суық) -------------------------------------
def fig_compare():
    names = ["Popularity", "ItemKNN", "Item2Vec", "BPR-MF", "LightGCN", "HyCoMus"]
    warm = [S[n]["NDCG@10"]["mean"] for n in names]
    cold = [S[n]["cold_NDCG@10"]["mean"] for n in names]
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 4))
    b1 = ax.bar(x - w / 2, warm, w, color="white", edgecolor="black", hatch="//", label="Жалпы тест (жылы объектілер)")
    b2 = ax.bar(x + w / 2, cold, w, color="#444444", edgecolor="black", label="Суық бастау жиыны")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.003, f"{b.get_height():.3f}",
                ha="center", fontsize=9)
    ax.axhline(0.0159, color="black", lw=0.8, ls=":", label="Суық жиындағы кездейсоқ деңгей")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("NDCG@10"); ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.set_ylim(0, 0.18); ax.grid(axis="y", alpha=0.3, lw=0.4)
    fig.tight_layout(); fig.savefig(OUT / "fig4_compare.png"); plt.close(fig)


# 5 — абляция --------------------------------------------------------------------
def fig_ablation():
    rows = [("CF-only", "HyCoMus-CFonly"), ("Content-only", "HyCoMus-ContentOnly"),
            ("Concat", "HyCoMus-Concat"), ("SSL-сіз", "HyCoMus-noSSL"), ("BCE", "HyCoMus-BCE"),
            ("d = 32", "HyCoMus-d32"), ("d = 128", "HyCoMus-d128"), ("Толық (негізгі)", "HyCoMus")]
    fig, ax = plt.subplots(figsize=(7, 5))
    for lbl, k in rows:
        wx, cy = S[k]["NDCG@10"]["mean"], S[k]["cold_NDCG@10"]["mean"]
        mk = "*" if k == "HyCoMus" else "o"
        ax.scatter(wx, cy, s=160 if mk == "*" else 45, marker=mk, color="black", zorder=3)
        ax.annotate(lbl, (wx, cy), xytext=(6, 4), textcoords="offset points", fontsize=10)
    for base, off in (("BPR-MF", (-48, 10)), ("ItemKNN", (-10, -16))):
        ax.scatter(S[base]["NDCG@10"]["mean"], S[base]["cold_NDCG@10"]["mean"], marker="s",
                   facecolor="white", edgecolor="black", s=45, zorder=3)
        ax.annotate(base, (S[base]["NDCG@10"]["mean"], S[base]["cold_NDCG@10"]["mean"]),
                    xytext=off, textcoords="offset points", fontsize=10)
    ax.set_xlabel("NDCG@10 — жалпы тест"); ax.set_ylabel("NDCG@10 — суық бастау")
    ax.set_xlim(0.115, 0.16); ax.set_ylim(-0.005, 0.17); ax.grid(alpha=0.3, lw=0.4)
    fig.tight_layout(); fig.savefig(OUT / "fig5_ablation.png"); plt.close(fig)


# 6 — қателер талдауы ------------------------------------------------------------------
def fig_errors(an: dict):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    q = an["by_item_pop"]
    lbl = ["Q1\n(≤10)", "Q2\n(11–41)", "Q3\n(42–123)", "Q4\n(>123)"]
    v = [q[k]["HR"] for k in ("Q1", "Q2", "Q3", "Q4")]
    bs = a1.bar(lbl, v, color="#bbbbbb", edgecolor="black")
    for b in bs:
        a1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}", ha="center", fontsize=9)
    a1.set_ylabel("HR@10"); a1.set_xlabel("Тест объектісінің танымалдық квартилі (оқыту тыңдаушылары)")
    a1.set_title("а) Танымалдық бойынша сапа"); a1.set_ylim(0, 0.6)
    act = an["by_activity"]
    lbl2 = ["5–20", "21–40", "41–50"]
    v2 = [act["1-20"]["NDCG"], act["21-40"]["NDCG"], act["41-60"]["NDCG"]]
    bs = a2.bar(lbl2, v2, color="white", edgecolor="black", hatch="..")
    for b in bs:
        a2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}", ha="center", fontsize=9)
    a2.set_ylabel("NDCG@10"); a2.set_xlabel("Пайдаланушының оқытудағы әрекеттесу саны")
    a2.set_title("ә) Белсенділік бойынша сапа"); a2.set_ylim(0, 0.22)
    for a in (a1, a2):
        a.grid(axis="y", alpha=0.3, lw=0.4)
    fig.tight_layout(); fig.savefig(OUT / "fig6_errors.png"); plt.close(fig)


if __name__ == "__main__":
    import sys
    fig_arch(); fig_data(); fig_curves(); fig_compare(); fig_ablation()
    if len(sys.argv) > 1:
        fig_errors(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    print("ok", sorted(p.name for p in OUT.iterdir()))
