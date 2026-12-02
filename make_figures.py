"""results/ ішіндегі нәтижелерден курстық жұмысқа арналған суреттерді құрады."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parent
RES = ROOT / "results"
FIG = ROOT / "figures"
ORDER = ["Popularity", "ItemKNN", "Item2Vec", "BPR-MF", "LightGCN",
         "HyCoMus-CFonly", "HyCoMus-ContentOnly", "HyCoMus"]


def fig_learning_curve(tag: str = "HyCoMus", seed: int = 42) -> None:
    f = RES / f"{tag}_seed{seed}.json"
    if not f.exists():
        return
    hist = json.loads(f.read_text(encoding="utf-8"))["history"]
    if not hist:
        return
    ep = [h["epoch"] for h in hist]
    key = next(k for k in hist[0] if k.startswith("NDCG@"))
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(ep, [h["loss"] for h in hist], color="#8a5a2b", label="Оқыту шығыны")
    ax1.set_xlabel("Эпоха")
    ax1.set_ylabel("BPR шығыны", color="#8a5a2b")
    ax2 = ax1.twinx()
    ax2.plot(ep, [h[key] for h in hist], color="#2f6f8f", label=f"Валидация {key}")
    ax2.set_ylabel(f"Валидация {key}", color="#2f6f8f")
    best = max(range(len(ep)), key=lambda i: hist[i][key])
    ax2.axvline(ep[best], ls="--", color="#c0392b", lw=1)
    ax1.set_title("Оқыту барысы")
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "learning_curve.png", dpi=160)
    plt.close(fig)


def fig_comparison() -> None:
    f = RES / "summary.json"
    if not f.exists():
        return
    s = json.loads(f.read_text(encoding="utf-8"))
    names = [n for n in ORDER if n in s]
    key = next(k for k in s[names[0]] if k.startswith("NDCG@"))
    vals = [s[n][key]["mean"] for n in names]
    errs = [s[n][key]["std"] for n in names]
    colors = ["#8a5a2b" if n == "HyCoMus" else "#9c8e7c" for n in names]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(names, vals, xerr=errs, color=colors)
    for y, v in enumerate(vals):
        ax.text(v + max(vals) * 0.015, y, f"{v:.3f}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel(key)
    ax.set_title("Модельдерді салыстыру")
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "comparison.png", dpi=160)
    plt.close(fig)


def fig_cold_start() -> None:
    f = RES / "summary.json"
    if not f.exists():
        return
    s = json.loads(f.read_text(encoding="utf-8"))
    key = "cold_NDCG@10"
    names = [n for n in ORDER if n in s and key in s[n]]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(names, [s[n][key]["mean"] for n in names],
            color=["#8a5a2b" if n == "HyCoMus" else "#9c8e7c" for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("NDCG@10 (суық бастау жиыны)")
    ax.set_title("Суық бастау сценарийі")
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "cold_start.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_learning_curve()
    fig_comparison()
    fig_cold_start()
    print(f"Суреттер: {FIG}")
