"""Барлық эксперименттерді (Э1–Э6) орындап, жинақ кесте шығарады.

Қолданылуы:
    python run_experiments.py                 # толық жиынтық, 3 seed
    python run_experiments.py --quick         # жылдам тексеру, 1 seed
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics as st
from pathlib import Path

import torch

from src.data_loader import build_dataset
from src.train import Config, run

RESULTS = Path(__file__).parent / "results"


def experiment_grid(quick: bool) -> list[Config]:
    ep = 6 if quick else 60
    ssl = 3 if quick else 20
    base = dict(epochs=ep, ssl_epochs=ssl)
    return [
        # Э1 — базалық шешімдер
        Config(model="popularity", tag="Popularity", **base),
        Config(model="itemknn", tag="ItemKNN", **base),
        Config(model="item2vec", tag="Item2Vec", **base),
        Config(model="bprmf", tag="BPR-MF", **base),
        Config(model="lightgcn", tag="LightGCN", **base),
        # Э2 — негізгі модель
        Config(model="hycomus", tag="HyCoMus", **base),
        # Э3 — шығын функциясы
        Config(model="hycomus", loss="bce", tag="HyCoMus-BCE", **base),
        # Э4 — абляция
        Config(model="hycomus", use_content=False, tag="HyCoMus-CFonly", **base),
        Config(model="hycomus", use_cf=False, tag="HyCoMus-ContentOnly", **base),
        Config(model="hycomus", fusion="concat", tag="HyCoMus-Concat", **base),
        Config(model="hycomus", tag="HyCoMus-noSSL", **{**base, "ssl_epochs": 0}),
        # Э6 — эмбеддинг өлшемі
        Config(model="hycomus", dim=32, tag="HyCoMus-d32", **base),
        Config(model="hycomus", dim=128, tag="HyCoMus-d128", **base),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="қысқартылған режим")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--synthetic", action="store_true", help="синтетикалық деректерді мәжбүрлеу")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seeds = args.seeds or ([42] if args.quick else [42, 1337, 2024])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info("Құрылғы: %s | seeds: %s", device, seeds)

    agg: dict[str, dict[str, list[float]]] = {}
    for seed in seeds:
        ds = build_dataset(seed=seed, use_synthetic=args.synthetic or None)
        logging.info("Деректер: %d пайдаланушы, %d объект, %d оқыту жолы, %d белгі",
                     ds.n_users, ds.n_items, len(ds.train), ds.n_features)
        for cfg in experiment_grid(args.quick):
            cfg.seed = seed
            res = run(cfg, ds=ds, device=device)
            slot = agg.setdefault(res["name"], {})
            for k, v in res["test"].items():
                slot.setdefault(k, []).append(v)
            for k, v in res["cold"].items():
                slot.setdefault("cold_" + k, []).append(v)
            slot.setdefault("seconds", []).append(res["train_seconds"])

    summary = {
        name: {k: {"mean": round(st.mean(v), 4),
                   "std": round(st.stdev(v), 4) if len(v) > 1 else 0.0}
               for k, v in m.items()}
        for name, m in agg.items()
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    cols = ["HR@10", "NDCG@10", "MRR", "Coverage@10", "Novelty@10", "cold_NDCG@10"]
    width = max(len(n) for n in summary) + 2
    print("\n" + "Модель".ljust(width) + "".join(c.rjust(14) for c in cols))
    print("-" * (width + 14 * len(cols)))
    for name, m in summary.items():
        row = name.ljust(width)
        for c in cols:
            if c in m:
                s = f"{m[c]['mean']:.3f}"
                if m[c]["std"]:
                    s += f"±{m[c]['std']:.3f}"
            else:
                s = "—"
            row += s.rjust(14)
        print(row)
    print(f"\nНәтижелер: {RESULTS / 'summary.json'}")


if __name__ == "__main__":
    main()
