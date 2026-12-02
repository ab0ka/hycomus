"""Рейтингтеу метрикалары: HR@K, NDCG@K, MRR, Coverage@K, Novelty@K."""
from __future__ import annotations

import numpy as np


def ranking_metrics(ranks: np.ndarray, k: int = 10) -> dict[str, float]:
    """ranks — әр пайдаланушы үшін дұрыс объектінің орны (1-ден басталады)."""
    ranks = np.asarray(ranks, dtype=np.float64)
    hit = ranks <= k
    hr = float(hit.mean())
    ndcg = float(np.where(hit, 1.0 / np.log2(ranks + 1.0), 0.0).mean())   # (13)
    mrr = float((1.0 / ranks).mean())                                     # (14)
    return {"HR@%d" % k: hr, "NDCG@%d" % k: ndcg, "MRR": mrr}


def coverage(topk: np.ndarray, n_items: int) -> float:
    """Ұсынылған бірегей объектілердің каталогтағы үлесі — (15)."""
    return float(len(np.unique(topk)) / n_items)


def novelty(topk: np.ndarray, item_pop: np.ndarray) -> float:
    """Ұсыныстың орташа ақпараттық мазмұны (өзіндік ақпарат) — (16)."""
    p = np.clip(item_pop[topk], 1e-12, None)
    return float((-np.log2(p)).mean())
