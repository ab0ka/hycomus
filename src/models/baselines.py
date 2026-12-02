"""Нейрондық емес базалық шешімдер: Popularity, ItemKNN, Item2Vec."""
from __future__ import annotations

import numpy as np
from scipy import sparse


class Popularity:
    """Барлық пайдаланушыға ең танымал объектілерді ұсынады."""

    name = "Popularity"

    def fit(self, train, n_users: int, n_items: int, **_):
        cnt = np.bincount(train["item"].to_numpy(), minlength=n_items).astype(np.float32)
        self.scores = cnt / (cnt.max() + 1e-9)
        return self

    def score(self, user: int, items: np.ndarray) -> np.ndarray:
        return self.scores[items]


class ItemKNN:
    """Бірге кездесу жиілігі бойынша косинустық ұқсастық."""

    name = "ItemKNN"

    def fit(self, train, n_users: int, n_items: int, topk: int = 200, **_):
        R = sparse.csr_matrix(
            (np.ones(len(train), dtype=np.float32),
             (train["user"].to_numpy(), train["item"].to_numpy())),
            shape=(n_users, n_items))
        norm = np.sqrt(R.multiply(R).sum(axis=0)).A1 + 1e-9
        S = (R.T @ R).toarray().astype(np.float32)
        S /= norm[:, None] * norm[None, :]
        np.fill_diagonal(S, 0.0)
        # Әр объект үшін тек topk көршіні қалдыру (шуды азайту)
        if topk < n_items:
            cut = np.partition(S, -topk, axis=1)[:, -topk][:, None]
            S[S < cut] = 0.0
        self.S, self.R = S, R
        return self

    def score(self, user: int, items: np.ndarray) -> np.ndarray:
        hist = self.R[user].indices
        if hist.size == 0:
            return np.zeros(items.size, dtype=np.float32)
        return self.S[np.ix_(items, hist)].sum(axis=1)


class Item2Vec:
    """Skip-gram ендірмелері (word2vec идеясы, силабустың 9-аптасы).

    Пайдаланушының тыңдау жиыны «сөйлем» ретінде қарастырылады.
    SGNS теріс іріктеумен қарапайым SGD арқылы іске асырылған.
    """

    name = "Item2Vec"

    def __init__(self, dim: int = 64, epochs: int = 5, lr: float = 0.025,
                 n_neg: int = 5, seed: int = 42):
        self.dim, self.epochs, self.lr, self.n_neg, self.seed = dim, epochs, lr, n_neg, seed

    def fit(self, train, n_users: int, n_items: int, **_):
        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(0, 0.1, (n_items, self.dim)).astype(np.float32)
        self.C = np.zeros((n_items, self.dim), dtype=np.float32)

        sessions = train.groupby("user")["item"].apply(lambda s: s.to_numpy()).tolist()
        cnt = np.bincount(train["item"].to_numpy(), minlength=n_items).astype(np.float64)
        noise = np.power(cnt + 1e-9, 0.75)
        noise /= noise.sum()

        for ep in range(self.epochs):
            lr = self.lr * (1.0 - ep / self.epochs)
            rng.shuffle(sessions)
            for sess in sessions:
                if sess.size < 2:
                    continue
                for a in sess:
                    b = sess[rng.integers(sess.size)]
                    if b == a:
                        continue
                    negs = rng.choice(n_items, size=self.n_neg, p=noise)
                    tgts = np.concatenate([[b], negs])
                    lbl = np.zeros(tgts.size, dtype=np.float32)
                    lbl[0] = 1.0
                    v = self.W[a]
                    z = self.C[tgts] @ v
                    g = (1.0 / (1.0 + np.exp(-z))) - lbl
                    self.W[a] -= lr * (g @ self.C[tgts])
                    self.C[tgts] -= lr * np.outer(g, v)

        self.user_vec = np.zeros((n_users, self.dim), dtype=np.float32)
        for u, items in train.groupby("user")["item"]:
            self.user_vec[u] = self.W[items.to_numpy()].mean(axis=0)
        n = np.linalg.norm(self.user_vec, axis=1, keepdims=True) + 1e-9
        self.user_vec /= n
        self.Wn = self.W / (np.linalg.norm(self.W, axis=1, keepdims=True) + 1e-9)
        return self

    def score(self, user: int, items: np.ndarray) -> np.ndarray:
        return self.Wn[items] @ self.user_vec[user]
