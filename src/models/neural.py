"""Нейрондық модельдер: BPR-MF, LightGCN және гибридті HyCoMus."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# BPR-MF — (1) формуласы
# --------------------------------------------------------------------------- #
class BPRMF(nn.Module):
    name = "BPR-MF"
    needs_features = False

    def __init__(self, n_users: int, n_items: int, dim: int = 64, **_):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, u, i, feats=None):
        return (self.user_emb(u) * self.item_emb(i)).sum(-1) + self.item_bias(i).squeeze(-1)


# --------------------------------------------------------------------------- #
# LightGCN — силабустың 14-аптасы (GCN)
# --------------------------------------------------------------------------- #
class LightGCN(nn.Module):
    """Жеңілдетілген графтық конволюция: сызықтық емес активация жоқ."""

    name = "LightGCN"
    needs_features = False

    def __init__(self, n_users: int, n_items: int, dim: int = 64, n_layers: int = 3,
                 adj: torch.Tensor | None = None, **_):
        super().__init__()
        self.n_users, self.n_items, self.n_layers = n_users, n_items, n_layers
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        self.register_buffer("adj", adj if adj is not None else torch.empty(0))
        self._cache: tuple[torch.Tensor, torch.Tensor] | None = None

    @staticmethod
    def build_adj(train, n_users: int, n_items: int) -> torch.Tensor:
        """Симметриялы нормаланған екі жақты граф: D^-1/2 A D^-1/2."""
        u = torch.as_tensor(train["user"].to_numpy(), dtype=torch.long)
        i = torch.as_tensor(train["item"].to_numpy(), dtype=torch.long) + n_users
        rows = torch.cat([u, i])
        cols = torch.cat([i, u])
        n = n_users + n_items
        deg = torch.bincount(rows, minlength=n).clamp(min=1).float()
        vals = deg[rows].pow(-0.5) * deg[cols].pow(-0.5)
        return torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (n, n)).coalesce()

    def propagate(self):
        x = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        out = x
        for _ in range(self.n_layers):
            x = torch.sparse.mm(self.adj, x)
            out = out + x
        out = out / (self.n_layers + 1)
        return out[: self.n_users], out[self.n_users:]

    def forward(self, u, i, feats=None):
        pu, qi = self.propagate()
        return (pu[u] * qi[i]).sum(-1)

    def train(self, mode: bool = True):
        self._cache = None
        return super().train(mode)


# --------------------------------------------------------------------------- #
# HyCoMus — ұсынылатын гибридті модель
# --------------------------------------------------------------------------- #
class ContentEncoder(nn.Module):
    """Контенттік энкодер — (5) формуласы.

    LayerNorm қолданылады (BatchNorm емес): BPR шығынында оң және теріс
    мысалдар бір батчта бірге өңделмесе, топтамалық статистика арқылы
    ақпарат ағып кетеді және шығын жасанды түрде нөлге ұмтылады.
    """

    def __init__(self, n_feat: int, dim: int = 64, hidden: int = 256, p_drop: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feat, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return self.net(x)


class HyCoMus(nn.Module):
    """Қос тармақты гибрид: CF эмбеддингтері + контенттік энкодер.

    fusion='attention' → (7)–(8) формулалары бойынша қақпалы назар аудару;
    fusion='concat'    → (6) формуласы бойынша қарапайым конкатенация.
    """

    name = "HyCoMus"
    needs_features = True

    def __init__(self, n_users: int, n_items: int, n_feat: int, dim: int = 64,
                 p_drop: float = 0.3, fusion: str = "attention",
                 use_cf: bool = True, use_content: bool = True, **_):
        super().__init__()
        assert use_cf or use_content, "кемінде бір тармақ қосулы болуы керек"
        self.dim, self.fusion = dim, fusion
        self.use_cf, self.use_content = use_cf, use_content

        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        # std=0.01 болса, p_u ⊙ q_i ~ 1e-4 шамасында болып, MLP-дің ReLU
        # қабаттарынан кейін сигнал ығысулармен басылады да, CF тармағы
        # мүлде оқымай қалады (шығын ln2 = 0,6931 деңгейінде қатып қалады).
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

        self.content = ContentEncoder(n_feat, dim, p_drop=p_drop) if use_content else None

        if fusion == "attention" and use_cf and use_content:
            self.att_W = nn.Linear(dim, dim)
            self.att_w = nn.Linear(dim, 1, bias=False)
            in_dim = dim * 2                      # [назар векторы ‖ c_i]
        else:
            in_dim = dim * (int(use_cf) + 2 * int(use_content))

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    # -- контрастивті алдын ала оқытуға арналған проекция (SimCLR, 13-апта) --
    def encode_content(self, x):
        return self.content(x)

    def _attend(self, v_cf, v_cnt):
        """(7) формуласы: екі тармақтың салмағын softmax арқылы есептеу."""
        v = torch.stack([v_cf, v_cnt], dim=1)                 # (B, 2, d)
        a = self.att_w(torch.tanh(self.att_W(v)))             # (B, 2, 1)
        alpha = torch.softmax(a, dim=1)
        return (alpha * v).sum(dim=1), alpha.squeeze(-1)

    def forward(self, u, i, feats, cold: bool = False, return_alpha: bool = False):
        pu = self.user_emb(u)
        parts, alpha = [], None

        ci = self.content(feats) if self.use_content else None
        if self.use_cf:
            qi = torch.zeros_like(pu) if cold else self.item_emb(i)
        if self.use_cf and self.use_content and self.fusion == "attention":
            fused, alpha = self._attend(pu * qi, pu * ci)
            parts = [fused, ci]
        else:
            if self.use_cf:
                parts.append(pu * qi)
            if self.use_content:
                parts += [pu * ci, ci]

        out = self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)
        return (out, alpha) if return_alpha else out


# --------------------------------------------------------------------------- #
# Шығын функциялары
# --------------------------------------------------------------------------- #
def bpr_loss(pos, neg):
    """(10) формуласы."""
    return -F.logsigmoid(pos - neg).mean()


def bce_loss(pos, neg):
    """(11) формуласы."""
    logits = torch.cat([pos, neg])
    target = torch.cat([torch.ones_like(pos), torch.zeros_like(neg)])
    return F.binary_cross_entropy_with_logits(logits, target)


def info_nce(z1, z2, tau: float = 0.2):
    """(17) формуласы — контрастивті алдын ала оқыту."""
    z1, z2 = F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)
    sim = z1 @ z2.t() / tau
    labels = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels))


def augment(x: torch.Tensor, noise: float = 0.1, mask_p: float = 0.15) -> torch.Tensor:
    """SimCLR тектес аугментация: гаусстық шу + белгілерді кездейсоқ маскалау."""
    x = x + noise * torch.randn_like(x)
    mask = (torch.rand_like(x) > mask_p).float()
    return x * mask
