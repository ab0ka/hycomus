"""FastAPI ұсыныс сервисі (силабустың 15-аптасы: MLOps, REST API, Docker).

Іске қосу:
    uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.data_loader import build_dataset, content_only
from src.models.neural import HyCoMus
from src.train import Config, train_neural

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "results" / "hycomus.pt"
CKPT_FULL = ROOT / "results" / "hycomus_full.pt"   # export_demo.py оқытқан толық модель

app = FastAPI(title="HyCoMus — музыкалық ұсыныстар сервисі", version="1.0")

STATE: dict = {}


class Recommendation(BaseModel):
    item_id: int
    name: str
    score: float
    cf_weight: float | None = None
    content_weight: float | None = None
    explanation: str


@app.on_event("startup")
def load_model() -> None:
    """Модельді жүктейді; сақталған салмақ жоқ болса, жылдам режимде оқытады."""
    ds = build_dataset(seed=42)
    cfg = Config(model="hycomus", epochs=8, ssl_epochs=5)
    model = HyCoMus(ds.n_users, ds.n_items, ds.n_features,
                    dim=cfg.dim, p_drop=cfg.p_drop, fusion=cfg.fusion)
    if CKPT_FULL.exists():                                 # платформа мен API бір модельді көрсетеді
        model.load_state_dict(torch.load(CKPT_FULL, map_location="cpu"))
    elif CKPT.exists():
        model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    else:
        model, _, _ = train_neural(ds, cfg)
        CKPT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CKPT)
    model.eval()

    feats = torch.as_tensor(ds.item_features)
    with torch.no_grad():
        # ұқсастық тек тегтер бойынша: мінез-құлықтық бағандар суық объектілерді жабыстырады
        content_vec = model.encode_content(torch.as_tensor(content_only(ds.item_features)))
    norm = torch.nn.functional.normalize(content_vec, dim=-1)

    STATE.update(ds=ds, model=model, feats=feats, content_norm=norm, cfg=cfg)


@app.get("/health")
def health() -> dict:
    ds = STATE.get("ds")
    return {"status": "ok" if ds else "loading",
            "users": getattr(ds, "n_users", 0),
            "items": getattr(ds, "n_items", 0)}


@app.get("/recommend", response_model=list[Recommendation])
def recommend(user_id: int = Query(..., ge=0), k: int = Query(10, ge=1, le=100)):
    """Тіркелген пайдаланушыға жеке ұсыныс."""
    ds, model = STATE["ds"], STATE["model"]
    if user_id >= ds.n_users:
        raise HTTPException(404, f"user_id {user_id} табылмады (0..{ds.n_users - 1})")

    items = torch.arange(ds.n_items)
    users = torch.full_like(items, user_id)
    with torch.no_grad():
        scores, alpha = model(users, items, STATE["feats"], return_alpha=True)
    scores = scores.numpy()
    seen = list(ds.user_history[user_id])
    if seen:
        scores[seen] = -np.inf                              # тыңдалғандарды алып тастау

    top = np.argsort(-scores)[:k]
    out = []
    for i in top:
        a = alpha[i].tolist() if alpha is not None else [None, None]
        cf, cnt = (a + [None, None])[:2]
        if cf is None:
            expl = "гибридті ұпай"
        elif cf >= cnt:
            expl = "ұқсас тыңдаушылардың таңдауы негізінде"
        else:
            expl = "треккің мазмұндық сипаттамалары негізінде"
        out.append(Recommendation(item_id=int(i), name=ds.item_names[int(i)],
                                  score=float(scores[i]), cf_weight=cf,
                                  content_weight=cnt, explanation=expl))
    return out


@app.get("/similar", response_model=list[Recommendation])
def similar(item_id: int = Query(..., ge=0), k: int = Query(10, ge=1, le=100)):
    """Контенттік векторға негізделген ұқсас тректер — суық бастау үшін жұмыс істейді."""
    ds = STATE["ds"]
    if item_id >= ds.n_items:
        raise HTTPException(404, f"item_id {item_id} табылмады")
    sim = (STATE["content_norm"] @ STATE["content_norm"][item_id]).numpy()
    sim[item_id] = -np.inf
    top = np.argsort(-sim)[:k]
    return [Recommendation(item_id=int(i), name=ds.item_names[int(i)],
                           score=float(sim[i]),
                           explanation="контенттік ұқсастық (cold start)") for i in top]


@app.get("/metrics")
def metrics() -> dict:
    """Соңғы эксперимент нәтижелерінің жинағы."""
    f = ROOT / "results" / "summary.json"
    if not f.exists():
        raise HTTPException(404, "summary.json әлі жоқ — run_experiments.py орындаңыз")
    return json.loads(f.read_text(encoding="utf-8"))


STATIC = Path(__file__).parent / "static"
if STATIC.exists():
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/demo.js")
    def demo_data() -> FileResponse:
        """Платформаның офлайн-деректері (export_demo.py жасайды)."""
        f = STATIC / "demo.js"
        if not f.exists():
            raise HTTPException(404, "demo.js жоқ — python export_demo.py орындаңыз")
        return FileResponse(f, media_type="application/javascript")
