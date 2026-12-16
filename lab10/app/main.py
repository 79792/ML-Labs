"""FastAPI inference service.

Run from repo root:  uvicorn lab10.app.main:app --port 8000
Other model:        set MODEL_CONFIG=project/serve_config.json  (same service, different config)
"""
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .model import Model
from .preprocess import InputError, drift_feature, input_hash, load_config, validate


class PredictRequest(BaseModel):
    image: list            # normalized C x H x W (or H x W for grayscale) nested list

    model_config = {"json_schema_extra": {"example": {"image": [[-0.81] * 28] * 28}}}


class PredictResponse(BaseModel):
    predicted_class: int
    label: str
    confidence: float
    probabilities: list[float]
    latency_ms: float


class RequestLogger:
    """Appends one JSON line per request; a lock keeps lines whole under concurrency."""

    def __init__(self, log_dir):
        self.path = Path(log_dir) / "requests.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def log(self, **rec):
        line = json.dumps(rec)
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    app.state.cfg = cfg
    app.state.model = Model(cfg)                                  # loaded ONCE at startup
    log_dir = Path(os.environ.get("LOG_DIR", cfg["log_dir"]))
    if not log_dir.is_absolute():
        log_dir = Path(cfg["_root"]) / log_dir
    app.state.logger = RequestLogger(log_dir)
    app.state.started = time.time()
    yield


app = FastAPI(title="ML inference service", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def bad_body(request: Request, exc: RequestValidationError):
    # malformed JSON / missing field -> 400 instead of FastAPI's default 422
    msgs = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
    return JSONResponse(status_code=400, content={"detail": f"invalid request body: {msgs}"})


@app.get("/health")
def health():
    cfg = app.state.cfg
    return {"status": "ok", "model": cfg["name"], "model_loaded": app.state.model is not None,
            "input_shape": cfg["input_shape"], "classes": len(cfg["labels"]),
            "uptime_s": round(time.time() - app.state.started, 1)}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    cfg = app.state.cfg
    try:
        x = validate(req.image, cfg)
    except InputError as e:
        raise HTTPException(status_code=400, detail=str(e))
    probs = app.state.model.predict_proba(x)[0]
    k = int(probs.argmax())
    latency = (time.perf_counter() - t0) * 1e3
    app.state.logger.log(time=datetime.now(timezone.utc).isoformat(), input_hash=input_hash(x),
                         prediction=k, confidence=round(float(probs[k]), 6),
                         latency_ms=round(latency, 4), input_mean=round(drift_feature(x), 6))
    return PredictResponse(predicted_class=k, label=cfg["labels"][k], confidence=float(probs[k]),
                           probabilities=[float(p) for p in probs], latency_ms=latency)
