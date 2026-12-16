"""Locust user: sends one real test image per request, no think time (closed loop)."""
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, task

ROOT = Path(__file__).resolve().parents[2]
_d = np.load(ROOT / "lab10" / "artifacts" / "test_1000.npz")
PAYLOADS = [{"image": ((im / 255.0 - 0.2860) / 0.3530).astype(np.float32).tolist()} for im in _d["images"][:200]]


class Client(HttpUser):
    wait_time = constant(0)

    def on_start(self):
        self.i = 0

    @task
    def predict(self):
        self.client.post("/predict", json=PAYLOADS[self.i % len(PAYLOADS)])
        self.i += 1
