"""Train the project baseline and write project/results/metrics.json.

Run from repo root:  python project/src/train_baseline.py   (~10-20 min on CPU)
"""
import io
import json
import platform
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import RES, build, load_config


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16x16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 8x8
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
                                  nn.Linear(128, 10))

    def forward(self, x):
        return self.head(self.features(x))


@torch.no_grad()
def accuracy(model, X, y):
    model.eval()
    return sum((model(X[i:i + 1000]).argmax(1) == y[i:i + 1000]).sum().item()
               for i in range(0, len(X), 1000)) / len(X)


def main():
    cfg = load_config()
    b = cfg["baseline"]
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    (Xtr, ytr), (Xval, yval), (Xte, yte), info = build(cfg)

    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=b["lr"])
    history = []
    for ep in range(b["epochs"]):
        model.train()
        g = torch.Generator().manual_seed(cfg["seed"] + ep)
        t0, tot, n = time.perf_counter(), 0.0, 0
        for x, y in DataLoader(TensorDataset(Xtr, ytr), batch_size=b["batch_size"],
                               shuffle=True, generator=g):
            flip = torch.rand(len(x), generator=g) < 0.5            # random horizontal flip
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        val = accuracy(model, Xval, yval)
        history.append({"epoch": ep + 1, "train_loss": round(tot / n, 4), "val_acc": round(val, 4),
                        "epoch_s": round(time.perf_counter() - t0, 1)})
        print(history[-1])

    torch.save(model.state_dict(), RES / "baseline.pt")
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    size_mb = buf.getbuffer().nbytes / 2**20

    # latency as in the proposal: batch 1, single thread, median of 100 after warm-up
    torch.set_num_threads(1)
    model.eval()
    x1 = Xte[:1]
    with torch.no_grad():
        for _ in range(10):
            model(x1)
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            model(x1)
            ts.append(time.perf_counter() - t0)
    lat = float(np.median(ts)) * 1e3
    test_acc = accuracy(model, Xte, yte)
    t = cfg["targets"]

    metrics = {
        "model": "SmallCNN baseline (float32)",
        "test_acc": round(test_acc, 4),
        "val_acc": history[-1]["val_acc"],
        "params": sum(p.numel() for p in model.parameters()),
        "size_MB": round(size_mb, 3),
        "latency_ms_b1_1thread": round(lat, 3),
        "targets": t,
        "meets_targets": {"test_acc": test_acc >= t["test_acc"],
                          "latency": lat <= t["latency_ms_b1_1thread"],
                          "size": size_mb <= t["size_MB"]},
        "history": history,
        "data": {k: info[k] for k in ("raw_sha256", "processed_sha256", "n_train", "n_val",
                                       "n_test", "mean", "std")},
        "config": cfg,
        "environment": {"python": platform.python_version(), "torch": torch.__version__},
    }
    (RES / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("test_acc", "params", "size_MB",
                                               "latency_ms_b1_1thread", "meets_targets")}, indent=2))


if __name__ == "__main__":
    main()
