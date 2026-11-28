"""Data, models, training and measurement helpers for Lab 7."""
import gzip
import io
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
RES = Path(__file__).resolve().parents[1] / "results"
RES.mkdir(parents=True, exist_ok=True)
CKPT = ROOT / "data" / "lab07"
CKPT.mkdir(parents=True, exist_ok=True)
BATCH = 128


def set_seed(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


# ---------- data: whole dataset as tensors, no per-item Python transform ----------
def load_data():
    root = ROOT / "data"
    tr = datasets.FashionMNIST(root, train=True, download=True)
    te = datasets.FashionMNIST(root, train=False, download=True)

    def prep(ds):
        x = ds.data.float().div(255).sub(0.2860).div(0.3530).unsqueeze(1)
        return x, ds.targets.clone()

    X, y = prep(tr)
    X_te, y_te = prep(te)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(SEED))
    val, train = perm[:5000], perm[5000:]
    return (X[train], y[train]), (X[val], y[val]), (X_te, y_te)


def loader(*tensors, shuffle=False, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(*tensors), batch_size=BATCH, shuffle=shuffle, generator=g)


# ---------- model ----------
class Net(nn.Module):
    """conv(c1) -> pool -> conv(c2) -> pool -> fc(hidden) -> fc(10)."""

    def __init__(self, c1, c2, hidden):
        super().__init__()
        self.c1, self.c2, self.hidden = c1, c2, hidden
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.fc1 = nn.Linear(c2 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))      # 28 -> 14
        x = self.pool(F.relu(self.conv2(x)))      # 14 -> 7
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)


def teacher_model():
    return Net(32, 64, 300)       # ~963k params


def student_model():
    return Net(16, 32, 60)        # ~99.5k params


# ---------- train / eval ----------
@torch.no_grad()
def accuracy(model, X, y):
    model.eval()
    correct = 0
    for i in range(0, len(X), 1000):
        correct += (model(X[i:i + 1000]).argmax(1) == y[i:i + 1000]).sum().item()
    return correct / len(X)


def kd_loss(s_logits, t_logits, y, T=4.0, alpha=0.5):
    """alpha*CE + (1-alpha)*T^2*KL between softened teacher and student distributions."""
    ce = F.cross_entropy(s_logits, y)
    kl = F.kl_div(F.log_softmax(s_logits / T, dim=1), F.softmax(t_logits / T, dim=1),
                  reduction="batchmean")
    return alpha * ce + (1 - alpha) * T * T * kl


def train(model, train_data, epochs, lr=1e-3, teacher_logits=None, seed=SEED, log=None,
          tag=""):
    """Plain CE training, or distillation when teacher_logits is given."""
    X, y = train_data
    tensors = (X, y) if teacher_logits is None else (X, y, teacher_logits)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        model.train()
        t0, tot, n = time.perf_counter(), 0.0, 0
        for batch in loader(*tensors, shuffle=True, seed=seed + ep):
            opt.zero_grad()
            out = model(batch[0])
            loss = (F.cross_entropy(out, batch[1]) if teacher_logits is None
                    else kd_loss(out, batch[2], batch[1]))
            loss.backward()
            opt.step()
            tot += loss.item() * len(batch[1])
            n += len(batch[1])
        msg = f"{tag} epoch {ep + 1}/{epochs} loss {tot / n:.4f} ({time.perf_counter() - t0:.1f}s)"
        print(msg)
        if log is not None:
            log.append(msg)
    return model


@torch.no_grad()
def logits_of(model, X):
    model.eval()
    return torch.cat([model(X[i:i + 1000]) for i in range(0, len(X), 1000)])


# ---------- measurements ----------
def prunable(model):
    return [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def n_nonzero(model):
    return sum(int((p != 0).sum()) for p in model.parameters())


def sparsity(model):
    w = [m.weight for m in prunable(model)]
    return sum(int((t == 0).sum()) for t in w) / sum(t.numel() for t in w)


def dense_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def gzip_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(gzip.compress(buf.getvalue()))


def raw_dense_bytes(model):
    return sum(p.numel() * 4 for p in model.parameters())     # float32


def sparse_csr_bytes(model):
    """Raw bytes if weights are stored as CSR: float32 values + int64 column ids + int64 row ptrs."""
    total = 0
    for k, v in model.state_dict().items():
        if k.endswith("weight"):
            nnz, rows = int((v != 0).sum()), v.shape[0]
            total += nnz * (4 + 8) + (rows + 1) * 8
        else:
            total += v.numel() * 4
    return total


def flops(model, effective=False):
    """2*MACs of conv/linear layers for one 28x28 image; effective scales by weight density."""
    total, hooks = 0.0, []

    def hook(m, inp, out):
        nonlocal total
        if isinstance(m, nn.Conv2d):
            f = 2 * out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        else:
            f = 2 * m.in_features * m.out_features
        if effective:
            f *= float((m.weight != 0).float().mean())
        total += f

    for m in prunable(model):
        hooks.append(m.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 1, 28, 28))
    for h in hooks:
        h.remove()
    return int(total)


@torch.no_grad()
def latency_ms(fn, runs, warmup=10):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return float(np.median(t)) * 1e3


def model_latency(model):
    model.eval()
    x1, x128 = torch.randn(1, 1, 28, 28), torch.randn(128, 1, 28, 28)
    return (latency_ms(lambda: model(x1), 200), latency_ms(lambda: model(x128), 30))


ASSUMED_CPU_W = 15.0   # typical laptop CPU package power under load


@torch.no_grad()
def energy_per_1k(model, X):
    """Energy per 1000 test images. Tries CodeCarbon; always also gives time x 15 W estimate."""
    model.eval()

    def run(seconds=3.0):
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            for i in range(0, len(X), 512):
                model(X[i:i + 512])
            n += len(X)
        return n, time.perf_counter() - t0

    est_j, cc_j = None, None
    try:
        from codecarbon import OfflineEmissionsTracker
        tr = OfflineEmissionsTracker(country_iso_code="POL", save_to_file=False,
                                     log_level="error", measure_power_secs=1)
        tr.start()
        n, secs = run()
        tr.stop()
        kwh = tr.final_emissions_data.energy_consumed
        cc_j = kwh * 3.6e6 / n * 1000
    except Exception as e:                    # codecarbon missing or no power source
        print(f"CodeCarbon not used: {type(e).__name__}: {str(e)[:80]}")
        n, secs = run()
    est_j = secs * ASSUMED_CPU_W / n * 1000
    return est_j, cc_j
