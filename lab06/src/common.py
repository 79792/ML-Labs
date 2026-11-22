"""Shared training pipeline driven by one YAML config dict."""
import copy
import random
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import mlflow
import numpy as np
import psutil
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[2]
LAB = Path(__file__).resolve().parents[1]
RES = LAB / "results"
RES.mkdir(parents=True, exist_ok=True)


# ---------- config ----------
def load_config(path=LAB / "config.yaml", overrides=None):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key, val in (overrides or {}).items():
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node[p]
        node[last] = val
    return cfg


def parse_set_args(items):
    """'optim.lr=0.01' -> {'optim.lr': 0.01}"""
    out = {}
    for item in items or []:
        k, v = item.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


# ---------- reproducibility ----------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(cfg):
    want = cfg["train"]["device"]
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


# ---------- model (best model from Lab 3) ----------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.net(x)


# ---------- data ----------
def get_datasets(cfg):
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.2860,), (0.3530,))])
    root = ROOT / cfg["data"]["root"]
    full = datasets.FashionMNIST(root, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=tf)
    # fixed split, same for every run
    perm = torch.randperm(len(full), generator=torch.Generator().manual_seed(cfg["seed"]))
    n_val = cfg["data"]["val_size"]
    val = Subset(full, perm[:n_val].tolist())
    train = Subset(full, perm[n_val:].tolist())
    return train, val, test


def make_train_loader(cfg, train_ds):
    # own generator: reseeded per epoch, so shuffle order does not depend on resume
    gen = torch.Generator()
    sampler = RandomSampler(train_ds, generator=gen)
    loader = DataLoader(train_ds, batch_size=cfg["data"]["batch_size"], sampler=sampler,
                        num_workers=cfg["data"]["num_workers"])
    return loader, gen


def make_eval_loader(ds):
    return DataLoader(ds, batch_size=512)


# ---------- optimizer / scheduler ----------
def make_optimizer(cfg, model):
    o = cfg["optim"]
    if o["name"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=o["lr"], momentum=o["momentum"],
                               weight_decay=o["weight_decay"])
    return torch.optim.Adam(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])


def make_scheduler(cfg, opt):
    s = cfg["sched"]
    if s["name"] == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=s["step_size"], gamma=s["gamma"])
    if s["name"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    if s["name"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=s["factor"],
                                                          patience=s["patience"])
    return None


# ---------- memory ----------
class PeakMemory:
    """Peak process RSS (MiB) sampled in a background thread; on CUDA uses the allocator."""

    def __init__(self, device):
        self.device, self.peak, self._stop = device, 0.0, threading.Event()

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        proc = psutil.Process()

        def sample():
            while not self._stop.is_set():
                self.peak = max(self.peak, proc.memory_info().rss / 2**20)
                time.sleep(0.02)
        self._t = threading.Thread(target=sample, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        if self.device.type == "cuda":
            self.peak = torch.cuda.max_memory_allocated() / 2**20


# ---------- evaluation ----------
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    loss = correct = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss += loss_fn(out, y).item()
        correct += (out.argmax(1) == y).sum().item()
        n += y.numel()
    return loss / n, correct / n


# ---------- training ----------
def train_one_epoch(model, loader, opt, loss_fn, device, accum_steps, prof_labels=False):
    """Returns (mean loss, samples, seconds, phase times). prof_labels adds record_function scopes."""
    from torch.profiler import record_function
    rf = record_function if prof_labels else (lambda name: nullcontext())
    phases = {"data_loading": 0.0, "forward": 0.0, "backward": 0.0, "optimizer_step": 0.0}

    model.train()
    opt.zero_grad()
    total_loss, n, step = 0.0, 0, 0
    it = iter(loader)
    t_epoch = time.perf_counter()
    n_batches = len(loader)
    for i in range(n_batches):
        t0 = time.perf_counter()
        with rf("data_loading"):
            x, y = next(it)
            x, y = x.to(device), y.to(device)
        t1 = time.perf_counter()
        with rf("forward"):
            out = model(x)
            loss = loss_fn(out, y)
        t2 = time.perf_counter()
        with rf("backward"):
            (loss / accum_steps).backward()      # scale so accumulated grad = mean
        t3 = time.perf_counter()
        step += 1
        last = i == n_batches - 1
        if step % accum_steps == 0 or last:      # flush leftover at epoch end
            with rf("optimizer_step"):
                opt.step()
                opt.zero_grad()
        t4 = time.perf_counter()
        for k, a, b in [("data_loading", t0, t1), ("forward", t1, t2),
                        ("backward", t2, t3), ("optimizer_step", t3, t4)]:
            phases[k] += b - a
        total_loss += loss.item() * y.numel()
        n += y.numel()
    return total_loss / n, n, time.perf_counter() - t_epoch, phases


def save_checkpoint(path, model, opt, sched, epoch, history, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched else None,
        "history": history,
        "config": cfg,
        "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                "python": random.getstate()},
    }, path)


def run_training(cfg, run_name, stop_at_epoch=None, resume_from=None, quiet=False):
    """Full pipeline: seed, data, model, train/val per epoch, checkpoints, MLflow.

    stop_at_epoch: simulate an interruption after this epoch.
    resume_from: checkpoint path to continue from.
    Returns history (list of per-epoch dicts) and final test accuracy (None if stopped early).
    """
    cfg = copy.deepcopy(cfg)
    set_seed(cfg["seed"])
    device = get_device(cfg)
    train_ds, val_ds, test_ds = get_datasets(cfg)
    train_dl, gen = make_train_loader(cfg, train_ds)
    val_dl, test_dl = make_eval_loader(val_ds), make_eval_loader(test_ds)

    model = CNN().to(device)
    opt = make_optimizer(cfg, model)
    sched = make_scheduler(cfg, opt)
    loss_fn = nn.CrossEntropyLoss()
    history, start_epoch = [], 1

    if resume_from:
        ck = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if sched and ck["scheduler"]:
            sched.load_state_dict(ck["scheduler"])
        history = ck["history"]
        start_epoch = ck["epoch"] + 1
        torch.set_rng_state(ck["rng"]["torch"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])

    ck_dir = ROOT / cfg["checkpoint"]["dir"] / run_name
    mlflow.set_tracking_uri((ROOT / cfg["mlflow"]["tracking_dir"]).as_uri())
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    with mlflow.start_run(run_name=run_name + ("-resumed" if resume_from else "")):
        mlflow.log_params(flatten(cfg))
        mlflow.log_param("device", str(device))
        if resume_from:
            mlflow.log_param("resumed_from_epoch", start_epoch - 1)
        cfg_path = RES / f"config_{run_name}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        mlflow.log_artifact(str(cfg_path))

        with PeakMemory(device) as mem:
            for epoch in range(start_epoch, cfg["train"]["epochs"] + 1):
                gen.manual_seed(cfg["seed"] + epoch)          # same shuffle per epoch
                tr_loss, n, secs, _ = train_one_epoch(model, train_dl, opt, loss_fn, device,
                                                      cfg["train"]["accum_steps"])
                val_loss, val_acc = evaluate(model, val_dl, device)
                lr = opt.param_groups[0]["lr"]
                if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    sched.step(val_loss)
                elif sched:
                    sched.step()
                row = {"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
                       "val_acc": val_acc, "lr": lr, "epoch_s": secs,
                       "throughput": n / secs}
                history.append(row)
                mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
                save_checkpoint(ck_dir / "last.pt", model, opt, sched, epoch, history, cfg)
                if not quiet:
                    print(f"[{run_name}] epoch {epoch}/{cfg['train']['epochs']} "
                          f"loss {tr_loss:.4f} val_acc {val_acc:.4f} lr {lr:.2e} "
                          f"{n / secs:.0f} samples/s")
                if stop_at_epoch and epoch == stop_at_epoch:
                    print(f"[{run_name}] simulated interruption after epoch {epoch}")
                    return history, None, mem

        _, test_acc = evaluate(model, test_dl, device)
        mlflow.log_metric("test_acc", test_acc)
        mlflow.log_metric("peak_mem_mib", mem.peak)
        mlflow.log_artifact(str(ck_dir / "last.pt"))
        if not quiet:
            print(f"[{run_name}] test_acc {test_acc:.4f}, peak mem {mem.peak:.0f} MiB")
    return history, test_acc, mem
