"""Project data pipeline (same ideas as Lab 4): raw copy untouched, split before
any statistic, normalization fitted on train only, SHA256 hashes for reproducibility."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[2]
PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"
RES.mkdir(parents=True, exist_ok=True)


def load_config():
    with open(PROJ / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def build(cfg):
    root = ROOT / cfg["data"]["root"]
    tr = datasets.CIFAR10(root, train=True, download=True)        # raw uint8 HWC arrays
    te = datasets.CIFAR10(root, train=False, download=True)
    X, y = tr.data, np.array(tr.targets, dtype=np.int64)   # int64: Windows default is int32
    X_te, y_te = te.data, np.array(te.targets, dtype=np.int64)
    raw_hash = sha256(X, y, X_te, y_te)

    # 1) validate: shapes, dtypes, label range, class balance (report only)
    report = {
        "train_shape": list(X.shape), "test_shape": list(X_te.shape), "dtype": str(X.dtype),
        "labels_in_0_9": bool(set(np.unique(y)) <= set(range(10))),
        "train_class_counts": np.bincount(y, minlength=10).tolist(),
        "test_class_counts": np.bincount(y_te, minlength=10).tolist(),
        "exact_duplicate_train_images": int(len(X) - len(np.unique(X.reshape(len(X), -1), axis=0))),
    }

    # 2) split BEFORE computing any statistic
    idx_tr, idx_val = train_test_split(np.arange(len(X)), test_size=cfg["data"]["val_size"],
                                       stratify=y, random_state=cfg["seed"])
    # 3) normalization stats from train split only (no leakage)
    Xtr = X[idx_tr].astype(np.float32) / 255
    mean = Xtr.mean(axis=(0, 1, 2)).tolist()
    std = Xtr.std(axis=(0, 1, 2)).tolist()
    proc_hash = sha256(idx_tr, idx_val, np.array(mean), np.array(std))

    info = {"raw_sha256": raw_hash, "processed_sha256": proc_hash,
            "n_train": len(idx_tr), "n_val": len(idx_val), "n_test": len(X_te),
            "mean": mean, "std": std, "validation": report}
    (RES / "data_report.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    def to_tensor(arr):
        t = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255)
        return (t - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)

    return ((to_tensor(X[idx_tr]), torch.from_numpy(y[idx_tr])),
            (to_tensor(X[idx_val]), torch.from_numpy(y[idx_val])),
            (to_tensor(X_te), torch.from_numpy(y_te)), info)


if __name__ == "__main__":
    *_, info = build(load_config())
    print(json.dumps({k: v for k, v in info.items() if k != "validation"}, indent=2))
    print(json.dumps(info["validation"], indent=2))
