"""Drift detection: recent request inputs vs the training reference (KS test + PSI).

python -m lab10.monitoring.drift          (from repo root) checks the last window of logs/requests.jsonl
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from lab10.app.preprocess import load_config


def psi(reference, current, bins=10):
    """Population Stability Index with bins at the reference quantiles."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-6, None), np.clip(cur, 1e-6, None)      # avoid log(0)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def check(reference, current, cfg):
    d = cfg["drift"]
    ks = ks_2samp(reference, current)
    p = psi(reference, current, d["bins"])
    alert = bool(ks.pvalue < d["ks_p_threshold"] or p > d["psi_threshold"])
    return {"time": datetime.now(timezone.utc).isoformat(), "n_current": int(len(current)),
            "ks_stat": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue), "psi": round(p, 4),
            "current_mean": round(float(np.mean(current)), 4),
            "reference_mean": round(float(np.mean(reference)), 4), "alert": alert}


def paths(cfg, log_dir=None):
    root = Path(cfg["_root"])
    log_dir = Path(log_dir or cfg["log_dir"])
    log_dir = log_dir if log_dir.is_absolute() else root / log_dir
    return root / cfg["reference_path"], log_dir


def load_reference(cfg):
    ref_path, _ = paths(cfg)
    return np.load(ref_path)["input_mean"]


def recent_inputs(log_dir, window):
    lines = (Path(log_dir) / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    return np.array([json.loads(l)["input_mean"] for l in lines[-window:]])


def run(cfg=None, log_dir=None):
    cfg = cfg or load_config()
    _, log_dir = paths(cfg, log_dir)
    res = check(load_reference(cfg), recent_inputs(log_dir, cfg["drift"]["window"]), cfg)
    if res["alert"]:
        with open(log_dir / "alerts.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"type": "DRIFT_ALERT", **res}) + "\n")
        print(f"ALERT: input drift (KS p = {res['ks_p']:.2e}, PSI = {res['psi']})")
    else:
        print(f"OK: no drift (KS p = {res['ks_p']:.3f}, PSI = {res['psi']})")
    return res


if __name__ == "__main__":
    run()
