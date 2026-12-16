"""Drift demonstration: real traffic, then shifted traffic, through the real API (in-process).

python -m lab10.monitoring.simulate_drift      (from repo root)
Writes lab10/logs/requests.jsonl, lab10/logs/alerts.jsonl and lab10/results/drift_demo.json.
"""
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from lab10.app.main import app
from lab10.app.preprocess import load_config, normalize
from lab10.monitoring import drift
from lab10.monitoring.policy import should_retrain


def send(client, raw_images, cfg):
    for img in raw_images:
        r = client.post("/predict", json={"image": normalize(img, cfg).tolist()})
        assert r.status_code == 200, r.text


def main():
    cfg = load_config()
    root = Path(cfg["_root"])
    data = np.load(root / cfg["test_set_path"])
    raw = data["images"]                                    # uint8 N x 28 x 28
    w = cfg["drift"]["window"]
    rng = np.random.default_rng(42)
    log_dir = root / cfg["log_dir"]
    for f in ("requests.jsonl", "alerts.jsonl"):
        (log_dir / f).unlink(missing_ok=True)

    phases = {
        "normal traffic (real test images)": raw[rng.choice(len(raw), w, replace=False)],
        # brighter, lower-contrast camera: stays a valid input, so the API accepts it
        "shifted traffic (x*0.7 + 0.3, brighter)": np.clip(
            raw[rng.choice(len(raw), w, replace=False)] / 255.0 * 0.7 + 0.3, 0, 1),
    }
    results = []
    with TestClient(app) as client:
        for name, imgs in phases.items():
            send(client, imgs, cfg)
            print(f"\n--- {name}: {len(imgs)} requests ---")
            res = drift.run(cfg)
            results.append({"phase": name, **res})

    # policy demo: alerts on the next 3 days -> retrain
    days = [False, True, True, True]
    decision = should_retrain(days)
    out = {"checks": results, "policy_example": {"daily_alerts": days, "retrain": decision[0],
                                                 "reason": decision[1]}}
    (root / "lab10" / "results").mkdir(exist_ok=True)
    (root / "lab10" / "results" / "drift_demo.json").write_text(json.dumps(out, indent=2))
    print(f"\nRetraining policy on alerts {days}: {decision}")


if __name__ == "__main__":
    main()
