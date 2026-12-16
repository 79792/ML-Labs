"""Milestone: deployed prototype. Exports the project baseline to ONNX and writes a serving config,
so the Lab 10 service runs the CIFAR-10 model unchanged.

python project/src/export_onnx.py
PowerShell:  $env:MODEL_CONFIG="project/serve_config.json"; uvicorn lab10.app.main:app --port 8001
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from train_baseline import SmallCNN

PROJ = Path(__file__).resolve().parents[1]
RES = PROJ / "results"


def main():
    metrics = json.loads((RES / "metrics.json").read_text())
    data = json.loads((RES / "data_report.json").read_text())
    model = SmallCNN()
    model.load_state_dict(torch.load(RES / "baseline.pt"))
    model.eval()
    x = torch.randn(1, 3, 32, 32)
    torch.onnx.export(model, x, str(RES / "model.onnx"), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    sess = ort.InferenceSession(str(RES / "model.onnx"), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        diff = float(np.abs(sess.run(None, {"input": x.numpy()})[0] - model(x).numpy()).max())
    cfg = {
        "name": "cifar10-smallcnn-baseline",
        "model_path": "project/results/model.onnx",
        "input_shape": [3, 32, 32],
        "mean": data["mean"], "std": data["std"],
        "labels": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
        "lab8_accuracy": metrics["test_acc"],
        "regression_threshold": round(metrics["test_acc"] - 0.02, 4),
        "test_set_path": None, "reference_path": None,
        "log_dir": "project/logs",
        "drift": {"window": 200, "ks_p_threshold": 0.01, "psi_threshold": 0.2, "bins": 10},
    }
    (PROJ / "serve_config.json").write_text(json.dumps(cfg, indent=2))
    print(f"ONNX exported, max |diff| vs torch = {diff:.2e}; config written to project/serve_config.json")


if __name__ == "__main__":
    main()
