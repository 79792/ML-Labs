"""ONNX Runtime model wrapper: the session is created once and reused."""
from pathlib import Path

import numpy as np
import onnxruntime as ort


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class Model:
    def __init__(self, cfg):
        path = Path(cfg["model_path"])
        if not path.is_absolute():
            path = Path(cfg["_root"]) / path
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.labels = cfg["labels"]

    def predict_proba(self, x):
        """x: CxHxW or NxCxHxW float32 normalized -> N x classes probabilities."""
        if x.ndim == 3:
            x = x[None]
        logits = self.session.run(None, {self.input_name: x.astype(np.float32)})[0]
        return softmax(logits)
