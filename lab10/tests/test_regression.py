"""Regression test: accuracy on a fixed 1000-image test subset must stay >= Lab 8 accuracy - 0.02."""
from pathlib import Path

import numpy as np

from lab10.app.model import Model
from lab10.app.preprocess import load_config, normalize

CFG = load_config()


def test_accuracy_on_fixed_1000_images():
    data = np.load(Path(CFG["_root"]) / CFG["test_set_path"])
    images, labels = data["images"], data["labels"]
    assert len(images) == 1000
    x = np.stack([normalize(im, CFG) for im in images])
    pred = Model(CFG).predict_proba(x).argmax(1)
    acc = float((pred == labels).mean())
    print(f"accuracy on fixed 1000 = {acc:.4f}, threshold = {CFG['regression_threshold']}")
    assert acc >= CFG["regression_threshold"], f"accuracy {acc:.4f} < {CFG['regression_threshold']}"
