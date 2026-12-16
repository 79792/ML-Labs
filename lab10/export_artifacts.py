"""One-time export (needs torch, run locally, commit the outputs):
  lab10/artifacts/model.onnx       final model (Lab 7/8 baseline CNN) in ONNX
  lab10/artifacts/test_1000.npz    fixed 1000 test images (uint8) + labels for the regression test
  lab10/artifacts/reference.npz    training-set drift reference (mean normalized intensity per image)
  lab10/artifacts/model_card.json  accuracy and checks

python lab10/export_artifacts.py      (from repo root)
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab07" / "src"))
from common import SEED, accuracy, load_data, teacher_model  # noqa: E402

ART = ROOT / "lab10" / "artifacts"
ART.mkdir(parents=True, exist_ok=True)


def main():
    model = teacher_model()
    model.load_state_dict(torch.load(ROOT / "data" / "lab07" / "teacher.pt"))
    model.eval()
    (X_tr, _), _, (X_te, y_te) = load_data()          # same split and normalization as Lab 7
    full_acc = accuracy(model, X_te, y_te)

    x1 = X_te[:1]
    torch.onnx.export(model, x1, str(ART / "model.onnx"), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)

    # fixed regression subset: first 1000 official test images, raw uint8
    te = datasets.FashionMNIST(ROOT / "data", train=False, download=True)
    imgs, labels = te.data[:1000].numpy(), te.targets[:1000].numpy()
    np.savez_compressed(ART / "test_1000.npz", images=imgs, labels=labels)

    # drift reference from the training split (no test data)
    ref = X_tr.mean(dim=(1, 2, 3)).numpy().astype(np.float32)
    np.savez_compressed(ART / "reference.npz", input_mean=ref)

    sess = ort.InferenceSession(str(ART / "model.onnx"), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref_out = model(X_te[:1000]).numpy()
    ort_out = sess.run(None, {"input": X_te[:1000].numpy()})[0]
    sub_acc = float((ort_out.argmax(1) == y_te[:1000].numpy()).mean())
    card = {"model": "Lab 7/8 baseline CNN (962 926 params), ONNX opset 17",
            "test_accuracy_10k": round(full_acc, 4), "test_accuracy_first_1000": round(sub_acc, 4),
            "max_abs_diff_onnx_vs_torch": float(np.abs(ort_out - ref_out).max()),
            "reference_images": int(len(ref)), "seed": SEED}
    (ART / "model_card.json").write_text(json.dumps(card, indent=2))
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
