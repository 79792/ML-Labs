"""Lab 8: manual quantization, dynamic/static PTQ, ONNX export, variant comparison.

Run from repo root:  python lab08/src/run_lab08.py   (~10-15 min on CPU)
Reuses the Lab 7 code and its cached teacher (data/lab07/teacher.pt).
"""
import copy
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils import prune

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab07" / "src"))
from common import (accuracy, dense_bytes, gzip_bytes, latency_ms, load_data,  # noqa: E402
                    logits_of, model_latency, n_params, prunable, set_seed, sparsity,
                    student_model, teacher_model, train)

RES = Path(__file__).resolve().parents[1] / "results"
RES.mkdir(parents=True, exist_ok=True)
CK = ROOT / "data" / "lab08"
CK.mkdir(parents=True, exist_ok=True)
LOG = []


def log(msg=""):
    print(msg)
    LOG.append(str(msg))


# ---------- backend ----------
def pick_backend():
    arm = platform.machine().lower() in ("arm64", "aarch64")
    want = "qnnpack" if arm else "fbgemm"              # Apple Silicon / ARM vs Intel / AMD
    if want not in torch.backends.quantized.supported_engines:
        want = torch.backends.quantized.supported_engines[-1]
    torch.backends.quantized.engine = want
    return want


# ---------- models (cached) ----------
def get_models(train_d):
    set_seed()
    teacher = teacher_model()
    tpath = ROOT / "data" / "lab07" / "teacher.pt"
    if tpath.exists():
        teacher.load_state_dict(torch.load(tpath))
    else:
        train(teacher, train_d, 5, tag="baseline")
        tpath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(teacher.state_dict(), tpath)

    # pruned: global magnitude 90 % + 3 epochs fine-tune (best from Lab 7)
    pruned = teacher_model()
    ppath = CK / "pruned90.pt"
    if ppath.exists():
        pruned.load_state_dict(torch.load(ppath))
    else:
        pruned = copy.deepcopy(teacher)
        prune.global_unstructured([(m, "weight") for m in prunable(pruned)],
                                  pruning_method=prune.L1Unstructured, amount=0.9)
        set_seed()
        train(pruned, train_d, 3, lr=5e-4, tag="prune 90% fine-tune")
        for m in prunable(pruned):
            prune.remove(m, "weight")
        torch.save(pruned.state_dict(), ppath)

    # distilled student, T=4, alpha=0.5 (Lab 7)
    student = student_model()
    spath = CK / "student_kd.pt"
    if spath.exists():
        student.load_state_dict(torch.load(spath))
    else:
        set_seed()
        student = student_model()
        train(student, train_d, 5, teacher_logits=logits_of(teacher, train_d[0]),
              tag="student KD")
        torch.save(student.state_dict(), spath)
    return teacher.eval(), pruned.eval(), student.eval()


# ---------- 1. manual quantization ----------
def fake_quant(W, bits, per_channel):
    """Symmetric quantization, zero-point 0. Returns dequantized tensor and int codes."""
    qmax = 2 ** (bits - 1) - 1                          # 127, 7, 1
    W2 = W.reshape(W.shape[0], -1)
    amax = W2.abs().amax(dim=1, keepdim=True) if per_channel else W2.abs().max()
    scale = (amax / qmax).clamp(min=1e-12)
    q = torch.clamp(torch.round(W2 / scale), -qmax, qmax)
    return (q * scale).reshape(W.shape), q


def manual_quant(teacher, test):
    log("=== 1. Manual quantization ===")
    rows = []
    for layer in ("fc1", "conv2"):
        mod = getattr(teacher, layer)
        W = mod.weight.data.clone()
        for bits in (8, 4, 2):
            for pc in (False, True):
                Wq, q = fake_quant(W, bits, pc)
                err = Wq - W
                mod.weight.data.copy_(Wq)                  # swap in, test, restore
                acc = accuracy(teacher, *test)
                mod.weight.data.copy_(W)
                rows.append({
                    "layer": layer, "shape": tuple(W.shape), "bits": bits,
                    "scaling": "per-channel" if pc else "per-tensor",
                    "levels_used": int(q.unique().numel()),
                    "mse": float((err ** 2).mean()),
                    "max_abs_err": float(err.abs().max()),
                    "rel_err_%": float(100 * err.norm() / W.norm()),
                    "zeroed_%": float(100 * ((q == 0) & (W.reshape(q.shape) != 0)).float().mean()),
                    "test_acc": round(acc, 4)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "manual_quant.csv", index=False)
    log(f"Float accuracy: {accuracy(teacher, *test):.4f}")
    log(df.to_string(index=False, float_format=lambda x: f"{x:.3g}"))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, layer in zip(ax, ("fc1", "conv2")):
        d = df[df.layer == layer]
        for sc, off in (("per-tensor", -0.2), ("per-channel", 0.2)):
            dd = d[d.scaling == sc]
            a.bar(np.arange(3) + off, dd.mse, width=0.4, label=sc)
        a.set(xticks=range(3), xticklabels=["8-bit", "4-bit", "2-bit"], yscale="log",
              title=f"{layer} {tuple(d.iloc[0]['shape'])}: reconstruction MSE", ylabel="MSE")
        a.legend()
        a.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(RES / "manual_quant.png", dpi=150)
    return df


# ---------- 2-3. PTQ ----------
def dynamic_quant(model):
    # only Linear layers have a dynamic kernel; convs stay float
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), {nn.Linear},
                                                  dtype=torch.qint8).eval()


def static_quant(model, calib_x, backend):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    m = copy.deepcopy(model).eval()
    prepared = prepare_fx(m, get_default_qconfig_mapping(backend),
                          example_inputs=(calib_x[:1],))
    with torch.no_grad():                                   # observers record ranges
        for i in range(0, len(calib_x), 100):
            prepared(calib_x[i:i + 100])
    return convert_fx(prepared).eval()


def calibration_sets(train_d):
    X, y = train_d
    g = torch.Generator().manual_seed(42)
    good = X[torch.randperm(len(X), generator=g)[:500]]         # random, all classes
    one_class = X[(y == 1).nonzero().flatten()[:500]]           # only "Trouser"
    noise = torch.randn(500, 1, 28, 28, generator=g) * 0.3      # not real images
    return {"random 500 train images": good,
            "500 images of one class (Trouser)": one_class,
            "500 random-noise images": noise}


# ---------- 4. ONNX ----------
def onnx_export(model, name, test, ref_lat):
    import onnxruntime as ort
    path = RES / f"{name}.onnx"
    torch.onnx.export(model, torch.randn(1, 1, 28, 28), str(path), input_names=["input"],
                      output_names=["logits"], dynamic_axes={"input": {0: "batch"},
                                                             "logits": {0: "batch"}},
                      opset_version=17)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    X = test[0][:1000]
    with torch.no_grad():
        ref = model(X).numpy()
    out = sess.run(None, {"input": X.numpy()})[0]
    diff = float(np.abs(out - ref).max())
    x1, x128 = X[:1].numpy(), X[:128].numpy()
    l1 = latency_ms(lambda: sess.run(None, {"input": x1}), 200)
    l128 = latency_ms(lambda: sess.run(None, {"input": x128}), 30)
    same_pred = float((out.argmax(1) == ref.argmax(1)).mean())
    return {"model": name, "max_abs_diff": diff, "pass_1e-4": diff < 1e-4,
            "same_prediction_%": 100 * same_pred, "onnx_KB": round(path.stat().st_size / 1024, 1),
            "pytorch_b1_ms": round(ref_lat[0], 4), "ort_b1_ms": round(l1, 4),
            "pytorch_b128_ms": round(ref_lat[1], 3), "ort_b128_ms": round(l128, 3),
            "ort_version": ort.__version__}


# ---------- 5. comparison ----------
def describe(name, model, test, base_note=""):
    lat1, lat128 = model_latency(model)
    return {"variant": name, "test_acc": round(accuracy(model, *test), 4),
            "size_KB": round(dense_bytes(model) / 1024, 1),
            "gzip_KB": round(gzip_bytes(model) / 1024, 1),
            "lat_b1_ms": round(lat1, 4), "lat_b128_ms": round(lat128, 3), "note": base_note}


def plot_variants(df):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for a, col, title in ((ax[0], "lat_b128_ms", "Latency, batch 128 (ms)"),
                          (ax[1], "size_KB", "Size on disk (KB, log)")):
        for _, r in df.iterrows():
            a.scatter(r[col], r.test_acc, s=90, zorder=3)
            a.annotate(r.variant, (r[col], r.test_acc), textcoords="offset points",
                       xytext=(6, 5), fontsize=8)
        a.set(xlabel=title)
        a.grid(alpha=0.3)
    ax[1].set_xscale("log")
    ax[0].set_ylabel("Test accuracy")
    fig.suptitle("Deployment variants: accuracy vs latency and size")
    fig.tight_layout()
    fig.savefig(RES / "variants.png", dpi=150)


def main():
    set_seed()
    backend = pick_backend()
    log(f"torch {torch.__version__}, CPU {platform.processor() or platform.machine()}, "
        f"quantization backend: {backend} (supported: {torch.backends.quantized.supported_engines})")
    train_d, _, test = load_data()
    teacher, pruned, student = get_models(train_d)
    log(f"teacher {n_params(teacher)} params, pruned sparsity {sparsity(pruned):.3f}, "
        f"student {n_params(student)} params")

    manual_quant(teacher, test)

    log("\n=== 2-3. Post-training quantization ===")
    calib = calibration_sets(train_d)
    good = calib["random 500 train images"]
    dyn = dynamic_quant(teacher)
    stat = static_quant(teacher, good, backend)

    cal_rows = []
    for name, cx in calib.items():
        acc = accuracy(static_quant(teacher, cx, backend), *test)
        cal_rows.append({"calibration_set": name, "test_acc": round(acc, 4)})
    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(RES / "calibration.csv", index=False)
    log("Static quantization with different calibration sets:\n" + df_cal.to_string(index=False))

    log("\n=== 4. ONNX export ===")
    base_lat = model_latency(teacher)
    on = [onnx_export(teacher, "baseline", test, base_lat),
          onnx_export(student, "distilled", test, model_latency(student))]
    df_on = pd.DataFrame(on)
    df_on.to_csv(RES / "onnx.csv", index=False)
    log(df_on.to_string(index=False))

    log("\n=== 5. Variant comparison ===")
    rows = [
        describe("baseline", teacher, test, "float32"),
        describe("pruned", pruned, test, "global 90 %, float32"),
        describe("distilled", student, test, "99.5k params, float32"),
        describe("dynamic quant", dyn, test, "int8 Linear only"),
        describe("static quant", stat, test, "int8 conv + linear"),
        describe("pruned + quant", static_quant(pruned, good, backend), test, "static int8"),
        describe("distilled + quant", static_quant(student, good, backend), test, "static int8"),
    ]
    df = pd.DataFrame(rows)
    df.to_csv(RES / "variants.csv", index=False)
    log(df.to_string(index=False))
    plot_variants(df)
    (RES / "summary.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
