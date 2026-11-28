"""Lab 7: pruning (global, layer-wise, structured) and knowledge distillation.

Run from repo root:  python lab07/src/run_lab07.py      (~15-30 min on CPU)
The trained baseline is cached in data/lab07/teacher.pt, so a rerun skips step 1.
"""
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.utils import prune

from common import (CKPT, RES, Net, accuracy, dense_bytes, energy_per_1k, flops, gzip_bytes,
                    latency_ms, load_data, raw_dense_bytes, logits_of, model_latency, n_nonzero, n_params,
                    prunable, set_seed, sparse_csr_bytes, sparsity, student_model,
                    teacher_model, train)

BASE_EPOCHS = 5
FT_EPOCHS = 3
FT_LR = 5e-4
SPARSITIES = [0, 0.25, 0.5, 0.75, 0.9, 0.95]
FILTER_RATIOS = [0.1, 0.25, 0.5]
LOG = []


def log(msg=""):
    print(msg)
    LOG.append(str(msg))


def describe(name, model, test, kind):
    lat1, lat128 = model_latency(model)
    return {"model": name, "kind": kind, "test_acc": round(accuracy(model, *test), 4),
            "params": n_params(model), "nonzero_params": n_nonzero(model),
            "sparsity": round(sparsity(model), 4),
            "dense_KB": round(dense_bytes(model) / 1024, 1),
            "raw_dense_KB": round(raw_dense_bytes(model) / 1024, 1),
            "gzip_KB": round(gzip_bytes(model) / 1024, 1),
            "sparse_csr_KB": round(sparse_csr_bytes(model) / 1024, 1),
            "MFLOPs": round(flops(model) / 1e6, 3),
            "effective_MFLOPs": round(flops(model, effective=True) / 1e6, 3),
            "lat_b1_ms": round(lat1, 4), "lat_b128_ms": round(lat128, 3)}


# ---------- 1. baseline ----------
def get_teacher(train_d, test):
    path = CKPT / "teacher.pt"
    set_seed()
    t = teacher_model()
    if path.exists():
        t.load_state_dict(torch.load(path))
        log(f"Loaded cached baseline from {path}")
    else:
        train(t, train_d, BASE_EPOCHS, log=LOG, tag="baseline")
        torch.save(t.state_dict(), path)
    return t


# ---------- 2. unstructured pruning ----------
def unstructured(teacher, train_d, test, mode):
    rows, models = [], {}
    for s in SPARSITIES:
        m = copy.deepcopy(teacher)
        if s > 0:
            params = [(mod, "weight") for mod in prunable(m)]
            if mode == "global":     # one threshold over all layers
                prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=s)
            else:                    # same fraction removed in every layer
                for mod, name in params:
                    prune.l1_unstructured(mod, name, amount=s)
        acc_before = accuracy(m, *test)
        set_seed()
        train(m, train_d, FT_EPOCHS, lr=FT_LR, log=LOG, tag=f"{mode} s={s}")   # mask stays fixed
        for mod in prunable(m):
            if prune.is_pruned(mod):
                prune.remove(mod, "weight")        # make zeros permanent
        layer_sp = {name: round(float((mod.weight == 0).float().mean()), 3)
                    for name, mod in m.named_modules() if mod in prunable(m)}
        row = describe(f"{mode}_{int(s * 100)}", m, test, f"unstructured-{mode}")
        row.update({"target_sparsity": s, "acc_before_finetune": round(acc_before, 4),
                    "layer_sparsity": layer_sp})
        rows.append(row)
        models[s] = m
        log(f"{mode} s={s}: acc before FT {acc_before:.4f}, after {row['test_acc']:.4f}, "
            f"per-layer sparsity {layer_sp}")
    return rows, models


# ---------- 2b. structured pruning: physically remove filters ----------
def shrink(teacher, ratio):
    k1 = round(teacher.c1 * (1 - ratio))
    k2 = round(teacher.c2 * (1 - ratio))
    w1, b1 = teacher.conv1.weight.data, teacher.conv1.bias.data
    idx1 = torch.sort(w1.flatten(1).norm(dim=1).topk(k1).indices).values      # L2 per filter
    w2 = teacher.conv2.weight.data[:, idx1]                                    # drop removed inputs
    idx2 = torch.sort(w2.flatten(1).norm(dim=1).topk(k2).indices).values
    cols = (idx2[:, None] * 49 + torch.arange(49)).flatten()                   # fc1 inputs of kept channels

    m = Net(k1, k2, teacher.hidden)
    with torch.no_grad():
        m.conv1.weight.copy_(w1[idx1]); m.conv1.bias.copy_(b1[idx1])
        m.conv2.weight.copy_(w2[idx2]); m.conv2.bias.copy_(teacher.conv2.bias.data[idx2])
        m.fc1.weight.copy_(teacher.fc1.weight.data[:, cols]); m.fc1.bias.copy_(teacher.fc1.bias.data)
        m.fc2.load_state_dict(teacher.fc2.state_dict())
    return m


def structured(teacher, train_d, test):
    rows, models = [], {}
    for r in FILTER_RATIOS:
        m = shrink(teacher, r)
        acc_before = accuracy(m, *test)
        set_seed()
        train(m, train_d, FT_EPOCHS, lr=FT_LR, log=LOG, tag=f"structured {r}")
        row = describe(f"structured_{int(r * 100)}", m, test, "structured")
        row.update({"filter_ratio": r, "acc_before_finetune": round(acc_before, 4),
                    "params_removed": round(1 - n_params(m) / n_params(teacher), 4),
                    "channels": f"{m.c1}/{m.c2}"})
        rows.append(row)
        models[r] = m
        log(f"structured {r}: channels {m.c1}/{m.c2}, acc before FT {acc_before:.4f}, "
            f"after {row['test_acc']:.4f}")
    return rows, models


# ---------- 3. sparse kernels: does sparsity make a layer faster? ----------
def sparse_kernel_test(models):
    rows = []
    for s, m in models.items():
        W, b = m.fc1.weight.data, m.fc1.bias.data            # 300 x 3136, the biggest layer
        Wcoo, Wcsr = W.to_sparse(), W.to_sparse_csr()
        for bs in (1, 128):
            x = torch.randn(bs, W.shape[1])
            xt = x.t().contiguous()
            dense = latency_ms(lambda: F.linear(x, W, b), 300 if bs == 1 else 100)
            coo = latency_ms(lambda: torch.sparse.mm(Wcoo, xt), 300 if bs == 1 else 100)
            try:
                csr = latency_ms(lambda: Wcsr @ xt, 300 if bs == 1 else 100)
            except Exception:
                csr = None
            rows.append({"fc1_sparsity": round(float((W == 0).float().mean()), 3), "batch": bs,
                         "dense_ms": round(dense, 4), "sparse_coo_ms": round(coo, 4),
                         "sparse_csr_ms": None if csr is None else round(csr, 4)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "sparse_kernel.csv", index=False)
    log("\nfc1 layer (300 x 3136), dense vs sparse kernels:\n" + df.to_string(index=False))
    return df


# ---------- 4. distillation ----------
def distill(teacher, train_d, test):
    t_logits = logits_of(teacher, train_d[0])       # teacher is fixed, compute once
    set_seed()
    plain = train(student_model(), train_d, BASE_EPOCHS, log=LOG, tag="student plain")
    set_seed()                                       # same init for a fair comparison
    kd = train(student_model(), train_d, BASE_EPOCHS, teacher_logits=t_logits, log=LOG,
               tag="student KD")
    return plain, kd


# ---------- plots ----------
def plot_sparsity(df_u, df_s, base_acc):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for mode, mk in [("global", "o-"), ("layerwise", "s--")]:
        d = df_u[df_u.kind == f"unstructured-{mode}"]
        ax[0].plot(d.target_sparsity, d.test_acc, mk, label=f"{mode}, after fine-tune")
        ax[0].plot(d.target_sparsity, d.acc_before_finetune, mk, alpha=0.35,
                   label=f"{mode}, before fine-tune")
    ax[0].plot(df_s.params_removed, df_s.test_acc, "^-", color="tab:red",
               label="structured (filters), after fine-tune")
    ax[0].axhline(base_acc, color="gray", ls=":", label="baseline")
    ax[0].set(xlabel="fraction of weights removed", ylabel="test accuracy",
              title="Accuracy vs sparsity", ylim=(max(0, base_acc - 0.4), base_acc + 0.02))
    ax[0].legend(fontsize=8)

    ax[1].plot(df_u[df_u.kind == "unstructured-global"].target_sparsity,
               df_u[df_u.kind == "unstructured-global"].lat_b128_ms, "o-", label="unstructured (global)")
    ax[1].plot(df_s.params_removed, df_s.lat_b128_ms, "^-", color="tab:red", label="structured")
    ax[1].set(xlabel="fraction of weights removed", ylabel="latency, batch 128 (ms)",
              title="Latency vs sparsity", ylim=(0, None))
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "sparsity.png", dpi=150)


def main():
    set_seed()
    log(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    train_d, _, test = load_data()

    log("\n=== 1. Baseline ===")
    teacher = get_teacher(train_d, test)
    base = describe("baseline", teacher, test, "baseline")
    log(base)

    log("\n=== 2. Unstructured pruning ===")
    rows_g, models_g = unstructured(teacher, train_d, test, "global")
    rows_l, models_l = unstructured(teacher, train_d, test, "layerwise")
    df_u = pd.DataFrame(rows_g + rows_l)
    df_u.to_csv(RES / "pruning_unstructured.csv", index=False)

    log("\n=== 2b. Structured pruning ===")
    rows_s, models_s = structured(teacher, train_d, test)
    df_s = pd.DataFrame(rows_s)
    df_s.to_csv(RES / "pruning_structured.csv", index=False)
    plot_sparsity(df_u, df_s, base["test_acc"])

    log("\n=== 3. Size and latency ===")
    cols = ["model", "test_acc", "sparsity", "dense_KB", "raw_dense_KB", "sparse_csr_KB", "gzip_KB",
            "lat_b1_ms", "lat_b128_ms"]
    log(pd.concat([pd.DataFrame([base]), df_u, df_s])[cols].to_string(index=False))
    sparse_kernel_test(models_l)

    log("\n=== 4. Distillation ===")
    plain, kd = distill(teacher, train_d, test)
    d_plain = describe("student_plain", plain, test, "student")
    d_kd = describe("student_KD", kd, test, "student")
    df_d = pd.DataFrame([base, d_plain, d_kd])
    df_d.to_csv(RES / "distillation.csv", index=False)
    log(df_d[["model", "test_acc", "params", "dense_KB", "MFLOPs", "lat_b1_ms",
              "lat_b128_ms"]].to_string(index=False))

    log("\n=== 5. Efficiency pillars ===")
    g90 = df_u[(df_u.kind == "unstructured-global") & (df_u.target_sparsity == 0.9)].iloc[0].to_dict()
    s50 = df_s[df_s.filter_ratio == 0.5].iloc[0].to_dict()
    picks = [(base, teacher), (g90, models_g[0.9]), (s50, models_s[0.5]), (d_plain, plain), (d_kd, kd)]
    pillars = []
    for row, m in picks:
        est_j, cc_j = energy_per_1k(m, test[0])
        train_samples = {"baseline": BASE_EPOCHS, "student_plain": BASE_EPOCHS,
                         "student_KD": BASE_EPOCHS}.get(row["model"], BASE_EPOCHS + FT_EPOCHS)
        pillars.append({
            "model": row["model"],
            "data: training epochs (55k images)": train_samples,
            "data: needs teacher": row["model"] == "student_KD",
            "model: params": row["params"],
            "model: nonzero params": row["nonzero_params"],
            "model: dense size KB": row["dense_KB"],
            "model: gzip size KB": row["gzip_KB"],
            "compute: MFLOPs": row["MFLOPs"],
            "compute: effective MFLOPs": row["effective_MFLOPs"],
            "compute: latency b1 ms": row["lat_b1_ms"],
            "compute: latency b128 ms": row["lat_b128_ms"],
            "energy: J per 1k images (time x 15 W)": round(est_j, 3),
            "energy: J per 1k images (CodeCarbon)": None if cc_j is None else round(cc_j, 3),
            "test_acc": row["test_acc"],
        })
    df_p = pd.DataFrame(pillars)
    df_p.to_csv(RES / "pillars.csv", index=False)
    log(df_p.T.to_string())

    (RES / "summary.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
