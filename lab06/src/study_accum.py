"""Step 6: batch 64 x accumulation 4 vs real batch 256, 5 epochs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import RES, load_config, run_training

RUNS = {
    "batch256": {"data.batch_size": 256, "train.accum_steps": 1},
    "batch64_accum4": {"data.batch_size": 64, "train.accum_steps": 4},
}


def main():
    rows, curves = [], {}
    for name, ov in RUNS.items():
        cfg = load_config(overrides={**ov, "train.epochs": 5})
        hist, test_acc, mem = run_training(cfg, name)
        curves[name] = hist
        rows.append({"run": name, "final_train_loss": round(hist[-1]["train_loss"], 4),
                     "final_val_acc": round(hist[-1]["val_acc"], 4),
                     "test_acc": round(test_acc, 4), "peak_mem_mib": round(mem.peak)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "grad_accum.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for (name, h), ls in zip(curves.items(), ["-", "--"]):
        ep = [r["epoch"] for r in h]
        ax[0].plot(ep, [r["train_loss"] for r in h], ls, marker="o", label=name)
        ax[1].plot(ep, [r["val_acc"] for r in h], ls, marker="o", label=name)
    ax[0].set(title="Train loss", xlabel="epoch")
    ax[1].set(title="Validation accuracy", xlabel="epoch")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(RES / "grad_accum.png", dpi=150)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
