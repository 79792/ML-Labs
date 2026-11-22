"""Step 5: LR schedules (SGD+momentum) and SGD vs Adam, 10 epochs each."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import RES, load_config, run_training

RUNS = {
    "sgd_step":    {"optim.name": "sgd", "optim.lr": 0.05, "sched.name": "step"},
    "sgd_cosine":  {"optim.name": "sgd", "optim.lr": 0.05, "sched.name": "cosine"},
    "sgd_plateau": {"optim.name": "sgd", "optim.lr": 0.05, "sched.name": "plateau"},
    "adam_cosine": {"optim.name": "adam", "optim.lr": 0.001, "sched.name": "cosine"},
}


def main():
    rows, curves = [], {}
    for name, ov in RUNS.items():
        cfg = load_config(overrides={**ov, "train.epochs": 10})
        hist, test_acc, _ = run_training(cfg, name)
        curves[name] = hist
        rows.append({"run": name, "optimizer": ov["optim.name"], "schedule": ov["sched.name"],
                     "best_val_acc": round(max(h["val_acc"] for h in hist), 4),
                     "final_val_acc": round(hist[-1]["val_acc"], 4),
                     "test_acc": round(test_acc, 4),
                     "final_train_loss": round(hist[-1]["train_loss"], 4)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "optim_sched.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    for name, h in curves.items():
        ep = [r["epoch"] for r in h]
        ax[0].plot(ep, [r["lr"] for r in h], "o-", label=name)
        ax[1].plot(ep, [r["train_loss"] for r in h], "o-", label=name)
        ax[2].plot(ep, [r["val_acc"] for r in h], "o-", label=name)
    ax[0].set(title="Learning rate", xlabel="epoch", yscale="log")
    ax[1].set(title="Train loss", xlabel="epoch")
    ax[2].set(title="Validation accuracy", xlabel="epoch")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(RES / "optim_sched.png", dpi=150)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
