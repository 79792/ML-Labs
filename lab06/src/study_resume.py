"""Step 7: stop at epoch 3, resume from checkpoint, compare with uninterrupted run."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT, RES, load_config, run_training

EPOCHS = 6


def main():
    cfg = load_config(overrides={"train.epochs": EPOCHS})
    full, _, _ = run_training(cfg, "resume_reference")

    run_training(cfg, "resume_test", stop_at_epoch=3)               # "crash" after epoch 3
    ck = ROOT / cfg["checkpoint"]["dir"] / "resume_test" / "last.pt"
    resumed, test_acc, _ = run_training(cfg, "resume_test", resume_from=ck)

    rows = []
    for a, b in zip(full, resumed):
        rows.append({"epoch": a["epoch"], "loss_uninterrupted": round(a["train_loss"], 5),
                     "loss_resumed": round(b["train_loss"], 5),
                     "val_acc_uninterrupted": round(a["val_acc"], 4),
                     "val_acc_resumed": round(b["val_acc"], 4),
                     "abs_loss_diff": abs(a["train_loss"] - b["train_loss"])})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "resume.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ep = df.epoch
    ax[0].plot(ep, df.loss_uninterrupted, "o-", lw=3, alpha=0.4, label="uninterrupted")
    ax[0].plot(ep[:3], df.loss_resumed[:3], "s--", color="tab:red", label="run 1 (stopped at 3)")
    ax[0].plot(ep[2:], df.loss_resumed[2:], "s--", color="tab:green", label="resumed from 3")
    ax[1].plot(ep, df.val_acc_uninterrupted, "o-", lw=3, alpha=0.4, label="uninterrupted")
    ax[1].plot(ep, df.val_acc_resumed, "s--", color="tab:green", label="interrupted + resumed")
    for a, t in zip(ax, ["Train loss", "Validation accuracy"]):
        a.axvline(3.5, color="gray", ls=":", label="interruption")
        a.set(title=t, xlabel="epoch")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(RES / "resume.png", dpi=150)
    print(df.to_string(index=False))
    print(f"Max |loss difference|: {df.abs_loss_diff.max():.2e}")


if __name__ == "__main__":
    main()
