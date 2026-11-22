"""Step 3: num_workers in [0,1,2,4,8], one epoch each."""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from torch import nn

from common import (CNN, RES, get_datasets, get_device, load_config, make_optimizer,
                    make_train_loader, set_seed, train_one_epoch)

WORKERS = [0, 1, 2, 4, 8]


def main():
    rows = []
    for w in WORKERS:
        cfg = load_config(overrides={"data.num_workers": w})
        set_seed(cfg["seed"])
        device = get_device(cfg)
        train_ds, _, _ = get_datasets(cfg)
        loader, gen = make_train_loader(cfg, train_ds)
        gen.manual_seed(cfg["seed"] + 1)
        model = CNN().to(device)
        opt = make_optimizer(cfg, model)
        t0 = time.perf_counter()
        _, n, secs, ph = train_one_epoch(model, loader, opt, nn.CrossEntropyLoss(), device, 1)
        wall = time.perf_counter() - t0          # includes worker start-up
        compute = ph["forward"] + ph["backward"] + ph["optimizer_step"]
        rows.append({"num_workers": w, "epoch_s": round(wall, 2),
                     "throughput": round(n / wall),
                     "data_wait_s": round(ph["data_loading"], 2),
                     "compute_s": round(compute, 2),
                     "data_wait_%": round(100 * ph["data_loading"] / wall, 1)})
        print(rows[-1])

    df = pd.DataFrame(rows)
    df.to_csv(RES / "workers.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(df.num_workers, df.throughput, "o-")
    ax[0].set(xlabel="num_workers", ylabel="samples / s", title="Training throughput")
    ax[1].bar(df.num_workers.astype(str), df.compute_s, label="compute (fwd+bwd+step)")
    ax[1].bar(df.num_workers.astype(str), df.data_wait_s, bottom=df.compute_s,
              label="waiting for data")
    ax[1].set(xlabel="num_workers", ylabel="seconds per epoch", title="Where the epoch time goes")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "workers.png", dpi=150)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
