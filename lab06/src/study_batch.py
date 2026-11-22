"""Step 4: batch size in [32..512], 5 epochs each: throughput, peak memory, accuracy."""
import numpy as np
import pandas as pd

from common import RES, load_config, run_training

BATCHES = [32, 64, 128, 256, 512]


def main():
    rows = []
    for b in BATCHES:
        cfg = load_config(overrides={"data.batch_size": b, "train.epochs": 5})
        hist, test_acc, mem = run_training(cfg, f"batch{b}")
        rows.append({"batch_size": b,
                     "throughput": round(np.median([h["throughput"] for h in hist])),
                     "peak_mem_mib": round(mem.peak),
                     "final_val_acc": round(hist[-1]["val_acc"], 4),
                     "test_acc": round(test_acc, 4)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "batch_size.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
