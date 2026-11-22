"""Step 2: profile one epoch, share of time per phase."""
import pandas as pd
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

from common import (CNN, RES, get_datasets, get_device, load_config, make_optimizer,
                    make_train_loader, set_seed, train_one_epoch)

PHASES = ["data_loading", "forward", "backward", "optimizer_step"]


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device(cfg)
    train_ds, _, _ = get_datasets(cfg)
    loader, gen = make_train_loader(cfg, train_ds)
    gen.manual_seed(cfg["seed"] + 1)
    model = CNN().to(device)
    opt = make_optimizer(cfg, model)

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    with profile(activities=acts) as prof:
        _, n, secs, manual = train_one_epoch(model, loader, opt, nn.CrossEntropyLoss(),
                                             device, accum_steps=1, prof_labels=True)

    # profiler: time inside each record_function scope
    prof_us = {e.key: e.cpu_time_total for e in prof.key_averages() if e.key in PHASES}
    rows = []
    tot_p = sum(prof_us.get(p, 0) for p in PHASES) or 1
    tot_m = sum(manual.values())
    for p in PHASES:
        rows.append({"phase": p,
                     "profiler_s": round(prof_us.get(p, 0) / 1e6, 3),
                     "profiler_share_%": round(100 * prof_us.get(p, 0) / tot_p, 1),
                     "timer_s": round(manual[p], 3),
                     "timer_share_%": round(100 * manual[p] / tot_m, 1)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "profile_breakdown.csv", index=False)

    table = prof.key_averages().table(sort_by="cpu_time_total", row_limit=25)
    (RES / "profile_top_ops.txt").write_text(table, encoding="utf-8")
    text = (f"One epoch, batch {cfg['data']['batch_size']}, workers {cfg['data']['num_workers']}, "
            f"device {device}: {n} samples in {secs:.1f} s with profiler on\n\n"
            + df.to_string(index=False))
    (RES / "profile_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
