"""Train from the YAML config.

python lab06/src/train.py                         # base config
python lab06/src/train.py --set optim.lr=0.01     # override any key
python lab06/src/train.py --stop-at-epoch 3       # simulate interruption
python lab06/src/train.py --resume data/checkpoints/base/last.pt
"""
import argparse

from common import LAB, load_config, parse_set_args, run_training


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(LAB / "config.yaml"))
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    ap.add_argument("--name", default="base")
    ap.add_argument("--stop-at-epoch", type=int)
    ap.add_argument("--resume")
    a = ap.parse_args()
    cfg = load_config(a.config, parse_set_args(a.set))
    run_training(cfg, a.name, stop_at_epoch=a.stop_at_epoch, resume_from=a.resume)


if __name__ == "__main__":
    main()
