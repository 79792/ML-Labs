"""Run every step in order and export the MLflow runs table. ~45-60 min on CPU.

python lab06/src/run_all.py            # everything
python lab06/src/run_all.py batch      # only steps whose name contains 'batch'
"""
import subprocess
import sys
from pathlib import Path

import mlflow

SRC = Path(__file__).resolve().parent
STEPS = [
    ("1. base pipeline run", ["train.py", "--name", "base"]),
    ("2. profiler", ["profile_epoch.py"]),
    ("3. num_workers study", ["study_workers.py"]),
    ("4. batch size study", ["study_batch.py"]),
    ("5. schedules + optimizers", ["study_optim.py"]),
    ("6. gradient accumulation", ["study_accum.py"]),
    ("7. interrupt + resume", ["study_resume.py"]),
]


def export_runs():
    from common import RES, ROOT, load_config
    cfg = load_config()
    mlflow.set_tracking_uri((ROOT / cfg["mlflow"]["tracking_dir"]).as_uri())
    df = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experiment"]])
    keep = [c for c in df.columns if c in ("run_id", "tags.mlflow.runName", "start_time")
            or c.startswith("metrics.") or c in ("params.optim.name", "params.optim.lr",
                                                  "params.sched.name", "params.data.batch_size",
                                                  "params.train.accum_steps")]
    df[keep].to_csv(RES / "mlflow_runs.csv", index=False)
    print(f"Exported {len(df)} MLflow runs to results/mlflow_runs.csv")


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for title, cmd in STEPS:
        if only and only not in title:
            continue
        print(f"\n===== {title} =====", flush=True)
        subprocess.run([sys.executable, str(SRC / cmd[0]), *cmd[1:]], check=True, cwd=SRC)
    export_runs()


if __name__ == "__main__":
    main()
