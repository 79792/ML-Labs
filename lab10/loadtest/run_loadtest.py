"""Start the service, run Locust headless at 1/10/50/100 users, collect p50/p95/p99.

python lab10/loadtest/run_loadtest.py       (from repo root, ~3 min)
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "lab10" / "results"
OUT = RES / "locust"
OUT.mkdir(parents=True, exist_ok=True)
USERS = [1, 10, 50, 100]
DURATION = os.environ.get("LOCUST_DURATION", "30s")
PORT = 8000
HOST = f"http://127.0.0.1:{PORT}"


def wait_ready(timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(HOST + "/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("service did not start")


def server_latencies(log_path, start_line):
    lines = log_path.read_text(encoding="utf-8").splitlines()[start_line:]
    return np.array([json.loads(l)["latency_ms"] for l in lines])


def main():
    log_dir = RES / "loadtest_logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / "requests.jsonl"
    log_path.unlink(missing_ok=True)
    env = dict(os.environ, LOG_DIR=str(log_dir))
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "lab10.app.main:app", "--port", str(PORT),
                               "--log-level", "warning"], cwd=ROOT, env=env)
    rows = []
    try:
        wait_ready()
        for u in USERS:
            start = len(log_path.read_text().splitlines()) if log_path.exists() else 0
            prefix = OUT / f"u{u}"
            subprocess.run([sys.executable, "-m", "locust", "-f", str(ROOT / "lab10/loadtest/locustfile.py"),
                            "--headless", "-u", str(u), "-r", str(u), "-t", DURATION, "--host", HOST,
                            "--csv", str(prefix), "--only-summary"], cwd=ROOT, check=True)
            st = pd.read_csv(f"{prefix}_stats.csv")
            agg = st[st["Name"] == "Aggregated"].iloc[0]
            srv = server_latencies(log_path, start)
            rows.append({"users": u, "requests": int(agg["Request Count"]),
                         "failures": int(agg["Failure Count"]), "req_per_s": round(float(agg["Requests/s"]), 1),
                         "p50_ms": float(agg["50%"]), "p95_ms": float(agg["95%"]), "p99_ms": float(agg["99%"]),
                         "server_p50_ms": round(float(np.percentile(srv, 50)), 3),
                         "server_p99_ms": round(float(np.percentile(srv, 99)), 3)})
            print(rows[-1])
    finally:
        server.terminate()
        server.wait()

    df = pd.DataFrame(rows)
    df.to_csv(RES / "loadtest.csv", index=False)
    print(df.to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for c, m in (("p50_ms", "o-"), ("p95_ms", "s-"), ("p99_ms", "^-")):
        ax[0].plot(df.users, df[c], m, label=c.replace("_ms", ""))
    ax[0].plot(df.users, df.server_p50_ms, "x--", label="server-side p50 (model + validation)")
    ax[0].set(xscale="log", yscale="log", xticks=USERS, xticklabels=USERS, xlabel="concurrent users",
              ylabel="latency (ms)", title="End-to-end latency under load")
    ax[1].plot(df.users, df.req_per_s, "o-")
    ax[1].set(xscale="log", xticks=USERS, xticklabels=USERS, xlabel="concurrent users",
              ylabel="requests / s", title="Throughput")
    ax[0].legend()
    for a in ax:
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(RES / "loadtest.png", dpi=150)


if __name__ == "__main__":
    main()
