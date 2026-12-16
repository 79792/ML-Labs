"""Lab 9: benchmark protocol, latency percentiles, scaling, roofline, energy, PyTorch vs ORT.

Run from repo root, laptop plugged in, other apps closed:
    python lab09/src/run_lab09.py          (~10-15 min)
Reuses the Lab 7 model code and its cached CNN (data/lab07/teacher.pt).
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab07" / "src"))
from common import accuracy, load_data, set_seed, teacher_model, train  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
RES.mkdir(parents=True, exist_ok=True)

# ---------- protocol constants (written down BEFORE measuring) ----------
SEED = 42
WARMUP = 10
REPS = 100
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
THREAD_BATCH = 128                      # batch used for the thread-scaling test
MATMUL_N = [128, 256, 512, 1024, 2048]
ADD_N = [2**16, 2**20, 2**24, 2**26]    # 256 KB ... 256 MB per tensor
COMPARE_RUNS = 5                        # independent repeats for PyTorch vs ORT

# Published peaks: fill from the CPU's spec sheet (ark.intel.com / amd.com).
# Left as None -> estimated: physical cores x max clock x 32 FP32 FLOP/cycle (AVX2: 2 FMA x 8 lanes x 2).
PEAK_GFLOPS = None
PEAK_BW_GBS = None                      # e.g. DDR4-3200 dual channel = 51.2 GB/s
ASSUMED_BW_GBS = 51.2

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(str(msg))


def cpu_name():
    if platform.system() == "Windows":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def environment():
    bat = psutil.sensors_battery()
    freq = psutil.cpu_freq()
    return {
        "cpu": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cpus": psutil.cpu_count(logical=True),
        "cpu_freq_max_mhz": freq.max if freq else None,
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_default_threads": torch.get_num_threads(),
        "on_ac_power": None if bat is None else bool(bat.power_plugged),
        "battery_percent": None if bat is None else bat.percent,
        "cpu_load_before_%": psutil.cpu_percent(interval=1.0),
    }


def write_protocol(env):
    text = f"""# Benchmark protocol (written before measuring)

Checklist after Reddi Ch. 12.4 (benchmark components).

| Item | Choice |
|---|---|
| Problem / task | Fashion-MNIST image classification, inference |
| Workload | Single-sample inference (batch 1) of the Lab 7 CNN (962 926 params, 9.57 MFLOPs) |
| Dataset | Fashion-MNIST test set, real images (not random tensors) |
| Model | Trained weights `data/lab07/teacher.pt`, float32, `eval()`, `torch.no_grad()` |
| Metrics | Latency p50 / p95 / p99 (ms), throughput (samples/s); energy (kWh) and CO2e (g) as estimates |
| System under test | {env['cpu']}, {env['physical_cores']} cores / {env['logical_cpus']} threads, {env['ram_gb']} GB RAM, {env['os']} |
| Software | Python {env['python']}, PyTorch {env['torch']}, ONNX Runtime (CPU provider) |
| Run rules | Seed {SEED}; {WARMUP} warm-up runs discarded; {REPS} timed repetitions; `time.perf_counter()` per call; same input for every runtime |
| Controlled conditions | Laptop on AC power (detected: {env['on_ac_power']}), other apps closed, CPU load before start {env['cpu_load_before_%']} %, no other runs in parallel |
| Threads | Default ({env['torch_default_threads']}) unless the test varies it |
| Scaling tests | Batch sizes {BATCHES}; threads 1, 2, 4, 8, max at batch {THREAD_BATCH} |
| Roofline | matmul n = {MATMUL_N} (FLOP/s = 2n^3/t); element-wise add N = {ADD_N} (bandwidth = 3*4*N/t) |
| Comparison | PyTorch vs ONNX Runtime, {COMPARE_RUNS} independent runs of the full protocol each; difference must exceed run-to-run variation |
| Reporting | Distributions and percentiles, not a single run; all raw times saved to `results/` |
"""
    (RES / "protocol.md").write_text(text, encoding="utf-8")


def timed(fn, warmup=WARMUP, reps=REPS):
    """Returns (warm-up times, timed times) in ms."""
    w, t = [], []
    for _ in range(warmup):
        t0 = time.perf_counter(); fn(); w.append((time.perf_counter() - t0) * 1e3)
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); t.append((time.perf_counter() - t0) * 1e3)
    return np.array(w), np.array(t)


def pct(a):
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "mean": float(a.mean()), "std": float(a.std()),
            "min": float(a.min()), "max": float(a.max())}


def load_model(train_d):
    set_seed(SEED)
    m = teacher_model()
    p = ROOT / "data" / "lab07" / "teacher.pt"
    if p.exists():
        m.load_state_dict(torch.load(p))
    else:
        train(m, train_d, 5, tag="baseline")
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(m.state_dict(), p)
    return m.eval()


# ---------- 2. single-sample latency ----------
def single_latency(model_factory, x1):
    log("\n=== 2. Single-sample latency (batch 1) ===")
    model = model_factory()                          # fresh object: first call is a true cold start
    with torch.no_grad():
        warm, times = timed(lambda: model(x1))
    s = pct(times)
    log(f"cold start (1st call): {warm[0]:.3f} ms; warm-up calls 2-10 median {np.median(warm[1:]):.3f} ms")
    log(f"timed: p50 {s['p50']:.3f} ms, p95 {s['p95']:.3f} ms, p99 {s['p99']:.3f} ms, "
        f"mean {s['mean']:.3f} ± {s['std']:.3f} ms, max {s['max']:.3f} ms")
    pd.DataFrame({"call": np.arange(1, WARMUP + REPS + 1), "phase": ["warmup"] * WARMUP + ["timed"] * REPS,
                  "ms": np.concatenate([warm, times])}).to_csv(RES / "latency_raw.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].hist(times, bins=30, color="tab:blue", alpha=0.8)
    for k, c in (("p50", "black"), ("p95", "tab:orange"), ("p99", "tab:red")):
        ax[0].axvline(s[k], color=c, ls="--", label=f"{k} = {s[k]:.3f} ms")
    ax[0].set(title=f"Batch-1 latency, {REPS} timed runs", xlabel="ms", ylabel="count")
    ax[0].legend()
    allt = np.concatenate([warm, times])
    ax[1].plot(np.arange(1, len(allt) + 1), allt, ".-", lw=0.8)
    ax[1].axvspan(0.5, WARMUP + 0.5, color="tab:orange", alpha=0.15, label="warm-up (discarded)")
    ax[1].set(title="Every call in order: cold start", xlabel="call #", ylabel="ms", yscale="log")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "latency.png", dpi=150)
    return {"cold_start_ms": float(warm[0]), "warmup_median_ms": float(np.median(warm[1:])), **s}


# ---------- 3. throughput vs batch ----------
def batch_scaling(model, X):
    log("\n=== 3. Throughput vs batch size ===")
    rows = []
    with torch.no_grad():
        for b in BATCHES:
            xb = X[:b]
            _, t = timed(lambda: model(xb))
            rows.append({"batch": b, "p50_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
                         "throughput": b / (np.median(t) / 1e3)})
    df = pd.DataFrame(rows)
    df["gain_vs_prev_%"] = (df.throughput.pct_change() * 100).round(1)
    knee = None
    for b, g in zip(df.batch, df["gain_vs_prev_%"]):
        if b > 1 and g < 10:                              # first batch adding < 10 % throughput
            knee = int(b)
            break
    df.to_csv(RES / "batch_scaling.csv", index=False)
    log(df.round(3).to_string(index=False))
    log(f"Throughput stops improving (<10 % gain over previous batch) at batch: {knee}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df.batch, df.throughput, "o-")
    if knee:
        ax.axvline(knee, color="gray", ls=":", label=f"gain < 10 % from batch {knee}")
        ax.legend()
    ax.set(xscale="log", xticks=BATCHES, xticklabels=BATCHES, xlabel="batch size",
           ylabel="samples / s", title="Throughput vs batch size (median of 100)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "batch_scaling.png", dpi=150)
    return knee


# ---------- 4. thread scaling ----------
def thread_scaling(model, X):
    log("\n=== 4. Thread scaling (batch %d) ===" % THREAD_BATCH)
    default = torch.get_num_threads()
    mx = os.cpu_count()
    threads = sorted({t for t in [1, 2, 4, 8, mx] if t <= mx})
    xb = X[:THREAD_BATCH]
    rows = []
    with torch.no_grad():
        for t in threads:
            torch.set_num_threads(t)
            _, ts = timed(lambda: model(xb))
            rows.append({"threads": t, "p50_ms": float(np.median(ts))})
    torch.set_num_threads(default)
    df = pd.DataFrame(rows)
    df["speedup"] = df.p50_ms.iloc[0] / df.p50_ms
    df["ideal"] = df.threads.astype(float)
    df["efficiency_%"] = (100 * df.speedup / df.ideal).round(1)
    df.to_csv(RES / "thread_scaling.csv", index=False)
    log(df.round(3).to_string(index=False))
    log(f"physical cores: {psutil.cpu_count(logical=False)}, logical: {mx}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df.threads, df.ideal, "--", color="gray", label="ideal linear")
    ax.plot(df.threads, df.speedup, "o-", label="measured")
    ax.axvline(psutil.cpu_count(logical=False), color="tab:orange", ls=":", label="physical cores")
    ax.set(xlabel="threads", ylabel="speedup vs 1 thread", title=f"Thread scaling, batch {THREAD_BATCH}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "thread_scaling.png", dpi=150)


# ---------- 5. roofline ----------
def roofline(env):
    log("\n=== 5. Roofline ===")
    torch.manual_seed(SEED)
    peak_g = PEAK_GFLOPS
    if peak_g is None and env["cpu_freq_max_mhz"]:
        peak_g = env["physical_cores"] * env["cpu_freq_max_mhz"] / 1000 * 32
    peak_bw = PEAK_BW_GBS or ASSUMED_BW_GBS
    ridge = peak_g / peak_bw
    log(f"Peak compute {peak_g:.0f} GFLOP/s ({'published' if PEAK_GFLOPS else 'estimated: cores x max GHz x 32'}), "
        f"peak bandwidth {peak_bw} GB/s ({'published' if PEAK_BW_GBS else 'assumed DDR4-3200 dual channel'}), "
        f"ridge point {ridge:.1f} FLOP/byte")

    rows = []
    for n in MATMUL_N:
        a, b = torch.randn(n, n), torch.randn(n, n)
        c = torch.empty(n, n)
        reps = 100 if n <= 512 else (30 if n == 1024 else 10)
        _, t = timed(lambda: torch.matmul(a, b, out=c), warmup=3, reps=reps)
        sec = np.median(t) / 1e3
        flops = 2 * n ** 3
        rows.append({"op": f"matmul n={n}", "size": n, "ms": np.median(t), "GFLOP/s": flops / sec / 1e9,
                     "GB/s": 3 * 4 * n * n / sec / 1e9, "FLOP/byte": flops / (3 * 4 * n * n)})
    for N in ADD_N:
        a, b = torch.randn(N), torch.randn(N)
        c = torch.empty(N)
        reps = 100 if N <= 2**20 else 20
        _, t = timed(lambda: torch.add(a, b, out=c), warmup=3, reps=reps)
        sec = np.median(t) / 1e3
        rows.append({"op": f"add N=2^{int(np.log2(N))}", "size": N, "ms": np.median(t),
                     "GFLOP/s": N / sec / 1e9, "GB/s": 3 * 4 * N / sec / 1e9, "FLOP/byte": 1 / 12})
    df = pd.DataFrame(rows)
    df["%_of_peak_compute"] = 100 * df["GFLOP/s"] / peak_g
    df["%_of_peak_bw"] = 100 * df["GB/s"] / peak_bw
    df["bound"] = np.where(df["FLOP/byte"] >= ridge, "compute-bound", "memory-bound")
    df.to_csv(RES / "roofline.csv", index=False)
    log(df.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ai = np.logspace(-2, 3, 200)
    ax.plot(ai, np.minimum(peak_g, peak_bw * ai), "k-", lw=2, label="roofline")
    ax.axvline(ridge, color="gray", ls=":", label=f"ridge = {ridge:.1f} FLOP/B")
    for _, r in df.iterrows():
        mk = "o" if r.op.startswith("matmul") else "s"
        ax.scatter(r["FLOP/byte"], r["GFLOP/s"], marker=mk, s=60, zorder=3)
        ax.annotate(r.op, (r["FLOP/byte"], r["GFLOP/s"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set(xscale="log", yscale="log", xlabel="arithmetic intensity (FLOP/byte)", ylabel="achieved GFLOP/s",
           title="Roofline: matmul vs element-wise add")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(RES / "roofline.png", dpi=150)
    return {"peak_gflops": peak_g, "peak_bw_gbs": peak_bw, "ridge": ridge}


# ---------- 6. energy and carbon ----------
def energy(train_d, test):
    log("\n=== 6. Energy and carbon (CodeCarbon, estimates) ===")
    rows = []
    try:
        from codecarbon import OfflineEmissionsTracker
    except ImportError:
        log("codecarbon not installed: skipped")
        return None

    def track(name, fn, n_items):
        tr = OfflineEmissionsTracker(country_iso_code="POL", save_to_file=False, log_level="error",
                                     measure_power_secs=1, project_name=name)
        tr.start()
        t0 = time.perf_counter()
        fn()
        secs = time.perf_counter() - t0
        kg = tr.stop()
        d = tr.final_emissions_data
        rows.append({"run": name, "seconds": round(secs, 2), "items": n_items,
                     "energy_kWh": d.energy_consumed, "cpu_kWh": d.cpu_energy, "ram_kWh": d.ram_energy,
                     "CO2e_g": kg * 1000, "cpu_power_W": d.cpu_power, "grid_gCO2_per_kWh": (kg * 1000 / d.energy_consumed) if d.energy_consumed else None,
                     "J_per_item": d.energy_consumed * 3.6e6 / n_items})

    set_seed(SEED)
    m = teacher_model()
    track("training: 1 epoch, 55k images", lambda: train(m, train_d, 1, tag="energy run"), len(train_d[0]))
    m.eval()

    def infer():
        with torch.no_grad():
            for i in range(0, len(test[0]), 128):
                m(test[0][i:i + 128])
    track("inference: 10k test images, batch 128", infer, len(test[0]))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "energy.csv", index=False)
    log(df.to_string(index=False))
    ratio = rows[0]["energy_kWh"] / rows[1]["energy_kWh"] * len(test[0])
    log(f"One training epoch uses as much energy as ~{ratio:,.0f} single inferences")
    return df


# ---------- 7. PyTorch vs ONNX Runtime ----------
def compare_ort(model, x1):
    log("\n=== 7. PyTorch vs ONNX Runtime, batch 1 ===")
    import onnxruntime as ort
    path = RES / "cnn.onnx"
    torch.onnx.export(model, x1, str(path), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    so = ort.SessionOptions()
    so.intra_op_num_threads = torch.get_num_threads()            # same thread budget
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    xn = x1.numpy()
    with torch.no_grad():
        diff = float(np.abs(sess.run(None, {"input": xn})[0] - model(x1).numpy()).max())

    runs, raw = [], {}
    for r in range(COMPARE_RUNS):                                   # alternate order to avoid drift bias
        order = [("pytorch", lambda: model(x1)), ("onnxruntime", lambda: sess.run(None, {"input": xn}))]
        if r % 2:
            order.reverse()
        for name, fn in order:
            with torch.no_grad():
                _, t = timed(fn)
            raw.setdefault(name, []).append(t)
            runs.append({"run": r + 1, "runtime": name, **{k: round(v, 4) for k, v in pct(t).items()}})
    df = pd.DataFrame(runs)
    df.to_csv(RES / "pytorch_vs_ort.csv", index=False)

    s = df.groupby("runtime").p50.agg(["mean", "std", "min", "max"])
    pt, ox = s.loc["pytorch"], s.loc["onnxruntime"]
    delta = pt["mean"] - ox["mean"]
    noise = max(pt["std"], ox["std"])
    ranges_overlap = not (pt["min"] > ox["max"] or ox["min"] > pt["max"])
    try:
        from scipy.stats import mannwhitneyu
        p = float(mannwhitneyu(np.concatenate(raw["pytorch"]), np.concatenate(raw["onnxruntime"])).pvalue)
    except ImportError:
        p = None
    verdict = (not ranges_overlap) and abs(delta) > 2 * noise
    log(f"max |output diff| = {diff:.2e}")
    log(s.round(4).to_string())
    log(f"Difference of mean p50: {delta:.4f} ms ({delta / pt['mean'] * 100:.1f} % of PyTorch); "
        f"run-to-run std: PyTorch {pt['std']:.4f}, ORT {ox['std']:.4f} ms; "
        f"p50 ranges overlap: {ranges_overlap}; Mann-Whitney p = {p}")
    log(f"Difference exceeds run-to-run variation: {verdict}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot([np.concatenate(raw["pytorch"]), np.concatenate(raw["onnxruntime"])],
               labels=["PyTorch", "ONNX Runtime"], showfliers=False)
    for i, name in enumerate(["pytorch", "onnxruntime"], start=1):
        meds = [np.median(t) for t in raw[name]]
        ax.scatter([i] * len(meds), meds, color="tab:red", zorder=3, label="p50 of each run" if i == 1 else None)
    ax.set(ylabel="latency (ms)", title=f"Batch-1 latency, {COMPARE_RUNS} runs x {REPS} reps each")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "pytorch_vs_ort.png", dpi=150)
    return {"diff": diff, "delta_ms": delta, "noise_ms": noise, "overlap": ranges_overlap, "p": p,
            "exceeds_variation": bool(verdict)}


def main():
    set_seed(SEED)
    env = environment()
    write_protocol(env)                                       # 1. protocol first
    log("=== 1. Protocol written to results/protocol.md ===")
    log(json.dumps(env, indent=2))
    if env["on_ac_power"] is False:
        log("WARNING: laptop is on battery, plug it in for the protocol")

    train_d, _, test = load_data()
    X = test[0]
    x1 = X[:1]

    def factory():
        return load_model(train_d)

    lat = single_latency(factory, x1)
    model = factory()
    log(f"Model test accuracy: {accuracy(model, *test):.4f}")
    knee = batch_scaling(model, X)
    thread_scaling(model, X)
    roof = roofline(env)
    energy(train_d, test)
    cmp_ = compare_ort(model, x1)

    (RES / "summary.json").write_text(json.dumps({"env": env, "latency": lat, "batch_knee": knee,
                                                  "roofline": roof, "ort": cmp_}, indent=2, default=str),
                                      encoding="utf-8")
    (RES / "summary.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
