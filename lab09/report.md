# Lab 9: Benchmarking and acceleration concepts

## 1. Benchmark protocol

The protocol was written to `results/protocol.md` before any measurement, following the Ch. 12.4 checklist: task, workload, dataset, model, metrics, system under test, run rules, controlled conditions, reporting.

- **Workload:** single-sample inference of the Lab 7 Fashion-MNIST CNN (962 926 params, 9.57 MFLOPs, test accuracy 0.9170), real test images, `eval()` + `no_grad()`.
- **Metrics:** latency p50 / p95 / p99, throughput (samples/s); energy and CO₂e as estimates.
- **Run rules:** seed 42, 10 warm-up runs discarded, 100 timed runs, `time.perf_counter()` around each call, same input for both runtimes.
- **System under test:** Intel Core i5-11400H (6 cores / 12 threads, 2.7 GHz base, 4.5 GHz max turbo), 15.7 GB RAM, Windows 10, Python 3.11.9, PyTorch 2.3.1 (CPU), ONNX Runtime 1.18.0.
- **Conditions:** laptop on AC power (checked by the script: plugged in), other apps closed. The script measured 25 % CPU load in the second before the start, so some background activity (Windows services) was still running. This is a limitation and probably adds to the tail latencies.

## 2. Single-sample latency (`results/latency.png`, `results/latency_raw.csv`)

| Cold start (1st call) | Warm-up calls 2–10 (median) | p50 | p95 | p99 | max |
|---|---|---|---|---|---|
| **37.66 ms** | 0.557 ms | **0.503 ms** | **0.646 ms** | **0.802 ms** | 1.342 ms |

Mean 0.527 ± 0.104 ms over 100 timed runs.

The cold-start effect is clear: the very first call took 37.7 ms, about 75 times the median. In the first call PyTorch allocates memory, picks and initialises the CPU kernels and loads weights and code into the caches. From the second call on, the latency drops to about 0.55–0.71 ms and settles near 0.5 ms. That is why the 10 warm-up runs are discarded; with them the mean would be badly distorted. The distribution has a long right tail: p99 is 1.6× the median and the slowest run 2.7×, caused by background activity and the OS scheduler.

## 3. Throughput vs batch size (`results/batch_scaling.png`)

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| p50 (ms) | 0.54 | 1.03 | 1.55 | 1.92 | 3.34 | 6.04 | 11.03 | 22.74 |
| Samples/s | 1 850 | 1 937 | 2 574 | 4 165 | 4 794 | 5 298 | **5 801** | 5 629 |
| Gain vs previous | — | +4.7 % | +32.9 % | +61.8 % | +15.1 % | +10.5 % | +9.5 % | −3.0 % |

Throughput grows up to batch 8 (2.3× more samples/s than batch 1), then gains get smaller and **stops improving at batch 64** (5 801 samples/s, 3.1× batch 1); batch 128 is even 3 % lower. Small batches waste time on per-call overhead; once the batch is large enough to keep all cores busy, latency grows linearly with batch size and throughput flattens. Batch 2 gave almost no gain (+4.7 %), probably because at that size the work is still too small to be split well across threads.

Note: the first version of the script took the first step with < 10 % gain as the end of scaling, which wrongly pointed to batch 2. The rule now requires every later step to add < 10 %, which gives batch 64; the plot was redrawn from the same measurements.

## 4. Thread scaling (`results/thread_scaling.png`, batch 128)

| Threads | 1 | 2 | 4 | 8 | 12 (max) |
|---|---|---|---|---|---|
| p50 (ms) | 70.04 | 37.30 | 28.30 | 19.18 | 19.50 |
| Speedup | 1.00 | 1.88 | 2.48 | **3.65** | 3.59 |
| Ideal | 1 | 2 | 4 | 8 | 12 |
| Efficiency | 100 % | 94 % | 62 % | 46 % | 30 % |

Two threads scale almost perfectly (94 %), but after that the gain falls far below linear. Best speedup is 3.65× at 8 threads; 12 threads are not faster, because the CPU has only 6 physical cores and the extra 6 are hyper-threads that share the same compute units. The gap to ideal comes from parts that do not run in parallel (Amdahl’s law), synchronisation between threads, shared memory bandwidth and caches, and lower turbo clocks when more cores are active.

## 5. Roofline (`results/roofline.png`, `results/roofline.csv`)

Published peaks (Intel ark, i5-11400H): 6 cores, 4.5 GHz max turbo, 51.2 GB/s max memory bandwidth (DDR4-3200, 2 channels).

- Peak compute = 6 cores × 4.5 GHz × 32 FP32 FLOP/cycle (two 256-bit FMA, or one 512-bit FMA, × 8 lanes × 2) = **864 GFLOP/s**. This is a theoretical upper bound; under load on all cores the clock is lower than 4.5 GHz.
- Peak bandwidth = **51.2 GB/s**.
- Ridge point = 864 / 51.2 = **16.9 FLOP/byte**.

Arithmetic intensity: matmul = 2n³ / (3 · 4 · n²) = n/6 FLOP/byte; element-wise add = N / (3 · 4 · N) = 1/12 FLOP/byte.

| Operation | FLOP/byte | Achieved | % of peak | Bound |
|---|---|---|---|---|
| matmul n = 128 | 21.3 | 168 GFLOP/s | 19 % compute | compute-bound |
| matmul n = 256 | 42.7 | 217 GFLOP/s | 25 % compute | compute-bound |
| matmul n = 512 | 85.3 | 239 GFLOP/s | 28 % compute | compute-bound |
| matmul n = 1024 | 170.7 | 229 GFLOP/s | 27 % compute | compute-bound |
| matmul n = 2048 | 341.3 | 250 GFLOP/s | 29 % compute | compute-bound |
| add N = 2¹⁶ (0.75 MB) | 0.083 | 45.1 GB/s | 88 % bandwidth | memory-bound (L2 cache) |
| add N = 2²⁰ (12 MB) | 0.083 | 80.6 GB/s | 157 % bandwidth | memory-bound (L3 cache) |
| add N = 2²⁴ (192 MB) | 0.083 | 16.4 GB/s | 32 % bandwidth | memory-bound (DRAM) |
| add N = 2²⁶ (768 MB) | 0.083 | 17.0 GB/s | 33 % bandwidth | memory-bound (DRAM) |

All matrix multiplications are right of the ridge point, so they are **compute-bound**: each number loaded from memory is reused n times. They reach 168–250 GFLOP/s, 19–29 % of the theoretical peak. The gap comes from the real all-core clock being well below 4.5 GHz, the peak assuming a perfect FMA every cycle, and per-call overhead at small n (n = 128 takes only 25 µs).

The element-wise add does one addition per 12 bytes moved, far left of the ridge, so it is **memory-bound**: the CPU waits for data and reaches only 1.4–6.7 GFLOP/s, under 1 % of peak compute. Its speed depends on where the data fits: 0.75 MB fits in L2 (1.25 MB per core) and the 12 MB case just fits in the 12 MB L3, which is why it exceeds the DRAM limit (157 %). The 192 MB and 768 MB cases come from DRAM and reach about 17 GB/s, a third of the published 51.2 GB/s; a single simple add on one stream rarely reaches the full peak, and the write also has to read the destination line first.

## 6. Energy and carbon (`results/energy.csv`)

| Run | Time | Energy | CO₂e | Energy per image |
|---|---|---|---|---|
| Training, 1 epoch (55 000 images) | 24.5 s | 0.250 Wh (2.50 × 10⁻⁴ kWh) | 0.158 g | 0.0163 J |
| Inference, 10 000 test images, batch 128 | 1.8 s | 0.018 Wh (1.83 × 10⁻⁵ kWh) | 0.012 g | 0.0066 J |

CodeCarbon used 22.5 W for the CPU and 633 g CO₂e per kWh for the Polish grid.

**One training epoch uses as much energy as about 136 000 single-image inferences.** This links to Ch. 18.3.4: training is a large one-time cost, inference is small per request but repeats for every user, so for a model serving millions of requests inference ends up using more energy over its lifetime than training.

**Why these are estimates, not measurements:**
- On Windows CodeCarbon has no access to a real power sensor (no Intel RAPL readings there), so it estimates CPU power from the processor’s TDP. The constant 22.5 W in both runs shows it did not measure the real, changing power.
- RAM power is a fixed rule per GB, not measured.
- GPU, screen, disk, cooling and power-supply losses are not counted.
- CO₂ uses the yearly average carbon intensity of the Polish grid, not the real mix at the hour of the run.
- Very short runs (1.8 s) give few samples, so the inference number is especially rough.

## 7. PyTorch vs ONNX Runtime (`results/pytorch_vs_ort.png`, `results/pytorch_vs_ort.csv`)

Same protocol for both: batch 1, 10 warm-up + 100 timed runs, same input, same number of threads (6). The full protocol was repeated **5 times** for each runtime, alternating which one ran first. Outputs agree within 4.3 × 10⁻⁶.

| Runtime | p50 per run (ms) | Mean of p50 | Std between runs | Range |
|---|---|---|---|---|
| PyTorch | 0.553, 0.531, 0.458, 0.588, 0.490 | **0.524 ms** | 0.051 ms | 0.458–0.588 |
| ONNX Runtime | 0.120, 0.132, 0.110, 0.109, 0.102 | **0.115 ms** | 0.012 ms | 0.102–0.132 |

ONNX Runtime is **4.6× faster** (0.41 ms less, −78 %). The difference is about 8 times larger than the biggest run-to-run standard deviation (0.051 ms), the ranges of the 5 runs do not overlap at all (slowest ORT run 0.132 ms vs fastest PyTorch run 0.458 ms), and a Mann-Whitney U test over all 500 vs 500 timings gives p ≈ 6 × 10⁻¹⁶⁵. So the difference **clearly exceeds run-to-run variation**. The reason is overhead: for one 28 × 28 image the network does very little work, and eager PyTorch spends most of the time in Python and in dispatching each operator, while ONNX Runtime runs one pre-optimised graph with fused operations in C++.

## 8. Conclusions

1. One number is not enough. The first call was 75× slower than normal (cold start), and the tail (p99 = 0.80 ms) is 1.6× the median. A benchmark needs warm-up, many repetitions and percentiles, and the conditions must be fixed in a protocol written beforehand.

2. More parallelism helps only up to a point. Throughput grew 3.1× with batch size and stopped at batch 64; threads gave at most 3.65× at 8 threads and nothing beyond the 6 physical cores. Overheads, serial parts and shared memory keep real scaling below ideal.

3. The roofline explains why some operations are fast and some are slow. Matrix multiplication reuses data and is compute-bound (up to 250 GFLOP/s), while element-wise add moves 12 bytes per operation and is memory-bound (17 GB/s from DRAM, under 1 % of peak compute). Speed also depends strongly on whether the data fits in the cache. To accelerate ML, operations need high arithmetic intensity or must be fused so the data is not moved many times.

4. The runtime matters as much as the model: ONNX Runtime ran the same model 4.6× faster than PyTorch, and with 5 independent runs this difference is far larger than the noise. Energy numbers from CodeCarbon are only rough estimates, but they still show the training vs inference trade-off: one epoch costs as much as ~136 000 inferences.
