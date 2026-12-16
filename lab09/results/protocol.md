# Benchmark protocol (written before measuring)

Checklist after Reddi Ch. 12.4 (benchmark components).

| Item | Choice |
|---|---|
| Problem / task | Fashion-MNIST image classification, inference |
| Workload | Single-sample inference (batch 1) of the Lab 7 CNN (962 926 params, 9.57 MFLOPs) |
| Dataset | Fashion-MNIST test set, real images (not random tensors) |
| Model | Trained weights `data/lab07/teacher.pt`, float32, `eval()`, `torch.no_grad()` |
| Metrics | Latency p50 / p95 / p99 (ms), throughput (samples/s); energy (kWh) and CO2e (g) as estimates |
| System under test | 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz, 6 cores / 12 threads, 15.7 GB RAM, Windows-10-10.0.19045-SP0 |
| Software | Python 3.11.9, PyTorch 2.3.1+cpu, ONNX Runtime (CPU provider) |
| Run rules | Seed 42; 10 warm-up runs discarded; 100 timed repetitions; `time.perf_counter()` per call; same input for every runtime |
| Controlled conditions | Laptop on AC power (detected: True), other apps closed, CPU load before start 25.3 %, no other runs in parallel |
| Threads | Default (6) unless the test varies it |
| Scaling tests | Batch sizes [1, 2, 4, 8, 16, 32, 64, 128]; threads 1, 2, 4, 8, max at batch 128 |
| Roofline | matmul n = [128, 256, 512, 1024, 2048] (FLOP/s = 2n^3/t); element-wise add N = [65536, 1048576, 16777216, 67108864] (bandwidth = 3*4*N/t) |
| Comparison | PyTorch vs ONNX Runtime, 5 independent runs of the full protocol each; difference must exceed run-to-run variation |
| Reporting | Distributions and percentiles, not a single run; all raw times saved to `results/` |
