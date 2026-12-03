# Individual project: on-device CIFAR-10 classifier

Goal (see `lab06/proposal.md`): ≥ 85 % test accuracy, ≤ 50 ms latency (batch 1, 1 thread, CPU) and ≤ 5 MB on disk, using distillation and int8 quantization.

## Milestone 1 (Lab 8): data pipeline + baseline

```bash
python project/src/data.py              # build and validate the data, print hashes
python project/src/train_baseline.py    # train baseline, write results/metrics.json
```

- `src/data.py`: same rules as the Lab 4 pipeline. Raw CIFAR-10 is downloaded once into `data/` (git-ignored) and never modified. It is validated (shapes, labels, class balance, duplicates), split 45k/5k stratified **before** any statistics, and the per-channel mean/std are computed on the train split only. SHA256 hashes of the raw data and of the split + normalization go into `results/data_report.json`.
- `src/train_baseline.py`: small CNN (4 conv + 2 FC), Adam, horizontal flip, 8 epochs, seed 42.
- `results/metrics.json`: accuracy, parameters, size, latency, comparison with the targets, training history, data hashes, config and environment.
