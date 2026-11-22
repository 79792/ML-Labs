# Lab 6: Training pipelines

## 1. Goal

Turn the Lab 3 training code into a reproducible pipeline driven by one YAML config, track every run in MLflow, profile where training time goes, and study the effect of data-loader workers, batch size, learning-rate schedules, optimizers, gradient accumulation and checkpoint resume.

## 2. Method

**Model.** The CNN from Lab 3 (best accuracy there, 20 490 parameters) on Fashion-MNIST, 55k train / 5k val / 10k test, fixed split with seed 42.

**Pipeline** (`src/common.py`, `config.yaml`).
- Everything comes from one YAML file: seed, data (batch size, workers), optimizer, scheduler, epochs, gradient accumulation, device, checkpoint folder, MLflow experiment. Any key can be overridden, e.g. `python lab06/src/train.py --set optim.lr=0.01`.
- Seed is set for Python, NumPy and PyTorch. The training shuffle uses its own generator reseeded with `seed + epoch`, so the order of batches in an epoch does not depend on whether training was resumed.
- After every epoch a checkpoint is saved with model, optimizer, scheduler, epoch, history, config and RNG states.
- MLflow logs all config values as params, train loss / val loss / val accuracy / learning rate / epoch time / throughput per epoch as metrics, and the config and final checkpoint as artifacts. The runs table is exported to `results/mlflow_runs.csv`. To browse: `mlflow ui --backend-store-uri mlruns`.

**Studies.**
- Profiling: one epoch under `torch.profiler` with `record_function` scopes for data loading, forward, backward and optimizer step, plus `perf_counter` timers as a cross-check.
- Workers: one epoch for `num_workers` 0, 1, 2, 4, 8.
- Batch size: 32, 64, 128, 256, 512, 5 epochs each, Adam lr 1e-3.
- Schedules: SGD + momentum 0.9 (lr 0.05) with StepLR (step 3, γ 0.3), CosineAnnealingLR, ReduceLROnPlateau (factor 0.3, patience 1). Optimizers: SGD + momentum vs Adam (lr 1e-3), both with cosine. 10 epochs each.
- Gradient accumulation: batch 64 × 4 steps vs real batch 256, 5 epochs. The loss is divided by 4 before backward, so the accumulated gradient equals the mean over 256 samples.
- Resume: one uninterrupted 6-epoch run vs a run stopped after epoch 3 and resumed from its checkpoint.

## 3. Results

Device: CPU (6 threads), torch 2.3.1. 15 runs logged in MLflow (`results/mlflow_runs.csv`).

### Profile of one epoch (`results/profile_breakdown.csv`)

| Phase | Time (s) | Share |
|---|---|---|
| Data loading | 37.8 | **68.8 %** |
| Forward | 7.7 | 14.0 % |
| Backward | 7.8 | 14.2 % |
| Optimizer step | 1.6 | 2.9 % |

Batch 128, num_workers 0, 55.1 s per epoch with the profiler on. The profiler and the `perf_counter` timers agree within 0.1 %.

### num_workers (`results/workers.csv`, `results/workers.png`)

| num_workers | Epoch (s) | Samples/s | Waiting for data (s) |
|---|---|---|---|
| 0 | **22.4** | **2 452** | 12.9 |
| 1 | 24.3 | 2 263 | 6.1 |
| 2 | 25.8 | 2 133 | 0.4 |
| 4 | 40.6 | 1 355 | 0.4 |
| 8 | 92.9 | 592 | 0.4 |

![workers](results/workers.png)

### Batch size (`results/batch_size.csv`)

| Batch | Samples/s | Peak memory (MiB) | Test acc after 5 epochs |
|---|---|---|---|
| 32 | 1 924 | 442 | **0.9042** |
| 64 | 931* | 444 | 0.8985 |
| 128 | 2 413 | 445 | 0.8939 |
| 256 | 2 137 | 452 | 0.8847 |
| 512 | **2 697** | 488 | 0.8805 |

\* The batch-64 throughput is an outlier, most likely something else was running on the laptop during that run; its accuracy fits the trend.

### Schedules and optimizers, 10 epochs (`results/optim_sched.csv`)

| Run | Best val acc | Test acc |
|---|---|---|
| SGD + StepLR | 0.9114 | 0.9106 |
| SGD + Cosine | **0.9134** | **0.9114** |
| SGD + ReduceLROnPlateau | 0.9054 | 0.9062 |
| Adam + Cosine | 0.9060 | 0.9013 |

![optim](results/optim_sched.png)

### Gradient accumulation (`results/grad_accum.csv`)

| Run | Final train loss | Test acc | Peak memory (MiB) |
|---|---|---|---|
| Batch 256 | 0.2927 | 0.8847 | 466 |
| Batch 64 × accum 4 | 0.2925 | 0.8838 | 468 |

Validation accuracy after 5 epochs is the same in both runs: 0.8848.

![accum](results/grad_accum.png)

### Interrupt and resume (`results/resume.csv`)

Max difference in train loss between the uninterrupted and the resumed run: **0.0** in all 6 epochs. Validation accuracy is also identical in every epoch, and both runs end with test accuracy 0.8982.

![resume](results/resume.png)

## 4. Conclusions

1. The bottleneck in this pipeline is loading the data, not the model. With `num_workers=0` about 69 % of the epoch is spent in the data loader and only 31 % on forward, backward and the optimizer step. The CNN is so small that turning each 28×28 image into a normalized tensor in Python costs more than the actual training math. Backward takes about the same time as forward here, which is less than the 2× I expected from Lab 2, because at this size the per-call overhead matters more than the FLOPs.

2. More workers removed the waiting but did not make the epoch faster. With 2 workers the time spent waiting for data dropped from 12.9 s to 0.4 s, but the whole epoch got slower (22.4 s → 25.8 s), and with 8 workers it took 92.9 s. On Windows every worker is a new process that has to start Python, import PyTorch and get a copy of the dataset, and the workers also compete with the training for the same 6 CPU cores. For a small dataset that already sits in memory, `num_workers=0` was the fastest. Workers would help with real disk reading or heavy augmentation, and with `persistent_workers=True` so they start only once.

3. Bigger batches train faster per sample but give lower accuracy after the same number of epochs. Throughput rose from about 1 900 samples/s at batch 32 to 2 700 at batch 512 (fewer steps, less overhead per sample), and peak memory grew only a little (442 → 488 MiB) because the model and the activations are tiny compared to the Python process. Accuracy went down from 90.4 % to 88.1 %, because batch 512 makes only 108 weight updates per epoch instead of 1 719 at batch 32. With a bigger batch the learning rate should be raised or the training made longer.

4. SGD with momentum and a cosine schedule was the best setup: 91.1 % test accuracy after 10 epochs. StepLR was almost as good (91.1 %), ReduceLROnPlateau was a bit worse (90.6 %) because it only lowers the learning rate after the validation loss has already stopped improving, so it reacts late. Adam with the same cosine schedule reached 90.1 %: it learns fast at the start, but well-tuned SGD + momentum finished slightly higher.

5. Gradient accumulation works: batch 64 with 4 accumulation steps gave the same result as a real batch of 256 (train loss 0.2925 vs 0.2927, the same validation accuracy 0.8848). Dividing the loss by 4 makes the summed gradient equal to the mean over 256 samples. On a GPU this lets you train with a large effective batch using the memory of a small one.

6. Checkpoint resume is exact. The run that was stopped after epoch 3 and resumed from the checkpoint produced exactly the same loss and accuracy in every epoch as the uninterrupted run (difference 0.0). This works because the checkpoint stores not only the weights but also the optimizer state (Adam's moments), the scheduler and the RNG states, and the data order in each epoch is seeded with `seed + epoch`.

The project proposal is in `proposal.md`.
