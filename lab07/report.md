# Lab 7: Compression: pruning and distillation

## 1. Goal

Compress an oversized CNN in two ways, by pruning weights (unstructured global, unstructured layer-wise and structured filter pruning) and by distilling it into a 10× smaller student, and check which of these give real gains in size, latency, compute and energy and which only look good on paper.

## 2. Method

**Data.** Fashion-MNIST, 55k train / 5k val / 10k test (seed 42). The whole dataset is loaded once as tensors, so data loading is not the bottleneck like in Lab 6.

**Models.**
- Baseline / teacher: conv(1→32) → pool → conv(32→64) → pool → FC(3136→300) → FC(300→10), **962 926 params**. Adam lr 1e-3, 5 epochs.
- Student: same shape with conv 16/32 and FC 60, **99 550 params**.

**Unstructured magnitude pruning** (`torch.nn.utils.prune`, L1 = absolute value) of all conv and linear weights at sparsity 0, 25, 50, 75, 90, 95 %:
- *global*: one threshold for all layers, so layers with many small weights lose more;
- *layer-wise*: the same fraction removed in every layer.

The mask stays fixed while fine-tuning 3 epochs (Adam lr 5e-4), then it is made permanent.

**Structured pruning:** remove 10, 25 and 50 % of the filters in both conv layers, ranked by L2 norm, and the matching input channels of the next layer. The network is rebuilt smaller (not just masked), then fine-tuned 3 epochs.

**Measurements.** Test accuracy, parameters and non-zero parameters, file size (dense `.pt`, gzip of it, raw dense float32 and raw CSR = 4 B value + 8 B index per non-zero), FLOPs (2 × MACs of conv/linear) and effective FLOPs (scaled by weight density), latency (median of 200 runs at batch 1 and 30 runs at batch 128, after warm-up). For the biggest layer (FC 3136→300) dense `F.linear` vs sparse COO/CSR matmul at each sparsity. Energy per 1000 test images: CodeCarbon if it works, and always time × 15 W as an estimate.

**Distillation.** Teacher = baseline (logits computed once). Loss = α·CE(student, labels) + (1 − α)·T²·KL(softmax(teacher/T) ‖ softmax(student/T)), T = 4, α = 0.5, using `F.kl_div(log_softmax(s/T), softmax(t/T))`. The same student is also trained with plain CE. Both start from the same initial weights, 5 epochs.

## 3. Results

### Baseline
Test accuracy **0.9170**, 962 926 params, 3 764 KB on disk, 9.57 MFLOPs, latency 0.363 ms (batch 1) / 19.9 ms (batch 128). CPU, torch 2.3.1, 6 threads.

Note: every pruned model gets 3 extra fine-tune epochs, which by itself raises accuracy (0 % sparsity + 3 epochs = 0.9233). So the fair reference for pruned models is **0.9233**, not 0.9170.

### Accuracy vs sparsity (`results/pruning_unstructured.csv`, `results/pruning_structured.csv`)

| Sparsity | Global, before FT | Global, after FT | Layer-wise, before FT | Layer-wise, after FT |
|---|---|---|---|---|
| 0 % | 0.9170 | 0.9233 | 0.9170 | 0.9233 |
| 25 % | 0.9166 | 0.9240 | 0.9117 | 0.9238 |
| 50 % | 0.9170 | 0.9257 | 0.8575 | 0.9242 |
| 75 % | 0.9140 | 0.9259 | 0.3358 | 0.9187 |
| 90 % | 0.8833 | **0.9235** | 0.2209 | 0.8840 |
| 95 % | 0.7531 | **0.9183** | 0.2292 | 0.8429 |

Per-layer sparsity at global 90 %: conv1 9.7 %, conv2 60 %, fc1 90.7 %, fc2 67 %. The global threshold takes most weights from the big FC layer and protects the small first conv layer.

| Filters removed | Channels | Params removed | Acc before FT | Acc after FT | Latency b128 (ms) |
|---|---|---|---|---|---|
| 10 % | 29/58 | 9.5 % | 0.9139 | 0.9235 | 18.5 |
| 25 % | 24/48 | 25.3 % | 0.8854 | 0.9241 | 15.7 |
| 50 % | 16/32 | 50.3 % | 0.8125 | 0.9200 | **8.9** |

![sparsity](results/sparsity.png)

### Size and latency

| Model | Sparsity | .pt (KB) | gzip (KB) | raw dense (KB) | raw CSR (KB) | Latency b1 (ms) | Latency b128 (ms) |
|---|---|---|---|---|---|---|---|
| baseline | 0 | 3 764 | 3 495 | 3 761 | 11 284 | 0.363 | 19.9 |
| global 50 % | 0.50 | 3 764 | 2 088 | 3 761 | 5 645 | 0.364 | 20.0 |
| global 90 % | 0.90 | 3 764 | 647 | 3 761 | 1 133 | 0.378 | 20.3 |
| global 95 % | 0.95 | 3 764 | 441 | 3 761 | 569 | 0.381 | 21.0 |
| structured 50 % | 0 | 1 872 | 1 741 | 1 869 | 5 608 | **0.244** | **8.9** |

All pruned models keep the same latency as the baseline (19.8–21.0 ms at batch 128, also for layer-wise), only structured pruning gets faster.

**FC 3136→300 layer, dense vs sparse kernel** (`results/sparse_kernel.csv`, batch 128):

| Sparsity | Dense (ms) | Sparse COO (ms) | Sparse CSR (ms) |
|---|---|---|---|
| 0 % | 0.97 | 118.7 | 3.91 |
| 50 % | 0.89 | 61.0 | 1.86 |
| 90 % | 0.82 | 12.3 | 0.32 |
| 95 % | 0.87 | 6.8 | 0.19 |

At batch 1 the dense layer takes 0.03–0.05 ms and sparse CSR is slower or equal at every sparsity (0.46 ms at 0 %, 0.046 ms at 95 %). COO is always much slower.

### Distillation (`results/distillation.csv`)

| Model | Params | Size (KB) | MFLOPs | Latency b1 (ms) | Latency b128 (ms) | Test acc |
|---|---|---|---|---|---|---|
| Teacher | 962 926 | 3 764 | 9.57 | 0.363 | 19.9 | **0.9170** |
| Student, plain CE | 99 550 | 392 | 2.22 | 0.210 | 8.9 | 0.8945 |
| Student, distilled | 99 550 | 392 | 2.22 | 0.232 | 8.9 | 0.8955 |

### Efficiency pillars (Ch. 9) (`results/pillars.csv`)

| Pillar | Metric | Baseline | Global 90 % | Structured 50 % | Student plain | Student KD |
|---|---|---|---|---|---|---|
| Data | training epochs | 5 | 5 + 3 | 5 + 3 | 5 | 5 + teacher |
| Model | params (non-zero) | 962 926 | 962 926 (96 658) | 478 510 | 99 550 | 99 550 |
| Model | size, gzip KB | 3 495 | 647 | 1 741 | 363 | 363 |
| Compute | MFLOPs (effective) | 9.57 | 9.57 (3.47) | 2.98 | 2.22 | 2.22 |
| Compute | latency b128, ms | 19.9 | 20.3 | 8.9 | 8.9 | 8.9 |
| Energy | J per 1000 images (time × 15 W) | 2.51 | 2.59 | 1.19 | 1.13 | 1.13 |
| — | test accuracy | 0.9170 | 0.9235 | 0.9200 | 0.8945 | 0.8955 |

CodeCarbon also ran, but on Windows it has no real power sensor and only estimates from CPU load over a few seconds, so its values (4.95–9.47 J) were noisy and even ranked structured 50 % above the baseline. I use the time × 15 W estimate, which follows the measured latency.

## 4. Conclusions

1. The baseline was very over-parameterized. With global pruning I removed 90 % of the weights and after 3 epochs of fine-tuning the accuracy was 92.35 %, the same as the unpruned model with the same extra training (92.33 %). Even at 95 % it lost only 0.5 %. Global pruning worked much better than layer-wise: at 90 % layer-wise dropped to 88.4 %. The global threshold took most weights from the big FC layer (90.7 % pruned) and almost nothing from the first conv layer (9.7 %), while layer-wise also removed 90 % of conv1, which has only 288 weights and all of them matter. Fine-tuning is essential: right after pruning, layer-wise 75 % had only 33.6 % accuracy and recovered to 91.9 % after fine-tuning.

2. Unstructured pruning makes the file smaller but not the model faster. All pruned models still ran in 19.8–21 ms at batch 128, the same as the baseline, because the zeros are still stored in the dense weight matrices and the CPU still multiplies them. Dense matrix multiplication is highly optimized (contiguous memory, SIMD, cache blocking) and does not check for zeros. Sparse formats need an index for every non-zero (8 bytes for a 4-byte value), so CSR storage only beats dense above about 67 % sparsity (at 90 %: 1 133 KB vs 3 761 KB), and gzip gives a similar saving because long runs of zeros compress well. In the kernel test for the biggest layer, CSR was faster than dense only at batch 128 and 75 %+ sparsity (0.19 ms vs 0.87 ms at 95 %), and at batch 1 it was never faster. COO was always 7–120 times slower. So a real speedup from unstructured sparsity needs very high sparsity and a special sparse kernel, which normal PyTorch models do not use.

3. Structured pruning gives a real speedup. Removing half of the conv filters rebuilt the network with 16/32 channels: half the parameters, 3.2× fewer FLOPs, latency 8.9 ms instead of 19.9 ms at batch 128 (2.2× faster), and accuracy 92.0 %. This works because the matrices really become smaller and the dense kernels just do less work. The downside is that whole features are removed, so before fine-tuning the accuracy dropped more (81 % at 50 %).

4. Distillation helped only a little here. The distilled student reached 89.55 % vs 89.45 % without the teacher, +0.1 %, which is about the size of random variation, so I cannot claim a clear gain on this easy dataset with 5 epochs. Both students are 10× smaller (99 550 params, 392 KB) and 2.2× faster than the teacher, but they lose about 2 % accuracy. Structured pruning at 50 % gave the same speed with much better accuracy (92.0 %), so for this model it was the best trade-off.

5. By the Ch. 9 pillars: pruning costs extra **data/training** (3 more epochs), the distilled student needs a trained teacher, and plain students are cheapest to train. For the **model** pillar global 90 % pruning is best in storage (647 KB gzip), and students are smallest in memory (392 KB). For **compute** and **energy**, only the models with really smaller matrices (structured 50 %, students) are better: about 2.2× less latency and energy per image. Unstructured pruning saves storage, but not compute or energy on a normal CPU.
