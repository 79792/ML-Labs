# Lab 8: Quantization and export

## 1. Goal

Quantize weights by hand to see where the error comes from, apply dynamic and static post-training quantization, export the model to ONNX and check it gives the same outputs, and pick a deployment variant for Cloud, Edge, Mobile and TinyML from accuracy, latency and size.

## 2. Method

**Models** (from Lab 7, same code): baseline CNN (962 926 params), pruned = global magnitude 90 % + 3 epochs fine-tune, distilled student (99 550 params, T = 4, α = 0.5). Fashion-MNIST test set (10k).

**Manual quantization.** Symmetric, zero-point 0: scale = max|W| / q_max with q_max = 127 / 7 / 1 for 8 / 4 / 2 bits, q = clamp(round(W / scale), −q_max, q_max), Ŵ = q · scale. Per-tensor uses one scale for the whole tensor, per-channel one scale per output row. Done for fc1 (300 × 3136) and conv2 (64 × 32 × 3 × 3). Metrics: MSE, max error, relative error, and the test accuracy when that one layer is replaced by its quantized version.

**Dynamic PTQ.** `quantize_dynamic` on `nn.Linear` (int8 weights, activations quantized on the fly). Conv layers stay float32, because PyTorch has no dynamic conv kernel.

**Static PTQ.** FX graph mode (`prepare_fx` → calibration → `convert_fx`) with the default qconfig for the backend. Conv + ReLU are fused, weights and activations are int8. Calibration: 500 random training images. To show why the calibration set matters, the same model is also calibrated on 500 images of one class and on 500 random-noise images.

**Backend:** fbgemm (CPU: Intel64 Family 6 Model 141, Intel x86; supported engines: none, onednn, x86, fbgemm). torch 2.3.1, ONNX Runtime 1.18.0.

**ONNX.** `torch.onnx.export`, opset 17, dynamic batch axis. ONNX Runtime CPU. Max absolute difference vs PyTorch on 1 000 test images, threshold 1e−4. Latency median of 200 runs (batch 1) and 30 runs (batch 128).

## 3. Results

### Manual quantization (`results/manual_quant.csv`)

Float test accuracy: **0.9170**. Only one layer is quantized at a time, the rest stays float.

| Layer | Bits | Scaling | MSE | Rel. error | Test acc |
|---|---|---|---|---|---|
| fc1 | 8 | per-tensor | 8.81e−7 | 2.91 % | 0.9168 |
| fc1 | 8 | per-channel | 1.64e−7 | 1.26 % | 0.9170 |
| fc1 | 4 | per-tensor | 2.32e−4 | 47.2 % | 0.9168 |
| fc1 | 4 | per-channel | 5.41e−5 | 22.8 % | 0.9169 |
| fc1 | 2 | per-tensor | 1.03e−3 | 99.7 % | **0.2623** |
| fc1 | 2 | per-channel | 8.88e−4 | 92.5 % | 0.8291 |
| conv2 | 8 | per-tensor | 9.59e−7 | 1.45 % | 0.9171 |
| conv2 | 8 | per-channel | 3.08e−7 | 0.82 % | 0.9169 |
| conv2 | 4 | per-tensor | 3.14e−4 | 26.2 % | 0.9163 |
| conv2 | 4 | per-channel | 1.02e−4 | 15.0 % | 0.9155 |
| conv2 | 2 | per-tensor | 4.35e−3 | 97.6 % | **0.5133** |
| conv2 | 2 | per-channel | 3.25e−3 | 84.4 % | 0.8109 |

![manual](results/manual_quant.png)

### Calibration set (`results/calibration.csv`)

| Calibration data | Test acc |
|---|---|
| 500 random train images | 0.9172 |
| 500 images of one class (Trouser) | 0.9173 |
| 500 random-noise images | 0.9170 |

### ONNX (`results/onnx.csv`)

| Model | Max abs diff | < 1e−4 | Same prediction | PyTorch b1 / b128 (ms) | ORT b1 / b128 (ms) |
|---|---|---|---|---|---|
| baseline | 9.5e−6 | ✓ | 100 % | 0.313 / 20.4 | **0.093 / 6.13** |
| distilled | 5.7e−6 | ✓ | 100 % | 0.190 / 9.27 | **0.052 / 1.16** |

### All variants (`results/variants.csv`)

| Variant | Test acc | Size (KB) | gzip (KB) | Latency b1 (ms) | Latency b128 (ms) |
|---|---|---|---|---|---|
| baseline | 0.9170 | 3 764 | 3 495 | 0.377 | 20.6 |
| pruned | **0.9235** | 3 764 | 647 | 0.325 | 20.7 |
| distilled | 0.8955 | 392 | 363 | **0.191** | 7.4 |
| dynamic quant | 0.9166 | 1 000 | 710 | 0.427 | 17.4 |
| static quant | 0.9172 | 956 | 854 | 0.436 | 5.0 |
| pruned + quant | 0.9222 | 956 | 174 | 0.419 | 5.0 |
| distilled + quant | 0.8934 | **107** | **94** | 0.386 | **3.6** |

![variants](results/variants.png)

### Deployment choice

| Target | Variant | Why |
|---|---|---|
| Cloud | pruned + static quant (or the float model in ONNX Runtime) | Highest accuracy that is also cheap: 92.2 %, 4× higher throughput than float at batch 128. On a server requests are batched, so throughput matters more than batch-1 latency. |
| Edge | pruned + static quant | 92.2 % at 5 ms per 128 images and under 1 MB (174 KB compressed). Fits easily on a Raspberry Pi-class device and keeps almost all the accuracy. |
| Mobile | pruned + static quant (qnnpack on ARM); distilled + quant if app size or battery is critical | A phone has enough memory for 1 MB, so I keep the 3 % better accuracy. The distilled int8 model is 9× smaller and fastest if the budget is tight. |
| TinyML | distilled + static quant | The only variant around 100 KB (94 KB compressed), which fits the flash of a microcontroller with 256 KB. Its largest activation map is 16 × 28 × 28 int8 ≈ 12.5 KB. It would still need to be converted to a microcontroller runtime (e.g. TFLite Micro), because PyTorch does not run there. |

## 4. Conclusions

1. 8-bit quantization is almost free, 2-bit is not. At 8 bits the relative weight error was about 1–3 % and the accuracy did not change at all (0.917). At 4 bits the error was 15–47 % but the accuracy still stayed at 91.6 %, because the network tolerates noise in one layer. At 2 bits there are only three levels (−1, 0, +1): with one scale for the whole tensor 99.97 % of the fc1 weights became 0 and the accuracy fell to 26 %. Per-channel scaling was always better, with 3–5× lower MSE at 8 and 4 bits, and at 2 bits it saved the model (83 % instead of 26 %, 81 % instead of 51 %). With one scale, the largest weight in the whole tensor decides the step size, so rows with small weights get rounded to zero. A separate scale per output channel gives each row its own range.

2. Static quantization gave a real speedup, dynamic did not. Both cut the size about 4× (3 764 → 956–1 000 KB) with no accuracy loss (91.7 %). Dynamic quantization only converts the Linear layers and quantizes activations on the fly, so the convs stay float32 and it was only 1.2× faster at batch 128. Static quantization runs conv and linear layers in int8 with fused conv+ReLU and was 4.1× faster (20.6 → 5.0 ms). At batch 1 all quantized models were slightly slower (0.42–0.44 ms vs 0.38 ms), because converting the input to int8 and the output back to float costs time that a tiny batch cannot hide.

3. Calibration should use real data, but in my test it made no difference. Calibration records the range of the activations in every layer, and that range sets the int8 step. If the calibration images are not like the real inputs, the ranges are wrong: values outside the range get clipped, or a too-wide range wastes levels and rounds small values together, and accuracy drops. In my experiment, calibrating on one class (Trouser) or even on random noise still gave 91.7 %, the same as random training images. This model is small, every input is normalized the same way, and 8 bits give 256 levels, so even a somewhat wrong range still leaves enough resolution. With bigger models, unusual inputs or 4-bit quantization the calibration set matters much more, so it should still be a random sample that covers all classes and real conditions.

4. ONNX export is exact and ONNX Runtime is faster. The maximum difference from PyTorch was 9.5e−6 (baseline) and 5.7e−6 (student), below the 1e−4 limit, and all 1 000 predictions were the same. ONNX Runtime was 3.4× faster at batch 1 and 3.3× at batch 128 for the baseline, and 8× faster at batch 128 for the student, because it optimizes and fuses the whole graph and has less Python overhead than eager PyTorch.

5. Combining compression with quantization gives the best variants. Pruned + static quant kept 92.2 % accuracy at 5 ms per 128 images and 174 KB compressed, 20× smaller than the original compressed file. The int8 model also stores the zeros, so pruning only helps after compression, not in memory. Distilled + quant is the smallest and fastest (107 KB, 3.6 ms) but 2.4 % less accurate. Quantization cuts size and latency the most, pruning helps compressed size, and distillation is the only way to get small enough for TinyML.

## 5. Project milestone

Committed in `project/`: data pipeline (`src/data.py`), trained baseline (`results/baseline.pt`), `results/metrics.json` and `results/data_report.json`.

**Data pipeline** (same rules as Lab 4): CIFAR-10, 50 000 train / 10 000 test images, perfectly balanced (5 000 and 1 000 per class), no exact duplicates. Split 45 000 / 5 000 stratified before any statistics; per-channel mean (0.491, 0.482, 0.446) and std (0.247, 0.243, 0.262) computed on the train split only. Raw SHA256 `6b3883dc…`, processed SHA256 `c9f95058…`.

**Baseline** (SmallCNN: 4 conv + 2 FC, 591 274 params, Adam, horizontal flip, 8 epochs, seed 42):

| Metric | Baseline | Target | Met |
|---|---|---|---|
| Test accuracy | 0.7782 (val 0.7826) | ≥ 0.85 | ✗ |
| Latency, batch 1, 1 thread | 1.39 ms | ≤ 50 ms | ✓ |
| Size | 2.26 MB | ≤ 5 MB | ✓ |

The baseline already fits both deployment limits with a lot of room, so the gap is accuracy (−7.2 points). Validation accuracy was still rising at epoch 8 (0.772 → 0.780 → 0.783), so longer training and stronger augmentation come first; then the planned ResNet-18 teacher and distillation should close the rest, and int8 quantization keeps the student far under 5 MB.
