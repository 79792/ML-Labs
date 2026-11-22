# Individual project proposal

**Student:** Arsenii Kravets **Student ID:** 79792

## Problem
Classify small colour photos into 10 everyday object classes (airplane, car, bird, cat, deer, dog, frog, horse, ship, truck) directly on a phone or a small edge device, without sending images to a server. Running on the device keeps photos private and works without internet, but the device has little memory and a weak CPU, so the model has to be small and fast.

## Dataset
**CIFAR-10** (Krizhevsky, 2009): 60 000 colour images, 32×32 pixels, 10 balanced classes; 50 000 train and 10 000 test. Loaded with `torchvision.datasets.CIFAR10`. I will split 5 000 images from train for validation (seed 42), so the test set is used only once at the end.

## Success metric
- **Top-1 test accuracy ≥ 85%** for the final compressed model.
- Accuracy drop after compression **≤ 2 percentage points** compared to the uncompressed model.
- Both deployment constraints below must be met at the same time.

## Deployment constraints
- **Latency ≤ 50 ms** per image (batch 1) on a laptop CPU, single thread, measured as the median of 100 runs after warm-up.
- **Model size ≤ 5 MB** on disk (saved file).

## Baseline and planned optimization
1. **Teacher:** ResNet-18 adapted for 32×32 input (~11M parameters, ~45 MB in float32, ~93–95% accuracy). Too large for the size limit.
2. **Student:** small CNN (around 0.5–1M parameters, a few MB in float32).
3. **Knowledge distillation:** train the student on the teacher's soft outputs together with the true labels, to get back most of the accuracy lost by making the model smaller.
4. **Post-training int8 quantization** of the student (PyTorch static quantization), which cuts the size about 4× and usually speeds up CPU inference.

The main planned optimization is **distillation**; quantization is the second step that guarantees the 5 MB limit.

## Evaluation plan
For teacher, student, distilled student and quantized distilled student I will report accuracy, size (MB), parameters, latency at batch 1, and plot accuracy vs size and accuracy vs latency. The training pipeline will reuse Lab 6: YAML config, seed, checkpoints and MLflow logging.

## Risks
If the student does not reach 85%, I will make it a bit wider, since even after quantization there is room under 5 MB. If int8 quantization drops accuracy by more than 2 points, I will try quantization-aware training.
