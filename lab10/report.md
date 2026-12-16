# Lab 10: Deployment and MLOps

## How to run (from repo root)

```
python lab10/export_artifacts.py                 # once: model.onnx, test_1000.npz, reference.npz
pytest lab10/tests -v                            # unit + API + regression + monitoring tests
uvicorn lab10.app.main:app --port 8000           # service; docs at http://127.0.0.1:8000/docs
python lab10/loadtest/run_loadtest.py            # Locust at 1/10/50/100 users
python -m lab10.monitoring.simulate_drift        # drift demo -> lab10/logs/
```

## 1. Model artifact and schema

- **Artifact:** `lab10/artifacts/model.onnx`, the Lab 7/8 baseline CNN (962 926 params) exported to ONNX (opset 17). Test accuracy 0.917 (full 10k), 0.911 on the fixed 1000-image subset, max difference from PyTorch 9.5e-6 (`artifacts/model_card.json`). ONNX Runtime was chosen because in Lab 9 it was 4.6× faster than PyTorch at batch 1 with the same outputs, and serving then needs no PyTorch.
- **Input schema:** JSON `{"image": [...]}`, a 28 × 28 (or 1 × 28 × 28) grayscale float32 image, normalized as (pixel/255 − 0.2860) / 0.3530, so every value must be in [−0.8102, 2.0227].
- **Output schema:** `predicted_class` (0–9), `label`, `confidence`, `probabilities` (10 softmax values summing to 1), `latency_ms`.

## 2. Service

FastAPI app (`lab10/app/main.py`): the ONNX session is created once in the startup `lifespan` and reused for every request. `GET /health` returns status, model name and input shape. `POST /predict` validates and predicts. Every invalid input returns **400** with a clear message: wrong shape, values outside the normalized range (e.g. raw 0–255 pixels), NaN/inf, non-numeric values, or a missing/malformed body (FastAPI’s default 422 is turned into 400).

## 3. Tests (`lab10/tests`, 22 passed)

- **Unit (preprocessing):** normalization values and shape, uint8 vs float input, H×W and C×H×W accepted, wrong shapes, unnormalized values, NaN and text rejected, deterministic hash.
- **API (TestClient):** `/health`, valid prediction (10 probabilities summing to 1), four kinds of bad input → 400, every request is logged.
- **Regression:** accuracy on the fixed 1000 test images ≥ **0.897** (= Lab 8 accuracy 0.917 − 0.02). Measured: 0.911, passes with a 0.014 margin.
- **Monitoring:** no alert on the same distribution, alert on a shifted one, PSI of identical data = 0, retraining policy cases.

## 4. Load test (`results/loadtest.csv`, `results/loadtest.png`)

Locust, closed loop (no wait time), 30 s per level, one uvicorn worker, real test images.

| Users | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) | Server-side p50 (ms) | Failures |
|---|---|---|---|---|---|---|
| 1 | 339.2 | 3 | 4 | 5 | 0.34 | 0 |
| 10 | 616.2 | 15 | 20 | 22 | 0.56 | 0 |
| 50 | 590.2 | 83 | 97 | 110 | 0.57 | 0 |
| 100 | 584.7 | 170 | 190 | 200 | 0.54 | 0 |

Offline (Lab 9, same model, ONNX Runtime, batch 1): p50 0.115 ms, PyTorch 0.50 ms.

**Conclusions.** No request failed at any level. Throughput stops growing already at 10 users (~600 req/s) and even drops a bit after that, so the service is saturated: one uvicorn worker plus Python/JSON overhead is the limit, not the model. After saturation the extra users just wait in the queue, which is why p50 grows almost linearly with users (15 → 83 → 170 ms) while throughput stays flat. The server-side time (validation + inference + logging) stays around 0.5 ms at every level, and that is close to the Lab 9 offline number. So the model itself is not the bottleneck: at 1 user the client sees 3 ms, about 25× the pure ONNX inference time, and the difference is HTTP, JSON parsing of 784 numbers and the event loop. To serve more users I would add more uvicorn workers or batch requests, not make the model faster.

## 5. CI (GitHub Actions, `.github/workflows/ci.yml`)

On every push: checkout → Python 3.11 → `pip install -r lab10/requirements-ci.txt` → `pytest lab10/tests -v`.

- Passing run: ___ (screenshot)
- Deliberately failing run: ___ (regression threshold raised to 0.99 in `lab10/config.json`, so the regression test fails; reverted in the next commit)

## 6. Monitoring

- **Request log** `lab10/logs/requests.jsonl`: time, input hash, prediction, confidence, latency, plus the input’s mean intensity used for drift.
- **Drift check** `lab10/monitoring/drift.py`: the last 200 requests vs the training reference (55 000 training images), feature = mean normalized intensity per image, two-sample **KS test** and **PSI** (10 bins at reference quantiles). Alert if KS p < 0.01 or PSI > 0.2, written to `lab10/logs/alerts.jsonl`.
- **Demonstration** (`results/drift_demo.json`, `logs/alerts.jsonl`):

| Traffic | KS p | PSI | Alert |
|---|---|---|---|
| 200 real test images | 0.185 | 0.093 | no |
| 200 shifted images (brighter, x·0.7 + 0.3) | 3.0e-92 | 8.01 | **DRIFT_ALERT** |

On normal traffic both checks stay quiet (p well above 0.01, PSI below 0.2). After the shift the mean input moved from 0.00 to 0.61 and both checks fire at once; the alert line is in `logs/alerts.jsonl`. Note that the model still returns confident predictions on the shifted images, so without drift monitoring nobody would notice the problem from the outputs alone. The policy example (alerts on days 2, 3, 4) gives `retrain = true, drift alert on 3 consecutive days`.

- **Retraining policy** (`monitoring/policy.py`): retrain when a drift alert is raised on **3 consecutive days**, or when accuracy on freshly labelled data drops by **more than 5 percentage points** below the deployed 0.917 (i.e. below 0.867). One day of drift alone does not trigger retraining, because a single bad batch or a temporary camera problem should not cause an expensive retrain.

## 7. Hidden technical debt

1. **Preprocessing duplicated between training and serving (training/serving skew).** The normalization mean 0.2860 / std 0.3530 lives in the Lab 7 training code and again, hard-coded, in `lab10/config.json`, and the client must apply it before calling the API. If someone retrains with a different normalization and forgets to update the config, the service keeps running and returns wrong answers with no error. A fix is to save the preprocessing parameters inside the model artifact (or model card) at export time and have the service read them from there.
2. **Pipeline glue and hidden dependencies.** `export_artifacts.py` imports the model class and data loader from `lab07`, so the serving artifact depends on old lab code; changing Lab 7 can silently break the export. The thresholds (0.897 regression, p < 0.01, PSI > 0.2, 3 days) are also magic numbers that nobody owns. On top of that, drift is watched on a single feature (mean intensity), so a change that keeps the mean (e.g. rotated or blurred images) would not be detected. These are the "glue code / pipeline jungle" and "undeclared consumers / configuration debt" problems from the hidden technical debt paper.

## 8. Project milestone: deployed prototype

`project/src/export_onnx.py` exports the CIFAR-10 baseline to ONNX and writes `project/serve_config.json`; the same service then serves it unchanged (`MODEL_CONFIG=project/serve_config.json`). The same `/health` and `/predict` endpoints, validation (now 3×32×32) and request logging work for the project model without any code change.
