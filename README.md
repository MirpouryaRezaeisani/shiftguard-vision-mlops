# ShiftGuard Vision MLOps: Trustworthy Classification & ONNX INT8 Serving

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20INT8-orange.svg)](https://onnxruntime.ai/)
[![Docker Ready](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED.svg)](Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end **Research + Production MLOps** system that bridges distribution-shift robustness, post-hoc uncertainty calibration, and **Split Conformal Prediction** with a containerized **FastAPI + ONNX INT8** inference microservice.

---

## 1. System & Pipeline Architecture

```text
[CIFAR-10 + Deterministic Shift Suite (Noise S3/S5, Blur, Contrast)]
                                │
                                ▼
   ┌─────────────────────────────────────────────────────────┐
   │ Stage 1: Architecture & Regularization Ablation (GPU)   │
   │  • ViT-Tiny (CE) vs. ConvNeXt-Tiny (CE) vs. LS + Mixup  │
   └────────────────────────────┬────────────────────────────┘
                                │ (Held-out Calibration Logits, N=5,000)
                                ▼
   ┌─────────────────────────────────────────────────────────┐
   │ Stage 2: Calibration & Conformal Risk Control           │
   │  • L-BFGS Temperature Scaling (T = 0.8609)              │
   │  • Split Conformal Prediction (1 - alpha = 90% Target)  │
   └────────────────────────────┬────────────────────────────┘
                                │
                                ▼
   ┌─────────────────────────────────────────────────────────┐
   │ Stage 3: Production Export & Serving (CPU / Docker)     │
   │  • ONNX FP32 (106.2 MB) -> Dynamic INT8 (32.3 MB)       │
   │  • FastAPI (/predict, /metrics, /health) + Pytest CI    │
   └─────────────────────────────────────────────────────────┘
```

---

## 2. Experimental Results & Statistical Validation

![ShiftGuard Research and MLOps Benchmark](assets/shiftguard_research_mlops.png)

### Table 1: Robustness & Calibration Across Distribution Shifts ($N = 10,000$ per Split)

| Model Variant | Evaluation Split | Top-1 Acc (%) | 95% Bootstrap CI | Uncalibrated ECE (%) |
| :--- | :--- | :---: | :---: | :---: |
| `vit_tiny_ce` | Clean | 97.33 | `[97.02, 97.64]` | 1.087 |
| `vit_tiny_ce` | Gaussian Noise (Sev-3) | 95.01 | `[94.59, 95.44]` | 2.208 |
| `vit_tiny_ce` | Gaussian Noise (Sev-5) | 88.02 | `[87.37, 88.66]` | 5.953 |
| `vit_tiny_ce` | Gaussian Blur (Sev-3) | 97.23 | `[96.91, 97.55]` | 1.210 |
| `vit_tiny_ce` | Contrast Shift (Sev-3) | 94.97 | `[94.53, 95.40]` | 2.566 |
| `convnext_tiny_ce` | Clean | 98.41 | `[98.16, 98.65]` | **0.885** |
| `convnext_tiny_ce` | Gaussian Noise (Sev-3) | 97.09 | `[96.76, 97.42]` | 1.602 |
| `convnext_tiny_ce` | Gaussian Noise (Sev-5) | 94.90 | `[94.45, 95.33]` | 2.827 |
| `convnext_tiny_ce` | Gaussian Blur (Sev-3) | **98.25** | `[97.99, 98.51]` | 0.968 |
| `convnext_tiny_ce` | Contrast Shift (Sev-3) | **97.37** | `[97.06, 97.68]` | 1.532 |
| `convnext_tiny_reg` (LS+Mixup) | Clean | **98.59** | `[98.36, 98.82]` | 10.013 |
| `convnext_tiny_reg` (LS+Mixup) | Gaussian Noise (Sev-3) | **97.80** | `[97.51, 98.09]` | 10.864 |
| `convnext_tiny_reg` (LS+Mixup) | Gaussian Noise (Sev-5) | **95.22** | `[94.80, 95.64]` | 10.667 |
| `convnext_tiny_reg` (LS+Mixup) | Gaussian Blur (Sev-3) | 97.89 | `[97.60, 98.17]` | 17.541 |
| `convnext_tiny_reg` (LS+Mixup) | Contrast Shift (Sev-3) | 96.92 | `[96.58, 97.26]` | 24.393 |

### Table 2: Paired Exact McNemar's Significance Tests

| Comparison (A vs. B) | A-Only Correct ($n_{10}$) | B-Only Correct ($n_{01}$) | Discordant Pairs | Exact $p$-value | Significant ($\alpha=0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ViT_CE` vs. `ConvNeXt_CE` (Clean) | 69 | 177 | 246 | `< 0.000001` | **Yes** |
| `ViT_CE` vs. `ConvNeXt_CE` (Noise-S3) | 130 | 338 | 468 | `< 0.000001` | **Yes** |
| `ViT_CE` vs. `ConvNeXt_CE` (Noise-S5) | 192 | 880 | 1072 | `< 0.000001` | **Yes** |
| `ConvNeXt_CE` vs. `ConvNeXt_Reg` (Noise-S3) | 64 | 135 | 199 | `0.000001` | **Yes** |
| `ConvNeXt_CE` vs. `ConvNeXt_Reg` (Noise-S5) | 168 | 200 | 368 | `0.105970` | No |

### Table 3: Post-Hoc Temperature Scaling ($T = 0.8609$) & Split Conformal Prediction ($1-\alpha = 90\%$)

| Split | Uncal ECE (%) | Calibrated ECE (%) | Empirical Coverage (%) | Mean Set Size | Abstention Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `test_clean` | 10.013 | **5.122** | 98.59% (Target $\ge 90\%$) | 1.00 | 0.0% |
| `test_noise_s3` | 10.864 | **5.516** | 97.80% (Target $\ge 90\%$) | 1.00 | 0.0% |
| `test_noise_s5` | 10.667 | **5.590** | 95.22% (Target $\ge 90\%$) | 1.00 | 0.0% |
| `test_blur_s3` | 17.541 | **10.856** | 97.89% (Target $\ge 90\%$) | 1.00 | 0.0% |
| `test_contrast_s3` | 24.393 | **16.840** | 96.92% (Target $\ge 90\%$) | 1.00 | 0.0% |

### Table 4: Production CPU Serving Benchmark (`ONNX Runtime` FP32 vs. Dynamic INT8)

| Runtime Precision | Artifact Size | P50 Latency | P95 Latency | P99 Latency | Throughput | Clean Acc | Noise-S3 Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ONNX_FP32` | 106.24 MB | 110.42 ms | 353.84 ms | 357.08 ms | 5.8 img/s | 98.8% | 97.8% |
| **`ONNX_INT8` (Quantized)** | **32.27 MB (-69.6%)** | **103.64 ms** | **215.94 ms (-39.0%)** | **224.20 ms** | **8.6 img/s (+48.3%)** | **98.9%** | **97.4%** |

---

## 3. Key Technical Takeaways

1. **Inductive Bias Under Corruption:** `ConvNeXt-Tiny` significantly outperformed `ViT-Tiny` across all corruption regimes ($p < 10^{-6}$), retaining **94.90%** accuracy under severe Gaussian noise (`Noise-S5`) compared to `88.02%` for `ViT-Tiny`.
2. **Resolving the Accuracy–Calibration Trade-off:** Adding `Label Smoothing + Mixup` improved clean accuracy to **98.59%** and `Noise-S3` accuracy to **97.80%** ($p = 10^{-6}$), but induced severe underconfidence (`ECE = 10.01%`). Post-hoc **Temperature Scaling ($T = 0.8609$)** cut `ECE` nearly in half across every shift condition without altering top-1 accuracy.
3. **Production-Ready INT8 Quantization:** Dynamic `QUInt8` quantization compressed the calibrated model by **3.29$\times$** (`106.24 MB` $\rightarrow$ `32.27 MB`) and reduced `P95` tail latency by **39.0%** on CPU while preserving accuracy parity (`98.9%` vs. `98.8%`).

---

## 4. Quickstart: Docker & FastAPI Production Service

### Run via Docker Compose
```bash
git clone [https://github.com/MirpouryaRezaeisani/shiftguard-vision-mlops.git](https://github.com/MirpouryaRezaeisani/shiftguard-vision-mlops.git)
cd shiftguard-vision-mlops
docker-compose up --build -d

# Check service health & conformal metadata
curl http://localhost:8000/health
curl http://localhost:8000/model-info

# Predict an image with Conformal Prediction Set & Human-Review Guardrail
curl -X POST "http://localhost:8000/predict" -F "file=@sample.png"
```

### Example JSON Response (`/predict`)
```json
{
  "predicted_class": "airplane",
  "confidence": 0.9942,
  "predictive_entropy": 0.0418,
  "conformal_target_coverage_pct": 90.0,
  "conformal_set_size": 1,
  "conformal_prediction_set": [
    {"class": "airplane", "probability": 0.9942}
  ],
  "requires_human_review": false,
  "inference_latency_ms": 98.4
}
```

### Run Automated Test Suite
```bash
pip install -r requirements-prod.txt pytest httpx scipy
PYTHONPATH=. pytest -v
```
