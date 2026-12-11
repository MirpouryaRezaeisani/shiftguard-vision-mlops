import os
import json
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import binomtest
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

from src.models import build_vision_backbone, compute_ece, TemperatureScaler
from src.dataset import get_dataloaders

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def softmax_np(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

def bootstrap_ci(arr, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(arr, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(arr.mean()), 2), round(float(lo), 2), round(float(hi), 2)

def mcnemar_exact(corr_a, corr_b):
    a = np.asarray(corr_a, dtype=bool)
    b = np.asarray(corr_b, dtype=bool)
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    disc = n10 + n01
    pval = float(binomtest(n10, disc, 0.5).pvalue) if disc > 0 else 1.0
    return {
        "a_only_correct": n10,
        "b_only_correct": n01,
        "discordant_pairs": disc,
        "p_value": round(pval, 6),
        "significant_0_05": bool(pval < 0.05),
    }

def fit_conformal_lac(cal_probs: np.ndarray, cal_labels: np.ndarray, alpha: float = 0.10) -> float:
    n = len(cal_labels)
    true_class_probs = cal_probs[np.arange(n), cal_labels]
    nonconformity_scores = 1.0 - true_class_probs
    q_level = np.ceil((n + 1) * (1.0 - alpha)) / n
    q_hat = float(np.quantile(nonconformity_scores, min(q_level, 1.0), method="higher"))
    return round(q_hat, 6)

def eval_conformal(probs: np.ndarray, labels: np.ndarray, q_hat: float, abstention_thresh: int = 3):
    pred_sets = probs >= (1.0 - q_hat)
    top1 = np.argmax(probs, axis=1)
    pred_sets[np.arange(len(labels)), top1] = True

    covered = pred_sets[np.arange(len(labels)), labels]
    set_sizes = pred_sets.sum(axis=1)
    abstained = set_sizes >= abstention_thresh

    return {
        "empirical_coverage_pct": round(float(covered.mean() * 100.0), 2),
        "avg_set_size": round(float(set_sizes.mean()), 3),
        "abstention_rate_pct": round(float(abstained.mean() * 100.0), 2),
    }

class CalibratedExportWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, temperature: float):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("temperature", torch.tensor([temperature], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x) / self.temperature

def benchmark_onnx_session(onnx_path: str, sample_input: np.ndarray, n_iters: int = 60):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    for _ in range(10):
        sess.run(None, {in_name: sample_input})

    latencies_ms = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        sess.run(None, {in_name: sample_input})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    size_mb = round(os.path.getsize(onnx_path) / (1024 * 1024), 2)
    p50 = round(float(np.percentile(arr, 50)), 2)
    p95 = round(float(np.percentile(arr, 95)), 2)
    p99 = round(float(np.percentile(arr, 99)), 2)
    throughput = round(1000.0 / float(np.mean(arr)), 1)
    return {
        "model_size_mb": size_mb,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "p99_latency_ms": p99,
        "throughput_img_per_sec": throughput,
    }

@torch.no_grad()
def eval_onnx_accuracy(onnx_path: str, loader):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    correct, total = 0, 0
    for x, y in loader:
        logits = sess.run(None, {in_name: x.numpy()})[0]
        preds = np.argmax(logits, axis=1)
        correct += int((preds == y.numpy()).sum())
        total += len(y)
    return round(correct / total * 100.0, 2)

def main():
    with open("configs/vision_mlops.yaml") as f:
        cfg = yaml.safe_load(f)

    variants = ["vit_tiny_ce", "convnext_tiny_ce", "convnext_tiny_reg"]
    splits = ["test_clean", "test_noise_s3", "test_noise_s5", "test_blur_s3", "test_contrast_s3"]
    bundles = {v: np.load(f"results/logits_{v}.npz") for v in variants}

    robustness_rows = []
    for v in variants:
        b = bundles[v]
        for sp in splits:
            lg, lb = b[f"{sp}_logits"], b[f"{sp}_labels"]
            probs = softmax_np(lg)
            corr = (np.argmax(probs, axis=1) == lb).astype(float) * 100.0
            acc, lo, hi = bootstrap_ci(corr)
            ece = compute_ece(probs, lb)
            robustness_rows.append({
                "Variant": v,
                "Split": sp,
                "Accuracy (%)": acc,
                "95% Bootstrap CI": f"[{lo}, {hi}]",
                "ci_low": lo,
                "ci_high": hi,
                "ECE (%)": ece,
            })

    df_rob = pd.DataFrame(robustness_rows)
    df_rob.to_csv("results/robustness_table.csv", index=False)

    def get_corr(v_name, sp_name):
        b = bundles[v_name]
        return np.argmax(b[f"{sp_name}_logits"], axis=1) == b[f"{sp_name}_labels"]

    mcnemar_tests = {
        "ViT_CE_vs_ConvNeXt_CE_Clean": mcnemar_exact(get_corr("vit_tiny_ce", "test_clean"), get_corr("convnext_tiny_ce", "test_clean")),
        "ViT_CE_vs_ConvNeXt_CE_NoiseS3": mcnemar_exact(get_corr("vit_tiny_ce", "test_noise_s3"), get_corr("convnext_tiny_ce", "test_noise_s3")),
        "ViT_CE_vs_ConvNeXt_CE_NoiseS5": mcnemar_exact(get_corr("vit_tiny_ce", "test_noise_s5"), get_corr("convnext_tiny_ce", "test_noise_s5")),
        "ConvNeXt_CE_vs_Reg_NoiseS3": mcnemar_exact(get_corr("convnext_tiny_ce", "test_noise_s3"), get_corr("convnext_tiny_reg", "test_noise_s3")),
        "ConvNeXt_CE_vs_Reg_NoiseS5": mcnemar_exact(get_corr("convnext_tiny_ce", "test_noise_s5"), get_corr("convnext_tiny_reg", "test_noise_s5")),
    }

    reg_b = bundles["convnext_tiny_reg"]
    scaler = TemperatureScaler()
    opt_temp = scaler.fit(reg_b["cal_logits"], reg_b["cal_labels"])
    print(f"\n=== Optimal Temperature for convnext_tiny_reg: T = {opt_temp} ===", flush=True)

    alpha = cfg["conformal"]["alpha"]
    abs_thresh = cfg["conformal"]["abstention_set_size_threshold"]

    uncal_cal_probs = softmax_np(reg_b["cal_logits"])
    cal_cal_probs = softmax_np(reg_b["cal_logits"] / opt_temp)

    q_hat_uncal = fit_conformal_lac(uncal_cal_probs, reg_b["cal_labels"], alpha=alpha)
    q_hat_cal = fit_conformal_lac(cal_cal_probs, reg_b["cal_labels"], alpha=alpha)

    conformal_rows = []
    for sp in splits:
        lb = reg_b[f"{sp}_labels"]
        p_uncal = softmax_np(reg_b[f"{sp}_logits"])
        p_cal = softmax_np(reg_b[f"{sp}_logits"] / opt_temp)

        ece_uncal = compute_ece(p_uncal, lb)
        ece_cal = compute_ece(p_cal, lb)

        c_uncal = eval_conformal(p_uncal, lb, q_hat_uncal, abs_thresh)
        c_cal = eval_conformal(p_cal, lb, q_hat_cal, abs_thresh)

        conformal_rows.append({
            "Split": sp,
            "Uncal_ECE (%)": ece_uncal,
            "Cal_ECE (%)": ece_cal,
            "Uncal_Coverage (%)": c_uncal["empirical_coverage_pct"],
            "Cal_Coverage (%)": c_cal["empirical_coverage_pct"],
            "Uncal_SetSize": c_uncal["avg_set_size"],
            "Cal_SetSize": c_cal["avg_set_size"],
            "Cal_Abstention (%)": c_cal["abstention_rate_pct"],
        })

    df_conf = pd.DataFrame(conformal_rows)
    df_conf.to_csv("results/conformal_calibration_table.csv", index=False)

    prod_meta = {
        "model_architecture": "convnext_tiny_reg",
        "classes": CIFAR10_CLASSES,
        "img_size": cfg["data"]["img_size"],
        "temperature": opt_temp,
        "conformal_alpha": alpha,
        "target_coverage_pct": round((1.0 - alpha) * 100.0, 1),
        "conformal_q_hat": q_hat_cal,
        "abstention_set_size_threshold": abs_thresh,
    }
    with open("checkpoints/production_metadata.json", "w") as f:
        json.dump(prod_meta, f, indent=2)

    print("\n=== Exporting Calibrated Model to ONNX FP32 & INT8 ===", flush=True)
    backbone = build_vision_backbone("convnext_tiny", num_classes=cfg["data"]["num_classes"], pretrained=False)
    backbone.load_state_dict(torch.load("checkpoints/convnext_tiny_reg.pt", map_location="cpu"))
    wrapped = CalibratedExportWrapper(backbone, opt_temp).eval()

    dummy_x = torch.randn(1, 3, cfg["data"]["img_size"], cfg["data"]["img_size"])
    fp32_path = cfg["serving"]["onnx_fp32_path"]
    int8_path = cfg["serving"]["onnx_int8_path"]

    torch.onnx.export(
        wrapped,
        dummy_x,
        fp32_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["calibrated_logits"],
        dynamic_axes={"input": {0: "batch_size"}, "calibrated_logits": {0: "batch_size"}},
        dynamo=False,
    )

    quantize_dynamic(
        model_input=fp32_path,
        model_output=int8_path,
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QUInt8,
    )

    print("Benchmarking ONNX FP32 & INT8 latency (60 iters)...", flush=True)
    fp32_bench = benchmark_onnx_session(fp32_path, dummy_x.numpy(), n_iters=60)
    int8_bench = benchmark_onnx_session(int8_path, dummy_x.numpy(), n_iters=60)

    print("Evaluating ONNX accuracy parity on 1,000 test samples...", flush=True)
    loaders = get_dataloaders(
        img_size=cfg["data"]["img_size"],
        val_size=cfg["data"]["val_size"],
        batch_size=64,
        num_workers=0,
        seed=cfg["seed"],
    )
    clean_sub = DataLoader(Subset(loaders["test_clean"].dataset, range(1000)), batch_size=64, shuffle=False, num_workers=0)
    noise_sub = DataLoader(Subset(loaders["test_noise_s3"].dataset, range(1000)), batch_size=64, shuffle=False, num_workers=0)

    fp32_clean_acc = eval_onnx_accuracy(fp32_path, clean_sub)
    int8_clean_acc = eval_onnx_accuracy(int8_path, clean_sub)
    fp32_noise_acc = eval_onnx_accuracy(fp32_path, noise_sub)
    int8_noise_acc = eval_onnx_accuracy(int8_path, noise_sub)

    serving_summary = {
        "ONNX_FP32": {**fp32_bench, "clean_acc_pct": fp32_clean_acc, "noise_s3_acc_pct": fp32_noise_acc},
        "ONNX_INT8": {**int8_bench, "clean_acc_pct": int8_clean_acc, "noise_s3_acc_pct": int8_noise_acc},
    }

    with open("results/phase2_full_report.json", "w") as f:
        json.dump({
            "mcnemar_tests": mcnemar_tests,
            "conformal_table": conformal_rows,
            "serving_benchmark": serving_summary,
            "production_metadata": prod_meta,
        }, f, indent=2)

    print("\n=== Table 1: Robustness & Calibration Across Distribution Shifts ===")
    print(df_rob[["Variant", "Split", "Accuracy (%)", "95% Bootstrap CI", "ECE (%)"]].to_markdown(index=False))

    print("\n=== Table 2: Paired McNemar Exact Significance Tests ===")
    print(pd.DataFrame([{"Comparison": k, **v} for k, v in mcnemar_tests.items()]).to_markdown(index=False))

    print("\n=== Table 3: Temperature Scaling + Split Conformal Prediction (Target 90% Coverage) ===")
    print(df_conf.to_markdown(index=False))

    print("\n=== Table 4: Production ONNX Runtime Benchmark (CPU Serving: FP32 vs INT8) ===")
    print(pd.DataFrame([{"Runtime": k, **v} for k, v in serving_summary.items()]).to_markdown(index=False))

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.5), dpi=160)

    split_labels = ["Clean", "Noise\n(Sev-3)", "Noise\n(Sev-5)", "Blur\n(Sev-3)", "Contrast\n(Sev-3)"]
    x = np.arange(len(splits))
    w = 0.26
    colors_a = {"vit_tiny_ce": "#457b9d", "convnext_tiny_ce": "#2a9d8f", "convnext_tiny_reg": "#e76f51"}
    names_a = {"vit_tiny_ce": "ViT-Tiny (CE)", "convnext_tiny_ce": "ConvNeXt-Tiny (CE)", "convnext_tiny_reg": "ConvNeXt-Tiny (LS+Mixup)"}

    for idx_v, v in enumerate(variants):
        sub = df_rob[df_rob["Variant"] == v].set_index("Split").loc[splits]
        axes[0].bar(x + (idx_v - 1) * w, sub["Accuracy (%)"], w, label=names_a[v], color=colors_a[v], edgecolor="black", linewidth=0.6)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(split_labels, fontsize=9, fontweight="bold")
    axes[0].set_ylim(55, 103)
    axes[0].set_ylabel("Top-1 Accuracy (%)", fontsize=10.5, fontweight="bold")
    axes[0].set_title("A. Robustness Under Distribution Shift", fontsize=11.5, fontweight="bold")
    axes[0].legend(fontsize=8.5, loc="lower left")

    ax2 = axes[1].twinx()
    p1 = axes[1].bar(x - 0.18, df_conf["Uncal_ECE (%)"], 0.34, color="#d62828", alpha=0.85, edgecolor="black", linewidth=0.6, label="Uncalibrated ECE (%)")
    p2 = axes[1].bar(x + 0.18, df_conf["Cal_ECE (%)"], 0.34, color="#2a9d8f", alpha=0.9, edgecolor="black", linewidth=0.6, label="Temp-Scaled ECE (%)")
    l1 = ax2.plot(x, df_conf["Cal_SetSize"], "o-", color="#1d3557", linewidth=2.2, label="Conformal Set Size (90% Cov)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(split_labels, fontsize=9, fontweight="bold")
    axes[1].set_ylabel("Expected Calibration Error - ECE (%)", fontsize=10, fontweight="bold", color="#b02a37")
    ax2.set_ylabel("Mean Conformal Set Size (Classes)", fontsize=10, fontweight="bold", color="#1d3557")
    ax2.set_ylim(0.8, 3.8)
    ax2.grid(False)
    axes[1].set_title("B. Post-Hoc Calibration & Conformal Set Size", fontsize=11.5, fontweight="bold")
    lines = [p1, p2, l1[0]]
    axes[1].legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper left")

    metrics_c = ["Model Size\n(MB)", "P50 Latency\n(ms)", "P95 Latency\n(ms)", "Noise-S3 Acc\n(%)"]
    fp32_vals = [fp32_bench["model_size_mb"], fp32_bench["p50_latency_ms"], fp32_bench["p95_latency_ms"], fp32_noise_acc]
    int8_vals = [int8_bench["model_size_mb"], int8_bench["p50_latency_ms"], int8_bench["p95_latency_ms"], int8_noise_acc]
    xc = np.arange(len(metrics_c))
    b_fp = axes[2].bar(xc - 0.18, fp32_vals, 0.35, label="ONNX FP32", color="#457b9d", edgecolor="black", linewidth=0.6)
    b_i8 = axes[2].bar(xc + 0.18, int8_vals, 0.35, label="ONNX INT8 (Quantized)", color="#f4a261", edgecolor="black", linewidth=0.6)
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(metrics_c, fontsize=9, fontweight="bold")
    axes[2].set_ylim(0, max(fp32_vals + int8_vals) * 1.22)
    axes[2].set_ylabel("Value (MB / ms / %)", fontsize=10.5, fontweight="bold")
    axes[2].set_title("C. Production ONNX Runtime Benchmark (CPU)", fontsize=11.5, fontweight="bold")
    axes[2].legend(fontsize=9, loc="upper left")
    for bars in [b_fp, b_i8]:
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width()/2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    out_fig = "assets/shiftguard_research_mlops.png"
    plt.savefig(out_fig, bbox_inches="tight")
    plt.show()
    print(f"\nSaved publication figure to {out_fig}")

if __name__ == "__main__":
    main()
