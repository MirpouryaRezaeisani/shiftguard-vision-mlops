import io
import os
import json
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
import onnx
from onnx import helper, TensorProto
from app.main import app

def fit_conformal_lac(cal_probs: np.ndarray, cal_labels: np.ndarray, alpha: float = 0.10) -> float:
    n = len(cal_labels)
    nonconformity_scores = 1.0 - cal_probs[np.arange(n), cal_labels]
    q_level = np.ceil((n + 1) * (1.0 - alpha)) / n
    return round(float(np.quantile(nonconformity_scores, min(q_level, 1.0), method="higher")), 6)

def eval_conformal(probs: np.ndarray, labels: np.ndarray, q_hat: float, abstention_thresh: int = 3):
    pred_sets = probs >= (1.0 - q_hat)
    top1 = np.argmax(probs, axis=1)
    pred_sets[np.arange(len(labels)), top1] = True
    covered = pred_sets[np.arange(len(labels)), labels]
    set_sizes = pred_sets.sum(axis=1)
    return {
        "empirical_coverage_pct": round(float(covered.mean() * 100.0), 2),
        "avg_set_size": round(float(set_sizes.mean()), 3),
        "abstention_rate_pct": round(float((set_sizes >= abstention_thresh).mean() * 100.0), 2),
    }

def ensure_test_artifacts(tmp_path):
    if os.path.exists("checkpoints/convnext_calibrated_int8.onnx") and os.path.exists("checkpoints/production_metadata.json"):
        return
    # Lightweight fallback ONNX graph for CI environments without large binary weights
    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 3, 224, 224])
    Y = helper.make_tensor_value_info("calibrated_logits", TensorProto.FLOAT, [None, 10])
    W_init = helper.make_tensor("W", TensorProto.FLOAT, [3 * 224 * 224, 10], np.zeros(3 * 224 * 224 * 10, dtype=np.float32).tolist())
    B_init = helper.make_tensor("B", TensorProto.FLOAT, [10], [2.5, 0.1, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    shape_init = helper.make_tensor("shape", TensorProto.INT64, [2], [-1, 3 * 224 * 224])
    n_flat = helper.make_node("Reshape", ["input", "shape"], ["flat"])
    n_gemm = helper.make_node("Gemm", ["flat", "W", "B"], ["calibrated_logits"])
    graph = helper.make_graph([n_flat, n_gemm], "DummyShiftGuard", [X], [Y], [W_init, B_init, shape_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx_file = tmp_path / "dummy.onnx"
    meta_file = tmp_path / "meta.json"
    onnx.save(model, str(onnx_file))
    meta_file.write_text(json.dumps({
        "classes": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
        "img_size": 224,
        "conformal_alpha": 0.10,
        "target_coverage_pct": 90.0,
        "conformal_q_hat": 0.45,
        "abstention_set_size_threshold": 3
    }))
    os.environ["ONNX_MODEL_PATH"] = str(onnx_file)
    os.environ["PROD_META_PATH"] = str(meta_file)

def make_dummy_png_bytes() -> bytes:
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()

def test_conformal_coverage_guarantee():
    rng = np.random.default_rng(123)
    logits = rng.normal(size=(1000, 10))
    labels = np.argmax(logits, axis=1)
    flip_mask = rng.random(1000) < 0.15
    labels[flip_mask] = rng.integers(0, 10, size=flip_mask.sum())
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = e / np.sum(e, axis=1, keepdims=True)
    q_hat = fit_conformal_lac(probs[:500], labels[:500], alpha=0.10)
    res = eval_conformal(probs[500:], labels[500:], q_hat, abstention_thresh=3)
    assert res["empirical_coverage_pct"] >= 87.0

def test_fastapi_endpoints_end_to_end(tmp_path):
    ensure_test_artifacts(tmp_path)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["model_loaded"] is True

        r_info = client.get("/model-info")
        assert r_info.status_code == 200
        assert r_info.json()["metadata"]["conformal_alpha"] == 0.10

        r_pred = client.post("/predict", files={"file": ("sample.png", make_dummy_png_bytes(), "image/png")})
        assert r_pred.status_code == 200
        body = r_pred.json()
        assert "conformal_prediction_set" in body
        assert body["conformal_set_size"] >= 1
        assert isinstance(body["requires_human_review"], bool)

        r_bad = client.post("/predict", files={"file": ("bad.txt", b"hello", "text/plain")})
        assert r_bad.status_code == 400

        r_met = client.get("/metrics")
        assert r_met.status_code == 200
        assert r_met.json()["total_requests"] >= 1
