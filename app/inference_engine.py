import io
import os
import json
import time
import urllib.request
import numpy as np
from PIL import Image
import onnxruntime as ort

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
DEFAULT_RELEASE_URL = (
    "https://github.com/MirpouryaRezaeisani/shiftguard-vision-mlops/"
    "releases/download/v1.0.0/convnext_calibrated_int8.onnx"
)

def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

class ShiftGuardEngine:
    def __init__(
        self,
        model_path: str = "checkpoints/convnext_calibrated_int8.onnx",
        meta_path: str = "checkpoints/production_metadata.json",
    ):
        with open(meta_path) as f:
            self.meta = json.load(f)

        if not os.path.exists(model_path):
            os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
            model_url = os.getenv("ONNX_MODEL_URL", DEFAULT_RELEASE_URL)
            urllib.request.urlretrieve(model_url, model_path)

        self.classes = self.meta["classes"]
        self.img_size = int(self.meta["img_size"])
        self.q_hat = float(self.meta["conformal_q_hat"])
        self.abstention_thresh = int(self.meta["abstention_set_size_threshold"])
        self.model_path = model_path

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("ORT_NUM_THREADS", "2"))
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        self.total_requests = 0
        self.total_abstentions = 0
        self.latencies_ms = []

    def preprocess_bytes(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]
        return (arr - IMAGENET_MEAN) / IMAGENET_STD

    def predict(self, image_bytes: bytes) -> dict:
        t0 = time.perf_counter()
        tensor = self.preprocess_bytes(image_bytes)
        calibrated_logits = self.session.run(None, {self.input_name: tensor})[0]
        probs = softmax(calibrated_logits)[0]

        top_idx = int(np.argmax(probs))
        top_class = self.classes[top_idx]
        top_conf = round(float(probs[top_idx]), 4)

        in_set = probs >= (1.0 - self.q_hat)
        in_set[top_idx] = True
        conformal_set = [
            {"class": self.classes[i], "probability": round(float(probs[i]), 4)}
            for i in np.argsort(-probs)
            if in_set[i]
        ]

        set_size = len(conformal_set)
        requires_review = bool(set_size >= self.abstention_thresh)
        entropy = round(float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)))), 4)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        self.total_requests += 1
        if requires_review:
            self.total_abstentions += 1
        self.latencies_ms.append(latency_ms)

        return {
            "predicted_class": top_class,
            "confidence": top_conf,
            "predictive_entropy": entropy,
            "conformal_target_coverage_pct": self.meta["target_coverage_pct"],
            "conformal_set_size": set_size,
            "conformal_prediction_set": conformal_set,
            "requires_human_review": requires_review,
            "inference_latency_ms": latency_ms,
        }
