import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def build_vision_backbone(arch: str, num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    if arch == "vit_tiny":
        return timm.create_model("vit_tiny_patch16_224", pretrained=pretrained, num_classes=num_classes)
    elif arch == "convnext_tiny":
        return timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=pretrained, num_classes=num_classes)
    raise ValueError(f"Unsupported architecture: {arch}")

def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) across equal-width confidence bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            avg_conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_conf_in_bin - acc_in_bin) * prop_in_bin
    return round(float(ece * 100.0), 3)

class TemperatureScaler(nn.Module):
    """Post-hoc Temperature Scaling for probability calibration."""
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.2)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=0.05, max=10.0)

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray):
        logits_t = torch.tensor(val_logits, dtype=torch.float32)
        labels_t = torch.tensor(val_labels, dtype=torch.long)
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=60)

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(logits_t), labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)
        return round(float(self.temperature.item()), 4)
