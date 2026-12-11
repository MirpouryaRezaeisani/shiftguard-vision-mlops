import os
import json
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
from src.dataset import get_dataloaders
from src.models import build_vision_backbone, compute_ece

def mixup_batch(x, y, alpha: float = 0.2):
    if alpha <= 0.0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[idx]
    return mixed_x, y, y[idx], lam

@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            logits = model(x)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)

def train_variant(variant_name: str, arch: str, use_reg: bool, loaders: dict, cfg: dict, device):
    print(f"\n==================== Training Variant: {variant_name} ====================")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    model = build_vision_backbone(arch, num_classes=cfg["data"]["num_classes"], pretrained=True).to(device)
    n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

    ls = cfg["training"]["label_smoothing"] if use_reg else 0.0
    mix_alpha = cfg["training"]["mixup_alpha"] if use_reg else 0.0
    criterion = nn.CrossEntropyLoss(label_smoothing=ls)

    epochs = cfg["training"]["epochs"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loaders["train"]))
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if mix_alpha > 0.0:
                x, y_a, y_b, lam = mixup_batch(x, y, mix_alpha)
                with torch.amp.autocast("cuda"):
                    out = model(x)
                    loss = lam * criterion(out, y_a) + (1.0 - lam) * criterion(out, y_b)
            else:
                with torch.amp.autocast("cuda"):
                    out = model(x)
                    loss = criterion(out, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

        cal_logits, cal_labels = collect_logits(model, loaders["cal"], device)
        cal_acc = round(float((np.argmax(cal_logits, axis=1) == cal_labels).mean() * 100.0), 2)
        print(f"  Epoch {ep}/{epochs} | Train Loss: {running_loss/len(loaders['train']):.4f} | Val/Cal Acc: {cal_acc}%")

    train_min = round((time.time() - t0) / 60.0, 2)
    ckpt_path = f"checkpoints/{variant_name}.pt"
    torch.save(model.state_dict(), ckpt_path)

    # Evaluate across Clean + Distribution Shift splits and store raw logits for Phase 2
    eval_splits = ["cal", "test_clean", "test_noise_s3", "test_noise_s5", "test_blur_s3", "test_contrast_s3"]
    logits_bundle = {}
    metrics = {
        "arch": arch,
        "regularized": use_reg,
        "params_m": n_params_m,
        "train_time_min": train_min,
        "splits": {},
    }

    for sp in eval_splits:
        lg, lb = collect_logits(model, loaders[sp], device)
        probs = torch.softmax(torch.tensor(lg), dim=-1).numpy()
        acc = round(float((np.argmax(probs, axis=1) == lb).mean() * 100.0), 2)
        ece = compute_ece(probs, lb)
        metrics["splits"][sp] = {"accuracy_pct": acc, "ece_pct": ece}
        logits_bundle[f"{sp}_logits"] = lg
        logits_bundle[f"{sp}_labels"] = lb

    np.savez_compressed(f"results/logits_{variant_name}.npz", **logits_bundle)
    print(f"Summary [{variant_name}]: Clean Acc = {metrics['splits']['test_clean']['accuracy_pct']}% | "
          f"Noise-S3 Acc = {metrics['splits']['test_noise_s3']['accuracy_pct']}% | Clean ECE = {metrics['splits']['test_clean']['ece_pct']}%")
    return metrics

def main():
    with open("configs/vision_mlops.yaml") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = get_dataloaders(
        img_size=cfg["data"]["img_size"],
        val_size=cfg["data"]["val_size"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        seed=cfg["seed"],
    )

    variants = [
        ("vit_tiny_ce", "vit_tiny", False),
        ("convnext_tiny_ce", "convnext_tiny", False),
        ("convnext_tiny_reg", "convnext_tiny", True),
    ]

    all_metrics = {}
    for v_name, arch, use_reg in variants:
        all_metrics[v_name] = train_variant(v_name, arch, use_reg, loaders, cfg, device)

    with open("results/phase1_training_summary.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print("\nPhase 1 complete! Saved all checkpoints and logits.")

if __name__ == "__main__":
    main()
