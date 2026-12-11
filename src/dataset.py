import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

class ShiftedDataset(Dataset):
    """Wraps a clean image dataset and applies deterministic distribution shifts."""
    def __init__(self, base_ds, shift_type: str = "clean", severity: int = 3, seed: int = 42):
        self.base_ds = base_ds
        self.shift_type = shift_type
        self.severity = severity
        self.seed = seed

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        img, label = self.base_ds[idx]  # img is normalized tensor [3, H, W]
        if self.shift_type == "clean":
            return img, label

        g = torch.Generator()
        g.manual_seed(self.seed + idx)

        if self.shift_type == "gaussian_noise":
            std = 0.22 if self.severity == 3 else 0.42
            noise = torch.randn(img.shape, generator=g) * std
            img = img + noise
        elif self.shift_type == "gaussian_blur":
            k_size = 5 if self.severity == 3 else 9
            sigma = 1.6 if self.severity == 3 else 3.0
            img = TF.gaussian_blur(img, kernel_size=[k_size, k_size], sigma=[sigma, sigma])
        elif self.shift_type == "contrast_shift":
            factor = 0.45 if self.severity == 3 else 0.22
            mean_val = img.mean(dim=(1, 2), keepdim=True)
            img = (img - mean_val) * factor + mean_val
        return img, label

def get_dataloaders(img_size: int = 224, val_size: int = 5000, batch_size: int = 128, num_workers: int = 2, seed: int = 42):
    train_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    full_train = torchvision.datasets.CIFAR10(root="./data_cache", train=True, download=True, transform=train_tf)
    full_train_eval = torchvision.datasets.CIFAR10(root="./data_cache", train=True, download=False, transform=eval_tf)
    test_clean = torchvision.datasets.CIFAR10(root="./data_cache", train=False, download=True, transform=eval_tf)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(full_train), generator=g).tolist()
    val_indices = perm[:val_size]
    train_indices = perm[val_size:]

    train_ds = Subset(full_train, train_indices)
    # Calibration/Validation split uses deterministic eval transforms (critical for Conformal Prediction)
    cal_ds = Subset(full_train_eval, val_indices)

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True),
        "cal": DataLoader(cal_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
        "test_clean": DataLoader(test_clean, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
        "test_noise_s3": DataLoader(ShiftedDataset(test_clean, "gaussian_noise", 3, seed), batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test_noise_s5": DataLoader(ShiftedDataset(test_clean, "gaussian_noise", 5, seed), batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test_blur_s3": DataLoader(ShiftedDataset(test_clean, "gaussian_blur", 3, seed), batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test_contrast_s3": DataLoader(ShiftedDataset(test_clean, "contrast_shift", 3, seed), batch_size=batch_size, shuffle=False, num_workers=num_workers),
    }
    return loaders
