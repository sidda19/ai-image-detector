# src/dataset.py

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ──────────────────────────────────────────────
# 1. TRANSFORMS
# ──────────────────────────────────────────────

def get_transforms(image_size: int = 224, mode: str = "train") -> transforms.Compose:
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    if mode == "train":
        return transforms.Compose([
            transforms.Resize((image_size + 16, image_size + 16)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ])


# ──────────────────────────────────────────────
# 2. DATASET LOADER
# ──────────────────────────────────────────────

def get_datasets(config: dict):
    data_cfg  = config["data"]
    raw_dir   = Path(data_cfg["raw_dir"])
    img_size  = data_cfg["image_size"]
    val_split = 1.0 - data_cfg["train_split"]
    seed      = config["training"]["seed"]

    full_train = datasets.ImageFolder(
        root=str(raw_dir / "train"),
        transform=get_transforms(img_size, mode="train")
    )

    full_train_val = datasets.ImageFolder(
        root=str(raw_dir / "train"),
        transform=get_transforms(img_size, mode="val")
    )

    indices = list(range(len(full_train)))
    labels  = full_train.targets

    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_split,
        stratify=labels,
        random_state=seed
    )

    train_dataset = Subset(full_train,     train_idx)
    val_dataset   = Subset(full_train_val, val_idx)

    test_dataset = datasets.ImageFolder(
        root=str(raw_dir / "test"),
        transform=get_transforms(img_size, mode="val")
    )

    class_names = full_train.classes

    print(f"[INFO] Classes       : {class_names}")
    print(f"[INFO] Train samples : {len(train_dataset)}")
    print(f"[INFO] Val samples   : {len(val_dataset)}")
    print(f"[INFO] Test samples  : {len(test_dataset)}")

    return train_dataset, val_dataset, test_dataset, class_names


# ──────────────────────────────────────────────
# 3. DATALOADERS
# ──────────────────────────────────────────────

def get_dataloaders(config: dict) -> tuple:
    data_cfg = config["data"]

    train_ds, val_ds, test_ds, class_names = get_datasets(config)

    train_loader = DataLoader(
        train_ds,
        batch_size=data_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg["num_workers"],
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=data_cfg["batch_size"],
        shuffle=False,
        num_workers=data_cfg["num_workers"],
        pin_memory=True
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=data_cfg["batch_size"],
        shuffle=False,
        num_workers=data_cfg["num_workers"],
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, class_names


# ──────────────────────────────────────────────
# 4. HELPER — find images regardless of extension
# ──────────────────────────────────────────────

def _get_images(folder: Path, n: int = None) -> list:
    """
    Return image paths from a folder.
    Supports .jpg, .jpeg, and .png automatically.
    If n is given, return only first n images.
    """
    exts = ["*.jpg", "*.jpeg", "*.png"]
    images = []
    for ext in exts:
        images.extend(list(folder.glob(ext)))
    images = sorted(images)          # Sort for consistency
    return images[:n] if n else images


# ──────────────────────────────────────────────
# 5. EXPLORATION & VISUALIZATION
# ──────────────────────────────────────────────

def explore_dataset(config: dict) -> None:
    """
    Print dataset statistics and save 3 visualizations to outputs/plots/.
    Run this once before training to understand your data.
    """

    raw_dir   = Path(config["data"]["raw_dir"])
    plots_dir = Path(config["paths"]["plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)

    # ── Count images per class per split ──
    splits = ["train", "test"]
    stats  = {}

    for split in splits:
        stats[split] = {}
        for cls in ["REAL", "FAKE"]:
            folder = raw_dir / split / cls
            count  = len(_get_images(folder))      # works for jpg/jpeg/png
            stats[split][cls] = count

    print("\n========== DATASET STATISTICS ==========")
    for split, counts in stats.items():
        total = sum(counts.values())
        print(f"\n{split.upper()} SET (Total: {total})")
        for cls, count in counts.items():
            pct = count / total * 100
            print(f"  {cls}: {count} images ({pct:.1f}%)")
    print("=========================================\n")

    # ── Plot 1: Class distribution bar chart ──
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, split in enumerate(splits):
        classes = list(stats[split].keys())
        counts  = list(stats[split].values())
        colors  = ["#e74c3c", "#2ecc71"]
        axes[i].bar(classes, counts, color=colors, edgecolor="black", width=0.5)
        axes[i].set_title(f"{split.capitalize()} Set Distribution", fontsize=13)
        axes[i].set_ylabel("Number of Images")
        for j, v in enumerate(counts):
            axes[i].text(j, v + 100, str(v), ha="center", fontweight="bold")

    plt.suptitle("Class Distribution: REAL vs FAKE", fontsize=15, fontweight="bold")
    plt.tight_layout()
    save_path = plots_dir / "class_distribution.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"[INFO] Saved: {save_path}")

    # ── Plot 2: Sample images grid ──
    fig, axes = plt.subplots(2, 6, figsize=(16, 6))
    for row, cls in enumerate(["REAL", "FAKE"]):
        folder = raw_dir / "train" / cls
        images = _get_images(folder, n=6)          # get first 6 jpg/png images
        for col, img_path in enumerate(images):
            img = Image.open(img_path).convert("RGB")
            axes[row, col].imshow(img)
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_ylabel(cls, fontsize=12, fontweight="bold")

    plt.suptitle("Sample Images: REAL (top) vs FAKE (bottom)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = plots_dir / "sample_images.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"[INFO] Saved: {save_path}")

    # ── Plot 3: Pixel intensity distribution ──
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = {"REAL": "#2ecc71", "FAKE": "#e74c3c"}

    for cls in ["REAL", "FAKE"]:
        folder = raw_dir / "train" / cls
        sample = _get_images(folder, n=100)        # sample 100 images
        pixels = []
        for p in sample:
            arr = np.array(Image.open(p).convert("RGB").resize((32, 32)))
            pixels.extend(arr.flatten().tolist())
        ax.hist(pixels, bins=50, alpha=0.5, label=cls, color=colors[cls])

    ax.set_xlabel("Pixel Intensity (0-255)")
    ax.set_ylabel("Frequency")
    ax.set_title("Pixel Intensity Distribution: REAL vs FAKE")
    ax.legend()
    plt.tight_layout()
    save_path = plots_dir / "pixel_distribution.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"[INFO] Saved: {save_path}")


# ──────────────────────────────────────────────
# 6. VERIFY DATALOADER
# ──────────────────────────────────────────────

def verify_dataloader(config: dict) -> None:
    """
    Load one batch and print shapes to confirm everything works.
    Always run this sanity check before starting training.
    """
    train_loader, _, _, class_names = get_dataloaders(config)

    images, labels = next(iter(train_loader))

    print("\n========== DATALOADER VERIFICATION ==========")
    print(f"Batch image shape : {images.shape}")    # Expected: [32, 3, 224, 224]
    print(f"Batch label shape : {labels.shape}")    # Expected: [32]
    print(f"Image dtype       : {images.dtype}")    # Expected: torch.float32
    print(f"Label values      : {labels.unique()}") # Expected: tensor([0, 1])
    print(f"Class names       : {class_names}")
    print(f"Pixel min/max     : {images.min():.3f} / {images.max():.3f}")
    print("==============================================\n")