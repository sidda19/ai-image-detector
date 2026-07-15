# src/models/resnet.py

import torch
import torch.nn as nn
from torchvision import models

def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def build_resnet18(num_classes: int = 2, strategy: str = "partial") -> nn.Module:
    """
    Build a ResNet18 model with pretrained ImageNet weights.

    Fine-tuning strategies:
        'frozen'  → only train the final classifier head
        'partial' → freeze early layers, train layer3, layer4, and head
        'full'    → train all layers

    Args:
        num_classes: Number of output classes (2 for FAKE/REAL)
        strategy   : One of 'frozen', 'partial', 'full'

    Returns:
        Modified ResNet18 model ready for training
    """

    # Load ResNet18 with pretrained ImageNet weights
    # These weights encode knowledge from 1.2M images across 1000 categories
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model   = models.resnet18(weights=weights)

    # ── Step 1: Freeze ALL layers first ──
    # requires_grad=False means these weights won't be updated during training
    # We're saying "keep the knowledge you already have"
    for param in model.parameters():
        param.requires_grad = False

    # ── Step 2: Selectively unfreeze based on strategy ──
    if strategy == "partial":
        # Unfreeze layer3, layer4 (deeper layers = more task-specific)
        # Early layers (layer1, layer2) detect edges/textures — keep frozen
        # Deep layers detect complex patterns — fine-tune for our task
        for param in model.layer3.parameters():
            param.requires_grad = True
        for param in model.layer4.parameters():
            param.requires_grad = True

    elif strategy == "full":
        # Unfreeze everything
        for param in model.parameters():
            param.requires_grad = True

    # strategy == "frozen" keeps everything frozen except the new head below

    # ── Step 3: Replace the classification head ──
    # ResNet18's original head: Linear(512, 1000) for 1000 ImageNet classes
    # We replace it with our own head for 2 classes
    in_features = model.fc.in_features   # 512 for ResNet18

    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),     # Compress 512 → 256
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),               # Lower dropout than baseline (pretrained = less overfit risk)
        nn.Linear(256, num_classes)      # Final: 256 → 2
    )

    # The new head always has requires_grad=True by default
    import types
    model.count_parameters = types.MethodType(count_parameters, model)

    return model



def count_trainable_params(model: nn.Module) -> dict:
    """
    Count total vs trainable parameters.
    Shows how many weights we're actually updating.
    """
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen    = total - trainable

    print(f"Total parameters     : {total:,}")
    print(f"Trainable parameters : {trainable:,}")
    print(f"Frozen parameters    : {frozen:,}")
    print(f"% being trained      : {trainable/total*100:.1f}%")



    return {"total": total, "trainable": trainable, "frozen": frozen}