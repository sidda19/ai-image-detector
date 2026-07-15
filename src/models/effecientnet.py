# src/models/efficientnet.py

import torch
import torch.nn as nn
import timm


def build_efficientnet_b0(num_classes: int = 2) -> nn.Module:
    """
    Build EfficientNet-B0 with pretrained ImageNet weights.
    Uses timm library for easy access to EfficientNet variants.

    Strategy: freeze early blocks, train last 2 blocks + classifier
    """

    # Load pretrained EfficientNet-B0
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=True,
        num_classes=num_classes
    )

    # Freeze all layers first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last blocks and classifier
    for name, param in model.named_parameters():
        if any(x in name for x in ["blocks.6", "blocks.5", "conv_head", "bn2", "classifier"]):
            param.requires_grad = True

    return model


def count_trainable_params(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen    = total - trainable

    print(f"Total parameters     : {total:,}")
    print(f"Trainable parameters : {trainable:,}")
    print(f"Frozen parameters    : {frozen:,}")
    print(f"% being trained      : {trainable/total*100:.1f}%")

    return {"total": total, "trainable": trainable, "frozen": frozen}