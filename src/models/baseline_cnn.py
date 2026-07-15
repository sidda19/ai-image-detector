# src/models/baseline_cnn.py

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Reusable block: Conv2D → BatchNorm → ReLU → optional MaxPool

    Grouping these into a block is clean software engineering —
    instead of repeating 3-4 lines every time, we call ConvBlock once.
    This is called the DRY principle: Don't Repeat Yourself.
    """

    def __init__(
        self,
        in_channels: int,   # Number of input feature maps
        out_channels: int,  # Number of filters to learn
        pool: bool = True   # Whether to apply MaxPool after activation
    ):
        super().__init__()

        self.block = nn.Sequential(
            # Conv2D: learns 'out_channels' filters of size 3×3
            # padding=1 keeps spatial size same after convolution
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),

            # BatchNorm: normalizes activations across the batch
            # Reduces internal covariate shift — makes training faster
            nn.BatchNorm2d(out_channels),

            # ReLU: f(x) = max(0, x)
            # Without this, stacking linear layers = still one linear layer
            # inplace=True saves memory by modifying tensor directly
            nn.ReLU(inplace=True),
        )

        # MaxPool: 2×2 window, stride 2 → halves H and W
        # Example: 224×224 → 112×112 after one MaxPool
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if pool else nn.Identity()

    def forward(self, x):
        return self.pool(self.block(x))


class BaselineCNN(nn.Module):
    """
    Custom CNN built from scratch for binary image classification.

    Architecture:
        Block 1: 3   → 32  channels, pool  → 112×112
        Block 2: 32  → 64  channels, pool  → 56×56
        Block 3: 64  → 128 channels, pool  → 28×28
        Block 4: 128 → 256 channels, pool  → 14×14
        Block 5: 256 → 256 channels, pool  → 7×7
        Classifier: Flatten → FC(256*7*7, 512) → Dropout → FC(512, 2)
    """

    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.5):
        super().__init__()

        # ── Feature Extractor ──
        # Each block doubles the channels while halving spatial dimensions
        # More channels = more patterns learned
        # Smaller spatial = focuses on higher-level features
        self.features = nn.Sequential(
            ConvBlock(3,   32,  pool=True),   # Input: 3×224×224  → 32×112×112
            ConvBlock(32,  64,  pool=True),   # 32×112×112        → 64×56×56
            ConvBlock(64,  128, pool=True),   # 64×56×56          → 128×28×28
            ConvBlock(128, 256, pool=True),   # 128×28×28         → 256×14×14
            ConvBlock(256, 256, pool=True),   # 256×14×14         → 256×7×7
        )

        # AdaptiveAvgPool ensures output is always 7×7
        # regardless of input image size — makes model more flexible
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))

        # ── Classifier Head ──
        self.classifier = nn.Sequential(
            # Flatten: 256×7×7 = 12544 values → 1D vector
            nn.Flatten(),

            # First FC layer: compress 12544 → 512
            nn.Linear(256 * 7 * 7, 512),
            nn.BatchNorm1d(512),              # BatchNorm works on 1D too
            nn.ReLU(inplace=True),

            # Dropout: randomly zeros 50% of neurons during training
            # Forces network to learn redundant representations
            # ONLY active during training, disabled during evaluation
            nn.Dropout(p=dropout_rate),

            # Output layer: 512 → num_classes (2)
            # No softmax here — CrossEntropyLoss includes it internally
            nn.Linear(512, num_classes),
        )

        # ── Weight Initialization ──
        # By default PyTorch uses random weights
        # Kaiming initialization works better with ReLU activations
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Initialize Conv and Linear weights using Kaiming Normal.
        This gives better gradient flow at the start of training.
        Interview tip: poor initialization can cause vanishing/exploding gradients.
        """
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)   # Scale = 1
                nn.init.zeros_(module.bias)    # Shift = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: input image → class scores

        Args:
            x: Batch of images, shape [batch_size, 3, 224, 224]
        Returns:
            logits: Raw scores, shape [batch_size, 2]
        """
        x = self.features(x)           # Extract visual features
        x = self.adaptive_pool(x)      # Ensure 7×7 spatial size
        x = self.classifier(x)         # Classify
        return x

    def count_parameters(self) -> int:
        """Count trainable parameters — useful for comparing model sizes."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)