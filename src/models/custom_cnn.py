"""Experiment A: a CNN built from scratch.

Shape trace for a 224x224 grayscale input (batch dimension omitted):

    input              1 x 224 x 224
    block 1 (32)      32 x 112 x 112   edges, intensity boundaries
    block 2 (64)      64 x  56 x  56   textures, simple shapes
    block 3 (128)    128 x  28 x  28   larger structures
    block 4 (256)    256 x  14 x  14   region-level patterns
    global avg pool  256               one number per feature map
    dropout + linear   4               raw class scores (logits)

The network returns logits, not probabilities. nn.CrossEntropyLoss applies
log-softmax internally, so adding a softmax layer here (as the Keras example
does) would apply it twice. Call torch.softmax(logits, dim=1) at inference.
"""
from __future__ import annotations

import torch
from torch import nn


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """Two 3x3 convs (receptive field 5x5) then halve the resolution.

    bias=False because BatchNorm's own shift parameter makes a conv bias redundant.
    """
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class BrainTumorCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 4,
        in_channels: int = 1,
        widths: tuple[int, ...] = (32, 64, 128, 256),
        dropout: float = 0.3,
    ):
        super().__init__()
        blocks, c = [], in_channels
        for w in widths:
            blocks.append(conv_block(c, w))
            c = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))


if __name__ == "__main__":
    model = BrainTumorCNN()
    x = torch.randn(2, 1, 224, 224)
    for i, block in enumerate(model.features, 1):
        x = block(x)
        print(f"block {i}: {tuple(x.shape)}")
    print("logits:", tuple(model(torch.randn(2, 1, 224, 224)).shape))
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
