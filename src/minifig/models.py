"""Pretrained backbones with a new classification head."""

from __future__ import annotations

from torch import nn
from torchvision import models

ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.DEFAULT),
}


def build_model(arch: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2) -> nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"unknown arch {arch}, choose from {sorted(ARCHS)}")
    factory, weights = ARCHS[arch]
    model = factory(weights=weights if pretrained else None)

    if arch.startswith("resnet"):
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    else:
        last = model.classifier[-1]
        model.classifier[-1] = nn.Sequential(nn.Dropout(dropout), nn.Linear(last.in_features, num_classes))
    return model


def head_parameters(model: nn.Module, arch: str):
    return (model.fc if arch.startswith("resnet") else model.classifier).parameters()


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    for p in model.parameters():
        p.requires_grad = trainable
    for p in head_parameters(model, arch):
        p.requires_grad = True
