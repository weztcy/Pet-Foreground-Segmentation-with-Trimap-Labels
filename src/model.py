"""Lightweight PyTorch ResNet-34 U-Net and trimap-aware segmentation losses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.conv(x)


class ResNet34UNet(nn.Module):
    """Lightweight U-Net with torchvision ResNet-34 encoder and 2-channel logit output."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.enc1 = backbone.layer1  # 64
        self.enc2 = backbone.layer2  # 128
        self.enc3 = backbone.layer3  # 256
        self.enc4 = backbone.layer4  # 512

        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 32)
        self.dec0 = DecoderBlock(32, 0, 32)
        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.stem(x)          # H/2, 64
        x1 = self.enc1(self.maxpool(x0))  # H/4, 64
        x2 = self.enc2(x1)         # H/8, 128
        x3 = self.enc3(x2)         # H/16, 256
        x4 = self.enc4(x3)         # H/32, 512

        d4 = self.dec4(x4, x3)
        d3 = self.dec3(d4, x2)
        d2 = self.dec2(d3, x1)
        d1 = self.dec1(d2, x0)
        d0 = self.dec0(d1, None)
        if d0.shape[-2:] != x.shape[-2:]:
            d0 = F.interpolate(d0, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(d0)


def build_model(cfg: dict, pretrained: bool = True) -> nn.Module:
    num_classes = int(cfg["model"].get("num_classes", 2))
    return ResNet34UNet(num_classes=num_classes, pretrained=pretrained)


class SegmentationLoss(nn.Module):
    """Trimap-aware CrossEntropy and optional valid-pixel Foreground Dice loss."""

    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 0.0,
        ignore_index: int = 255,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.ignore_index = int(ignore_index)
        self.smooth = float(smooth)
        self.ce = nn.CrossEntropyLoss(ignore_index=self.ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        valid_mask = targets != self.ignore_index
        valid_per_img = valid_mask.view(valid_mask.shape[0], -1).sum(dim=1) > 0

        if not torch.any(valid_per_img):
            zero = logits.sum() * 0.0
            return zero, {"loss_total": 0.0, "loss_ce": 0.0, "loss_dice": 0.0}

        ce_loss = self.ce(logits, targets) if self.ce_weight > 0 else logits.sum() * 0.0

        if self.dice_weight > 0:
            fg_prob = F.softmax(logits, dim=1)[:, 1]
            fg_target = (targets == 1).float()
            valid_f = valid_mask.float()
            fg_prob_v = fg_prob * valid_f
            fg_target_v = fg_target * valid_f

            inter = (fg_prob_v * fg_target_v).sum(dim=(1, 2))
            denom = fg_prob_v.sum(dim=(1, 2)) + fg_target_v.sum(dim=(1, 2))
            dice_per_img = (2.0 * inter + self.smooth) / (denom + self.smooth)
            dice_loss = (1.0 - dice_per_img[valid_per_img]).mean()
        else:
            dice_loss = logits.sum() * 0.0

        total = self.ce_weight * ce_loss + self.dice_weight * dice_loss
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_ce": float(ce_loss.detach().item()),
            "loss_dice": float(dice_loss.detach().item()),
        }
