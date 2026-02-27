from __future__ import annotations

import torch.nn as nn
from torchvision import models

from .config import Config


class HeatmapNet(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(2048, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.final_layer = nn.Conv2d(256, cfg.num_kps, 1)

    def forward(self, x):
        x = self.backbone(x)
        x = self.deconv(x)
        return self.final_layer(x)
