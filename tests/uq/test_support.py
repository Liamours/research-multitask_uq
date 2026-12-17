from __future__ import annotations

import torch
from torch import nn


class SimpleConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TinyUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder_blocks = nn.ModuleList([SimpleConvBlock(1, 8), SimpleConvBlock(8, 16)])
        self.pools = nn.ModuleList([nn.MaxPool2d(2), nn.MaxPool2d(2)])
        self.bottleneck = SimpleConvBlock(16, 32)
        self.upconvs = nn.ModuleList(
            [nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2), nn.ConvTranspose2d(16, 8, kernel_size=2, stride=2)]
        )
        self.decoder_blocks = nn.ModuleList([SimpleConvBlock(32, 16), SimpleConvBlock(16, 8)])
        self.segmentation_head = nn.Conv2d(8, 2, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block, pool in zip(self.encoder_blocks, self.pools):
            x = block(x)
            skips.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        for upconv, block, skip in zip(self.upconvs, self.decoder_blocks, reversed(skips)):
            x = upconv(x)
            x = torch.cat([x, skip], dim=1)
            x = block(x)
        return self.segmentation_head(x)


class TinyCBAM(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 2, 1)
        self.channel_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel = self.channel_mlp(x)
        x = x * channel
        spatial_input = torch.cat([x.mean(dim=1, keepdim=True), x.max(dim=1, keepdim=True).values], dim=1)
        spatial = self.spatial(spatial_input)
        return x * spatial


class TinyUNetCBAM(TinyUNet):
    def __init__(self) -> None:
        super().__init__()
        self.decoder_cbam = nn.ModuleList([TinyCBAM(16), TinyCBAM(8)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block, pool in zip(self.encoder_blocks, self.pools):
            x = block(x)
            skips.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        for upconv, block, cbam, skip in zip(self.upconvs, self.decoder_blocks, self.decoder_cbam, reversed(skips)):
            x = upconv(x)
            x = torch.cat([x, skip], dim=1)
            x = block(x)
            x = cbam(x)
        return self.segmentation_head(x)


class TinySegFormerDecodeHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fusion_layers = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(8, 8, kernel_size=1), nn.ReLU(inplace=True)),
                nn.Sequential(nn.Conv2d(8, 8, kernel_size=3, padding=1), nn.ReLU(inplace=True)),
            ]
        )
        self.classifier = nn.Conv2d(8, 2, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.fusion_layers:
            x = layer(x)
        return self.classifier(x)


class TinySegFormer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=7, padding=3, stride=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decode_head = TinySegFormerDecodeHead()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        return self.decode_head(x)


def synthetic_case(height: int = 1024, width: int = 256) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image = torch.linspace(0, 1, steps=height * width, dtype=torch.float32).reshape(1, 1, height, width)
    target = torch.zeros(height, width, dtype=torch.bool)
    target[100:180, 30:60] = True
    target[500:620, 150:210] = True
    prediction = target.clone()
    prediction[700:760, 40:90] = True
    return image, prediction, target
