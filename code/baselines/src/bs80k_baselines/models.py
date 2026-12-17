"""Wrappers that connect the released code of each paper to the BS-80K data of this repository.

Bone-Segnet is imported from its repository at run time.
Each wrapper states what the paper or its code does and what had to change for whole-body views with two lesion classes.

bone_segnet  Dual-view Guided Context-aware Network (Chen et al., J. Imaging Inform. Med. 2026,
             DOI 10.1007/s10278-026-02484-z), repositories/bone-segnet.
             Paper and code: MK-UNet with a view embedding (0 anterior, 1 posterior), binary lesion output, 256 x 256 patches, input
             normalized with mean 0.485 and std 0.229, sigmoid threshold 0.4. Here: two sigmoid channels (benign, malignant), 256 x 256
             training crops, and configurable inference ('full_view' at 1024 x 256 or overlapping 'sliding_window' 256 x 256 patches).
joint_unet   Shared encoder and separate hotspot and skeleton decoders after Huang et al. (2023).
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import nn

from .losses import BoneSegnetLoss


@dataclass
class Baseline:
    name: str
    model: nn.Module
    loss: nn.Module
    forward: Callable  # (model, images [B,1,H,W] in 0..1, views [B]) -> logits
    class_map: Callable  # logits [B,C,H,W] -> int64 [B,H,W]
    predict: Callable  # (baseline, image [1,1,H,W], view) -> class map [H,W] numpy
    predict_skeleton: Callable | None = None  # same call, skeleton class map; only the joint model has one


def _add_path(path: Path) -> None:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _tile_starts(size: int, patch: int, stride: int) -> list[int]:
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts


def _sliding_window_logits(forward, model, image: torch.Tensor, view_tensor: torch.Tensor,
                           patch_size: tuple[int, int], stride: tuple[int, int]) -> torch.Tensor:
    height, width = image.shape[-2:]
    patch_h, patch_w = patch_size
    stride_h, stride_w = stride
    rows = _tile_starts(height, patch_h, stride_h)
    cols = _tile_starts(width, patch_w, stride_w)
    coords = [(top, left) for top in rows for left in cols]
    tiles = torch.cat([image[..., top:top + patch_h, left:left + patch_w] for top, left in coords], dim=0)
    views = view_tensor.repeat(len(coords))
    tile_logits = forward(model, tiles, views).float()
    batch = image.shape[0]
    accum = torch.zeros((batch, tile_logits.shape[1], height, width), dtype=torch.float32, device=image.device)
    counts = torch.zeros((1, 1, height, width), dtype=torch.float32, device=image.device)
    for idx, (top, left) in enumerate(coords):
        accum[..., top:top + patch_h, left:left + patch_w] += tile_logits[idx * batch:(idx + 1) * batch]
        counts[..., top:top + patch_h, left:left + patch_w] += 1.0
    return accum / counts


def build_bone_segnet(cfg: dict, root: Path) -> Baseline:
    repo = root / "bone-segnet" if (root / "bone-segnet").is_dir() else root / "repositories" / "bone-segnet"
    _add_path(repo)
    from mkunet_network import MK_UNet_ViewBranch

    model = MK_UNet_ViewBranch(num_classes=2, in_channels=3, view_embed_dim=32, view_scale=0.1)
    threshold = cfg["threshold"]
    inf = cfg.get("inference", {})
    mode = inf.get("mode", "full_view")
    if mode not in ("full_view", "sliding_window"):
        raise ValueError(f"Unsupported Bone-Segnet inference mode: {mode!r}")
    patch_size = tuple(inf.get("patch_size", (256, 256)))
    stride = tuple(inf.get("stride", (128, 128)))

    def forward(net, images, views):
        return net((images - 0.485) / 0.229, views)

    def class_map(logits):
        probs = torch.sigmoid(logits.float())
        out = torch.zeros(probs.shape[0], *probs.shape[2:], dtype=torch.long, device=probs.device)
        out[probs[:, 0] > threshold] = 1
        out[probs[:, 1] > threshold] = 2
        return out

    def predict(base, image, view):
        view_tensor = torch.tensor([view], device=image.device)
        with torch.no_grad():
            if mode == "sliding_window":
                logits = _sliding_window_logits(base.forward, base.model, image, view_tensor, patch_size, stride)
            else:
                logits = base.forward(base.model, image, view_tensor)
        return base.class_map(logits)[0].cpu().numpy()

    return Baseline("bone_segnet", model, BoneSegnetLoss(**cfg.get("loss", {})), forward, class_map, predict)


def _double_conv(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(channels_in, channels_out, 3, padding=1), nn.BatchNorm2d(channels_out), nn.ReLU(inplace=True),
                         nn.Conv2d(channels_out, channels_out, 3, padding=1), nn.BatchNorm2d(channels_out), nn.ReLU(inplace=True))


class JointUNet(nn.Module):
    """One U-Net encoder shared by two decoders: hotspot classes and skeleton regions (re-implementation after Huang et al. 2023).

    The paper (Bioinformatics 39, btac753) gives its architecture in figures, the text states a shared encoder, two decoders, weighted
    binary cross-entropy for lesions and cross-entropy for the skeleton, 128 x 128 patches. Depth, widths and class weights are therefore
    choices of this repository (configs/joint_unet.json, key "assumptions"): 4 down-sampling steps, 32 base channels, batch norm.
    """

    def __init__(self, lesion_classes: int = 3, bone_classes: int = 13, base: int = 32, depth: int = 4):
        super().__init__()
        widths = [base * 2 ** i for i in range(depth + 1)]
        self.encoder = nn.ModuleList([_double_conv(1 if i == 0 else widths[i - 1], widths[i]) for i in range(depth + 1)])
        self.pool = nn.MaxPool2d(2)

        def decoder(classes: int):
            ups = nn.ModuleList([nn.ConvTranspose2d(widths[i + 1], widths[i], 2, stride=2) for i in reversed(range(depth))])
            blocks = nn.ModuleList([_double_conv(widths[i] * 2, widths[i]) for i in reversed(range(depth))])
            return nn.ModuleDict({"ups": ups, "blocks": blocks, "head": nn.Conv2d(widths[0], classes, 1)})

        self.lesion, self.bone = decoder(lesion_classes), decoder(bone_classes)

    def _decode(self, branch, skips, x):
        for up, block, skip in zip(branch["ups"], branch["blocks"], reversed(skips)):
            x = block(torch.cat([up(x), skip], dim=1))
        return branch["head"](x)

    def forward(self, x):
        skips = []
        for i, stage in enumerate(self.encoder):
            x = stage(x if i == 0 else self.pool(x))
            skips.append(x)
        bottom, skips = skips[-1], skips[:-1]
        return self._decode(self.lesion, skips, bottom), self._decode(self.bone, skips, bottom)


class JointLoss(nn.Module):
    """Weighted cross-entropy on the hotspot classes plus cross-entropy on manual skeleton views; masks are [B, 2, H, W]."""

    def __init__(self, lesion_weights=(1.0, 5.0, 5.0), bone_weight: float = 1.0, bone_ignore_index: int = -100):
        super().__init__()
        self.register_buffer("lesion_weights", torch.tensor(lesion_weights, dtype=torch.float32))
        self.bone_weight = bone_weight
        self.bone_ignore_index = bone_ignore_index

    def forward(self, logits, masks):
        lesion, bone = logits
        lesion_loss = torch.nn.functional.cross_entropy(lesion.float(), masks[:, 0], weight=self.lesion_weights)
        bone_target = masks[:, 1]
        if (bone_target != self.bone_ignore_index).any():
            bone_loss = torch.nn.functional.cross_entropy(bone.float(), bone_target, ignore_index=self.bone_ignore_index)
        else:
            bone_loss = bone.float().sum() * 0.0
        return lesion_loss + self.bone_weight * bone_loss


def build_joint_unet(cfg: dict, root: Path) -> Baseline:
    model = JointUNet(base=cfg["base"], depth=cfg["depth"])

    def forward(net, images, views):
        return net(images)

    def class_map(logits):
        return logits[0].float().argmax(dim=1)

    def predict(base, image, view):
        with torch.no_grad():
            return base.class_map(base.forward(base.model, image, None))[0].cpu().numpy()

    def predict_skeleton(base, image, view):
        with torch.no_grad():
            return base.forward(base.model, image, None)[1].float().argmax(dim=1)[0].cpu().numpy()

    return Baseline("joint_unet", model, JointLoss(tuple(cfg["lesion_weights"]), cfg["bone_weight"]), forward, class_map, predict,
                    predict_skeleton)


BUILDERS = {"bone_segnet": build_bone_segnet, "joint_unet": build_joint_unet}


def build(cfg: dict, root: Path) -> Baseline:
    return BUILDERS[cfg["model"]["name"]](cfg["model"], root)
