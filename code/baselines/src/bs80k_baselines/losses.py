"""Losses of the baselines, written from the released training code of each paper.

Bone-Segnet: repositories/bone-segnet/trainnet.py, `CombinedLoss` = 0.60 Focal Tversky + 0.25 Dice + 0.15 weighted BCE on sigmoid outputs
(Focal Tversky alpha 0.25, beta 0.75, gamma 1.0; BCE positive weight 3.0).
"""
import torch
import torch.nn.functional as F
from torch import nn


class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.25, beta=0.75, gamma=1.0, smooth=1e-6):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits).flatten(1)
        targets = targets.flatten(1)
        tp = (probs * targets).sum(1)
        fp = ((1.0 - targets) * probs).sum(1)
        fn = (targets * (1.0 - probs)).sum(1)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return torch.pow(1.0 - tversky, self.gamma).mean()


class BinaryDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits).flatten(1)
        targets = targets.flatten(1)
        intersection = (probs * targets).sum(1)
        union = probs.sum(1) + targets.sum(1)
        return (1.0 - (2.0 * intersection + self.smooth) / (union + self.smooth)).mean()


class BoneSegnetLoss(nn.Module):
    """The single-class loss of Bone-Segnet, averaged over the benign and malignant sigmoid channels (targets: mask == 1, mask == 2)."""

    def __init__(self, weight_ft=0.60, weight_dice=0.25, weight_bce=0.15, alpha=0.25, beta=0.75, gamma=1.0, pos_weight=3.0):
        super().__init__()
        self.ft = FocalTverskyLoss(alpha, beta, gamma)
        self.dice = BinaryDiceLoss()
        self.weights = (weight_ft, weight_dice, weight_bce)
        self.register_buffer("pos_weight", torch.tensor([pos_weight]))

    def forward(self, logits, mask):
        total = 0.0
        for channel, value in enumerate((1, 2)):
            target = (mask == value).float().unsqueeze(1)
            out = logits[:, channel:channel + 1].float()
            bce = F.binary_cross_entropy_with_logits(out, target, pos_weight=self.pos_weight)
            total = total + self.weights[0] * self.ft(out, target) + self.weights[1] * self.dice(out, target) + self.weights[2] * bce
        return total / 2
