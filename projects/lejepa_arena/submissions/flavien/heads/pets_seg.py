"""Segmentation head: the baseline FPN decoder with every level normalized first.

Experiment H1 (flavien). On ConvNeXt the four stage maps have very different scales
(std 0.21 / 0.49 / 1.37 / 0.74 from stage1 to stage4, with outlier channels up to ~100),
so the baseline FPN, which sums the levels as they come, is dominated by a few loud
channels. The only change from the baseline head: a BatchNorm on each level before its
1x1 lateral convolution. Everything else (top-down sum, smoothing, classifier) is the same.
"""
import torch.nn as nn
import torch.nn.functional as F


class NormFPNHead(nn.Module):
    def __init__(self, feature_info, num_classes, channels=64):
        super().__init__()
        self.names = [f["name"] for f in feature_info]
        self.norms = nn.ModuleList([nn.BatchNorm2d(f["channels"]) for f in feature_info])
        self.lateral = nn.ModuleList([nn.Conv2d(f["channels"], channels, 1) for f in feature_info])
        self.smooth = nn.Conv2d(channels, channels, 3, padding=1)
        self.classifier = nn.Sequential(
            nn.ReLU(inplace=True), nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True), nn.Conv2d(channels, num_classes, 1))

    def forward(self, feats):
        laterals = [conv(norm(feats[n])) for norm, conv, n in zip(self.norms, self.lateral, self.names)]
        fused = laterals[-1]
        for lat in reversed(laterals[:-1]):  # top-down: coarse to fine
            fused = lat + F.interpolate(fused, size=lat.shape[-2:], mode="nearest")
        return self.classifier(self.smooth(fused))


def build_head(feature_info, embed_dim, num_classes):
    return NormFPNHead(feature_info, num_classes)
