"""Detection head: the baseline soft-argmax head, fed with a multi-scale map.

Experiment H1 (flavien). The baseline head reads a single map, the one closest to
stride 8. On a ViT that is the last block (fine and deep); on ConvNeXt it is stage2,
only 6 blocks deep, so the head sees textures more than concepts, while the deep
stages (stage3, stage4) are ignored.

Here every level with stride >= 8 is normalized (BatchNorm), projected to `channels`
with a 1x1 conv, upsampled to the finest of these grids and summed: a 16x16 map (at
128 px) that is both fine and deep. The rest is the baseline head unchanged: conv trunk,
attention softmax over locations, box geometry and attention-pooled classifier.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleSoftArgmaxHead(nn.Module):
    def __init__(self, feature_info, num_classes, channels=128):
        super().__init__()
        levels = [f for f in feature_info if f["stride"] >= 8] or list(feature_info)
        self.names = [f["name"] for f in levels]   # high to low resolution: the first is the target grid
        self.lateral = nn.ModuleList([
            nn.Sequential(nn.BatchNorm2d(f["channels"]), nn.Conv2d(f["channels"], channels, 1)) for f in levels])
        self.trunk = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
        self.attention = nn.Conv2d(channels, 1, 1)
        self.geometry = nn.Conv2d(channels, 4, 1)   # offset x, offset y, width, height
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, feats):
        maps = [lat(feats[n]) for lat, n in zip(self.lateral, self.names)]
        size = maps[0].shape[-2:]
        x = sum(m if m.shape[-2:] == size else F.interpolate(m, size=size, mode="bilinear", align_corners=False)
                for m in maps)
        x = self.trunk(x)
        B, _, H, W = x.shape
        weights = self.attention(x).flatten(1).softmax(1)                     # (B, H*W)
        ys, xs = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij")
        g = self.geometry(x).flatten(2)                                        # (B, 4, H*W)
        cx = ((xs.flatten() + g[:, 0].sigmoid()) / W * weights).sum(1)       # cell + offset, in [0, 1]
        cy = ((ys.flatten() + g[:, 1].sigmoid()) / H * weights).sum(1)
        bw = (g[:, 2].sigmoid() * weights).sum(1)
        bh = (g[:, 3].sigmoid() * weights).sum(1)
        box = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1).clamp(0, 1)
        pooled = (x.flatten(2) * weights[:, None]).sum(2)                      # attention-pooled features
        return {"box": box, "logits": self.classifier(pooled)}


def build_head(feature_info, embed_dim, num_classes):
    return MultiScaleSoftArgmaxHead(feature_info, num_classes)
