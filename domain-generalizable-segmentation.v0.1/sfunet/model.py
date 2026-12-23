"""SF-InstUNet: a U-Net whose skip connections are "style firewalls", with heads that separate instances.

Why it exists: a U-Net trained in one domain leans on that domain's look (colour, contrast, texture),
which reaches the output almost untouched through the shallow skips. Design rules:

* Style is mostly per-channel mean and spread, so it is removed (instance normalisation) and
  perturbed (DSU) where it lives: the first encoder stages and the skips.
* The blend of each firewall is a learned constant, one per channel, never a function of the input:
  the same kind of parameter as a BatchNorm scale, not attention.
* The decoder uses GroupNorm: no running statistics that go stale in a new domain.
* Centres and offsets depend on geometry only, so they are read BEFORE the full-resolution skip, the
  most style-laden one, is merged. Only the pixel-accurate heads see that skip.

SFInstUNet(dg=False, geo_tap="full") is the baseline: a plain U-Net with the same heads.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

OFFSET_SCALE_PX = 10.0                      # offsets are predicted in units of 10 px, so the head works near 1
FIREWALL_INIT = (0.9, 0.7, 0.5)             # share of instance norm each skip starts with, shallow first: so is style
CENTRE_BIAS = -2.0                          # the heatmap starts at sigmoid(-2) = 0.12: "no centres here"


def group_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, channels), channels)


class IBN(nn.Module):
    """IBN-Net's layer (Pan et al., 2018): instance norm on half of the channels, batch norm on the rest.

    Instance norm removes each image's own mean and spread (style); batch norm keeps what tells
    images apart.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.n_in = channels // 2
        self.inorm = nn.InstanceNorm2d(self.n_in, affine=True)
        self.bnorm = nn.BatchNorm2d(channels - self.n_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = torch.split(x, [self.n_in, x.shape[1] - self.n_in], dim=1)
        return torch.cat([self.inorm(a), self.bnorm(b)], dim=1)


NORMS = {"bn": nn.BatchNorm2d, "ibn": IBN, "gn": group_norm}


class DSU(nn.Module):
    """Domain shifts with uncertainty (Li et al., ICLR 2022): random, plausible styles in feature space.

    Each image's channel mean and spread are resampled around their value, with the batch's own
    variation of those statistics as the standard deviation. The identity in eval mode, with
    probability 1 - p, and on a batch of one.
    """

    def __init__(self, p: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.p, self.eps = p, eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or torch.rand(1).item() > self.p or x.shape[0] < 2:
            return x
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = (x.var(dim=(2, 3), keepdim=True) + self.eps).sqrt()
        normalised = (x - mean) / std
        mean_spread = (mean.var(dim=0, keepdim=True) + self.eps).sqrt()
        std_spread = (std.var(dim=0, keepdim=True) + self.eps).sqrt()
        new_mean = mean + torch.randn_like(mean) * mean_spread
        new_std = std + torch.randn_like(std) * std_spread
        return normalised * new_std + new_mean


class SkipFirewall(nn.Module):
    """This project's own block: what a skip connection may carry from the encoder to the decoder.

    out = a * IN(x) + (1 - a) * x, with a = sigmoid(w), one learned constant per channel; then DSU;
    then, in training, the whole skip of an image is dropped with probability p_drop, so the decoder
    must also be able to segment from the deep path alone.
    """

    def __init__(self, channels: int, init_in: float, p_drop: float):
        super().__init__()
        self.w = nn.Parameter(torch.full((1, channels, 1, 1), float(torch.logit(torch.tensor(init_in)))))
        self.inorm = nn.InstanceNorm2d(channels, affine=False)
        self.dsu = DSU()
        self.p_drop = p_drop

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.sigmoid(self.w)
        x = self.dsu(a * self.inorm(x) + (1 - a) * x)
        if self.training and self.p_drop > 0:
            keep = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) > self.p_drop).float()
            x = x * keep / (1 - self.p_drop)
        return x


class ResBlock(nn.Module):
    """Two 3 x 3 convolutions with a residual path. IBN, if asked for, only after the first (as IBN-Net does)."""

    def __init__(self, c_in: int, c_out: int, norm: str):
        super().__init__()
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
        self.n1 = NORMS[norm](c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.n2 = NORMS["bn" if norm == "ibn" else norm](c_out)
        self.proj = nn.Conv2d(c_in, c_out, 1, bias=False) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.n1(self.c1(x)))
        return F.relu(self.n2(self.c2(h)) + self.proj(x))


class Encoder(nn.Module):
    """One ResBlock per level, max-pooled in between. dg=True: IBN and DSU in the first two, where style lives."""

    def __init__(self, in_ch: int, widths: tuple[int, ...], dg: bool):
        super().__init__()
        norms = ["ibn" if dg and i < 2 else "bn" for i in range(len(widths))]
        self.stem = ResBlock(in_ch, widths[0], norms[0])
        self.stages = nn.ModuleList(ResBlock(widths[i - 1], widths[i], norms[i]) for i in range(1, len(widths)))
        self.dsu = nn.ModuleList(DSU() if dg and i < 2 else nn.Identity() for i in range(len(widths)))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Feature maps from full resolution down to 1 / 2^(levels - 1)."""
        feats = [self.dsu[0](self.stem(x))]
        for stage, dsu in zip(self.stages, self.dsu[1:]):
            feats.append(dsu(stage(F.max_pool2d(feats[-1], 2))))
        return feats


class UpBlock(nn.Module):
    """Upsample to the skip's size, concatenate, one ResBlock."""

    def __init__(self, c_in: int, c_skip: int, c_out: int):
        super().__init__()
        self.block = ResBlock(c_in + c_skip, c_out, "gn")

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, skip], dim=1))


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling (DeepLabv3): context at several dilations, for images larger than the scenes here.

    The pooling branch is a plain global average copied to every pixel, not an input-dependent weighting.
    """

    def __init__(self, channels: int, rates: tuple[int, ...] = (1, 6, 12, 18)):
        super().__init__()

        def branch(rate: int) -> nn.Sequential:
            kernel, padding = (1, 0) if rate == 1 else (3, rate)
            return nn.Sequential(nn.Conv2d(channels, channels, kernel, padding=padding, dilation=rate, bias=False),
                                 group_norm(channels), nn.ReLU(inplace=True))

        self.branches = nn.ModuleList(branch(r) for r in rates)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(nn.Conv2d(channels * (len(rates) + 1), channels, 1, bias=False),
                                  group_norm(channels), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [branch(x) for branch in self.branches]
        outs.append(self.pool(x).expand(-1, -1, *x.shape[-2:]))
        return self.fuse(torch.cat(outs, 1))


class SFInstUNet(nn.Module):
    """The network. Fully convolutional: any H and W that 2^(levels - 1) divides.

    n_classes: semantic classes, background included (class 0).
    widths: channels per level, four levels.
    dg: the domain-generalisation parts (IBN, DSU, skip firewalls). False: a plain U-Net.
    geo_tap: where centres and offsets are read, "half" (before the full-resolution skip) or "full".
    p_skip_drop: how often a firewall drops an image's whole skip in training.
    aspp: dilated context at the bottleneck, for images much larger than the 64 px scenes.
    """

    def __init__(self, n_classes: int, widths: tuple[int, ...] = (16, 32, 64, 128), dg: bool = True,
                 geo_tap: str = "half", p_skip_drop: float = 0.2, aspp: bool = False):
        super().__init__()
        assert geo_tap in ("half", "full") and len(widths) == len(FIREWALL_INIT) + 1
        # the order in which modules are built fixes the random initial weights: keep it
        self.aspp = ASPP(widths[-1]) if aspp else nn.Identity()
        self.geo_tap = geo_tap
        self.enc = Encoder(3, widths, dg)
        self.firewalls = nn.ModuleList(SkipFirewall(w, a, p_skip_drop) if dg else nn.Identity()
                                       for w, a in zip(widths, FIREWALL_INIT))
        self.ups = nn.ModuleList(UpBlock(widths[i + 1], widths[i], widths[i]) for i in reversed(range(len(widths) - 1)))
        self.seg = nn.Conv2d(widths[0], n_classes, 1)
        self.sdm = nn.Conv2d(widths[0], 1, 1)
        geo_ch = widths[1] if geo_tap == "half" else widths[0]
        self.geo = nn.Sequential(nn.Conv2d(geo_ch, geo_ch, 3, padding=1, bias=False), group_norm(geo_ch),
                                 nn.ReLU(inplace=True))
        self.heat = nn.Conv2d(geo_ch, 1, 1)
        self.off = nn.Conv2d(geo_ch, 2, 1)
        nn.init.constant_(self.heat.bias, CENTRE_BIAS)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x: (B, 3, H, W) float images in 0-1. Returns, at full resolution unless noted:

        logits (B, n_classes, H, W); sdm (B, 1, H, W), signed distance to the pixel's own object outline
        in -1 to 1, negative inside; heat (B, 1, H, W), centre probability; off (B, 2, H, W), the (dy, dx)
        in px from a pixel to its object's centre; and, for the consistency losses, bottleneck (the
        deepest features) and shallow (the first encoder level).
        """
        feats = self.enc(x)
        bottleneck = self.aspp(feats[-1])
        h = bottleneck
        for i, up in zip(reversed(range(len(self.ups))), self.ups):
            before_last_skip = h
            h = up(h, self.firewalls[i](feats[i]))
        g = self.geo(before_last_skip if self.geo_tap == "half" else h)
        heat = torch.sigmoid(self._full_size(self.heat(g), x))
        off = self._full_size(self.off(g), x) * OFFSET_SCALE_PX
        return {"logits": self.seg(h), "sdm": torch.tanh(self.sdm(h)), "heat": heat, "off": off,
                "bottleneck": bottleneck, "shallow": feats[0]}

    @staticmethod
    def _full_size(maps: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(maps, size=x.shape[-2:], mode="bilinear", align_corners=False)
