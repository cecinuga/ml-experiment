"""Style augmentations: change how an image looks, never where things are, so the labels stay valid.

This is what makes training on one domain work in others (README, Results). Two kinds:

* Whole-image styles (random_style): one random mapping for the whole picture. A rule such as "red
  means ellipse" survives them, because the two classes still differ in every view.
* Per-region styles (class_wise_style, instance_wise_style): each class, or each object, gets its own
  random style. Colour then says nothing about the class, and only shape is left to learn from.

Every function takes images (B, 3, H, W), float in 0-1, returns the same shape (values may leave 0-1,
which the network accepts), and draws from torch's global random generator.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

MIN_BLOB_PX = 20            # a pasted unknown object smaller than this is skipped


@torch.no_grad()
def random_conv(x: torch.Tensor, blend: bool = True, layers: int = 4, width: int = 2) -> torch.Tensor:
    """GIN (Ouyang et al., 2021): a freshly random, shallow convolutional network per image.

    Its 1 x 1 and 3 x 3 kernels remap colour and texture and cannot move objects. The output keeps the
    image's energy (L2 norm). blend: mix it with the input by a random share, else return it alone.
    """
    b, c, h, w = x.shape
    y = x.reshape(1, b * c, h, w)               # one group per image: every image gets its own network
    c_in = c
    for i in range(layers):
        last = i == layers - 1
        c_out = c if last else c * width
        k = int(torch.randint(0, 2, (1,)).item()) * 2 + 1
        kernel = torch.randn(b * c_out, c_in, k, k) / (c_in * k * k) ** 0.5
        bias = torch.randn(b * c_out) * 0.1
        y = F.conv2d(y, kernel, bias, padding=k // 2, groups=b)
        if not last:
            y = F.leaky_relu(y, 0.2)
        c_in = c_out
    y = y.reshape(b, c, h, w)
    y = y / (y.flatten(1).norm(dim=1).view(b, 1, 1, 1) + 1e-6)
    y = y * x.flatten(1).norm(dim=1).view(b, 1, 1, 1)
    share = torch.rand(b, 1, 1, 1) if blend else torch.ones(1)
    return share * y + (1 - share) * x


@torch.no_grad()
def amplitude_mix(x: torch.Tensor, strength: float = 0.6, low_freq: float = 0.25) -> torch.Tensor:
    """Fourier amplitude mixing (FDA, FACT): low-frequency amplitude is style, phase is structure.

    Each image takes a random share (up to `strength`) of another image's amplitude, on the lowest
    `low_freq` of the frequencies, and keeps its own phase.
    """
    b, _, h, w = x.shape
    spectrum = torch.fft.fft2(x, norm="ortho")
    amplitude, phase = spectrum.abs(), spectrum.angle()
    other = torch.randperm(b)
    share = torch.rand(b, 1, 1, 1) * strength
    low = torch.zeros(h, w)
    dh, dw = int(h * low_freq / 2), int(w * low_freq / 2)
    low[h // 2 - dh:h // 2 + dh + 1, w // 2 - dw:w // 2 + dw + 1] = 1
    low = torch.fft.ifftshift(low)
    mixed = amplitude * (1 - share * low) + amplitude[other] * (share * low)
    return torch.fft.ifft2(mixed * torch.exp(1j * phase), norm="ortho").real


@torch.no_grad()
def photometric(x: torch.Tensor) -> torch.Tensor:
    """Per-image gamma, contrast, brightness and noise; for the whole batch, sometimes a blur or an inversion."""
    b = x.shape[0]
    low, high = x.amin(dim=(1, 2, 3), keepdim=True), x.amax(dim=(1, 2, 3), keepdim=True)
    z = (x - low) / (high - low + 1e-6)
    z = z.clamp_min(0) ** torch.exp(torch.randn(b, 1, 1, 1) * 0.4)
    z = z * (0.6 + 0.8 * torch.rand(b, 1, 1, 1)) + 0.3 * (torch.rand(b, 1, 1, 1) - 0.5)
    if torch.rand(1).item() < 0.5:
        z = F.avg_pool2d(z, 3, 1, 1)
    z = z + torch.randn_like(z) * 0.05 * torch.rand(b, 1, 1, 1)
    if torch.rand(1).item() < 0.3:              # inverted contrast: as strong as a change of sensor
        z = 1 - z
    return z


def random_style(x: torch.Tensor) -> torch.Tensor:
    """One whole-image style: a random chain of the three augmentations above."""
    if torch.rand(1).item() < 0.8:
        x = random_conv(x)
    if torch.rand(1).item() < 0.5:
        x = amplitude_mix(x)
    if torch.rand(1).item() < 0.8:
        x = photometric(x)
    return x


@torch.no_grad()
def class_wise_style(x: torch.Tensor, sem: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Every class region of sem (B, H, W) gets its own random style.

    The idea of Ouyang et al.'s IPA (2021), with the training labels instead of random smooth masks.
    """
    out = torch.zeros_like(x)
    for c in range(n_classes):
        out = out + (sem == c).unsqueeze(1).float() * photometric(random_conv(x, blend=False))
    return out


@torch.no_grad()
def instance_wise_style(x: torch.Tensor, inst: torch.Tensor, n_styles: int = 4) -> torch.Tensor:
    """Every object of inst (B, H, W), and the background, gets one of n_styles random styles.

    It breaks "same colour, same object". It also draws a colour edge between touching objects, a cue
    that is missing at test time when neighbours look alike, so training mixes it with class_wise_style.
    """
    styles = [photometric(random_conv(x, blend=False)) for _ in range(n_styles)]
    out = torch.zeros_like(x)
    for b in range(x.shape[0]):
        for k in torch.unique(inst[b]).tolist():
            style = styles[int(torch.randint(0, n_styles, (1,)).item())]
            out[b] += (inst[b] == k).float() * style[b]
    return out


def style_view(x: torch.Tensor, sem: torch.Tensor, inst: torch.Tensor, n_classes: int) -> torch.Tensor:
    """One training view: class-wise style (1 in 4), object-wise style (1 in 4) or a whole-image style."""
    r = torch.rand(1).item()
    if r < 0.25:
        return class_wise_style(x, sem, n_classes)
    if r < 0.5:
        return instance_wise_style(x, inst)
    return random_style(x)


@torch.no_grad()
def paste_unknown(x: torch.Tensor, sem: torch.Tensor, inst: torch.Tensor, unknown_class: int,
                  p: float = 0.5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Teach "an object, but none of the known classes" without any extra label.

    With probability p per image, pastes one random smooth blob as a normal object of class
    unknown_class. Half of the blobs borrow the colour of an object in the image, so colour cannot give
    them away. Returns new (x, sem, inst). Apply it before the style augmentation.
    """
    x, sem, inst = x.clone(), sem.clone(), inst.clone()
    b, c, h, w = x.shape
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    waves = torch.arange(2, 6).view(-1, 1, 1)   # the outline is a circle plus four random waves
    for i in range(b):
        if torch.rand(1).item() > p:
            continue
        u = torch.rand(4).tolist()
        cy, cx, radius_px = u[0] * h, u[1] * w, (0.08 + 0.10 * u[2]) * min(h, w)
        angle, dist = torch.atan2(yy - cy, xx - cx), ((yy - cy) ** 2 + (xx - cx) ** 2).sqrt()
        amplitude = torch.rand(4, 1, 1) * 0.3
        phase = torch.rand(4, 1, 1) * 6.2832
        blob = dist <= radius_px * (1 + (amplitude * torch.cos(waves * angle + phase)).sum(0))
        if blob.sum() < MIN_BLOB_PX:
            continue
        ids = inst[i].unique()
        ids = ids[ids > 0]
        if u[3] < 0.5 and len(ids):
            donor = inst[i] == ids[torch.randint(len(ids), (1,)).item()]
            colour = x[i][:, donor].mean(1)
        else:
            colour = torch.rand(c)
        x[i][:, blob] = colour[:, None] + 0.03 * torch.randn(c, int(blob.sum()))
        sem[i][blob], inst[i][blob] = unknown_class, inst[i].max() + 1
    return x, sem, inst
