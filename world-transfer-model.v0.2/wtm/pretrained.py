"""The pretrained networks, frozen: convolutions only, no attention, no squeeze-and-excitation.

* TAEF1 (Ollin Boer Bohan, MIT licence): a tiny autoencoder with the latent space of FLUX.1's, 16 numbers for every 8 x 8
  pixels. Its decoder is the document's Decoder, and its encoder the document's TransformEncoder, Enc_T. It was distilled
  from an autoencoder and is one itself: nothing here denoises.
* MobileNetV2 (torchvision, BSD licence; ImageNet): what an entity looks like, 1,280 numbers, the raw material of its
  purpose.

Weights are downloaded once, into pretrained/, and checked against their hash.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

FOLDER = Path(__file__).resolve().parents[1] / "pretrained"
TAESD_URL = "https://raw.githubusercontent.com/madebyollin/taesd/fdbae2df989db95761f482efb8977e1182fb68d2/"
FILES = {  # name: (address, first characters of its SHA-256)
    "taef1_encoder.pth": (TAESD_URL + "taef1_encoder.pth", "1d1ad34546aea0ed"),
    "taef1_decoder.pth": (TAESD_URL + "taef1_decoder.pth", "beae86f2eeaf0cea"),
    "mobilenet_v2.pth": ("https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth", "7ebf99e0"),
}
LATENT_CHANNELS = 16
STRIDE = 8                      # pixels per latent cell
FEATURES = 1280                 # of MobileNetV2


def weights(name: str) -> Path:
    """The file of a pretrained network, downloaded if it is not there."""
    url, digest = FILES[name]
    path = FOLDER / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        print(f"downloading {url}", flush=True)
        torch.hub.download_url_to_file(url, str(path), hash_prefix=digest, progress=False)
    return path


def half_precision(wanted: str, device: torch.device) -> bool:
    """Whether to compute in bfloat16. "auto": where the hardware has instructions for it, elsewhere it would be slower."""
    if wanted != "auto":
        return wanted == "bfloat16"
    if device.type == "cuda":
        return torch.cuda.is_bf16_supported(including_emulation=False)
    return bool(torch.cpu.get_capabilities().get("amx_bf16"))


def _conv(cin: int, cout: int, **kw) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, 3, padding=1, **kw)


class _Block(nn.Module):
    """TAESD's residual block. Attribute names are those of the published weights."""

    def __init__(self, dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(_conv(dim, dim), nn.ReLU(), _conv(dim, dim), nn.ReLU(), _conv(dim, dim))
        self.fuse = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        return self.fuse(self.conv(x) + x)


class _Clamp(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return torch.tanh(x / 3) * 3


def _down() -> list[nn.Module]:
    return [_conv(64, 64, stride=2, bias=False), _Block(), _Block(), _Block()]


def _up() -> list[nn.Module]:
    return [_Block(), _Block(), _Block(), nn.Upsample(scale_factor=2), _conv(64, 64, bias=False)]


def _freeze(net: nn.Module) -> nn.Module:
    return net.eval().requires_grad_(False).to(memory_format=torch.channels_last)


class Autoencoder(nn.Module):
    """TAEF1: pictures to latents and back. half: compute in bfloat16."""

    def __init__(self, pretrained: bool = True, half: bool = False):
        super().__init__()
        self.half = half
        self.encoder = nn.Sequential(_conv(3, 64), _Block(), *_down(), *_down(), *_down(), _conv(64, LATENT_CHANNELS))
        self.decoder = nn.Sequential(_Clamp(), _conv(LATENT_CHANNELS, 64), nn.ReLU(), *_up(), *_up(), *_up(), _Block(),
                                     _conv(64, 3))
        if pretrained:
            for name in ("encoder", "decoder"):
                getattr(self, name).load_state_dict(torch.load(weights(f"taef1_{name}.pth"), weights_only=True))
        _freeze(self)

    @property
    def device(self) -> torch.device:
        return self.encoder[0].weight.device

    def encode(self, picture: Tensor) -> Tensor:
        """(B, 3, H, W) sRGB in 0-1 -> (B, 16, H/8, W/8)."""
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.half):
            return self.encoder(picture.to(self.device, memory_format=torch.channels_last)).float()

    def decode(self, latent: Tensor) -> Tensor:
        """(B, 16, h, w) -> (B, 3, 8h, 8w), sRGB, about 0-1."""
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.half):
            return self.decoder(latent.to(self.device, memory_format=torch.channels_last)).float()


class Appearance(nn.Module):
    """What a picture shows, as MobileNetV2 sees it: (B, 3, H, W) sRGB in 0-1 -> (B, 1280)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import mobilenet_v2

        net = mobilenet_v2()
        if pretrained:
            net.load_state_dict(torch.load(weights("mobilenet_v2.pth"), weights_only=True))
        self.features = net.features
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))
        _freeze(self)

    def forward(self, x: Tensor) -> Tensor:
        x = ((x - self.mean) / self.std).to(memory_format=torch.channels_last)
        return self.features(x).mean((2, 3))
