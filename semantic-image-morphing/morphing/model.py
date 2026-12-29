"""The convolutional beta-VAE of docs/specification.md, section 4.

The encoder does not answer with a point but with a cloud: a mean and a variance for each of the d latent numbers. The
decoder is trained on random points of that cloud, so neighbours of a code must decode to nearly the same picture. That
is what makes the space between two codes walkable, and an ordinary autoencoder lacks it.

* Every block changes the resolution by exactly 2, down to 4 x 4, so a picture of 64 needs 4 blocks and one of 128
  needs 5. The first block has `width` channels and each one after it twice as many.
* The decoder doubles the size with nearest-neighbour upsampling and then convolves. A transposed convolution with
  stride covers some output pixels more often than others, which shows as a checkerboard (Odena et al., 2016).
* Convolutions before a batch norm have no bias: the norm subtracts it again.
"""

from __future__ import annotations

from itertools import pairwise
from math import log2

import torch
from torch import Tensor, nn

GRID = 4                                                    # side of the last feature map
LEAK = 0.2


def widths(image_size: int, width: int) -> list[int]:
    """Channels after each block of the encoder: 32, 64, 128, 256 for a picture of 64."""
    return [width * 2**i for i in range(int(log2(image_size // GRID)))]


def down(channels_in: int, channels_out: int) -> nn.Sequential:
    """(B, in, H, W) -> (B, out, H/2, W/2)."""
    return nn.Sequential(nn.Conv2d(channels_in, channels_out, 4, 2, 1, bias=False), nn.BatchNorm2d(channels_out),
                         nn.LeakyReLU(LEAK))


def up(channels_in: int, channels_out: int) -> nn.Sequential:
    """(B, in, H, W) -> (B, out, 2H, 2W)."""
    return nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(channels_in, channels_out, 3, 1, 1, bias=False),
                         nn.BatchNorm2d(channels_out), nn.LeakyReLU(LEAK))


class Encoder(nn.Module):
    """Pictures (B, 3, S, S) in [-1, 1] -> mean and log-variance of their codes, (B, d) each."""

    def __init__(self, image_size: int = 64, latent_dim: int = 128, width: int = 32) -> None:
        super().__init__()
        channels = [3, *widths(image_size, width)]
        self.blocks = nn.Sequential(*(down(a, b) for a, b in pairwise(channels)))
        self.mean = nn.Linear(channels[-1] * GRID**2, latent_dim)
        self.logvar = nn.Linear(channels[-1] * GRID**2, latent_dim)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h = self.blocks(x).flatten(1)
        return self.mean(h), self.logvar(h)


class Decoder(nn.Module):
    """Codes (B, d) -> pictures (B, 3, S, S) in [-1, 1]."""

    def __init__(self, image_size: int = 64, latent_dim: int = 128, width: int = 32) -> None:
        super().__init__()
        channels = widths(image_size, width)[::-1]
        self.project = nn.Sequential(nn.Linear(latent_dim, channels[0] * GRID**2),
                                     nn.Unflatten(1, (channels[0], GRID, GRID)))
        self.blocks = nn.Sequential(*(up(a, b) for a, b in pairwise(channels)))
        self.paint = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(channels[-1], 3, 3, 1, 1), nn.Tanh())

    def forward(self, z: Tensor) -> Tensor:
        return self.paint(self.blocks(self.project(z)))


class BetaVAE(nn.Module):
    """Encoder, reparameterisation, decoder."""

    def __init__(self, image_size: int = 64, latent_dim: int = 128, width: int = 32) -> None:
        super().__init__()
        self.encoder = Encoder(image_size, latent_dim, width)
        self.decoder = Decoder(image_size, latent_dim, width)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Mean and log-variance, (B, d) each. The mean alone is the picture's code when morphing."""
        return self.encoder(x)

    @staticmethod
    def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
        """A random point of each cloud. The randomness comes in from outside, as a factor, so the gradient can pass
        through mu and logvar."""
        return mu + (0.5 * logvar).exp() * torch.randn_like(mu)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """(reconstruction from a random point, mean, log-variance)."""
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar
