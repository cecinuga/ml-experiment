"""The training objective: the negative ELBO with a weight beta on the KL divergence (specification, section 5).

    loss = squared error + perceptual weight * perceptual distance + beta * KL

All three are sums over the numbers of a picture, averaged over the batch, and the units matter. A decoder that answers
with a Gaussian of variance s^2 around its picture has the negative log-likelihood |x - x_hat|^2 / (2 s^2) + constant,
so with the squared error at weight 1, beta is 2 s^2: it says how much error per pixel the model should call noise.
With the *mean* error instead of the sum the same model has beta / (3 S^2), 1/12,288 for a picture of 64. Beta = 1 on
the mean asks for a decoder with a noise of 78 on a scale from -1 to 1, and the posterior collapses at once
(`tests/test_losses.py`).

The perceptual distance is an average over the picture, about 0.1 to 1, so it is multiplied by the same 3 S^2. Without
that, a weight of 0.1 to 1 would add less than a thousandth to the loss.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)      # what VGG16 was trained with
TEXTURE_LAYERS = (3, 8, 15)         # of VGG16's `features`: relu1_2, relu2_2, relu3_3. Edges, fur, small parts


def squared_error(x_hat: Tensor, x: Tensor) -> Tensor:
    """Summed over a picture's numbers, averaged over the batch."""
    return (x_hat - x).square().sum() / len(x)


def kl_per_dimension(mu: Tensor, logvar: Tensor) -> Tensor:
    """(d,) nats: how far each latent number's cloud is from N(0, 1), averaged over the batch. Their sum is the KL
    divergence of the loss. A dimension near 0 says the same about every picture: it is not used."""
    return -0.5 * (1 + logvar - mu.square() - logvar.exp()).mean(0)


def beta_at(epoch: float, epochs: int, beta: float, warmup: float) -> float:
    """The KL weight at a moment of the training (`epoch` counts from 0 and may be a fraction): from 0 up to `beta` in
    a straight line over the first `warmup` share of the epochs. Starting at 0 lets the codes become useful before
    they have to be cheap."""
    return beta * min(1.0, epoch / (warmup * epochs)) if warmup else beta


class PerceptualDistance(nn.Module):
    """How different two pictures look to VGG16, averaged over three layers: LPIPS (Zhang et al., 2018) without its
    learned layer weights.

    A blurred fur and the true one differ little in squared error and a lot here. At each layer the feature vectors of
    a pixel are scaled to length 1, so that the loud layers do not drown the others, and compared by squared distance:
    0 = same direction, 2 = nothing in common. That distance is 2 - 2 cos, which needs no scaled copies of the maps and
    made a training step 15% faster. The network is frozen; gradients reach only the pictures.
    """

    def __init__(self, pretrained: bool = True) -> None:
        """pretrained: torchvision's ImageNet weights (528 MB, downloaded once). False = random ones, for tests."""
        from torchvision.models import VGG16_Weights, vgg16

        super().__init__()
        self.features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None).features[
            :TEXTURE_LAYERS[-1] + 1]
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN)[:, None, None])
        self.register_buffer("std", torch.tensor(IMAGENET_STD)[:, None, None])
        self.eval().requires_grad_(False)

    def _layers(self, x: Tensor) -> list[Tensor]:
        h, found = ((x + 1) / 2 - self.mean) / self.std, []
        for i, layer in enumerate(self.features):
            h = layer(h)
            if i in TEXTURE_LAYERS:
                found.append(h)
        return found

    def forward(self, x_hat: Tensor, x: Tensor) -> Tensor:
        """Pictures (B, 3, S, S) in [-1, 1] -> their mean distance, a scalar from 0 to 2."""
        with torch.no_grad():
            target = self._layers(x)
        return torch.stack([(2 - 2 * _cosine(a.float(), b.float())).mean()
                            for a, b in zip(self._layers(x_hat), target)]).mean()


def _cosine(a: Tensor, b: Tensor) -> Tensor:
    """(B, H, W) cosine between the feature vectors of two maps (B, C, H, W); 1 where both are zero."""
    return ((a * b).sum(1) + 1e-6) / (a.square().sum(1) * b.square().sum(1)).clamp_min(1e-12).sqrt()
