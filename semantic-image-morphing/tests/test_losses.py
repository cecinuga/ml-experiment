"""The loss, against known answers, and why its units matter."""

from __future__ import annotations

import pytest
import torch
from torch.distributions import Normal, kl_divergence

from morphing.losses import PerceptualDistance, _cosine, beta_at, kl_per_dimension, squared_error


def test_squared_error_sums_over_the_picture_and_averages_over_the_batch():
    x = torch.zeros(5, 3, 8, 8)
    assert squared_error(x + 0.5, x).item() == pytest.approx(3 * 8 * 8 * 0.25)


def test_kl_is_the_one_of_torch():
    torch.manual_seed(0)
    mu, logvar = torch.randn(64, 7), torch.randn(64, 7)
    expected = kl_divergence(Normal(mu, (logvar / 2).exp()), Normal(0, 1))
    assert torch.allclose(kl_per_dimension(mu, logvar), expected.mean(0), rtol=1e-5)


def test_kl_of_the_prior_is_zero():
    assert kl_per_dimension(torch.zeros(3, 4), torch.zeros(3, 4)).sum() == 0


def test_beta_grows_in_a_line_and_then_stays():
    at = [beta_at(epoch, 100, 4.0, 0.2) for epoch in (0, 5, 10, 20, 21, 99)]
    assert at == pytest.approx([0, 1, 2, 4, 4, 4])
    assert beta_at(0, 100, 4.0, 0.0) == 4.0


def test_beta_of_one_needs_the_sum_and_collapses_with_the_mean():
    """The best model a single useful number allows: x = a * z in each of n pixels, with z known up to the noise s^2.

    With an error of (1 - r) n v after spending -log(1 - r) / 2 nats, spending pays while the first nat saves more
    than beta: 2 n v > beta for the sum, 2 v > beta for the mean. Pixels in [-1, 1] have v <= 1 and photos about 0.3."""
    variance, pixels, r = 0.3, 3 * 64 * 64, torch.linspace(0, 0.999, 1000)
    nats = -0.5 * torch.log1p(-r)

    def best_share(error_of_the_mean_picture: float, beta: float) -> float:
        return r[(error_of_the_mean_picture * (1 - r) + beta * nats).argmin()].item()

    assert best_share(variance * pixels, beta=1.0) > 0.99                   # sum: the code is used to the full
    assert best_share(variance, beta=1.0) == 0.0                            # mean: collapsed, the code says nothing
    assert best_share(variance, beta=1.0 / pixels) > 0.99                   # mean, with beta in its units: the same


@pytest.fixture(scope="module")
def distance():
    torch.manual_seed(0)
    return PerceptualDistance(pretrained=False)


def test_perceptual_distance_grows_with_the_blur(distance):
    torch.manual_seed(0)
    x = torch.rand(2, 3, 32, 32) * 2 - 1
    soft = [x] + [torch.nn.functional.avg_pool2d(torch.nn.functional.pad(x, [k // 2] * 4, "reflect"), k, 1)
                  for k in (3, 5)]
    values = [distance(s, x).item() for s in soft]
    assert abs(values[0]) < 1e-5 and 0.01 < values[1] < values[2] <= 2


def test_perceptual_distance_trains_the_picture_and_not_vgg(distance):
    x = (torch.rand(2, 3, 32, 32) * 2 - 1).requires_grad_()
    distance(x, torch.zeros(2, 3, 32, 32)).backward()
    assert x.grad.abs().sum() > 0 and all(p.grad is None for p in distance.parameters())


def test_nothing_seen_twice_is_no_difference():
    """Two feature maps of zeros are equal, and must not send NaN back."""
    a = torch.zeros(1, 4, 2, 2, requires_grad=True)
    cosine = _cosine(a, torch.zeros(1, 4, 2, 2))
    cosine.sum().backward()
    assert torch.allclose(cosine, torch.ones(1, 2, 2)) and torch.isfinite(a.grad).all()
    b = torch.randn(2, 8, 5, 5, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(_cosine(b, 3 * b), torch.ones(2, 5, 5)) and torch.allclose(_cosine(b, -b), -torch.ones(2, 5, 5))
