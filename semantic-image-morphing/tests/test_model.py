"""The network has the shapes of the specification."""

from __future__ import annotations

import torch

from morphing.model import BetaVAE


def shapes(module, x):
    """The output shape of each of a Sequential's parts, without the batch."""
    out = []
    for part in module:
        x = part(x)
        out.append(tuple(x.shape[1:]))
    return out


def test_shapes_are_those_of_the_specification():
    """Section 4, both tables, row by row."""
    net = BetaVAE()
    x = torch.zeros(2, 3, 64, 64)
    assert shapes(net.encoder.blocks, x) == [(32, 32, 32), (64, 16, 16), (128, 8, 8), (256, 4, 4)]
    mu, logvar = net.encode(x)
    assert mu.shape == logvar.shape == (2, 128) and net.encoder.mean.in_features == 4096
    h = net.decoder.project(mu)
    assert h.shape == (2, 256, 4, 4)
    assert shapes(net.decoder.blocks, h) == [(128, 8, 8), (64, 16, 16), (32, 32, 32)]
    assert net.decode(mu).shape == x.shape


def test_128_pixels_take_one_more_block():
    net = BetaVAE(image_size=128, latent_dim=256)
    x_hat, mu, logvar = net(torch.zeros(2, 3, 128, 128))
    assert len(net.encoder.blocks) == 5 and x_hat.shape == (2, 3, 128, 128) and mu.shape == logvar.shape == (2, 256)


def test_output_stays_in_range(net):
    out = net.decode(100 * torch.randn(8, 6))
    assert out.min() >= -1 and out.max() <= 1 and out.std() > 0.1


def test_reparameterisation_draws_from_the_cloud():
    torch.manual_seed(0)
    mu, logvar = torch.tensor([2.0, -1.0]).expand(200_000, 2), torch.tensor([0.0, -2.0]).expand(200_000, 2)
    z = BetaVAE.reparameterize(mu, logvar)
    # the standard error of a mean of 200,000 draws is 0.002
    assert torch.allclose(z.mean(0), mu[0], atol=0.01) and torch.allclose(z.std(0), (logvar[0] / 2).exp(), atol=0.01)


def test_codes_do_not_depend_on_chance_or_on_the_batch(net):
    x = torch.rand(4, 3, 32, 32) * 2 - 1
    mu, _ = net.encode(x)
    assert torch.equal(mu, net.encode(x)[0])
    assert torch.allclose(net.encode(x[:1])[0], mu[:1], atol=1e-5)


def test_every_weight_learns():
    net = BetaVAE(32, 6, 4)
    x_hat, mu, logvar = net(torch.randn(8, 3, 32, 32))
    (x_hat.square().sum() + mu.square().sum() + logvar.exp().sum()).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
