import torch

from bringitback import losses
from bringitback.model import DoNothing, Generator, PatchDiscriminator


def test_untrained_generator_returns_the_input():
    G = Generator().eval()
    x = torch.randn(2, 3, 64, 96)
    pred, logits = G(x, torch.randn(2, 16))
    assert torch.equal(pred, x) and logits.shape == (2, 1, 64, 96) and logits.abs().max() == 0


def test_noise_changes_the_output_once_trained():
    G = Generator().eval()
    torch.nn.init.normal_(G.head.weight, std=0.1)
    x = torch.randn(1, 3, 32, 32).expand(2, -1, -1, -1)
    pred, _ = G(x, torch.randn(2, 16))
    assert (pred[0] - pred[1]).abs().max() > 1e-4
    G0 = Generator(z_dim=0).eval()
    assert sum(p.numel() for p in G0.parameters()) < sum(p.numel() for p in G.parameters())


def test_discriminator_and_do_nothing_shapes():
    assert PatchDiscriminator()(torch.randn(2, 3, 128, 128), torch.randn(2, 3, 128, 128)).shape == (2, 1, 14, 14)
    x = torch.randn(2, 3, 32, 32)
    pred, logits = DoNothing()(x)
    assert torch.equal(pred, x) and (torch.sigmoid(logits) < 1e-3).all()


def test_reconstruction_weights_the_damage():
    y, m = torch.zeros(2, 3, 8, 8), torch.zeros(2, 1, 8, 8)
    m[:, :, :4] = 1
    assert losses.reconstruction(y, y, m).abs().max() == 0
    inside, outside = y.clone(), y.clone()
    inside[:, :, :4] += 1
    outside[:, :, 4:] += 1
    assert (losses.reconstruction(inside, y, m) > 5 * losses.reconstruction(outside, y, m)).all()


def test_diversity_loss():
    m = torch.zeros(3, 1, 8, 8)
    m[:2, :, :4] = 1                                                     # third photo is intact
    z1, z2 = torch.zeros(3, 16), torch.ones(3, 16)                       # mean |z1 - z2| = 1
    p = torch.zeros(3, 3, 8, 8)
    assert losses.diversity(p, p, z1, z2, m, tau=0.15) == 0               # identical versions -> no reward
    q = p.clone()
    q[:, :, :4] += 0.1                                                    # differ by 0.1 inside the damage
    assert torch.isclose(losses.diversity(p, q, z1, z2, m, tau=0.15), torch.tensor(-0.1))
    assert torch.isclose(losses.diversity(p, q * 10, z1, z2, m, tau=0.15), torch.tensor(-0.15))   # capped
    q2 = p.clone()
    q2[:, :, 4:] += 1                                                     # differences outside the damage don't count
    assert losses.diversity(p, q2, z1, z2, m, tau=0.15) == 0
    assert losses.diversity(p, q, z1, z2, torch.zeros_like(m), tau=0.15) == 0


def test_hinge_losses():
    good, bad = torch.full((2, 1, 4, 4), 2.0), torch.full((2, 1, 4, 4), -2.0)
    assert losses.d_hinge(good, bad) == 0 and losses.d_hinge(bad, good) == 6
    assert losses.g_hinge(good) == -2


def test_best_of_two():
    y, m = torch.zeros(2, 3, 8, 8), torch.zeros(2, 1, 8, 8)
    m[:, :, :4] = 1
    p = torch.rand(2, 3, 8, 8)
    for anchored in (False, True):           # identical versions: same as the plain reconstruction loss
        assert torch.allclose(losses.best_of_two(p, p, y, m, anchored), losses.reconstruction(p, y, m))
    q = p.clone()
    q[:, :, 4:] += 1                         # version 2 differs only OUTSIDE the damage
    assert torch.allclose(losses.best_of_two(p, q, y, m, False), losses.reconstruction(p, y, m))   # ignored
    assert (losses.best_of_two(p, q, y, m, True) > losses.reconstruction(p, y, m)).all()           # penalised
    r = p.clone()
    r[:, :, :4] += 1                         # version 2 differs only INSIDE the damage: free in both
    assert torch.allclose(losses.best_of_two(p, r, y, m, True), losses.reconstruction(p, y, m))


def test_erode_removes_thin_damage():
    m = torch.zeros(1, 1, 32, 32)
    m[:, :, 5, :] = 1                        # 1-pixel scratch
    m[:, :, 15:30, 10:25] = 1                # 15x15 hole
    e = losses.erode(m, 3)
    assert e[:, :, 5].sum() == 0             # the scratch is gone
    assert e[:, :, 18:27, 13:22].min() == 1 and e.sum() == 9 * 9   # the hole keeps its inside
    assert torch.equal(losses.erode(m, 0), m)


def test_best_of_two_free_area_and_hole_weight():
    y, m = torch.zeros(2, 3, 8, 8), torch.zeros(2, 1, 8, 8)
    m[:, :, :4] = 1
    free = torch.zeros_like(m)
    free[:, :, :2] = 1                        # only part of the damage is free
    p = torch.rand(2, 3, 8, 8)
    q = p.clone()
    q[:, :, 2:4] += 1                         # version 2 differs inside the damage but outside `free`
    assert (losses.best_of_two(p, q, y, m, True, 5.0, free) > losses.reconstruction(p, y, m)).all()
    assert torch.allclose(losses.reconstruction(p, y, m, 0.0), (p - y).abs().mean(dim=(1, 2, 3)))


def test_perceptual_loss():
    perc = losses.Perceptual(pretrained=False)
    a = torch.rand(2, 3, 32, 32)
    assert perc(a, a).abs().max() < 1e-5
    d = perc(a, torch.rand(2, 3, 32, 32))
    assert d.shape == (2,) and (d > 0).all()
    assert not any(p.requires_grad for p in perc.parameters())
