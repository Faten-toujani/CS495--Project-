"""Round 4: colour rebalancing, the saturation term, and versions free to differ in colour on colourless photos."""
from pathlib import Path

import pytest
import torch

from bringitback import losses
from bringitback.rebalance import N, cell, colour_prior, pixel_weights, saturation_deficit, weight_table


def test_colour_prior_and_weights(image_folder):
    prior = colour_prior(sorted(Path(image_folder).glob("*.jpg")), n=20, size=32)
    assert prior.shape == (N, N) and abs(float(prior.sum()) - 1) < 1e-5
    w = weight_table(prior)
    seen = prior > 1e-6
    assert abs(float((prior[seen] * w[seen]).sum()) - 1) < 1e-4                     # average weight over pixels = 1
    common, rare = prior.flatten()[seen.flatten()].argmax(), prior.flatten()[seen.flatten()].argmin()
    assert w[seen][rare] > w[seen][common]                                          # rare colours weigh more


def test_pixel_weights_follow_the_true_colour():
    table = torch.arange(N * N, dtype=torch.float32).view(N, N)
    y = torch.zeros(1, 3, 2, 2)
    y[0, 1, 0, 0], y[0, 2, 0, 0] = 0.5, -0.5                                        # a = 55, b = -55 (network units)
    w = pixel_weights(y, table)
    assert w.shape == (1, 1, 2, 2)
    assert w[0, 0, 0, 0] == table.flatten()[cell(torch.tensor([[[[55.0]], [[-55.0]]]]))].item()


def test_saturation_deficit():
    y = torch.zeros(2, 3, 4, 4)
    y[:, 1] = 0.4                                                                   # a saturated original
    assert saturation_deficit(y, y).abs().max() == 0
    assert saturation_deficit(y * 1.5, y).abs().max() == 0                          # more saturated costs nothing
    grey = y.clone()
    grey[:, 1:] = 0
    assert saturation_deficit(grey, y).min() == pytest.approx(0.4)


def test_colour_free_photo():
    """With the colour free over the whole photo, a second version of another colour costs nothing in the
    reconstruction, and its difference counts for the diversity everywhere."""
    y = torch.zeros(1, 3, 8, 8)
    other = y.clone()
    other[:, 1:] = 0.3                                                              # same lightness, other colour
    m = torch.zeros(1, 1, 8, 8)
    whole = torch.ones(1, 1, 8, 8)
    assert losses.best_of_two(y, other, y, m, True, 0.0, m, free_ab=whole) == 0
    assert losses.best_of_two(y, other, y, m, True, 0.0, m) > 0                     # anchored colours: it costs
    z1, z2 = torch.zeros(1, 16), torch.ones(1, 16)
    assert losses.diversity(y, other, z1, z2, m, 1.0, m_ab=whole) < 0               # rewarded
    assert losses.diversity(y, other, z1, z2, m, 1.0) == 0                          # no damage: nothing to reward
