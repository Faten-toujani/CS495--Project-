"""The interface's chosen noise vectors and the example picker's colour check."""
import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from bringitback.examples import colour_error, variety
from bringitback.infer import restore
from bringitback.model import Generator
from bringitback.noise import choose_noise, spread


def noisy_generator():
    G = Generator()
    torch.nn.init.normal_(G.head.weight, std=0.05)
    return G.eval()


def test_restore_with_given_noise(photo):
    G = noisy_generator()
    z = torch.randn(2, 16, generator=torch.Generator().manual_seed(5))
    a, b = restore(G, photo, z=z), restore(G, photo, z=z)
    assert len(a["versions"]) == 2                                        # one version per vector
    assert all(np.array_equal(u, v) for u, v in zip(a["versions"], b["versions"]))
    same = restore(G, photo, z=z[1:])["versions"][0]                      # a version depends on its vector only
    assert np.abs(same.astype(int) - a["versions"][1]).max() <= 1


def test_spread_puts_the_most_different_next():
    dist = torch.tensor([[0, 1, 5, 2], [1, 0, 4, 3], [5, 4, 0, 6], [2, 3, 6, 0]], dtype=torch.float)
    assert spread(dist) == [0, 2, 3, 1]          # best first, then farthest from all already placed


def test_choose_noise(monkeypatch):
    G = noisy_generator()
    x = torch.rand(6, 3, 32, 32) * 2 - 1                                  # normalised Lab, as the model sees it
    m = torch.zeros(6, 1, 32, 32)
    m[:, :, 8:20, 8:20] = 1
    loader = DataLoader(TensorDataset(x, x, m), batch_size=3)
    monkeypatch.setattr("bringitback.noise.to_device_batch", lambda batch, device, params: (*batch, None, None))
    lpips_fn = lambda a, b: (a - b).abs().mean(1, keepdim=True)          # stands in for LPIPS (no download)
    res = choose_noise(G, loader, {}, "cpu", lpips_fn, pool=6, keep=4, photos=5, compare=5)
    assert res["z"].shape == (4, 16) and len(set(res["index"].tolist())) == 4
    assert res["quality"][0] == res["pool_quality"].min()                 # the best candidate comes first
    assert res["quality"].max() <= res["pool_quality"].sort().values[3]  # only the 4 best are kept


def test_colour_error_catches_a_local_blotch():
    target = np.full((64, 64, 3), 120, np.uint8)
    where = np.ones((64, 64), bool)
    spread_out = target.copy()
    spread_out[..., 0] += 6                                               # slightly off everywhere
    blotch = target.copy()
    blotch[20:26, 20:26] = (200, 60, 200)                                 # one small garish patch
    lab = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 1:].astype(float)
    mean_error = lambda im: np.linalg.norm(lab(im) - lab(target), axis=2)[where].mean()
    assert mean_error(blotch) < mean_error(spread_out)                    # an average over the damage misses it
    assert colour_error(blotch, target, where) > 3 * colour_error(spread_out, target, where)
    assert colour_error(target, target, where) == 0


def test_variety():
    a = np.zeros((8, 8, 3), np.uint8)
    assert variety([a]) == 0 and variety([a, a + 10, a + 20]) == pytest.approx((10 + 20 + 10) / 3)
