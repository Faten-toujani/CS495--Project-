import numpy as np
import pandas as pd
import scipy.linalg
import torch

from bringitback.infer import load_generator, restore
from bringitback.metrics import frechet_distance, paired_bootstrap, psnr, ssim
from bringitback.model import Generator
from bringitback.train import save_atomic


def test_psnr_is_capped():
    assert psnr(torch.tensor(0.0)) == 50 and abs(psnr(torch.tensor(0.01)) - 20) < 1e-4


def test_ssim():
    a = torch.rand(2, 3, 32, 32)
    assert torch.allclose(ssim(a, a), torch.ones(2), atol=1e-5)
    assert (ssim(a, torch.rand(2, 3, 32, 32)) < 0.2).all()


def test_frechet_distance_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(300, 20)), rng.normal(0.5, 2, size=(300, 20))
    m1, s1, m2, s2 = a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False)
    ref = ((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * scipy.linalg.sqrtm(s1 @ s2).real)
    assert abs(frechet_distance(m1, s1, m2, s2) - ref) < 1e-6 * ref
    assert abs(frechet_distance(m1, s1, m1, s1)) < 1e-6


def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(20, 3, 500))
    mean, lo, hi = paired_bootstrap(a, a + 1 + rng.normal(0, 0.5, 500))
    assert lo < mean < hi and lo > 0.8 and hi < 1.2


def test_restore(tmp_path, photo):
    G = Generator()
    torch.nn.init.normal_(G.head.weight, std=0.05)
    save_atomic({"name": "div_cgan", "config": {"z_dim": 16}, "state_dict": G.state_dict()}, tmp_path / "g.pt")
    G = load_generator(tmp_path / "g.pt")
    r1, r2 = restore(G, photo, seed=1), restore(G, photo, seed=1)
    assert len(r1["versions"]) == 3 and r1["versions"][0].shape == photo.shape
    assert r1["damage"].shape == photo.shape[:2] and r1["damage"].dtype == np.uint8
    assert all(np.array_equal(a, b) for a, b in zip(r1["versions"], r2["versions"]))     # same seed, same result
    assert not np.array_equal(r1["versions"][0], r1["versions"][1])                      # versions differ
    big = np.tile(photo, (12, 12, 1))                                                   # 1152 x 1536
    assert max(restore(G, big, n_versions=1)["versions"][0].shape[:2]) == 1024


def test_untrained_model_changes_nothing(photo):
    r = restore(Generator(z_dim=0).eval(), photo)
    assert len(r["versions"]) == 1 and np.abs(r["versions"][0].astype(int) - photo).max() <= 1


def test_restore_with_marks(photo):
    damaged = photo.copy()
    damaged[40:44, :] = 0                                   # a black crack across the photo
    marks = np.zeros(photo.shape[:2], bool)
    marks[40:44, :] = True                                  # ... marked by the person
    G = Generator(z_dim=0).eval()                           # untrained: changes nothing by itself
    plain = restore(G, damaged)["versions"][0]
    fixed = restore(G, damaged, marks=marks)["versions"][0]
    err = lambda im: np.abs(im[40:44].astype(int) - photo[40:44]).mean()
    assert err(fixed) < err(plain) / 2                      # the marked crack is filled in
    assert np.abs(fixed[60:].astype(int) - plain[60:]).max() <= 1     # far from the marks nothing changes
    small_marks = marks[::2, ::2]                           # marks at another size are resized to the photo
    assert restore(G, damaged, marks=small_marks)["versions"][0].shape == photo.shape
