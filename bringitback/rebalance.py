"""Colour rebalancing (round 4): rare, saturated colours count more, and losing saturation is penalised.

A model trained to stay close to the original (L1) is safest when it predicts an average colour, which is greyish:
our round-3 models bring back about 80% of the colourfulness of the originals, and about 60% on black-and-white
photos. Zhang et al. (2016) fix this for colourisation by weighting every pixel by how rare its true colour is.
We do the same inside our reconstruction loss:
  - colour prior: the ab plane (Lab colour) is cut into cells of 10 x 10 units, and the share of training pixels
    whose colour falls in each cell is measured, then smoothed (Gaussian, sigma 5 units);
  - weight of a cell: 1 / ((1 - lam) * share + lam / Q), Q = number of cells that occur, lam = 0.5 (as Zhang et al.),
    normalised so that the average weight over the training pixels is 1;
  - the colour error (a, b channels) of each pixel is multiplied by the weight of its true colour.
A second term, saturation, penalises a restored pixel that is LESS saturated than the original (never more), so the
model cannot settle for grey; the hue stays free, so the versions of our model can still differ.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .color import AB_SCALE, rgb_to_lab

BIN, RANGE = 10.0, 110.0                       # cells of 10 Lab units, a and b in [-110, 110)
N = int(2 * RANGE / BIN)                       # 22 cells per axis


def cell(ab: torch.Tensor) -> torch.Tensor:
    """ab in Lab units (..., 2, H, W) -> flat cell index (..., H, W)."""
    idx = ((ab + RANGE) / BIN).floor().long().clamp(0, N - 1)
    return idx[..., 0, :, :] * N + idx[..., 1, :, :]


@torch.no_grad()
def colour_prior(paths, n: int = 2000, size: int = 64, seed: int = 0, sigma: float = 5.0) -> torch.Tensor:
    """Share of the pixels of n training photos in each colour cell, smoothed: (N, N), sums to 1."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
    counts = torch.zeros(N * N)
    for i in pick:
        with Image.open(paths[i]) as im:
            im.draft("RGB", (size, size))
            rgb = torch.from_numpy(np.asarray(im.convert("RGB").resize((size, size)), dtype=np.float32) / 255)
        lab = rgb_to_lab(rgb.permute(2, 0, 1)[None])
        counts += torch.bincount(cell(lab[:, 1:]).flatten(), minlength=N * N).float()
    p = (counts / counts.sum()).view(1, 1, N, N)
    s = sigma / BIN                                                   # sigma in cells
    r = torch.arange(-3, 4, dtype=torch.float32)
    k = torch.exp(-r ** 2 / (2 * s ** 2))
    k = k / k.sum()
    p = F.conv2d(p, k.view(1, 1, 1, -1), padding=(0, 3))
    p = F.conv2d(p, k.view(1, 1, -1, 1), padding=(3, 0))
    return (p / p.sum())[0, 0]


def weight_table(prior: torch.Tensor, lam: float = 0.5) -> torch.Tensor:
    """Weight of each colour cell (N, N): inverse of the smoothed share mixed with a uniform share; average weight
    over the training pixels = 1. Cells that never occur get weight 1 (no true pixel falls there)."""
    seen = prior > 1e-6
    q = int(seen.sum())
    w = torch.ones_like(prior)
    w[seen] = 1 / ((1 - lam) * prior[seen] + lam / q)
    w[seen] = w[seen] / (prior[seen] * w[seen]).sum()
    return w


def pixel_weights(y: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Weights of the true colours: y is the original in network format (B, 3, H, W) -> (B, 1, H, W)."""
    idx = cell(y[:, 1:] * AB_SCALE)
    return table.to(y.device).flatten()[idx].unsqueeze(1)


def saturation_deficit(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per image (B,): mean over pixels of how much LESS saturated (chroma = |ab|) the restoration is than the
    original, in network units (a, b / 110). More saturated than the original costs nothing here."""
    chroma = lambda t: t[:, 1:].norm(dim=1)
    return F.relu(chroma(y) - chroma(pred)).mean(dim=(1, 2))
