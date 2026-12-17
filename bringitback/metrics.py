"""Evaluation: per-image metrics, summaries, and a paired bootstrap to tell real differences from luck.

Restoration quality (vs the original photo)       Damage map              Several versions (noise models)
  psnr          whole photo, dB, capped at 50       iou          overlap    diversity       LPIPS between versions,
  psnr_damage   inside the damage only              false_alarm  intact                     inside the damage
  psnr_outside  outside the damage only (the model should leave intact areas alone)
  ssim          structure, 1 = identical                         photos      best_psnr_damage best of N versions
  lpips         perceptual distance, 0 = identical                           (does one of them get it right?)
  lpips_damage  same, inside the damage
  fid           distance between the restored and the original photo collections (whole set, lower = better)
  colour_ratio  colourfulness restored / original (1 = as colourful as the original, < 1 = washed out)
"""
import itertools

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .ageing import MODES
from .color import net_to_rgb, rgb_to_lab
from .damage import DAMAGES
from .dataset import to_device_batch


def psnr(mse: torch.Tensor) -> torch.Tensor:
    """PSNR in dB for images in [0, 1], capped at 50 dB (an untouched intact photo would otherwise be 'infinite')."""
    return 10 * torch.log10(1 / mse.clamp_min(1e-5))


def ssim(a: torch.Tensor, b: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Structural similarity per image (B,) for RGB in [0, 1], Gaussian window as in Wang et al. (2004)."""
    g = torch.exp(-(torch.arange(window, device=a.device) - window // 2) ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).to(a.dtype)
    k = (g[:, None] * g[None, :]).expand(3, 1, window, window)
    blur = lambda t: F.conv2d(t, k, groups=3)
    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return s.mean(dim=(1, 2, 3))


def colorfulness(rgb: torch.Tensor) -> torch.Tensor:
    """Hasler & Süsstrunk colourfulness (same as the data cleaning) per image (B,)."""
    r, g, b = (rgb * 255).unbind(1)
    rg, yb = r - g, 0.5 * (r + g) - b
    std = torch.sqrt(rg.var(dim=(1, 2), correction=0) + yb.var(dim=(1, 2), correction=0))
    return std + 0.3 * torch.sqrt(rg.mean(dim=(1, 2)) ** 2 + yb.mean(dim=(1, 2)) ** 2)


def masked_mean(t: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Mean of a (B,1,H,W) map inside the mask, NaN for images without damage."""
    area = m.sum(dim=(1, 2, 3))
    return torch.where(area > 0, (t * m).sum(dim=(1, 2, 3)) / area.clamp_min(1), torch.nan)


def get_lpips(device, pretrained: bool = True):
    """LPIPS (Zhang et al. 2018) with an AlexNet backbone, spatial=True: one distance per pixel, so we can average it
    inside the damage. pretrained=False uses random backbone weights (only for offline tests: meaningless values)."""
    import lpips
    return lpips.LPIPS(net="alex", spatial=True, pnet_rand=not pretrained, verbose=False).to(device).eval()


class FID:
    """Fréchet Inception Distance with the standard FID Inception weights (pytorch-fid, Heusel et al. 2017).
    Collect features of both photo sets with `add`, then `score()`. Reliable only with thousands of photos."""

    def __init__(self, device):
        from pytorch_fid.inception import InceptionV3
        self.net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
        self.feats = {"fake": [], "real": []}

    @torch.no_grad()
    def add(self, rgb: torch.Tensor, which: str) -> None:
        self.feats[which].append(self.net(rgb.float())[0].flatten(1).double().cpu())

    def score(self) -> float:
        stats = []
        for which in ("fake", "real"):
            f = torch.cat(self.feats[which]).numpy()
            stats += [f.mean(0), np.cov(f, rowvar=False)]
        return frechet_distance(*stats)


def frechet_distance(mu1, s1, mu2, s2) -> float:
    """|mu1 - mu2|^2 + tr(s1 + s2 - 2 sqrt(s1 s2)). The trace of sqrt(s1 s2) is computed from the eigenvalues of
    the symmetric matrix sqrt(s1) s2 sqrt(s1) (same eigenvalues, numerically stable). Own version: the one in
    pytorch-fid 0.3.0 calls scipy.linalg.sqrtm(disp=False), which recent SciPy versions removed."""
    w, V = np.linalg.eigh(s1)
    r = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    m = r @ s2 @ r
    ev = np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)
    d = mu1 - mu2
    return float(d @ d + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(ev).sum())


@torch.no_grad()
def predict(model, x: torch.Tensor, z: torch.Tensor | None = None, amp: bool = True):
    """Restored photo and damage probability, in float32."""
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp and x.device.type == "cuda"):
        pred, logits = model(x, z)
    return pred.float(), torch.sigmoid(logits.float())


@torch.no_grad()
def evaluate(model, loader, params: dict, device, n_versions: int = 1, lpips_fn=None, fid: FID | None = None,
             seed: int = 0, z_fixed: torch.Tensor | None = None) -> pd.DataFrame:
    """One row per photo. The first version (noise drawn with `seed`) gives the main metrics; with n_versions > 1
    the extra versions give diversity and best-of-N. FID (if given) is stored in df.attrs['fid'].
    z_fixed: (n_versions, z_dim) noise vectors used for every photo (as in the interface) instead of random ones."""
    was_training = model.training
    model.eval()
    z_gen = torch.Generator().manual_seed(seed)          # same noise for every model and every run
    z_dim = getattr(model, "z_dim", 0)
    n_versions = n_versions if z_dim else 1               # a model without noise has only one answer
    rows = []
    for batch in loader:
        x, y, m, mode, code = to_device_batch(batch, device, params)
        rgb_t = net_to_rgb(y)
        versions, prob = [], None
        for v in range(n_versions):
            if z_dim and z_fixed is not None:
                z = z_fixed[v].expand(len(x), -1).to(device)
            else:
                z = torch.randn(len(x), z_dim, generator=z_gen).to(device) if z_dim else None
            pred, p = predict(model, x, z)
            versions.append(net_to_rgb(pred))
            prob = p if prob is None else prob
        rgb_p = versions[0]
        se = ((rgb_p - rgb_t) ** 2).mean(1, keepdim=True)
        found = (prob > 0.5).float()
        inter = (found * m).sum(dim=(1, 2, 3))
        union = ((found + m) > 0).float().sum(dim=(1, 2, 3))
        damaged = m.sum(dim=(1, 2, 3)) > 0
        row = {
            "mode": [MODES[k] for k in mode.tolist()],
            "code": code.cpu().numpy(),
            "area": m.mean(dim=(1, 2, 3)).cpu().numpy(),
            "psnr": psnr(se.mean(dim=(1, 2, 3))).cpu().numpy(),
            "psnr_damage": psnr(masked_mean(se, m)).cpu().numpy(),
            "psnr_outside": psnr(masked_mean(se, 1 - m)).cpu().numpy(),
            "ssim": ssim(rgb_p, rgb_t).cpu().numpy(),
            "iou": torch.where(damaged, inter / union.clamp_min(1), torch.nan).cpu().numpy(),
            "false_alarm": torch.where(damaged, torch.nan, found.mean(dim=(1, 2, 3))).cpu().numpy(),
            "cf_pred": colorfulness(rgb_p).cpu().numpy(),
            "cf_true": colorfulness(rgb_t).cpu().numpy(),
            # how far the colours are from the true ones: mean distance in the ab plane of Lab, whole photo
            "ab_error": (rgb_to_lab(rgb_p)[:, 1:] - rgb_to_lab(rgb_t)[:, 1:]).norm(dim=1).mean(dim=(1, 2)).cpu().numpy(),
        }
        if lpips_fn is not None:
            d = lpips_fn(rgb_p * 2 - 1, rgb_t * 2 - 1).float()            # (B,1,H,W) distance per pixel
            row["lpips"] = d.mean(dim=(1, 2, 3)).cpu().numpy()
            row["lpips_damage"] = masked_mean(d, m).cpu().numpy()
        if n_versions > 1:
            best = torch.stack([psnr(masked_mean(((r - rgb_t) ** 2).mean(1, keepdim=True), m)) for r in versions])
            row["best_psnr_damage"] = best.max(0).values.cpu().numpy()
            pairs = list(itertools.combinations(versions, 2))
            if lpips_fn is not None:
                div = torch.stack([masked_mean(lpips_fn(a * 2 - 1, b * 2 - 1).float(), m) for a, b in pairs])
            else:                                                            # quick version during training
                div = torch.stack([masked_mean((a - b).abs().mean(1, keepdim=True), m) for a, b in pairs])
            row["diversity"] = div.mean(0).cpu().numpy()
            if lpips_fn is not None:                                         # versions over the whole photo
                whole = torch.stack([lpips_fn(a * 2 - 1, b * 2 - 1).float().mean(dim=(1, 2, 3)) for a, b in pairs])
                row["diversity_whole"] = whole.mean(0).cpu().numpy()
        if fid is not None:
            fid.add(rgb_p, "fake")
            fid.add(rgb_t, "real")
        rows.append(pd.DataFrame(row))
    model.train(was_training)
    df = pd.concat(rows, ignore_index=True)
    if fid is not None:
        df.attrs["fid"] = fid.score()
    return df


METRICS = ["psnr", "psnr_damage", "psnr_outside", "ssim", "lpips", "lpips_damage", "iou", "false_alarm", "colour_ratio",
           "ab_error", "diversity", "diversity_whole", "best_psnr_damage"]


def summarize(df: pd.DataFrame, by: str = "mode") -> pd.DataFrame:
    """Mean metrics per ageing type (by='mode') or per damage type (by='damage'), plus 'all'.
    A photo with several damages counts in each of its damage types."""
    if by == "damage":
        groups = {k: df[(df.code & (1 << i)) > 0] for i, k in enumerate(DAMAGES)} | {"intact": df[df.code == 0]}
    else:
        groups = {k: df[df["mode"] == k] for k in MODES}
    groups["all"] = df
    s = pd.DataFrame({k: g.drop(columns=["mode", "code"]).mean() for k, g in groups.items()}).T.astype(float)
    s["colour_ratio"] = s.cf_pred / s.cf_true
    s = s[[c for c in METRICS if c in s.columns]]
    s.insert(0, "images", [len(g) for g in groups.values()])
    if "fid" in df.attrs:
        s.loc["all", "fid"] = df.attrs["fid"]
    return s.round(3)


def paired_bootstrap(a: pd.Series, b: pd.Series, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (b - a) over the same photos, with a 95% confidence interval from resampling the photos.
    If the interval does not contain 0, the difference is not luck."""
    d = (b - a).dropna().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    means = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
