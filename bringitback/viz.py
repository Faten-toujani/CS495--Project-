"""Figures used in the notebook and the report."""
import matplotlib.pyplot as plt
import torch

from .ageing import MODES
from .damage import damage_names


def show_rows(rows: dict, titles: list | None = None, title: str = "", size: float = 2.2, save=None):
    """Image grid: one row per entry of `rows` (name -> (B,3,H,W) RGB in [0,1] or (B,1,H,W) map),
    one column per image."""
    n = len(next(iter(rows.values())))
    fig, axes = plt.subplots(len(rows), n, figsize=(size * n, size * 1.05 * len(rows)), squeeze=False)
    for r, (name, imgs) in enumerate(rows.items()):
        for k in range(n):
            im = imgs[k].float().clamp(0, 1).cpu()
            axes[r, k].imshow(im.expand(3, -1, -1).permute(1, 2, 0))
            axes[r, k].axis("off")
        axes[r, 0].text(-0.08, 0.5, name, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=11)
    for k, t in enumerate(titles or []):
        axes[0, k].set_title(t, fontsize=8)
    if title:
        fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.subplots_adjust(left=0.1)
    if save:
        fig.savefig(save, dpi=130, bbox_inches="tight")
    plt.show()


def batch_titles(mode, code, n: int | None = None) -> list:
    pairs = list(zip(code.tolist(), mode.tolist()))[:n]
    return [f"{damage_names(int(c)).replace(' + ', ', ')}\nageing: {MODES[int(k)]}" for c, k in pairs]


def plot_histories(histories: dict, reference: dict | None = None, save=None):
    """Validation curves of several models: PSNR inside the damage, damage-map IoU, diversity."""
    panels = [("val_psnr_damage", "PSNR inside the damage (dB, higher is better)"),
              ("val_iou", "Damage map IoU (1 = perfect)"),
              ("val_diversity", "Difference between 2 versions inside the damage")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 3.8))
    for ax, (col, title) in zip(axes, panels):
        for name, h in histories.items():
            if col in h:
                ax.plot(h.epoch, h[col], "o-", ms=3, label=name)
        if reference and col in reference:
            ax.axhline(reference[col], ls="--", c="grey", label="do nothing")
        ax.set(title=title, xlabel="epoch")
        ax.legend(fontsize=8)
    plt.tight_layout()
    if save:
        fig.savefig(save, dpi=130, bbox_inches="tight")
    plt.show()


def to_rgb_batch(imgs: list) -> torch.Tensor:
    """List of uint8 (H, W, 3) arrays of the same size -> (B,3,H,W) float in [0,1]."""
    return torch.stack([torch.from_numpy(i).permute(2, 0, 1).float() / 255 for i in imgs])
