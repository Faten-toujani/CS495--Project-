"""Figures made for the report (the others come from the notebooks, copied by name below).

    python report/make_figures.py --images path/to/val_256 [--cache path/to/cache]

Needs the Places365 photos (to rebuild test photos exactly as evaluated) and the trained models in models/.
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bringitback.data as data  # noqa: E402
from bringitback import realistic  # noqa: E402
from bringitback.examples import Candidates  # noqa: E402
from bringitback.infer import load_generator, restore  # noqa: E402

FIGS = ROOT / "report" / "figures"
COPY = {  # notebook figure -> report name
    "damage_types.png": "damage_types.png", "training_batch.png": "training_batch.png", "curves.png": "curves_round1.png",
    "curves_round2.png": "curves_round2.png", "results_grid.png": "results_grid.png", "versions.png": "versions.png",
    "real_Building_in_the_Taipei_Botanical_Garden.png": "real_taipei.png", "real_En_el_campo_(1999).png": "real_campo.png",
}
COPY_R3 = {  # round-3 notebook figure (runs/r3/figures) -> report name
    "round3_real_Building_in_the_Taipei_Botanical_Garden.png": "round3_real_taipei.png",
    "round3_real_En_el_campo_(1999).png": "round3_real_campo.png", "curves_round3.png": "curves_round3.png",
}
COPY_R4 = {"round4_colour.png": "round4_colour.png", "colour_weights.png": "colour_weights.png",
           "curves_round4.png": "curves_round4.png"}  # round-4 notebook figure (runs/r4/figures) -> report name
PINK = np.array([211, 24, 110])


def pink(img, prob):
    a = np.clip((prob.astype(np.float32) / 255 - 0.3) / 0.4, 0, 1)[..., None] * 0.8
    grey = img.mean(2, keepdims=True) * 0.6 + 60
    return (a * PINK + (1 - a) * grey).astype(np.uint8)


def grid(rows, col_titles, path, row_titles=None, size=2.2):
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(size * len(rows[0]), size * len(rows)))
    axes = np.atleast_2d(axes)
    for i, row in enumerate(rows):
        for j, im in enumerate(row):
            axes[i, j].imshow(im)
            axes[i, j].set_xticks([]), axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(col_titles[j], fontsize=9)
        if row_titles:
            axes[i, 0].set_ylabel(row_titles[i], fontsize=9)
    plt.tight_layout(pad=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def teaser(cands, ours, z):
    """Four demo examples: damaged photo, damage found, restored (our model, the interface's first version)."""
    rows = []
    for i in (510, 2565, 849, 829):          # forest path, pub, kangaroos, night sign (app examples 1-4)
        x = cands[i][0]
        out = restore(ours, x, z=z)
        rows.append([x, pink(x, out["damage"]), out["versions"][0]])
    grid(list(map(list, zip(*rows))), ["fold, faded", "burn, black-and-white", "tear, black-and-white", "burn, faded"],
         FIGS / "teaser.png", row_titles=["damaged", "damage found", "restored"])


def noise_choice(cands, ours, bank):
    """Versions 1-3 with the noise vectors used before (seed 0) and with the chosen ones."""
    rows, titles = [], []
    for i, name in ((148, "stain"), (209, "fold, scratches, tear")):
        x = cands[i][0]
        old = restore(ours, x, n_versions=3, seed=0)["versions"]
        new = restore(ours, x, z=bank[:3])["versions"]
        rows += [[x] + old, [x] + new]
        titles += ["first vectors (seed 0)", "chosen vectors"]
    grid(rows, ["damaged", "version 1", "version 2", "version 3"], FIGS / "noise_choice.png", row_titles=titles)


def realistic_figure(cands):
    kinds = list(realistic.REAL_DAMAGES)
    fig, axes = plt.subplots(3, 1 + len(kinds), figsize=(2.2 * (1 + len(kinds)), 2.2 * 3))
    for r, i in enumerate((0, 7, 12)):
        img = cv2.resize(cv2.imread(str(cands.files[i]))[..., ::-1], (128, 128), interpolation=cv2.INTER_AREA)
        axes[r, 0].imshow(img)
        for j, k in enumerate(kinds, start=1):
            out, mask, _ = realistic.realistic(img, np.random.default_rng(100 * r + j), chosen=[k])
            axes[r, j].imshow(out)
            axes[r, j].contour(mask, levels=[0.5], colors="cyan", linewidths=0.6)
    for j, t in enumerate(["original", *kinds]):
        axes[0, j].set_title(t, fontsize=9)
    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout(pad=0.3)
    fig.savefig(FIGS / "realistic_damage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGS / "realistic_damage.png")


def round4_versions(cands):
    """Black-and-white demo photos: round 3 (first version) and the three versions of round 4, with the noise vectors
    each model uses in the interface."""
    models = ROOT / "models"
    if not (models / "div_cgan_r4_G.pt").exists() or not (models / "div_cgan_r4_noise.pt").exists():
        return
    r3, r4 = load_generator(models / "div_cgan_r3_G.pt"), load_generator(models / "div_cgan_r4_G.pt")
    z3 = torch.load(models / "div_cgan_r3_noise.pt")["z"][:1]
    z4 = torch.load(models / "div_cgan_r4_noise.pt")["z"][:3]
    rows = []
    for i in (2565, 849, 591):                 # pub, kangaroos, plaza (app examples 2, 3, 7): black-and-white
        x = cands[i][0]
        rows.append([x, restore(r3, x, z=z3)["versions"][0]] + restore(r4, x, z=z4)["versions"])
    grid(rows, ["damaged", "round 3", "round 4, version 1", "version 2", "version 3"], FIGS / "round4_versions.png")


def box(ax, x, y, w, h, text, fc, fs=7.5, ec="#333333"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, style="-|>", color="#333333", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=8, color=color, lw=0.8, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def pipeline():
    """Full pipeline, raw data to interface (template: 'full pipeline from raw data to evaluation')."""
    steps = [("Places365\nval_256", "36,500 scene photos\n256 x 256, MD5-checked", "#eeeeee"),
             ("Cleaning\n+ splits", "colourless removed\n30,290 / 2,000 / 3,000", "#eeeeee"),
             ("Simulator", "6 damage kinds + realistic\nones, 4 ageings, scan\n-> input, map, target", "#fbe3c8"),
             ("Training", "Baseline, cGAN, Ours\n4 rounds on a T4 GPU", "#dbe8f5"),
             ("Evaluation", "3,000 test photos\nrealistic test set\nreal photos", "#e3f1dd"),
             ("Interface", "noise choice, examples\nFlask app on a CPU", "#ece3f5")]
    fig, ax = plt.subplots(figsize=(11, 2.1))
    ax.set_xlim(0, 6 * 3.7), ax.set_ylim(0, 2.6), ax.axis("off")
    for k, (title, text, fc) in enumerate(steps):
        x = k * 3.7 + 0.1
        box(ax, x, 0.15, 3.1, 2.2, "", fc)
        ax.text(x + 1.55, 1.85, title, ha="center", va="center", fontsize=9, weight="bold")
        ax.text(x + 1.55, 0.9, text, ha="center", va="center", fontsize=7.2)
        if k:
            arrow(ax, (x - 0.5, 1.25), (x - 0.02, 1.25))
    fig.savefig(FIGS / "pipeline.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGS / "pipeline.png")


def architecture():
    """Generator (U-Net with damage head and FiLM noise), discriminator and losses."""
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.set_xlim(0, 22), ax.set_ylim(0, 9), ax.axis("off")
    enc, dec, nz = "#dbe8f5", "#e3f1dd", "#fbe3c8"
    box(ax, 0.1, 6.6, 2.4, 1.4, "damaged, aged\nphoto $x$\nLab, 128$\\times$128", "#eeeeee")
    levels = [(32, 128), (64, 64), (128, 32), (256, 16)]
    ex = [3.0, 4.4, 5.8, 7.2]
    for k, ((c, s), x0) in enumerate(zip(levels, ex)):
        box(ax, x0, 6.6 - 1.25 * k, 1.25, 1.0, f"conv\n{c} ch\n{s}$\\times${s}", enc, fs=7)
        if k:
            arrow(ax, (ex[k - 1] + 0.62, 6.6 - 1.25 * (k - 1)), (x0 + 0.62, 7.6 - 1.25 * k))
    arrow(ax, (2.5, 7.3), (3.0, 7.1))
    box(ax, 8.4, 1.6, 1.6, 1.0, "bottleneck\n512 ch, 8$\\times$8", enc, fs=7)
    arrow(ax, (7.2 + 0.62, 6.6 - 1.25 * 3), (9.2, 2.6))
    dx = [10.5, 11.9, 13.3, 14.7]
    for k, ((c, s), x0) in enumerate(zip(reversed(levels), dx)):
        y0 = 6.6 - 1.25 * (3 - k)
        box(ax, x0, y0, 1.25, 1.0, f"up + conv\n{c} ch\n{s}$\\times${s}", dec, fs=7)
        arrow(ax, (ex[3 - k] + 1.25, y0 + 0.8), (x0, y0 + 0.8), color="#7a7a7a", ls="--")   # skip connection
        if k:
            arrow(ax, (dx[k - 1] + 0.62, 7.6 - 1.25 * (4 - k)), (x0 + 0.62, y0))
    arrow(ax, (10.0, 2.2), (dx[0] + 0.62, 6.6 - 1.25 * 3))
    box(ax, 10.4, 0.1, 5.0, 1.2, "noise $z$ (16 numbers): FiLM at the\nbottleneck and every decoder level\n"
                                 "$h \\cdot (1 + \\gamma(z)) + \\beta(z)$", nz, fs=7)
    arrow(ax, (10.4, 0.7), (9.2, 1.6), color="#c47a1d")                             # FiLM at the bottleneck
    for k, x0 in enumerate(dx):                                                      # FiLM at every decoder level
        arrow(ax, (x0 + 0.62, 1.3), (x0 + 0.62, 6.6 - 1.25 * (3 - k)), color="#c47a1d")
    box(ax, 16.3, 6.6, 1.4, 1.0, "1$\\times$1 conv\n4 channels", dec, fs=7)
    arrow(ax, (15.95, 7.1), (16.3, 7.1))
    box(ax, 18.0, 7.5, 3.8, 1.0, "restored $\\hat y = x + \\mathrm{correction}$\n(3 channels, Lab)", "#f2f2f2")
    box(ax, 18.0, 5.9, 3.8, 1.0, "damage map $\\hat m = \\sigma(\\mathrm{logit})$\n(1 channel)", "#f9d9e8")
    arrow(ax, (17.7, 7.3), (18.0, 8.0)), arrow(ax, (17.7, 6.9), (18.0, 6.4))
    box(ax, 17.0, 3.4, 4.8, 1.6, "PatchGAN discriminator $D(x, \\cdot)$\nspectral norm, hinge loss\n"
                                 "14$\\times$14 real/fake scores (70$\\times$70 patches)", "#ece3f5", fs=7)
    arrow(ax, (19.9, 7.5), (19.9, 5.0), color="#6a4c93", rad=0.0)
    box(ax, 16.0, 0.1, 5.8, 2.8,
        "losses (weights)\n"
        "L1 to the original, best of two versions (100)\n"
        "damage map, binary cross-entropy (20)\n"
        "perceptual, frozen VGG16 features (20)\n"
        "adversarial, hinge (1)\n"
        "diversity (mode seeking) in the damage (10)", "#ffffff", fs=7)
    ax.text(0.1, 8.6, "Generator: U-Net, residual output + damage head, 8.67 M parameters "
                      "(Baseline: no noise, no discriminator)", fontsize=8.5, weight="bold")
    fig.savefig(FIGS / "architecture.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIGS / "architecture.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=ROOT / "cache")
    args = ap.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    for src, dst in COPY.items():
        if (ROOT / "runs" / "figures" / src).exists():
            shutil.copy(ROOT / "runs" / "figures" / src, FIGS / dst)
    for src, dst in COPY_R3.items():
        if (ROOT / "runs" / "r3" / "figures" / src).exists():
            shutil.copy(ROOT / "runs" / "r3" / "figures" / src, FIGS / dst)
    for src, dst in COPY_R4.items():
        if (ROOT / "runs" / "r4" / "figures" / src).exists():
            shutil.copy(ROOT / "runs" / "r4" / "figures" / src, FIGS / dst)
    grid_png = FIGS / "results_grid.png"                      # 4 MB as PNG: the report uses a JPEG copy
    if grid_png.exists():
        Image.open(grid_png).convert("RGB").save(FIGS / "results_grid.jpg", quality=90)
        grid_png.unlink()
    architecture()
    pipeline()
    torch.set_grad_enabled(False)
    params = data.make_eval_params(data.make_splits(args.images, args.cache), args.cache)
    cands = Candidates(args.images, params["test"], 256)
    ours = load_generator(ROOT / "models" / "div_cgan_r2_G.pt")
    bank = torch.load(ROOT / "models" / "div_cgan_r2_noise.pt")["z"]
    teaser(cands, ours, bank[:1])
    noise_choice(cands, ours, bank)
    realistic_figure(cands)
    round4_versions(cands)


if __name__ == "__main__":
    main()
