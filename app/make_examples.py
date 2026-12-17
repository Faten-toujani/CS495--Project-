"""Rebuild the example photos of the interface from the Places365 test set: the test photos where the models clearly
work, judged on every version the interface shows. CPU only, about 15 minutes for the 3,000 test photos.

    Colab (any runtime, no GPU needed), two cells:
        from google.colab import drive; drive.mount("/content/drive")
        !python /content/drive/MyDrive/pickcolor/bring-it-back/app/make_examples.py

    Elsewhere, with the Places365 val_256 photos already extracted:
        python app/make_examples.py --images path/to/val_256

Our model is judged with the noise vectors the interface uses (models/div_cgan_r2_noise.pt, from
app/choose_noise.py), so the versions you see in the interface are the versions that were checked.
"""
import argparse
import sys

import pandas as pd
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bringitback.data as data  # noqa: E402
from bringitback.examples import export_examples  # noqa: E402
from bringitback.infer import load_generator  # noqa: E402

COLAB_ARCHIVE = Path("/content/drive/MyDrive/pickcolor")       # where Deliverable 2 cached val_256.tar
# The demo examples (test photo numbers, in the order shown). The rule in bringitback/examples.py ranks the
# candidates on the version the interface shows first; the best of each kind of damage were then looked at, because
# the scores do not see thin ghost lines or blur, and these twelve kept (water damage left out: every model rebuilds
# a large water patch as a blur). Use --auto for the rule alone.
#   forest path (fold, faded), pub (burn, b&w), kangaroos (tear, b&w), night sign (burn, faded), lockers (fold +
#   scratches, faded), skyline (tear, faded), plaza (stain, b&w), barn (fold), snowy trees (burn), alley
#   (scratches + burn, faded), glacier (fold), kayak (stain, faded)
DEMO = [510, 2565, 849, 829, 473, 1776, 591, 10, 2067, 304, 1296, 234]


def latest(folder: Path, model: str) -> Path:
    """The latest training round of a model in folder: div_cgan_r3_G.pt rather than div_cgan_r2_G.pt."""
    rounds = {1 if p.name == f"{model}_G.pt" else int(p.name[len(model) + 2:-5]): p
              for p in folder.glob(f"{model}*_G.pt")
              if p.name == f"{model}_G.pt" or p.name[len(model):].removesuffix("_G.pt")[2:].isdigit()}
    return rounds[max(rounds)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, help="folder with the Places365 val_256 photos")
    ap.add_argument("--cache", type=Path, default=ROOT / "cache", help="where the split CSV files are kept")
    ap.add_argument("--out", type=Path, default=ROOT / "app" / "static" / "examples")
    ap.add_argument("--models", type=Path, nargs="+", help="trained models to judge with "
                    "(default: our model and the GAN without diversity, from the models folder)")
    ap.add_argument("--versions", type=int, default=1, help="versions of our model judged (the interface shows one "
                    "by default; the others appear on request)")
    ap.add_argument("--good", type=int, default=12, help="number of examples where the models work well")
    ap.add_argument("--hard", type=int, default=0, help="number of harder cases (for the report, not the demo)")
    ap.add_argument("--scan", type=int, default=3000, help="test photos to consider")
    ap.add_argument("--reuse-scores", action="store_true",
                    help="pick again from the scores of the last run (same models and noise) without rescoring")
    ap.add_argument("--auto", action="store_true", help="use the ranking rule alone instead of the reviewed DEMO list")
    args = ap.parse_args()
    if args.images is None:
        if not COLAB_ARCHIVE.is_dir():
            sys.exit("Give the folder of the Places365 val_256 photos with --images (or run this on Colab).")
        args.images = data.fetch_places("val", COLAB_ARCHIVE, Path("/content/data"))
    torch.set_grad_enabled(False)
    args.cache.mkdir(parents=True, exist_ok=True)
    splits = data.make_splits(args.images, args.cache)              # same seed: the same test photos as always
    test_params = data.make_eval_params(splits, args.cache)["test"]
    paths = args.models or [latest(ROOT / "models", n) for n in ("div_cgan", "cgan")]
    models = {p.stem.removesuffix("_G"): load_generator(p) for p in paths}
    noise = {}
    for name in models:
        f = ROOT / "models" / f"{name}_noise.pt"
        if f.exists():
            noise[name] = torch.load(f)["z"][:args.versions]
            print(f"{name}: judged on the versions of the first {args.versions} vectors of {f.name}")
    scores_csv = args.cache / "example_scores.csv"
    scores = pd.read_csv(scores_csv) if args.reuse_scores and scores_csv.exists() else None
    written, scores = export_examples(models, args.images, test_params, args.out, n_good=args.good,
                                      n_hard=args.hard, scan=args.scan, noise=noise, scores=scores,
                                      chosen=None if args.auto else DEMO)
    scores.round(3).to_csv(scores_csv, index=False)
    for path in written:
        print("wrote", path)
    table = pd.read_csv(args.out / "examples.csv")
    print(table[["example", "damage", "ageing", "damaged_share", "iou", "psnr_damage_after", "colour_error",
                 "variety"]].to_string(index=False))


if __name__ == "__main__":
    main()
