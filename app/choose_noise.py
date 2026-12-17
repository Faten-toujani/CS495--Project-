"""Choose the noise vectors the interface uses for the versions of our model (see bringitback/noise.py), then
compare them on the test photos with random noise (the evaluation protocol of the notebook). CPU, about 30 minutes.

    python app/choose_noise.py --images path/to/val_256
    Colab: !python /content/drive/MyDrive/pickcolor/bring-it-back/app/choose_noise.py

Writes models/<model>_noise.pt (read by app/server.py) and runs/results/noise_choice_<model>.csv.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bringitback.data as data  # noqa: E402
from bringitback import metrics  # noqa: E402
from bringitback.ageing import params_from_df  # noqa: E402
from bringitback.dataset import DAMAGE_SEED, DamagedPlaces  # noqa: E402
from bringitback.infer import load_generator  # noqa: E402
from bringitback.noise import choose_noise  # noqa: E402

COLAB_ARCHIVE = Path("/content/drive/MyDrive/pickcolor")


def loader(img_dir: Path, df: pd.DataFrame, split: str) -> DataLoader:
    ds = DamagedPlaces([img_dir / f for f in df["file"]], train=False, seed_base=DAMAGE_SEED[split])
    return DataLoader(ds, batch_size=50, shuffle=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, help="folder with the Places365 val_256 photos")
    ap.add_argument("--cache", type=Path, default=ROOT / "cache", help="where the split CSV files are kept")
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "div_cgan_r2_G.pt")
    ap.add_argument("--pool", type=int, default=64, help="candidate noise vectors")
    ap.add_argument("--keep", type=int, default=32, help="vectors kept for the interface (the better half)")
    ap.add_argument("--photos", type=int, default=300, help="damaged validation photos used to judge them")
    ap.add_argument("--test", type=int, default=3000, help="test photos for the comparison (0 = skip it)")
    ap.add_argument("--reuse", action="store_true", help="keep the vectors already chosen, only run the comparison")
    args = ap.parse_args()
    if args.images is None:
        if not COLAB_ARCHIVE.is_dir():
            sys.exit("Give the folder of the Places365 val_256 photos with --images (or run this on Colab).")
        args.images = data.fetch_places("val", COLAB_ARCHIVE, Path("/content/data"))
    torch.set_grad_enabled(False)
    args.cache.mkdir(parents=True, exist_ok=True)
    params = data.make_eval_params(data.make_splits(args.images, args.cache), args.cache)
    G = load_generator(args.model)
    lpips_fn = metrics.get_lpips("cpu")

    out = args.model.with_name(args.model.name.replace("_G.pt", "_noise.pt"))
    if args.reuse and out.exists():
        res = torch.load(out)
        print(f"using the vectors already chosen in {out.name}: candidates {res['index'].tolist()}")
    else:
        print(f"judging {args.pool} candidate noise vectors on {args.photos} damaged validation photos")
        res = choose_noise(G, loader(args.images, params["val"], "val"), params_from_df(params["val"]), "cpu",
                           lpips_fn, pool=args.pool, keep=args.keep, photos=args.photos)
        torch.save({"z": res["z"], "index": res["index"], "quality": res["quality"],
                    "pool_quality": res["pool_quality"], "best": res["best"], "dist": res["dist"],
                    "how": "chosen on the validation photos by bringitback/noise.py (app/choose_noise.py)"}, out)
        q = res["pool_quality"]
        print(f"wrote {out.name}: candidates {res['index'].tolist()}")
        print(f"  quality (LPIPS inside the damage relative to a typical candidate, lower = better):")
        print(f"    chosen first three {[round(float(v), 2) for v in res['quality'][:3]]}, old versions 1-3 "
              f"{[round(float(v), 2) for v in q[:3]]}, all candidates {float(q.min()):.2f}-{float(q.max()):.2f}")
        print(f"  difference between the three versions inside the damage: chosen {res['variety']:.4f}, "
              f"old {res['old_variety']:.4f}")

    if args.test:
        test = params["test"].iloc[:args.test]
        tl, tp = loader(args.images, test, "test"), params_from_df(test)
        rows = {}
        for label, z in (("random noise (report protocol)", None), ("chosen noise (interface)", res["z"][:3])):
            print(f"test, {label}...")
            df = metrics.evaluate(G, tl, tp, "cpu", n_versions=3, lpips_fn=lpips_fn, z_fixed=z)
            rows[label] = metrics.summarize(df).loc["all"]
        table = pd.DataFrame(rows).T
        cols = [c for c in ("psnr", "psnr_damage", "psnr_outside", "lpips", "lpips_damage", "colour_ratio",
                            "diversity", "best_psnr_damage") if c in table]
        table = table[cols].round(3)
        dest = ROOT / "runs" / "results" / f"noise_choice_{args.model.name.removesuffix('_G.pt')}.csv"
        table.to_csv(dest)
        print(table.to_string())
        print(f"wrote {dest}")


if __name__ == "__main__":
    main()
