"""Example photos for the web interface, taken from the test set: the clearest successes (and, optionally, harder
cases for the report).

Each example is a test photo with exactly the damage and ageing it had in the evaluation. The models work at 128
pixels, but the original photo has 256: the undamaged parts are shown at 256 (sharp), and only the damaged pixels
come from the 128-pixel damaged photo, enlarged. The interface reduces the photo back to 128 to find the damage,
so the model sees what it was evaluated on.

The examples are chosen by running the trained models on candidates and judging every version the interface will
show (for our model: one version per chosen noise vector, see noise.py). A success is a photo whose damage every
model found by itself and rebuilt close to the original in every version, without a coloured blotch. Among the
successes, photos where the versions of our model differ visibly are preferred, since several versions are the point
of that model. The examples show the models at their best; the test-set averages, not these examples, are the
results of the project.
"""
import itertools
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from .ageing import MODES, apply_fade, params_from_df
from .color import lab_to_rgb, rgb_to_lab
from .damage import DAMAGES, damage_names
from .dataset import DAMAGE_SEED, DamagedPlaces
from .infer import restore

MIN_DAMAGE = 0.03            # a harder case must show some damage: at least 3% of the photo
GOOD_MIN_DAMAGE = 0.05       # a success shows clearly visible damage...
GOOD_IOU = 0.75              # ...that every model found by itself...
GOOD_MAX_DAMAGE = 0.15       # ...that is not a large hole (those are rebuilt as a blur by every model)...
GOOD_MAX_COLOUR_ERROR = 20   # ...and where no version painted a wrong colour (worst patch, see colour_error)


def sharp_example(original: np.ndarray, damaged: np.ndarray, mask: np.ndarray, p: dict, size: int) -> np.ndarray:
    """Test photo at `size` pixels: the original outside the damage, the enlarged 128-pixel damage inside it,
    then the same ageing as in the evaluation (the ageing does not depend on the resolution)."""
    clean = cv2.resize(original, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    up = cv2.resize(damaged, (size, size), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    grown = cv2.dilate(mask, np.ones((3, 3), np.uint8))                       # include the faint damage edges
    alpha = cv2.resize(grown.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)[..., None]
    mixed = torch.from_numpy(alpha * up + (1 - alpha) * clean).permute(2, 0, 1)[None] / 255
    aged = lab_to_rgb(apply_fade(rgb_to_lab(mixed.clamp(0, 1)), p))[0]
    return (aged.permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8)


def colour_error(out: np.ndarray, target: np.ndarray, where: np.ndarray) -> float:
    """How wrong the colours of the rebuilt pixels are (Lab a, b; lightness ignored) in the worst part of the
    damage: the distance averaged over 9x9 neighbourhoods, worst neighbourhood inside the damage. A coloured blotch
    is local: averaged over the whole damage (or even its worst 5%) a small one disappears in a large stain."""
    ab = lambda img: cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 1:].astype(np.float32)
    d = cv2.blur(np.linalg.norm(ab(out) - ab(target), axis=2), (9, 9))
    return float(d[where].max())


def variety(versions: list) -> float:
    """How different the versions are: mean absolute difference between every two of them, in 0-255 levels, over the
    whole photo (the versions of a black-and-white photo can differ in colour everywhere)."""
    if len(versions) < 2:
        return 0.0
    return float(np.mean([np.abs(a.astype(np.float32) - b.astype(np.float32)).mean()
                          for a, b in itertools.combinations(versions, 2)]))


def psnr(a: np.ndarray, b: np.ndarray, where: np.ndarray | None = None) -> float:
    se = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean(2)
    mse = se[where].mean() if where is not None else se.mean()
    return float(10 * np.log10(255 ** 2 / max(mse, 1e-3)))


class Candidates:
    """The damaged test (or validation) photos at `size` pixels, exactly as evaluated:
    candidates[i] -> (photo, original, damage map, damage code, ageing)."""

    def __init__(self, img_dir: Path, test_params: pd.DataFrame, size: int = 256, split: str = "test"):
        self.files = [Path(img_dir) / f for f in test_params["file"]]
        self.ds = DamagedPlaces(self.files, train=False, seed_base=DAMAGE_SEED[split])
        self.params, self.size, self.names = params_from_df(test_params), size, test_params["file"]

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i: int):
        _, damaged, mask, code, _ = self.ds[i]
        mask = mask.numpy()
        original = np.array(Image.open(self.files[i]).convert("RGB"))
        p = {k: v[[i]] for k, v in self.params.items()}
        x = sharp_example(original, damaged.permute(1, 2, 0).numpy(), mask, p, self.size)
        target = cv2.resize(original, (self.size, self.size), interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST) > 0
        return x, target, m, int(code), MODES[int(self.params["mode"][i])]


@torch.no_grad()
def score_candidates(models: dict, cands: Candidates, scan: int = 3000, noise: dict | None = None,
                     log=print) -> pd.DataFrame:
    """Run each model on the first `scan` damaged test photos (as shown in the interface) and measure, for every
    version it shows: damage found (IoU), PSNR inside the damage and on the whole photo, colour error; and how much
    the versions differ. noise: {model name: noise vectors}, one version each (default: one version, seed 0).
    The table keeps each model's numbers and the worst of them (iou, psnr_damage_after, psnr_after, colour_error):
    a photo is only as good as its worst version."""
    noise = noise or {}
    rows = []
    for i in range(min(scan, len(cands))):
        x, target, m, code, mode = cands[i]
        if code == 0 or m.mean() < MIN_DAMAGE:
            continue
        row = dict(index=i, file=cands.names.iloc[i], damage=damage_names(code), code=code, ageing=mode,
                   damaged_share=float(m.mean()), psnr_damage_before=psnr(x, target, m), psnr_before=psnr(x, target))
        for name, G in models.items():
            out = restore(G, x, n_versions=1, seed=0, z=noise.get(name))
            found, vs = out["damage"] > 127, out["versions"]
            row[f"iou {name}"] = float((found & m).sum() / max(1, (found | m).sum()))
            row[f"psnr_damage_after {name}"] = min(psnr(y, target, m) for y in vs)
            row[f"psnr_after {name}"] = min(psnr(y, target) for y in vs)
            row[f"colour_error {name}"] = max(colour_error(y, target, m) for y in vs)
            row[f"variety {name}"] = variety(vs)
        rows.append(row)
        if len(rows) % 250 == 0:
            log(f"  {i + 1}/{min(scan, len(cands))} test photos scored")
    df = pd.DataFrame(rows)
    if len(df):
        for col in ("iou", "psnr_damage_after", "psnr_after"):
            df[col] = df[[f"{col} {name}" for name in models]].min(axis=1)
        df["colour_error"] = df[[f"colour_error {name}" for name in models]].max(axis=1)
        df["variety"] = df[[f"variety {name}" for name in models]].max(axis=1)
    return df


def pick(df: pd.DataFrame, n_good: int = 6, n_hard: int = 0) -> tuple[list, list]:
    """Successes: among the photos every version of every model handled well, the best rebuilt (PSNR inside the
    damage, worst version), then the most varied (versions that differ; half the weight), preferring photos that
    add a kind of damage or ageing not shown yet. Harder cases: the photo whose damage was missed the most, and the worst rebuilt large
    damage."""
    if not len(df):
        return [], []
    ok = df[(df.iou >= GOOD_IOU) & (df.damaged_share >= GOOD_MIN_DAMAGE) & (df.damaged_share <= GOOD_MAX_DAMAGE)
            & (df.colour_error <= GOOD_MAX_COLOUR_ERROR)]
    score = ok.psnr_damage_after.rank(pct=True) + 0.5 * ok.variety.rank(pct=True)   # quality first
    ok = ok.loc[score.sort_values(ascending=False).index].head(max(n_good, len(ok) // 3))   # the best third
    good, kinds, modes = [], set(), set()
    for i in ok.index:                                   # first pass: something new each time
        new = {k for b, k in enumerate(DAMAGES) if df.code[i] >> b & 1} - kinds
        if len(good) < n_good and (new or df.ageing[i] not in modes):
            good.append(i)
            kinds |= new
            modes.add(df.ageing[i])
    good += [i for i in ok.index if i not in good][:n_good - len(good)]
    hard = []
    left = df[~df.index.isin(good) & (df.damaged_share >= 2 * MIN_DAMAGE)]
    if len(left) and n_hard > 0:
        hard.append(left.iou.idxmin())                   # the model did not see the damage
    big = left[~left.index.isin(hard) & (left.damaged_share > 0.15)]
    if len(big) and len(hard) < n_hard:
        hard.append(big.psnr_damage_after.idxmin())      # a large hole, rebuilt badly
    return good, hard


def export_examples(models, img_dir: Path, test_params: pd.DataFrame, out_dir: Path, n_good: int = 6,
                    n_hard: int = 0, scan: int = 3000, size: int = 256, noise: dict | None = None,
                    scores: pd.DataFrame | None = None, chosen: list | None = None,
                    log=print) -> tuple[list, pd.DataFrame]:
    """Write good_1.jpg ... (and hard_1.jpg ...) to out_dir (older example photos are removed) and examples.csv,
    which says what each one shows and how the models did on it. models: {name: generator}, or one generator.
    noise: {name: noise vectors} for the models that show several versions (as the interface does).
    scores: the table of an earlier score_candidates run with the same models and noise, to pick again quickly.
    chosen: test photo numbers to use as the good examples, in this order, instead of pick() (for example after
    looking at the best-ranked candidates). Returns the files written and the scores of every candidate."""
    if not isinstance(models, dict):
        models = {"model": models}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = Candidates(img_dir, test_params, size)
    df = score_candidates(models, cands, scan, noise, log) if scores is None else scores
    good, hard = pick(df, n_good, n_hard)
    if chosen:
        good = [df.index[df["index"] == i][0] for i in chosen]
    for old in [*out_dir.glob("test_*.jpg"), *out_dir.glob("good_*.jpg"), *out_dir.glob("hard_*.jpg")]:
        old.unlink()
    written, table = [], []
    for prefix, chosen in (("good", good), ("hard", hard)):
        for k, j in enumerate(chosen, start=1):
            row = df.loc[j]
            path = out_dir / f"{prefix}_{k}.jpg"
            cv2.imwrite(str(path), cv2.cvtColor(cands[int(row["index"])][0], cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            written.append(path)
            table.append({"example": path.name, **row.drop(["code"]).to_dict()})
    pd.DataFrame(table).round(3).to_csv(out_dir / "examples.csv", index=False)
    return written, df
