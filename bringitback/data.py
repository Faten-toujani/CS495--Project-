"""Data acquisition and cleaning: Places365 download, colourfulness filter, splits, fixed evaluation settings."""
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image
from tqdm.auto import tqdm

from .ageing import params_to_df, sample_fade_params
from .config import SEED

BASE_URL = "http://data.csail.mit.edu/places/places365/"
ARCHIVES = {  # split -> (file, md5, number of images)
    "val": ("val_256.tar", "e27b17d8d44f4af9a78502beb927f808", 36_500),      # 501 MB
    "test": ("test_256.tar", "f532f6ad7b582262a2ec8009075e186b", 328_500),   # 4.4 GB
}
CF_MIN = 6.0                    # below: black-and-white or toned photos (chosen by inspection in Deliverable 2)
N_VAL, N_TEST = 2_000, 3_000


def download(url: str, dst: Path, chunk: int = 1 << 20, retries: int = 10) -> None:
    """Resumable download: on a dropped connection it continues where it stopped."""
    for _ in range(retries):
        pos = dst.stat().st_size if dst.exists() else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 416:          # nothing left to download
                    return
                r.raise_for_status()
                if r.status_code != 206:          # server ignored the Range header -> restart
                    pos = 0
                total = pos + int(r.headers.get("content-length", 0))
                with open(dst, "ab" if pos else "wb") as f, \
                        tqdm(total=total, initial=pos, unit="B", unit_scale=True, desc=dst.name) as bar:
                    for block in r.iter_content(chunk):
                        f.write(block)
                        bar.update(len(block))
            return
        except requests.exceptions.RequestException as e:
            print(f"interrupted ({type(e).__name__}), resuming...")
    raise RuntimeError(f"download failed: {url}")


def md5sum(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fetch_places(source: str, cache_dir: Path, data_root: Path) -> Path:
    """Download (once, cached on Drive), verify by MD5 and extract to the fast local disk."""
    fname, md5, n_expected = ARCHIVES[source]
    img_dir = data_root / f"{source}_256"
    if img_dir.exists() and sum(1 for _ in img_dir.glob("*.jpg")) == n_expected:
        print(f"{img_dir} already extracted")
        return img_dir
    data_root.mkdir(parents=True, exist_ok=True)
    cached, local = cache_dir / fname, data_root / fname
    if cached.exists():
        archive = cached
    else:
        download(BASE_URL + fname, local)
        if md5sum(local) != md5:
            local.unlink()
            raise RuntimeError("Checksum mismatch: corrupted download, run again.")
        tmp = cached.with_name(fname + ".part")
        shutil.copy(local, tmp)           # copy then rename: never a half-copied archive on Drive
        os.replace(tmp, cached)
        archive = local
    subprocess.run(["tar", "-xf", str(archive), "-C", str(data_root)], check=True)
    local.unlink(missing_ok=True)
    n = sum(1 for _ in img_dir.glob("*.jpg"))
    assert n == n_expected, f"found {n} images, expected {n_expected}"
    print(f"{n:,} images in {img_dir}")
    return img_dir


def colorfulness(path: Path, size: int = 64) -> float:
    """Hasler & Süsstrunk (2003) colourfulness on a 64x64 version: 0 = no colour at all."""
    with Image.open(path) as im:
        im.draft("RGB", (size, size))
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    rg = rgb[..., 0] - rgb[..., 1]
    yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def make_splits(img_dir: Path, cache_dir: Path, source: str = "val") -> pd.DataFrame:
    """Remove photos without colour, then split the rest (seeded) into train / val / test. Cached as CSV."""
    stats_csv = cache_dir / f"colorfulness_{source}.csv"
    if stats_csv.exists():
        stats = pd.read_csv(stats_csv)
    else:
        files = sorted(img_dir.glob("*.jpg"))
        stats = pd.DataFrame({"file": [p.name for p in files],
                              "colorfulness": [colorfulness(p) for p in tqdm(files, desc="colourfulness")]})
        stats.to_csv(stats_csv, index=False)
        stats = pd.read_csv(stats_csv)    # same float rounding as a later run that reads the cache
    clean = stats[stats.colorfulness >= CF_MIN].sample(frac=1, random_state=SEED)
    split = np.full(len(clean), "train", dtype=object)
    split[:N_VAL] = "val"
    split[N_VAL:N_VAL + N_TEST] = "test"
    splits = pd.concat([clean.assign(split=split), stats[stats.colorfulness < CF_MIN].assign(split="excluded")])
    splits = splits.sort_values("file").reset_index(drop=True)
    splits.to_csv(cache_dir / f"splits_{source}.csv", index=False)
    return splits


def make_eval_params(splits: pd.DataFrame, cache_dir: Path) -> dict:
    """Fixed ageing settings for validation and test (one row per photo), saved as CSV."""
    out = {}
    for i, name in enumerate(("val", "test"), start=1):
        files = splits.loc[splits.split == name, "file"].to_numpy()
        df = params_to_df(files, sample_fade_params(len(files), torch.Generator().manual_seed(SEED + i)))
        df.to_csv(cache_dir / f"fade_params_{name}.csv", index=False)
        out[name] = df
    return out
