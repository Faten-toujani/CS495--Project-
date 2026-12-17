"""PyTorch Dataset and DataLoaders. Damage is drawn per photo on the CPU, ageing per batch on the GPU."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from .ageing import apply_fade, params_from_df, sample_fade_params
from .color import normalize_lab, rgb_to_lab
from .config import IMG_SIZE, SEED
from .damage import damage

DAMAGE_SEED = {"val": 1_000_000, "test": 2_000_000}   # validation photo i always gets damage seed 1_000_000 + i


class DamagedPlaces(Dataset):
    """One photo -> (clean, damaged, damage map, damage code, index). Images are uint8 (3, size, size).
    Training: random crop + horizontal flip and fresh random damage every time.
    Validation/test: full image and fixed damage (seed_base + index): every model sees exactly the same inputs.
    damage_fn: how the damage is drawn (default damage.damage; round 3 trains with realistic.train_damage)."""

    def __init__(self, paths, train: bool, seed_base: int = 0, size: int = IMG_SIZE, damage_fn=damage):
        self.paths = [Path(p) for p in paths]
        self.train, self.seed_base, self.damage_fn = train, seed_base, damage_fn
        self.tf = (v2.Compose([v2.RandomResizedCrop(size, scale=(0.5, 1.0), antialias=True),
                               v2.RandomHorizontalFlip()])        # never flip vertically: sky stays on top
                   if train else v2.Resize((size, size), antialias=True))

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = self.tf(torch.from_numpy(np.array(Image.open(self.paths[i]).convert("RGB"))).permute(2, 0, 1))
        seed = int(torch.randint(2 ** 31, ())) if self.train else self.seed_base + i
        damaged, mask, code = self.damage_fn(img.permute(1, 2, 0).contiguous().numpy(), np.random.default_rng(seed))
        return img, torch.from_numpy(damaged).permute(2, 0, 1), torch.from_numpy(mask), code, i


def make_loaders(splits: pd.DataFrame, eval_params: dict, img_dir: Path, batch_size: int = 64,
                 num_workers: int = 2, train_limit: int | None = None, eval_limit: int | None = None,
                 size: int = IMG_SIZE, train_damage=damage) -> dict:
    """DataLoaders + the fixed ageing settings of validation and test. *_limit: use fewer photos (quick tests).
    train_damage: damage of the training photos (validation and test always use damage.damage)."""
    train_files = splits.loc[splits.split == "train", "file"].to_numpy()[:train_limit]
    datasets = {"train": DamagedPlaces([img_dir / f for f in train_files], train=True, size=size,
                                       damage_fn=train_damage)}
    params = {}
    for name in ("val", "test"):
        df = eval_params[name].iloc[:eval_limit]                      # same order as the saved settings
        datasets[name] = DamagedPlaces([img_dir / f for f in df["file"]], train=False, seed_base=DAMAGE_SEED[name],
                                       size=size)
        params[name] = params_from_df(df)
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=num_workers > 0, multiprocessing_context="fork" if num_workers > 0 else None)
    return {
        "train": DataLoader(datasets["train"], shuffle=True, drop_last=True,
                            generator=torch.Generator().manual_seed(SEED), **kw),
        "val": DataLoader(datasets["val"], shuffle=False, **kw),
        "test": DataLoader(datasets["test"], shuffle=False, **kw),
        "params": params,
    }


def make_batch(clean, damaged, mask, p: dict, device):
    """uint8 batches -> model tensors on the device.
    x: damaged + aged photo (normalised Lab) = input · y: original photo (normalised Lab) = target
    m: damage map (1 channel, 0/1) = second target. No manual labels: we made the damage."""
    f = lambda t: t.to(device, non_blocking=True).float() / 255
    x = normalize_lab(apply_fade(rgb_to_lab(f(damaged)), p))
    y = normalize_lab(rgb_to_lab(f(clean)))
    m = mask.to(device, non_blocking=True).float().unsqueeze(1)
    return x, y, m


def to_device_batch(batch, device, params: dict | None = None, generator: torch.Generator | None = None):
    """Loader batch -> (x, y, m, mode, code). params=None: fresh random ageing (training, from `generator`);
    params=fixed settings of validation/test, picked by image index."""
    clean, damaged, mask, code, idx = batch
    p = sample_fade_params(len(clean), generator) if params is None else {k: v[idx] for k, v in params.items()}
    x, y, m = make_batch(clean, damaged, mask, p, device)
    return x, y, m, p["mode"].to(device), code.to(device)
