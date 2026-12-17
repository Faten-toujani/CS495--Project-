"""Project-wide settings: one place for seeds, sizes and the device."""
import random

import numpy as np
import torch

SEED = 42
IMG_SIZE = 128          # training resolution (pixels)
Z_DIM = 16              # size of the random noise vector that makes the restored versions differ


def seed_everything(seed: int = SEED) -> None:
    """Same seed -> same splits, damage, ageing and initial weights."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
