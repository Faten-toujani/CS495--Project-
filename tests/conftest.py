import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def photo():
    """A colourful 96x128 test picture: smooth colour gradients + a few shapes (no download needed)."""
    yy, xx = np.mgrid[0:96, 0:128] / 128
    img = np.stack([180 * xx + 40, 150 * yy + 60, 200 - 120 * xx * yy], -1)
    img[20:50, 30:70] = [200, 40, 40]
    img[60:90, 80:120] = [30, 160, 60]
    return img.clip(0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def image_folder(tmp_path_factory, photo):
    """60 small colourful photos named like Places365, for end-to-end tests."""
    d = tmp_path_factory.mktemp("places")
    rng = np.random.default_rng(0)
    for i in range(60):
        img = np.roll(photo, rng.integers(0, 128), axis=1)[:, :96]
        img = (img.astype(int) + rng.integers(-40, 40, 3)).clip(0, 255).astype(np.uint8)
        Image.fromarray(img).resize((64, 64)).save(d / f"Places365_val_{i:08d}.jpg")
    return d
