"""Restore any photo, at its own resolution. Used by the notebook (real damaged photos) and by the web interface.

The model was trained on 128-pixel photos, so damage and objects have a certain size in pixels. A large photo is
first reduced so its shorter side is `work_size` (the training scale), restored there, then brought back to full
resolution: tone and colour corrections are applied everywhere at full sharpness, and the rebuilt pixels replace
the photo only where the damage map says the photo is damaged.

The person can also mark damage the model did not find (`marks`). Marked pixels are first filled from their
surroundings, then rebuilt by the model like any damaged area.
"""
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .color import net_to_rgb, rgb_to_net
from .model import Generator

MAX_SIDE = 1024          # larger photos are reduced first (speed of the interface on a laptop CPU)


def load_generator(path, device="cpu") -> Generator:
    ck = torch.load(path, map_location=device, weights_only=False)
    G = Generator(z_dim=ck["config"]["z_dim"])
    G.load_state_dict(ck["state_dict"])
    G.name = ck.get("name", Path(path).stem)
    return G.to(device).eval()


def resize(t: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.interpolate(t, size=(h, w), mode="bilinear", align_corners=False, antialias=True)


def prefill(img: np.ndarray, marks: np.ndarray, fill: str) -> np.ndarray:
    """Fill the marked pixels before the model sees them.
    "inpaint": classical inpainting from the surrounding pixels (Telea 2004): thin cracks and small flakes vanish,
               larger areas become a smooth guess that the model then rebuilds.
    "paper":   flat light grey, like the torn-off areas the model was trained on."""
    out = img.copy()
    if fill == "paper":
        out[marks] = 225
        return out
    H, W = marks.shape
    s = min(1.0, 256 / min(H, W))                       # inpaint a small copy: same look, much faster
    small = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    m_small = cv2.resize(marks.astype(np.uint8), small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    m_small = cv2.dilate(m_small, np.ones((3, 3), np.uint8))
    filled = cv2.inpaint(small, m_small, 3, cv2.INPAINT_TELEA)
    out[marks] = cv2.resize(filled, (W, H), interpolation=cv2.INTER_CUBIC)[marks]
    return out


@torch.no_grad()
def restore(G: Generator, img: np.ndarray, n_versions: int = 3, work_size: int = 128, seed: int = 0,
            marks: np.ndarray | None = None, fill: str = "inpaint", z: torch.Tensor | None = None,
            threshold: float = 0.5, grow: int = 1) -> dict:
    """uint8 RGB (H, W, 3) -> {"damage": uint8 (H, W) probability x 255, "versions": [uint8 (H, W, 3), ...]}.
    A model without noise always gives one version. Same seed -> same versions.
    marks: optional (H', W') array, nonzero = damage marked by the person (any size: it is resized to the photo).
    z: optional noise vectors (n, z_dim), one version each, used instead of drawing n_versions from `seed`.
    threshold: damage probability above which a pixel is rebuilt; grow: the rebuilt area is grown by this many
    work-scale pixels around what was found (it covers the faint edges of the damage)."""
    device = next(G.parameters()).device
    H, W = img.shape[:2]
    if max(H, W) > MAX_SIDE:
        s = MAX_SIDE / max(H, W)
        H, W = round(H * s), round(W * s)
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    marked = None
    if marks is not None and np.any(marks):
        marked = cv2.resize((marks > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        marked = cv2.dilate(marked, np.ones((3, 3), np.uint8)) > 0       # cover the edge of each stroke
        img = prefill(img, marked, fill)
    rgb = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().to(device) / 255
    x_full = rgb_to_net(rgb)

    # the photo at the training scale, padded to a multiple of 16 (4 poolings in the U-Net)
    s = work_size / min(H, W)
    h, w = max(16, round(H * s)), max(16, round(W * s))
    ph, pw = -h % 16, -w % 16
    x = F.pad(resize(x_full, h, w), (0, pw, 0, ph), mode="replicate")

    if not G.z_dim:
        z = None
    elif z is None:
        z = torch.randn(n_versions, G.z_dim, generator=torch.Generator().manual_seed(seed))
    n = len(z) if z is not None else 1
    pred, logits = G(x.expand(n, -1, -1, -1), z.to(device) if z is not None else None)
    pred, logits = pred[..., :h, :w], logits[..., :h, :w]
    x = x[..., :h, :w]

    # back to full resolution
    prob_full = resize(torch.sigmoid(logits), H, W)
    cut = math.log(threshold / (1 - threshold))                 # the same threshold on the logits
    soft = resize((logits > cut).float(), H, W).round()         # damaged pixels, decided at the work scale
    k = max(3, (round(H / h) * 2 * grow) | 1)                   # grow the map by about `grow` work pixels
    soft = F.max_pool2d(soft, k, stride=1, padding=k // 2)
    if marked is not None:                                     # marked by the person: always rebuilt
        soft = torch.maximum(soft, torch.from_numpy(marked).float().to(device)[None, None])
    soft = F.avg_pool2d(soft, k, stride=1, padding=k // 2, count_include_pad=False)   # soft edge
    correction = resize(pred - x, H, W)                         # tone / colour changes, smooth
    rebuilt = resize(pred, H, W)                                # pixels drawn by the model
    out = soft * rebuilt + (1 - soft) * (x_full + correction)

    to_u8 = lambda t: (t.clamp(0, 1) * 255).round().byte().cpu().numpy()
    return {"damage": to_u8(prob_full[0, 0]),
            "versions": [to_u8(net_to_rgb(o[None])[0].permute(1, 2, 0)) for o in out]}
