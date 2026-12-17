"""Ageing of the whole photo: none, black-and-white, sepia, faded (applied in Lab, on the GPU)."""
import math

import pandas as pd
import torch

from .color import lab_to_rgb, rgb_to_lab

MODES = ("none", "bw", "sepia", "faded")
MODE_PROBS = (0.3, 0.3, 0.1, 0.3)


def sample_fade_params(n: int, generator: torch.Generator | None = None) -> dict:
    """Random ageing settings for n photos (sampled on the CPU so a seed gives identical results everywhere)."""
    def u(lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=generator)

    mode = torch.multinomial(torch.tensor(MODE_PROBS), n, replacement=True, generator=generator)
    none, sepia, faded = mode == MODES.index("none"), mode == MODES.index("sepia"), mode == MODES.index("faded")
    return {
        "mode": mode,
        "saturation": torch.where(faded, u(0.0, 0.7), torch.where(none, 1.0, 0.0)),  # colour that survives
        "cast_a": torch.where(sepia, u(4, 12), torch.where(faded, u(-6, 14), 0.0)),   # + red / - green tint
        "cast_b": torch.where(sepia, u(14, 30), torch.where(faded, u(-4, 30), 0.0)),  # + yellow / - blue tint
        "unevenness": torch.where(faded, u(0, 0.8), 0.0),      # how much the colour loss varies across the photo
        "angle": u(0, 2 * math.pi),                            # direction of that variation
        "black": torch.where(faded, u(0, 25), 0.0),            # lifted blacks: the darkest tone becomes this L
        "white": torch.where(faded, u(80, 100), 100.0),        # dimmed whites: the lightest tone becomes this L
    }


def apply_fade(lab: torch.Tensor, p: dict) -> torch.Tensor:
    """Age a batch of Lab images with the settings p. Returns the aged photo, as Lab."""
    B, _, H, W = lab.shape
    q = {k: v.to(lab.device, lab.dtype).view(B, 1, 1, 1) for k, v in p.items() if k != "mode"}
    L, ab = lab[:, :1], lab[:, 1:]

    # 1. contrast loss (faded prints only): L range [0, 100] is squeezed into [black, white]
    L = q["black"] + L * (q["white"] - q["black"]) / 100

    # 2. colour loss, possibly uneven: surviving saturation varies linearly across the photo
    ys = torch.linspace(-1, 1, H, device=lab.device).view(1, 1, H, 1)
    xs = torch.linspace(-1, 1, W, device=lab.device).view(1, 1, 1, W)
    ramp = torch.cos(q["angle"]) * xs + torch.sin(q["angle"]) * ys
    saturation = (q["saturation"] * (1 + q["unevenness"] * ramp)).clamp(0, 1)

    # 3. colour tint shaped by lightness: sepia strongest in mid-tones, faded everywhere (stronger in light areas)
    t = L / 100
    is_sepia = (p["mode"] == MODES.index("sepia")).to(lab.device).view(B, 1, 1, 1)
    weight = torch.where(is_sepia, 4 * t * (1 - t), 0.4 + 0.6 * t)
    cast = torch.cat([q["cast_a"], q["cast_b"]], dim=1) * weight

    degraded = torch.cat([L, ab * saturation + cast], dim=1)
    # 4. Lab -> RGB -> Lab clips impossible colours: the result is exactly what a scanned photo could be
    return rgb_to_lab(lab_to_rgb(degraded))


def params_to_df(files, p: dict) -> pd.DataFrame:
    df = pd.DataFrame({k: v.numpy() for k, v in p.items()})
    df["mode"] = [MODES[m] for m in df["mode"]]
    df.insert(0, "file", list(files))
    return df


def params_from_df(df: pd.DataFrame) -> dict:
    p = {k: torch.tensor(df[k].to_numpy(), dtype=torch.float32) for k in df.columns if k not in ("file", "mode")}
    p["mode"] = torch.tensor([MODES.index(m) for m in df["mode"]])
    return p
