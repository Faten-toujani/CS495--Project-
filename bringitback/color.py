"""RGB <-> Lab conversion in PyTorch (batched, runs on the GPU).

L is the brightness (the black-and-white picture), a and b hold the colour.
Constants are the same as scikit-image (sRGB, D65 white).
"""
import torch

_RGB2XYZ = torch.tensor([[0.412453, 0.357580, 0.180423],
                         [0.212671, 0.715160, 0.072169],
                         [0.019334, 0.119193, 0.950227]])
_XYZ2RGB = torch.linalg.inv(_RGB2XYZ)
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])     # D65 reference white
_D = 6 / 29                                        # where the Lab curve switches from linear to cube root

L_SCALE, AB_SCALE = 50.0, 110.0                    # network scaling: L -> [-1, 1], a/b -> about [-1, 1]


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) sRGB in [0,1] -> (B,3,H,W) Lab: L in [0,100], a and b roughly in [-110, 110]."""
    lin = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)   # undo gamma
    xyz = torch.einsum("ij,bjhw->bihw", _RGB2XYZ.to(rgb), lin)                       # RGB -> XYZ
    xyz = xyz / _WHITE.to(rgb).view(1, 3, 1, 1)
    f = torch.where(xyz > _D ** 3, xyz.clamp_min(_D ** 3) ** (1 / 3), xyz / (3 * _D ** 2) + 4 / 29)
    fx, fy, fz = f.unbind(1)
    return torch.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], dim=1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Exact inverse of rgb_to_lab. Colours a screen cannot display are clipped to [0,1]."""
    L, a, b = lab.unbind(1)
    fy = (L + 16) / 116
    f = torch.stack([fy + a / 500, fy, fy - b / 200], dim=1)
    xyz = torch.where(f > _D, f ** 3, 3 * _D ** 2 * (f - 4 / 29)) * _WHITE.to(lab).view(1, 3, 1, 1)
    lin = torch.einsum("ij,bjhw->bihw", _XYZ2RGB.to(lab), xyz).clamp(0, 1)
    rgb = torch.where(lin > 0.0031308, 1.055 * lin.clamp_min(0.0031308) ** (1 / 2.4) - 0.055, 12.92 * lin)
    return rgb.clamp(0, 1)


def normalize_lab(lab: torch.Tensor) -> torch.Tensor:
    return torch.cat([lab[:, :1] / L_SCALE - 1, lab[:, 1:] / AB_SCALE], dim=1)


def denormalize_lab(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([(x[:, :1] + 1) * L_SCALE, x[:, 1:] * AB_SCALE], dim=1)


def rgb_to_net(rgb: torch.Tensor) -> torch.Tensor:
    """RGB in [0,1] -> normalised Lab, the network's input/output format."""
    return normalize_lab(rgb_to_lab(rgb))


def net_to_rgb(x: torch.Tensor) -> torch.Tensor:
    """Normalised Lab (network format) -> RGB in [0,1]."""
    return lab_to_rgb(denormalize_lab(x.float()))
