"""Generator (U-Net with noise) and discriminator (conditional PatchGAN).

The same Generator class is used by the three models we compare:
    unet_l1   z_dim = 0  -> plain U-Net, one answer per photo (the baseline)
    cgan      z_dim = 16 -> receives noise, trained with a discriminator
    div_cgan  z_dim = 16 -> same, plus a diversity loss that forces different noise to give different photos
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from .config import Z_DIM


class DoubleConv(nn.Sequential):
    """(3x3 conv -> BatchNorm -> ReLU) x 2: the basic U-Net block."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class Up(nn.Module):
    """x2 bilinear upsampling then a 3x3 conv. (A transposed convolution leaves checkerboard patterns, which a
    discriminator then keeps chasing.)"""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, padding=1)

    def forward(self, h):
        return self.conv(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))


class FiLM(nn.Module):
    """Noise modulation: z -> one scale and one shift per channel, h * (1 + scale) + shift (as in AdaIN/StyleGAN).
    Small random start: the noise has a (tiny) effect from the first step, otherwise the diversity loss would
    have no gradient (two identical versions -> |difference| = 0 -> slope 0)."""

    def __init__(self, z_dim: int, channels: int):
        super().__init__()
        self.fc = nn.Linear(z_dim, 2 * channels)
        nn.init.normal_(self.fc.weight, std=0.02)
        nn.init.zeros_(self.fc.bias)

    def forward(self, h, z):
        scale, shift = self.fc(z).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        return h * (1 + scale) + shift


class Generator(nn.Module):
    """Damaged photo x (normalised Lab) [+ noise z] -> (restored photo, damage-map logits).

    restored = x + correction: the network only predicts what to change, so on intact areas it has to learn to
               output almost nothing, and an untrained network already returns the input ("do nothing").
    damage map = one extra output channel: a score per pixel, > 0 means 'damaged' (sigmoid -> probability).
    Noise z (z_dim > 0) modulates every decoder level, where the missing content is drawn."""

    def __init__(self, z_dim: int = Z_DIM, base: int = 32, depth: int = 4):
        super().__init__()
        self.z_dim = z_dim
        chs = [min(base * 2 ** i, 512) for i in range(depth + 1)]        # 32, 64, 128, 256, 512
        self.downs = nn.ModuleList()
        c = 3
        for ch in chs[:-1]:
            self.downs.append(DoubleConv(c, ch))
            c = ch
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(chs[-2], chs[-1])                   # 8x8 at 128 px: sees the whole photo
        self.ups, self.convs, self.films = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = chs[-1]
        if z_dim:
            self.film_bottleneck = FiLM(z_dim, c)
        for ch in reversed(chs[:-1]):
            self.ups.append(Up(c, ch))
            self.convs.append(DoubleConv(2 * ch, ch))
            if z_dim:
                self.films.append(FiLM(z_dim, ch))
            c = ch
        self.head = nn.Conv2d(chs[0], 4, 1)                              # 3 photo channels + 1 damage map
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None):
        if self.z_dim and z is None:
            z = torch.randn(len(x), self.z_dim, device=x.device)
        h, skips = x, []
        for down in self.downs:                                          # encoder: what is in the photo?
            h = down(h)
            skips.append(h)
            h = self.pool(h)
        h = self.bottleneck(h)
        if self.z_dim:
            h = self.film_bottleneck(h, z)
        for i, (up, conv, skip) in enumerate(zip(self.ups, self.convs, reversed(skips))):
            h = conv(torch.cat([up(h), skip], 1))                        # decoder: back to full size + details
            if self.z_dim:
                h = self.films[i](h, z)
        out = self.head(h)
        return x + out[:, :3], out[:, 3:]


class PatchDiscriminator(nn.Module):
    """Conditional PatchGAN: (damaged input, photo) -> one real/fake score per 70x70 patch.
    Spectral normalisation keeps it from overpowering the generator (no BatchNorm needed)."""

    def __init__(self, base: int = 64):
        super().__init__()
        sn = spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(6, base, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True),               # 64
            sn(nn.Conv2d(base, 2 * base, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True),        # 32
            sn(nn.Conv2d(2 * base, 4 * base, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True),    # 16
            sn(nn.Conv2d(4 * base, 8 * base, 4, 1, 1)), nn.LeakyReLU(0.2, inplace=True),    # 15
            sn(nn.Conv2d(8 * base, 1, 4, 1, 1)))                                             # 14x14 scores

    def forward(self, x: torch.Tensor, photo: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, photo], 1))


class DoNothing(nn.Module):
    """Reference 'model': returns the damaged photo unchanged and finds no damage. Every model must beat it."""
    z_dim = 0

    def forward(self, x, z=None):
        return x, torch.full_like(x[:, :1], -10.0)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
