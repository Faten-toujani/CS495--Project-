"""Losses. Photos are normalised Lab tensors unless stated; m is the true damage map (B, 1, H, W) with 0/1 values."""
import torch
import torch.nn as nn
import torch.nn.functional as F

HOLE_WEIGHT = 5.0       # round 1: errors inside the damage count 6x


def channel_error(pred: torch.Tensor, y: torch.Tensor, ab_w: torch.Tensor | None = None) -> torch.Tensor:
    """|pred - y| per channel (B, 3, H, W); ab_w (B, 1, H, W), if given, multiplies the colour channels (a, b):
    colour rebalancing, see rebalance.py."""
    e = (pred - y).abs()
    return e if ab_w is None else torch.cat([e[:, :1], e[:, 1:] * ab_w], dim=1)


def reconstruction(pred: torch.Tensor, y: torch.Tensor, m: torch.Tensor, hole_weight: float = HOLE_WEIGHT,
                   ab_w: torch.Tensor | None = None):
    """Weighted L1 per image (B,): how far the restored photo is from the original, (1 + hole_weight)x inside the
    damage. Where content is really missing, L1 is lowest for the AVERAGE of all possible contents, i.e. a blur.
    ab_w: weights of the colour error of each pixel (round 4, rare colours count more)."""
    w = 1 + hole_weight * m
    return (channel_error(pred, y, ab_w) * w).mean(dim=(1, 2, 3)) / w.mean(dim=(1, 2, 3))


def erode(m: torch.Tensor, pixels: int) -> torch.Tensor:
    """Shrink the damage map by `pixels` on every side: thin damage (scratches, fold lines) disappears, only the
    inside of large holes remains."""
    if pixels <= 0:
        return m
    k = 2 * pixels + 1
    return 1 - F.max_pool2d(1 - m, k, stride=1, padding=pixels)


def best_of_two(pred1, pred2, y, m, anchored: bool, hole_weight: float = HOLE_WEIGHT, free=None, ab_w=None,
                free_ab=None):
    """Reconstruction for the diversity model, per image (B,): only the closer of the two versions has to match
    the original in the `free` area (default: the damage), so the other one can propose something else there.
    anchored=False (round 1): the closer version over the whole photo; the other one is tied to the original
        nowhere, so it can also change intact areas (the colour of the sky, for example).
    anchored=True: outside `free` there is one right answer, so BOTH versions must match there.
    free_ab (round 4): a separate free area for the colour channels (a, b), e.g. the whole photo when its colour is
        lost (black-and-white, sepia): there the colours have no single right answer either. Default: `free`.
    Same weights as `reconstruction`."""
    if not anchored:
        return torch.minimum(reconstruction(pred1, y, m, hole_weight, ab_w), reconstruction(pred2, y, m, hole_weight, ab_w))
    free = m if free is None else free
    free_ab = free if free_ab is None else free_ab
    w = 1 + hole_weight * m
    e = [channel_error(p, y, ab_w) / 3 * w for p in (pred1, pred2)]                  # (B, 3, H, W) each
    eL, eab = [t[:, :1] for t in e], [t[:, 1:].sum(1, keepdim=True) for t in e]       # lightness, colour
    shared = ((eL[0] + eL[1]) / 2 * (1 - free) + (eab[0] + eab[1]) / 2 * (1 - free_ab)).sum(dim=(1, 2, 3))
    own = torch.minimum((eL[0] * free + eab[0] * free_ab).sum(dim=(1, 2, 3)),
                        (eL[1] * free + eab[1] * free_ab).sum(dim=(1, 2, 3)))
    return (shared + own) / w.sum(dim=(1, 2, 3))


class Perceptual(nn.Module):
    """Perceptual loss: distance between VGG16 features of two photos (RGB in [0, 1]), per image (B,).
    Features after relu1_2, relu2_2 and relu3_3, each unit-normalised per pixel, squared difference averaged:
    LPIPS without its learned weights (Zhang et al. 2018). Unlike L1, it compares textures and edges, so a sharp
    plausible fill scores better than a blur. VGG16 is pretrained on ImageNet and frozen: an auxiliary network
    used only inside the loss; our models are still trained from scratch."""
    CUTS = (4, 9, 16)

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16
        feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None).features[:self.CUTS[-1]]
        self.slices = nn.ModuleList(feats[a:b] for a, b in zip((0,) + self.CUTS[:-1], self.CUTS))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        h = (torch.cat([a, b]) - self.mean) / self.std
        total = 0
        for s in self.slices:
            h = s(h)
            fa, fb = (f / (f.norm(dim=1, keepdim=True) + 1e-6) for f in h.float().chunk(2))
            total = total + ((fa - fb) ** 2).sum(1).mean(dim=(1, 2))
        return total / len(self.slices)


def damage_map(logits: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy: did the model find the damaged pixels?"""
    return F.binary_cross_entropy_with_logits(logits, m)


def d_hinge(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    """Discriminator: push real patches above +1 and fake patches below -1."""
    return F.relu(1 - real_scores).mean() + F.relu(1 + fake_scores).mean()


def g_hinge(fake_scores: torch.Tensor) -> torch.Tensor:
    """Generator: make the discriminator score the restored patches as high as possible."""
    return -fake_scores.mean()


def diversity(pred1, pred2, z1, z2, m, tau: float, m_ab=None) -> torch.Tensor:
    """Mode-seeking / diversity-sensitive loss (Mao et al. 2019, Yang et al. 2019), measured inside the damage:
        ratio = mean |version 1 - version 2| inside the damage  /  mean |z1 - z2|
    Returning -min(ratio, tau) rewards different noise -> different reconstructions, up to tau (beyond that,
    more difference would just be noise). Intact areas are not pushed: there is only one right answer there.
    m_ab (round 4): where the colour channels may differ (e.g. the whole photo when its colour is lost); default m.
    Photos without any such area are skipped."""
    m_ab = m if m_ab is None else m_ab
    d = (pred1 - pred2).abs()
    area = m.sum(dim=(1, 2, 3)) + 2 * m_ab.sum(dim=(1, 2, 3))                       # channel-pixels counted
    diff = ((d[:, :1] * m).sum(dim=(1, 2, 3)) + (d[:, 1:] * m_ab).sum(dim=(1, 2, 3))) / area.clamp_min(1)
    ratio = diff / (z1 - z2).abs().mean(dim=1)
    has = area > 0
    if not has.any():
        return pred1.new_zeros(())
    return -ratio.clamp(max=tau)[has].mean()
