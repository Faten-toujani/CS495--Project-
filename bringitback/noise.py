"""Which noise vectors the interface uses for the versions of the diversity model.

In the evaluation every photo gets fresh random noise. The interface uses a few fixed noise vectors for every
photo, and the choice matters: some vectors make the model paint coloured blotches into the damage far more often
than others. It is the direction of the vector that matters, not its length, so shrinking the noise (the
"truncation trick") does not help.

The vectors are chosen on the validation photos, never on the test photos:
1. quality: every candidate restores the same validation photos, and is scored by how close its versions are to
   the original photo inside the damage (LPIPS). Each photo counts equally: on each photo a candidate is compared
   with the other candidates (1 = typical, below 1 = better than most).
2. variety: the best candidates are put in an order where each next vector is the one whose versions differ most
   from those of the vectors already placed, so the first three shown already look different.
"""
import torch

from .color import net_to_rgb
from .dataset import to_device_batch
from .metrics import masked_mean


def damaged_photos(loader, params: dict, device, n: int):
    """The first n damaged photos of an evaluation loader: (x, y, m) as the model sees them."""
    xs, ys, ms, total = [], [], [], 0
    for batch in loader:
        x, y, m, _, _ = to_device_batch(batch, device, params)
        has = m.sum(dim=(1, 2, 3)) > 0
        xs.append(x[has]), ys.append(y[has]), ms.append(m[has])
        total += int(has.sum())
        if total >= n:
            break
    return tuple(torch.cat(t)[:n] for t in (xs, ys, ms))


@torch.no_grad()
def versions(G, x: torch.Tensor, z: torch.Tensor, batch: int = 50) -> torch.Tensor:
    """RGB restorations of all photos x with the same noise vector z."""
    return torch.cat([net_to_rgb(G(x[i:i + batch], z.expand(len(x[i:i + batch]), -1))[0])
                      for i in range(0, len(x), batch)])


@torch.no_grad()
def choose_noise(G, loader, params: dict, device, lpips_fn, pool: int = 64, keep: int = 32, photos: int = 300,
                 compare: int = 100, seed: int = 0, log=print) -> dict:
    """Candidates: the first `pool` vectors drawn with `seed`. With seed 0 the first three are the vectors the
    interface used before this choice (version 1, 2, 3), so the two can be compared.
    Returns {"z": (keep, z_dim) vectors in the order to show them, "index": their candidate numbers, "quality":
    their relative LPIPS, "variety": mean difference between the versions of the first three, "old_variety": same
    for candidates 0-2, "pool_quality": scores of all candidates}."""
    G.eval()
    x, y, m = damaged_photos(loader, params, device, photos)
    rgb_t = net_to_rgb(y)
    z = torch.randn(pool, G.z_dim, generator=torch.Generator().manual_seed(seed)).to(device)
    scores = torch.empty(pool, len(x))
    for k in range(pool):
        out = versions(G, x, z[k])
        for i in range(0, len(x), 50):
            d = lpips_fn(out[i:i + 50] * 2 - 1, rgb_t[i:i + 50] * 2 - 1).float()
            scores[k, i:i + 50] = masked_mean(d, m[i:i + 50]).cpu()
        if (k + 1) % 8 == 0:
            log(f"  {k + 1}/{pool} candidates scored")
    quality = (scores / scores.median(0).values).mean(1)            # 1 = typical candidate, lower = better
    best = quality.argsort()[:keep]

    mm = m[:compare]
    diff = lambda a, b: float(masked_mean((a.float() - b.float()).abs().mean(1, keepdim=True), mm).nanmean())
    outs = torch.stack([versions(G, x[:compare], z[k]).half() for k in best])   # (keep, compare, 3, H, W)
    dist = torch.zeros(keep, keep)
    for a in range(keep):
        for b in range(a + 1, keep):
            dist[a, b] = dist[b, a] = diff(outs[a], outs[b])
    order = spread(dist)
    chosen = best[order]

    variety = float(sum(dist[a, b] for a in order[:3] for b in order[:3] if a < b) / 3)
    old = [versions(G, x[:compare], z[k]) for k in range(3)]        # what the interface showed before
    old_variety = sum(diff(old[a], old[b]) for a, b in ((0, 1), (0, 2), (1, 2))) / 3
    return {"z": z[chosen].cpu(), "index": chosen, "quality": quality[chosen], "variety": variety,
            "old_variety": old_variety, "pool_quality": quality, "best": best, "dist": dist}


def spread(dist: torch.Tensor) -> list:
    """Order for candidates sorted by quality, given how much their versions differ (dist): the best one first,
    then always the one that differs most from all those already placed (farthest-point order)."""
    order = [0]
    while len(order) < len(dist):
        rest = [j for j in range(len(dist)) if j not in order]
        order.append(max(rest, key=lambda j: float(dist[j, order].min())))
    return order
