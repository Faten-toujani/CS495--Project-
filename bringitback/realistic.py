"""Damage closer to what real old photos show (round 3), drawn at a larger scale and then shrunk.

The round-2 models find our six simulated kinds of damage (damage.py) but almost nothing on real damaged photos:
real damage looks different, and much of it is thin or small, so it becomes faint once a scan is reduced to the
128 pixels the models work at. Four kinds are added here, modelled on the real photos in real/:
    flakes   emulsion that came off: sharp, jagged patches, black or white, from large blots to tiny specks
    dust     specks and short hairs, white or black, scattered over the photo
    cracks   thin wavy lines across the photo (creases, cracked emulsion), dark or light, sometimes branching
    wear     a rubbed area near an edge: streaks where the image is worn down to the white paper
Each is drawn on a copy of the photo enlarged 1 to 4 times, then reduced back: at 128 pixels the model sees the
damage as it looks on a reduced scan, partly blended into the photo. Only the change caused by the damage is kept,
so the rest of the photo stays exactly as it was.

Used to train round 3 (on top of damage.py) and for a separate "realistic" test set. The original test set, drawn
by damage.py, is unchanged, so round 3 is compared with round 2 on exactly the same photos.
"""
import cv2
import numpy as np

from .damage import DAMAGES, VISIBLE, add_scan_artefacts, blob, damage, size_of, smooth_noise

REAL_DAMAGES = ("flakes", "dust", "cracks", "wear")
REAL_PROBS = {"flakes": 0.55, "dust": 0.5, "cracks": 0.45, "wear": 0.25}
P_REALISTIC = 0.5                  # share of the training photos that also get realistic damage
SCALES = (1, 2, 3, 4)              # drawn on a copy enlarged this many times, then reduced
BIT = {k: 1 << (len(DAMAGES) + i) for i, k in enumerate(REAL_DAMAGES)}   # codes after the six of damage.py


def rough(rng: np.random.Generator, H: int, W: int, cells: int, pixel: float = 0.04) -> np.ndarray:
    """Noise field with jagged detail: smooth noise at two scales plus a little pixel noise, so a threshold of it
    gives shapes with sharp, irregular edges (not the round blobs of damage.py)."""
    return (0.7 * smooth_noise(rng, H, W, cells) + 0.3 * smooth_noise(rng, H, W, cells * 5)
            + pixel * rng.uniform(-1, 1, (H, W)).astype(np.float32))


def flake_colour(rng: np.random.Generator) -> float:
    """Black (emulsion gone on the negative) or white (paper showing through)."""
    return float(rng.uniform(8, 40)) if rng.random() < 0.6 else float(rng.uniform(225, 250))


def add_flakes(out, mask, rng):
    H, W, S = size_of(out)
    shapes = np.zeros((H, W), bool)
    for _ in range(int(rng.integers(1, 4))):                         # a few clusters of flakes
        region = blob(rng, H, W, rng.uniform(0.08, 0.3) * S, on_edge=rng.random() < 0.4) < 1
        field = rough(rng, H, W, int(rng.integers(4, 12)))
        shapes |= region & (field > np.quantile(field, 1 - rng.uniform(0.15, 0.45)))
    k = max(3, S // 60) | 1                                          # solid blots: fill pinholes, drop crumbs
    shapes = cv2.morphologyEx(shapes.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0
    shapes = cv2.morphologyEx(shapes.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    n = int(rng.integers(0, 25))                                     # scattered small flakes
    for _ in range(n):
        r = max(1, int(S * rng.uniform(0.004, 0.02)))
        cx, cy = int(rng.integers(0, W)), int(rng.integers(0, H))
        x0, x1, y0, y1 = max(0, cx - 2 * r), min(W, cx + 2 * r + 1), max(0, cy - 2 * r), min(H, cy + 2 * r + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - cx, yy - cy) / r + 0.5 * rng.uniform(-1, 1, xx.shape)
        shapes[y0:y1, x0:x1] |= d < 1
    out[shapes] = flake_colour(rng) + rng.normal(0, 3, (int(shapes.sum()), 1))
    mask |= shapes


def add_dust(out, mask, rng):
    H, W, S = size_of(out)
    layer = np.zeros((H, W), np.float32)
    for _ in range(int(rng.integers(20, 150))):                     # specks
        r = max(1, int(round(S * rng.uniform(0.001, 0.006))))
        cv2.circle(layer, (int(rng.integers(0, W)), int(rng.integers(0, H))), r, float(rng.uniform(0.6, 1.0)),
                   -1, cv2.LINE_AA)
    for _ in range(int(rng.integers(0, 6))):                         # hairs: short curved lines
        x, y, angle = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0, 2 * np.pi)
        pts = []
        for _ in range(8):
            angle += rng.normal(0, 0.35)
            x, y = x + 0.012 * S * np.cos(angle), y + 0.012 * S * np.sin(angle)
            pts.append((x, y))
        cv2.polylines(layer, [np.array(pts, np.int32)], False, 1.0, max(1, S // 400), cv2.LINE_AA)
    colour = 240.0 if rng.random() < 0.6 else 20.0
    a = layer[..., None]
    out[:] = out * (1 - a) + colour * a
    mask |= layer > 0.3


def crack_path(rng, start, S, steps):
    """A wavy line made of short segments; returns the points."""
    x, y = start
    angle = rng.uniform(0, 2 * np.pi)
    pts = [(x, y)]
    for _ in range(steps):
        angle += rng.normal(0, 0.15)
        x, y = x + 0.03 * S * np.cos(angle), y + 0.03 * S * np.sin(angle)
        pts.append((x, y))
    return pts


def add_cracks(out, mask, rng):
    H, W, S = size_of(out)
    lines = np.zeros((H, W), np.float32)
    width = max(1, S // int(rng.choice([200, 300, 400])))
    for _ in range(int(rng.integers(1, 5))):
        pts = crack_path(rng, (rng.uniform(0, W), rng.uniform(0, H)), S, int(rng.integers(10, 40)))
        cv2.polylines(lines, [np.array(pts, np.int32)], False, 1.0, width, cv2.LINE_AA)
        for p in pts[2::6]:                                          # branches
            if rng.random() < 0.4:
                branch = crack_path(rng, p, S, int(rng.integers(3, 10)))
                cv2.polylines(lines, [np.array(branch, np.int32)], False, 1.0, width, cv2.LINE_AA)
    dark = rng.random() < 0.65
    a = lines[..., None] * rng.uniform(0.6, 1.0)
    if not dark:                                                     # light crack with a thin shadow on one side
        shadow = np.roll(lines, (max(1, width), max(1, width)), axis=(0, 1))[..., None] * 0.4
        out[:] = out * (1 - shadow)
        mask |= shadow[..., 0] > 0.3
    out[:] = out * (1 - a) + (25.0 if dark else 235.0) * a
    mask |= lines > 0.3


def add_wear(out, mask, rng):
    H, W, S = size_of(out)
    region = blob(rng, H, W, rng.uniform(0.2, 0.45) * S, on_edge=True)
    streaks = cv2.resize(rng.uniform(0, 1, (H // 4 + 1, 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:                                           # streaks along one direction
        streaks = cv2.resize(rng.uniform(0, 1, (2, W // 4 + 1)).astype(np.float32), (W, H),
                             interpolation=cv2.INTER_LINEAR)
    worn = np.clip((1.15 - region) / 0.3, 0, 1) * (0.5 + 0.5 * streaks)
    worn = np.where(rough(rng, H, W, 16, pixel=0) > -0.25, worn, 0)[..., None]   # broken, fibrous edge
    out[:] = out * (1 - worn) + float(rng.uniform(225, 245)) * worn
    mask |= worn[..., 0] > 0.3


ADD = {"flakes": add_flakes, "dust": add_dust, "cracks": add_cracks, "wear": add_wear}


def realistic(img: np.ndarray, rng: np.random.Generator, chosen: list | None = None):
    """uint8 RGB -> (damaged uint8 RGB, damage map uint8, code), without scanner artefacts. chosen: which kinds
    (default: random, at least one). Drawn at 1-4x the size, then reduced; the damage map is what covers at least
    a quarter of a pixel once reduced, plus every pixel that changed visibly."""
    if chosen is None:
        chosen = [k for k in REAL_DAMAGES if rng.random() < REAL_PROBS[k]] or [REAL_DAMAGES[rng.integers(4)]]
    H, W = img.shape[:2]
    f = int(rng.choice(SCALES))
    big = cv2.resize(img, (W * f, H * f), interpolation=cv2.INTER_CUBIC).astype(np.float32) if f > 1 \
        else img.astype(np.float32)
    clean, m_big = big.copy(), np.zeros(big.shape[:2], bool)
    for k in REAL_DAMAGES:
        if k in chosen:
            ADD[k](big, m_big, rng)
    if f > 1:
        delta = cv2.resize(big - clean, (W, H), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m_big.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > 0.25
    else:
        delta, m = big - clean, m_big
    out = np.clip(img.astype(np.float32) + delta, 0, 255)
    m |= np.abs(out - img).max(axis=2) > VISIBLE
    return out.astype(np.uint8), m.astype(np.uint8), sum(BIT[k] for k in chosen)


def train_damage(img: np.ndarray, rng: np.random.Generator):
    """Round-3 training damage: the six kinds of damage.py and, on half of the photos, realistic damage on top;
    scanner artefacts last. Same output as damage.damage."""
    out, mask, code = damage(img, rng, scan=False)
    if rng.random() < P_REALISTIC:
        out, m2, c2 = realistic(out, rng)
        mask, code = mask | m2, code | c2
    out = out.astype(np.float32)
    add_scan_artefacts(out, rng)
    return np.clip(out, 0, 255).astype(np.uint8), mask, code


def realistic_only(img: np.ndarray, rng: np.random.Generator):
    """Realistic test set: only the realistic kinds (at least one), scanner artefacts last."""
    out, mask, code = realistic(img, rng)
    out = out.astype(np.float32)
    add_scan_artefacts(out, rng)
    return np.clip(out, 0, 255).astype(np.uint8), mask, code


def names(code: int) -> str:
    """Code -> words, for both the six kinds of damage.py and the realistic ones."""
    kinds = list(DAMAGES) + list(REAL_DAMAGES)
    return " + ".join(k for i, k in enumerate(kinds) if code >> i & 1) or "intact"
