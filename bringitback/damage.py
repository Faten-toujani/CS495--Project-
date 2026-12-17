"""Local damage drawn with OpenCV, plus scanner artefacts.

Local damage (marked in the damage map):
    water      details washed away, smeared colour remains, brownish tide line
    stain      semi-transparent brown spot with a darker rim (coffee, foxing)
    fold       a crease: white cracked line with a soft shadow
    scratches  thin bent lines, mostly white
    burn       charred hole with a brown scorched rim
    tear       a missing piece (torn corner or cut strip) showing what is behind
Scanner artefacts (whole photo, NOT marked): slight blur, film grain, JPEG compression.
They are applied last, like a scanner would, so the damage is never cleaner than the rest of the photo.

The damage map is the area of each damage shape plus every pixel that differs visibly (> 10 levels) from the
original after the local damage, so nothing visible is left unlabelled. All sizes are relative to the image: same seed -> same damage at any size.
"""
import cv2
import numpy as np

DAMAGES = ("water", "stain", "fold", "scratches", "burn", "tear")   # applied in this order: a tear removes everything
DAMAGE_PROBS = {"water": 0.3, "stain": 0.25, "fold": 0.2, "scratches": 0.45, "burn": 0.3, "tear": 0.3}
P_INTACT = 0.1                                                      # some photos only age: nothing to rebuild
SCAN_PROBS = {"blur": 0.3, "grain": 0.5, "jpeg": 0.3}
VISIBLE = 10                                                        # a change > 10 levels counts as damage

cv2.setNumThreads(1)        # one thread per DataLoader worker: avoids oversubscribing Colab's 2 CPU cores


def smooth_noise(rng: np.random.Generator, H: int, W: int, cells: int = 6) -> np.ndarray:
    """Smooth random field in about [-1, 1]: a few random values enlarged with bicubic interpolation."""
    low = rng.uniform(-1, 1, (cells, cells)).astype(np.float32)
    return cv2.resize(low, (W, H), interpolation=cv2.INTER_CUBIC)


def blob(rng: np.random.Generator, H: int, W: int, radius: float, on_edge: bool) -> np.ndarray:
    """Irregular blob as a distance map: < 1 inside, growing outwards."""
    if on_edge:
        t = rng.uniform(0, 1)
        cx, cy = [(t * W, 0), (W, t * H), (t * W, H), (0, t * H)][rng.integers(4)]
    else:
        cx, cy = rng.uniform(0.15, 0.85, 2) * (W, H)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.hypot(xx - cx, yy - cy) / radius + 0.35 * smooth_noise(rng, H, W)


def jagged(rng: np.random.Generator, p1, p2, size: float, n: int = 16) -> np.ndarray:
    """Points from p1 to p2 with small random sideways offsets: a torn paper edge."""
    p1, p2 = np.array(p1, np.float32), np.array(p2, np.float32)
    t = np.linspace(0, 1, n)[:, None]
    normal = np.array([p1[1] - p2[1], p2[0] - p1[0]]) / (np.linalg.norm(p2 - p1) + 1e-6)
    offset = rng.normal(0, 0.012 * size, (n, 1)) * np.sin(np.pi * t)       # endpoints stay on the border
    return (p1 + t * (p2 - p1) + offset * normal).astype(np.int32)


def edge_to_edge(rng: np.random.Generator, H: int, W: int):
    """Two points on opposite borders of the image (for folds)."""
    a, b = rng.uniform(0.1, 0.9, 2)
    return ((0, a * H), (W, b * H)) if rng.random() < 0.5 else ((a * W, 0), (b * W, H))


# ── local damage: each function modifies `out` (float32 RGB) in place and marks its area in `mask` ──
def size_of(out):
    """Height, width, and the reference size for damage dimensions (the shorter side)."""
    H, W = out.shape[:2]
    return H, W, min(H, W)


def add_water(out, mask, rng):
    H, W, S = size_of(out)
    d = blob(rng, H, W, rng.uniform(0.2, 0.4) * S, on_edge=False)
    a = np.clip((1.0 - d) / 0.15, 0, 1)[..., None]                        # soft edge
    washed = cv2.GaussianBlur(out, (0, 0), sigmaX=S * rng.uniform(0.04, 0.08)) * 0.9 + 20
    out[:] = out * (1 - a) + washed * a
    tide = np.clip(1 - np.abs(d - 1.0) / 0.04, 0, 1)[..., None] * 0.5    # thin brownish ring
    out[:] = out * (1 - tide) + np.array([120, 90, 60], np.float32) * tide
    mask |= (a[..., 0] > 0.5) | (tide[..., 0] > 0.1)


def add_stain(out, mask, rng):
    H, W, S = size_of(out)
    d = blob(rng, H, W, rng.uniform(0.08, 0.25) * S, on_edge=False)
    a = np.clip((1.0 - d) / 0.2, 0, 1)[..., None] * rng.uniform(0.35, 0.6)
    colour = np.array([[110, 85, 50], [95, 70, 45], [140, 120, 80]][rng.integers(3)], np.float32)
    out[:] = out * (1 - a) + colour * a
    rim = np.clip(1 - np.abs(d - 1.0) / 0.06, 0, 1)[..., None] * 0.35   # darker dried edge
    out[:] = out * (1 - rim) + colour * 0.6 * rim
    mask |= (a[..., 0] > 0.15) | (rim[..., 0] > 0.1)


def add_fold(out, mask, rng):
    H, W, S = size_of(out)
    p1, p2 = edge_to_edge(rng, H, W)
    p1, p2 = tuple(int(v) for v in p1), tuple(int(v) for v in p2)
    shadow = np.zeros((H, W), np.float32)
    cv2.line(shadow, p1, p2, 1.0, thickness=max(3, S // 40), lineType=cv2.LINE_AA)
    shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=S * 0.012)[..., None] * 0.35
    out[:] = out * (1 - shadow)                                          # soft shadow along the crease
    crack = np.zeros((H, W), np.float32)
    cv2.line(crack, p1, p2, 1.0, thickness=max(1, S // 128), lineType=cv2.LINE_AA)
    crack = (crack * rng.uniform(0.5, 1.0, (H, W)).astype(np.float32))[..., None]   # broken white line
    out[:] = out * (1 - crack) + 225.0 * crack
    mask |= (crack[..., 0] > 0.2) | (shadow[..., 0] > 0.1)


def add_scratches(out, mask, rng):
    H, W, S = size_of(out)
    alpha = np.zeros((H, W), np.float32)
    width = max(1, S // 128)
    for _ in range(rng.integers(3, 12)):
        x, y = rng.uniform(0, 1, 2) * (W, H)
        angle, step = rng.uniform(0, 2 * np.pi), rng.uniform(0.1, 0.35) * S
        pts = [(x, y)]
        for _ in range(3):                                               # 3 segments, slightly bent
            angle += rng.normal(0, 0.25)
            x, y = x + step * np.cos(angle), y + step * np.sin(angle)
            pts.append((x, y))
        cv2.polylines(alpha, [np.array(pts, np.int32)], False, float(rng.uniform(0.6, 1.0)),
                      thickness=width * int(rng.choice([1, 1, 2])), lineType=cv2.LINE_AA)
    colour = 235.0 if rng.random() < 0.8 else 40.0
    a = alpha[..., None]
    out[:] = out * (1 - a) + colour * a
    mask |= alpha > 0.3


def add_burn(out, mask, rng):
    H, W, S = size_of(out)
    d = blob(rng, H, W, rng.uniform(0.15, 0.35) * S, on_edge=rng.random() < 0.7)
    rim = np.clip((1.3 - d) / 0.3, 0, 1)[..., None]                       # 1 at the charred edge -> 0 outside
    out[:] = out * (1 - 0.85 * rim) + np.array([110, 70, 35], np.float32) * 0.85 * rim
    core = d < 1.0
    out[core] = np.array([25, 18, 12], np.float32) + rng.normal(0, 6, (int(core.sum()), 1))
    mask |= rim[..., 0] > 0.25


def add_tear(out, mask, rng):
    H, W, S = size_of(out)
    m = np.zeros((H, W), np.uint8)
    if rng.random() < 0.7:                                               # torn corner
        cx, cy = [(0, 0), (W, 0), (W, H), (0, H)][rng.integers(4)]
        a, b = rng.uniform(0.2, 0.55, 2) * S
        sx, sy = (1 if cx == 0 else -1), (1 if cy == 0 else -1)
        edge = jagged(rng, (cx + sx * a, cy), (cx, cy + sy * b), S)
        poly = np.vstack([[(cx, cy)], edge])
        edges = [edge]
    else:                                                                # strip cut out across the photo
        vertical = rng.random() < 0.5
        L, span = (W, H) if vertical else (H, W)                         # strip position along L, crossing span
        pos, w = rng.uniform(0.2, 0.8) * L, rng.uniform(0.06, 0.15) * S
        e1 = jagged(rng, (0, pos), (span, pos + rng.normal(0, 0.05 * S)), S)
        e2 = jagged(rng, (0, pos + w), (span, pos + w + rng.normal(0, 0.05 * S)), S)
        if vertical:                                                     # swap x and y
            e1, e2 = e1[:, ::-1].copy(), e2[:, ::-1].copy()
        poly = np.vstack([e1, e2[::-1]])
        edges = [e1, e2]
    cv2.fillPoly(m, [poly.astype(np.int32)], 1)
    out[m == 1] = float(rng.choice([245, 225, 20]))                      # white table, paper, or dark background
    cv2.polylines(out, edges, False, (230, 225, 215), thickness=max(1, S // 128))   # light torn fibres
    mask |= cv2.dilate(m, np.ones((3, 3), np.uint8)) == 1


ADD = {"water": add_water, "stain": add_stain, "fold": add_fold,
       "scratches": add_scratches, "burn": add_burn, "tear": add_tear}


# ── scanner artefacts: whole photo, not part of the damage map ────────────────────────────────────
def add_scan_artefacts(out, rng):
    S = min(out.shape[:2])
    if rng.random() < SCAN_PROBS["blur"]:
        out[:] = cv2.GaussianBlur(out, (0, 0), sigmaX=rng.uniform(0.4, 1.0) * S / 128)
    if rng.random() < SCAN_PROBS["grain"]:
        out[:] = out + rng.normal(0, rng.uniform(2, 8), out.shape).astype(np.float32)
    if rng.random() < SCAN_PROBS["jpeg"]:
        bgr = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 80))])
        if ok:
            out[:] = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32)


def damage(img: np.ndarray, rng: np.random.Generator, scan: bool = True) -> tuple[np.ndarray, np.ndarray, int]:
    """uint8 RGB (H, W, 3) -> (damaged uint8 RGB, damage map uint8 (H, W): 1 = damaged, code of the damages used).
    `code` has one bit per entry of DAMAGES (0 = intact); `damage_names(code)` turns it into words."""
    out = img.astype(np.float32)
    mask = np.zeros(img.shape[:2], bool)
    chosen = [] if rng.random() < P_INTACT else (
        [k for k in DAMAGES if rng.random() < DAMAGE_PROBS[k]] or [DAMAGES[rng.integers(len(DAMAGES))]])
    for k in DAMAGES:
        if k in chosen:
            ADD[k](out, mask, rng)
    mask |= np.abs(out - img).max(axis=2) > VISIBLE                      # + every visibly changed pixel
    if scan:
        add_scan_artefacts(out, rng)
    code = sum(1 << i for i, k in enumerate(DAMAGES) if k in chosen)
    return np.clip(out, 0, 255).astype(np.uint8), mask.astype(np.uint8), code


def damage_names(code: int) -> str:
    return " + ".join(k for i, k in enumerate(DAMAGES) if code >> i & 1) or "intact"
