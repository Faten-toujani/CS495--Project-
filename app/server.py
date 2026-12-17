"""Web interface: drop a damaged photo, get the damage map and several restored versions.

    python app/server.py                      # then open http://127.0.0.1:5000
    python app/server.py --models path/to/dir --port 8000

Trained generators are read from models/ (files named like div_cgan_r3_G.pt: model, then training round). Only the
latest round of each model is shown unless --all (see LABELS).
Everything runs locally on the CPU: a photo takes well under a second.
"""
import argparse
import base64
import io
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bringitback.infer import load_generator, restore  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
LABELS = {  # model (file name without its round) -> what the person sees; the interface lists them in this order
    "div_cgan": ("Our model", "GAN + diversity: several versions of what is missing"),
    "cgan": ("GAN without diversity", "GAN: one version, sharper than the baseline"),
    "unet_l1": ("Baseline", "U-Net trained with L1 only, no GAN: one version"),
}
SEVERAL = {"div_cgan"}           # trained to give different versions (the plain GAN ignores its noise)


def split_round(name: str) -> tuple[str, int]:
    """'div_cgan_r3' -> ('div_cgan', 3); a name without '_r<k>' is round 1."""
    m = re.fullmatch(r"(.+?)(?:_r(\d+))?", name)
    return m[1], int(m[2] or 1)


def several(name: str) -> bool:
    return split_round(name)[0] in SEVERAL


def latest_only(names) -> list:
    """Keep only the latest training round of each model: ['cgan', 'cgan_r2', 'unet_l1'] -> ['cgan_r2', 'unet_l1']."""
    latest = {}
    for n in names:
        base, r = split_round(n)
        latest[base] = max(latest.get(base, 0), r)
    return [n for n in names if split_round(n)[1] == latest[split_round(n)[0]]]
MARKER = (211, 24, 110)          # damage colour, same as the page
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".jfif"}

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
MODELS: dict = {}
NOISE: dict = {}                 # model -> noise vectors chosen on the validation photos (models/<name>_noise.pt)


def data_url(img: np.ndarray, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, fmt, **({"quality": 92} if fmt == "JPEG" else {}))
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def damage_overlay(prob: np.ndarray) -> np.ndarray:
    """Damage probability (uint8) -> transparent PNG layer: marker colour where the model sees damage."""
    alpha = np.clip((prob.astype(np.float32) / 255 - 0.3) / 0.4, 0, 1) * 200
    rgba = np.empty((*prob.shape, 4), np.uint8)
    rgba[..., :3] = MARKER
    rgba[..., 3] = alpha.astype(np.uint8)
    return rgba


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(STATIC, name)


@app.get("/api/models")
def models():
    """Latest round of each model first, under its plain name; older rounds (only with --all) say their round."""
    latest = {}
    for k in MODELS:
        base, r = split_round(k)
        latest[base] = max(latest.get(base, 0), r)
    rank = {base: i for i, base in enumerate(LABELS)}
    order = sorted(MODELS, key=lambda k: (rank.get(split_round(k)[0], len(rank)), -split_round(k)[1], k))
    out = []
    for k in order:
        base, r = split_round(k)
        name, about = LABELS.get(base, (k, ""))
        out.append({"id": k, "name": name if r == latest[base] else f"{name}, round {r}", "about": about,
                    "versions": several(k)})
    return jsonify(out)


@app.get("/api/examples")
def examples():
    folder = STATIC / "examples"
    natural = lambda name: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]   # good_2 before good_10
    files = sorted((p.name for p in folder.glob("*") if p.suffix.lower() in IMAGE_TYPES), key=natural) \
        if folder.exists() else []
    return jsonify([f"/static/examples/{f}" for f in files])


@app.post("/api/restore")
def restore_photo():
    name = request.form.get("model", next(iter(MODELS), ""))
    if name not in MODELS:
        return jsonify(error=f"Model '{name}' is not loaded. Put {name}_G.pt in the models folder."), 400
    file = request.files.get("image")
    if file is None:
        return jsonify(error="No photo received. Choose a JPG or PNG file."), 400
    try:
        img = Image.open(file.stream)
        img = np.array(ImageOps.exif_transpose(img).convert("RGB"))
    except (UnidentifiedImageError, OSError):
        return jsonify(error="This file is not an image. Choose a JPG or PNG file."), 400
    versions = min(max(int(request.form.get("versions", 3)), 1), 4) if several(name) else 1
    seed = int(request.form.get("seed", 0))
    z = None
    if name in NOISE:                         # "Try new versions" (seed + 1) moves on to the next chosen vectors
        bank = NOISE[name]
        z = bank[(seed * versions + torch.arange(versions)) % len(bank)]
    marks = None
    if "marks" in request.files:              # damage painted by the person (transparent PNG, painted = opaque)
        try:
            marks = np.array(Image.open(request.files["marks"].stream).convert("RGBA"))[..., 3] > 0
        except (UnidentifiedImageError, OSError):
            return jsonify(error="The marked areas could not be read. Clear the marks and paint them again."), 400

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = restore(MODELS[name], img, n_versions=versions, seed=seed, marks=marks, z=z)
    seconds = time.perf_counter() - t0
    H, W = out["damage"].shape
    if img.shape[:2] != (H, W):                      # very large photos are reduced: show the same size
        img = np.array(Image.fromarray(img).resize((W, H), Image.LANCZOS))
    return jsonify(
        input=data_url(img),
        damage=data_url(damage_overlay(out["damage"]), "PNG"),
        damaged_fraction=float((out["damage"] > 127).mean()),
        versions=[data_url(v) for v in out["versions"]],
        width=W, height=H, seconds=round(seconds, 2), model=name, seed=seed,
        marked=bool(marks is not None and marks.any()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--all", action="store_true", help="also show the earlier training rounds of each model")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    names = sorted(p.name.removesuffix("_G.pt") for p in args.models.glob("*_G.pt"))
    if not args.all:              # keep the demo simple: only the latest training round of each model
        names = latest_only(names)
    for name in names:
        MODELS[name] = load_generator(args.models / f"{name}_G.pt", "cpu")
        print(f"loaded {name}_G.pt")
        noise = args.models / f"{name}_noise.pt"
        if several(name) and noise.exists():
            NOISE[name] = torch.load(noise)["z"]
            print(f"  versions use the {len(NOISE[name])} noise vectors in {noise.name}")
    if not MODELS:
        print(f"No trained model in {args.models}. Copy the *_G.pt files from runs/ there.")
    print(f"open http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
