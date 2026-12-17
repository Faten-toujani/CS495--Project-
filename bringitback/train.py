"""Training of the models, with checkpoints so a Colab disconnection costs at most one epoch."""
import os
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm.auto import tqdm

from . import losses, rebalance
from .ageing import MODES
from .color import net_to_rgb
from .config import SEED, Z_DIM, seed_everything
from .dataset import to_device_batch
from .metrics import evaluate, summarize
from .model import Generator, PatchDiscriminator

# Loss weights. rec and seg keep the Deliverable 2 ratio (1 : 0.2); adv = 1 with rec = 100 as in pix2pix.
REC_W, SEG_W, PERC_W = 100.0, 20.0, 20.0
TAU = 0.15                      # diversity cap (mean L1 between versions inside the damage / mean |z1 - z2|)
SAT_W = 20.0                    # round 4: weight of the saturation term (restored less saturated than the original)

# Each configuration:
#   z_dim        size of the noise vector (0 = no noise)      adv     weight of the adversarial loss (0 = no GAN)
#   div          weight of the diversity loss                 hole    extra L1 weight inside the damage
#   perc         weight of the perceptual loss                anchor  versions tied to the original outside `free`
#   free_erode   diversity and "free" area = damage map eroded by this many pixels (0 = the whole damage)
#   init         start from the final weights of this run (round 2 continues round 1)
CONFIGS = {
    # round 1: 15 epochs from scratch
    "unet_l1":  dict(z_dim=0, adv=0.0, div=0.0),         # baseline: no GAN, one answer
    "cgan":     dict(z_dim=Z_DIM, adv=1.0, div=0.0),     # GAN with noise but nothing forcing it to use the noise
    "div_cgan": dict(z_dim=Z_DIM, adv=1.0, div=10.0),    # ours: GAN + diversity loss -> several versions
    # round 2: 15 more epochs from the round-1 weights
    "unet_l1_r2":  dict(z_dim=0, adv=0.0, div=0.0, init="unet_l1"),                  # only more training
    "cgan_r2":     dict(z_dim=Z_DIM, adv=1.0, div=0.0, hole=0.0, perc=PERC_W, init="cgan"),
    "div_cgan_r2": dict(z_dim=Z_DIM, adv=1.0, div=10.0, hole=0.0, perc=PERC_W, anchor=True, free_erode=3,
                        init="div_cgan"),
    # round 3: 10 more epochs from the round-2 weights, same losses; half of the training photos also get realistic
    # damage (realistic.train_damage, set in the loaders: `realistic` only records it here)
    "div_cgan_r3": dict(z_dim=Z_DIM, adv=1.0, div=10.0, hole=0.0, perc=PERC_W, anchor=True, free_erode=3,
                        init="div_cgan_r2", realistic=True),
    "cgan_r3":     dict(z_dim=Z_DIM, adv=1.0, div=0.0, hole=0.0, perc=PERC_W, init="cgan_r2", realistic=True),
    # round 4: more epochs from the round-3 weights, same damage; colours: rare colours weigh more in the colour error
    # (rebalance) and a restoration less saturated than the original is penalised (sat). Ours also: on photos whose
    # colour is lost (b&w, sepia) the two versions may differ in colour over the whole photo (colour_free).
    "div_cgan_r4": dict(z_dim=Z_DIM, adv=1.0, div=10.0, hole=0.0, perc=PERC_W, anchor=True, free_erode=3,
                        init="div_cgan_r3", realistic=True, rebalance=True, sat=SAT_W, colour_free=("bw", "sepia")),
    "cgan_r4":     dict(z_dim=Z_DIM, adv=1.0, div=0.0, hole=0.0, perc=PERC_W, init="cgan_r3", realistic=True,
                        rebalance=True, sat=SAT_W),
}


def set_requires_grad(model, flag: bool) -> None:
    for p in model.parameters():
        p.requires_grad_(flag)


def lr_factor(epoch: int, epochs: int) -> float:
    """Constant learning rate for 2/3 of the training, then linear decay to 10% (helps the GAN settle)."""
    start = int(epochs * 2 / 3)
    return 1.0 if epoch < start else 1.0 - 0.9 * (epoch - start + 1) / (epochs - start)


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")            # write then rename: never a half-written file on Drive
    torch.save(obj, tmp)
    os.replace(tmp, path)


def log_line(h: dict) -> str:
    s = (f"epoch {h['epoch']:2d} | rec {h['rec']:.4f} map {h['seg']:.3f}"
         + (f" | G adv {h['adv']:.2f} D {h['d']:.2f}" if "adv" in h else "")
         + (f" div {h['div']:.3f}" if "div" in h else "")
         + (f" perc {h['perc']:.3f}" if "perc" in h else "")
         + (f" sat {h['sat']:.4f}" if "sat" in h else "")
         + f" | val PSNR {h['val_psnr']:.2f}, in damage {h['val_psnr_damage']:.2f}, IoU {h['val_iou']:.2f}"
         + (f", diversity {h['val_diversity']:.3f}" if "val_diversity" in h else "")
         + f" | {h['minutes']:.1f} min")
    return s


def train(name: str, loaders: dict, out_dir: Path, device, epochs: int = 15, lr: float = 2e-4,
          max_steps: int | None = None, log=print, pretrained_vgg: bool = True,
          colour_table: torch.Tensor | None = None) -> pd.DataFrame:
    """Train CONFIGS[name]. Resumes from out_dir/{name}.pt if it exists. Saves out_dir/{name}_G.pt (generator
    only, used by the evaluation and the interface) and out_dir/{name}_history.csv.
    max_steps: stop each epoch early (quick tests). pretrained_vgg=False: random VGG (offline tests only)."""
    cfg = CONFIGS[name]
    if cfg.get("rebalance") and colour_table is None:
        raise ValueError(f"{name} rebalances the colours: pass colour_table (rebalance.weight_table).")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{name}.pt"
    cuda = torch.device(device).type == "cuda"
    torch.backends.cudnn.benchmark = True

    seed_everything()
    G = Generator(z_dim=cfg["z_dim"]).to(device, memory_format=torch.channels_last)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    scaler_g = torch.amp.GradScaler(enabled=cuda)
    use_d = cfg["adv"] > 0
    if use_d:
        D = PatchDiscriminator().to(device, memory_format=torch.channels_last)
        opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
        scaler_d = torch.amp.GradScaler(enabled=cuda)

    history, start = [], 1
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        G.load_state_dict(ck["G"]); opt_g.load_state_dict(ck["opt_g"]); scaler_g.load_state_dict(ck["scaler_g"])
        if use_d:
            D.load_state_dict(ck["D"]); opt_d.load_state_dict(ck["opt_d"]); scaler_d.load_state_dict(ck["scaler_d"])
        history, start = ck["history"], ck["epoch"] + 1
        log(f"[{name}] checkpoint found: resuming after epoch {ck['epoch']} (delete {ckpt_path.name} to retrain)")
        for h in history:
            log(log_line(h))
    elif cfg.get("init"):                          # round 2: start from the final weights of a round-1 run
        init_path = out_dir / f"{cfg['init']}.pt"
        if not init_path.exists():
            raise FileNotFoundError(f"{name} starts from {cfg['init']}: train {cfg['init']} first.")
        ck = torch.load(init_path, map_location=device, weights_only=False)
        G.load_state_dict(ck["G"])
        if use_d and "D" in ck:
            D.load_state_dict(ck["D"])
        log(f"[{name}] starting from the weights of {cfg['init']} (epoch {ck['epoch']})")

    hole = cfg.get("hole", losses.HOLE_WEIGHT)
    perceptual = losses.Perceptual(pretrained_vgg).to(device) if cfg.get("perc") else None

    params_val = loaders["params"]["val"]
    for epoch in range(start, epochs + 1):
        for opt in [opt_g] + ([opt_d] if use_d else []):
            for group in opt.param_groups:
                group["lr"] = lr * lr_factor(epoch - 1, epochs)
        age_gen = torch.Generator().manual_seed(SEED + epoch)     # random ageing of the training photos
        t0 = time.perf_counter()
        sums, steps = {}, 0
        G.train()
        for batch in tqdm(loaders["train"], desc=f"{name} {epoch}/{epochs}", leave=False):
            x, y, m, mode, _ = to_device_batch(batch, device, generator=age_gen)
            x, y = x.contiguous(memory_format=torch.channels_last), y.contiguous(memory_format=torch.channels_last)
            B = len(x)
            # two noise vectors per photo for the diversity model: one forward pass on the doubled batch
            if cfg["div"]:
                x_in, y_in, m_in = x.repeat(2, 1, 1, 1), y.repeat(2, 1, 1, 1), m.repeat(2, 1, 1, 1)
            else:
                x_in, y_in, m_in = x, y, m
            z = torch.randn(len(x_in), cfg["z_dim"], device=device) if cfg["z_dim"] else None
            with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=cuda):
                pred, logits = G(x_in, z)
            pred, logits = pred.float(), logits.float()
            log_items = {}

            # 1. discriminator step: real (input, original) vs fake (input, restored)
            if use_d:
                set_requires_grad(D, True)
                with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=cuda):
                    d_real, d_fake = D(x, y), D(x_in, pred.detach())
                loss_d = losses.d_hinge(d_real.float(), d_fake.float())
                opt_d.zero_grad(set_to_none=True)
                scaler_d.scale(loss_d).backward()
                scaler_d.step(opt_d)
                scaler_d.update()
                set_requires_grad(D, False)
                log_items["d"] = loss_d.detach()

            # 2. generator step
            free = losses.erode(m, cfg.get("free_erode", 0))     # where the 2 versions may differ
            free_ab = free                                       # where their colours may differ
            if cfg.get("colour_free"):                           # colour lost: no single right colour anywhere
                lost = torch.zeros_like(mode, dtype=torch.bool)
                for k in cfg["colour_free"]:
                    lost |= mode == MODES.index(k)
                free_ab = torch.maximum(free, lost.float().view(-1, 1, 1, 1).expand_as(free))
            ab_w = rebalance.pixel_weights(y, colour_table) if cfg.get("rebalance") else None
            if cfg["div"]:      # the closer of the 2 versions must match the original; the other is free to differ
                rec = losses.best_of_two(pred[:B], pred[B:], y, m, cfg.get("anchor", False), hole, free, ab_w,
                                         free_ab).mean()
            else:
                rec = losses.reconstruction(pred, y, m, hole, ab_w).mean()
            seg = losses.damage_map(logits, m_in)
            loss = REC_W * rec + SEG_W * seg
            log_items |= {"rec": rec.detach(), "seg": seg.detach()}
            if perceptual is not None:
                with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=cuda):
                    perc = perceptual(net_to_rgb(pred), net_to_rgb(y_in))
                if cfg["div"]:                                   # like L1: the closer version counts
                    perc = torch.minimum(perc[:B], perc[B:])
                perc = perc.mean()
                loss = loss + cfg["perc"] * perc
                log_items["perc"] = perc.detach()
            if cfg.get("sat"):                                   # every version, at least as saturated as the original
                sat = rebalance.saturation_deficit(pred, y_in).mean()
                loss = loss + cfg["sat"] * sat
                log_items["sat"] = sat.detach()
            if use_d:
                with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=cuda):
                    adv = losses.g_hinge(D(x_in, pred).float())
                loss = loss + cfg["adv"] * adv
                log_items["adv"] = adv.detach()
            if cfg["div"]:
                div = losses.diversity(pred[:B], pred[B:], z[:B], z[B:], free, TAU, free_ab)
                loss = loss + cfg["div"] * div
                log_items["div"] = -div.detach()
            opt_g.zero_grad(set_to_none=True)
            scaler_g.scale(loss).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

            for k, v in log_items.items():
                sums[k] = sums.get(k, 0) + v
            steps += 1
            if max_steps and steps >= max_steps:
                break

        val = summarize(evaluate(G, loaders["val"], params_val, device, n_versions=2)).loc["all"]
        h = {"epoch": epoch, **{k: float(v) / steps for k, v in sums.items()},
             "val_psnr": float(val.psnr), "val_psnr_damage": float(val.psnr_damage), "val_iou": float(val.iou),
             "minutes": (time.perf_counter() - t0) / 60}
        if "diversity" in val:
            h["val_diversity"] = float(val.diversity)
        history.append(h)
        ck = {"G": G.state_dict(), "opt_g": opt_g.state_dict(), "scaler_g": scaler_g.state_dict(),
              "epoch": epoch, "history": history, "config": cfg}
        if use_d:
            ck |= {"D": D.state_dict(), "opt_d": opt_d.state_dict(), "scaler_d": scaler_d.state_dict()}
        save_atomic(ck, ckpt_path)
        log(log_line(h))

    save_atomic({"name": name, "config": cfg, "epoch": len(history), "state_dict": G.state_dict()},
                out_dir / f"{name}_G.pt")
    hist = pd.DataFrame(history)
    hist.to_csv(out_dir / f"{name}_history.csv", index=False)
    return hist
