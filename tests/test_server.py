"""Interface server: which models are shown, under which names."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import server  # noqa: E402
from bringitback.model import Generator  # noqa: E402


def test_rounds():
    assert server.split_round("div_cgan_r3") == ("div_cgan", 3) and server.split_round("unet_l1") == ("unet_l1", 1)
    names = ["cgan", "cgan_r2", "cgan_r3", "div_cgan_r2", "unet_l1", "unet_l1_r2"]
    assert server.latest_only(names) == ["cgan_r3", "div_cgan_r2", "unet_l1_r2"]
    assert server.several("div_cgan_r3") and not server.several("cgan_r3")


def test_model_menu(monkeypatch):
    models = {n: Generator(z_dim=0 if n.startswith("unet") else 16) for n in ("cgan_r2", "cgan_r3", "div_cgan_r3", "unet_l1_r2")}
    monkeypatch.setattr(server, "MODELS", models)
    menu = server.app.test_client().get("/api/models").get_json()
    assert [(m["id"], m["name"]) for m in menu] == [
        ("div_cgan_r3", "Our model"), ("cgan_r3", "GAN without diversity"),
        ("cgan_r2", "GAN without diversity, round 2"), ("unet_l1_r2", "Baseline")]
    assert [m["versions"] for m in menu] == [True, False, False, False]
