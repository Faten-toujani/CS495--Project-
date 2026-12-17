import torch

from bringitback.ageing import MODES, apply_fade, params_from_df, params_to_df, sample_fade_params
from bringitback.color import lab_to_rgb, net_to_rgb, rgb_to_lab, rgb_to_net


def test_lab_roundtrip():
    rgb = torch.rand(4, 3, 16, 16)
    assert torch.allclose(lab_to_rgb(rgb_to_lab(rgb)), rgb, atol=1e-4)
    assert torch.allclose(net_to_rgb(rgb_to_net(rgb)), rgb, atol=1e-4)


def test_lab_reference_values():
    white, black = torch.ones(1, 3, 1, 1), torch.zeros(1, 3, 1, 1)
    assert abs(rgb_to_lab(white)[0, 0].item() - 100) < 1e-3
    assert rgb_to_lab(black).abs().max() < 1e-3
    assert rgb_to_lab(white)[0, 1:].abs().max() < 1e-2          # white has no colour


def test_ageing_modes():
    lab = rgb_to_lab(torch.rand(64, 3, 16, 16))
    p = sample_fade_params(64, torch.Generator().manual_seed(0))
    out = apply_fade(lab, p)
    none, bw = p["mode"] == MODES.index("none"), p["mode"] == MODES.index("bw")
    assert none.any() and bw.any()
    assert torch.allclose(out[none], lab[none], atol=1e-2)       # 'none' leaves the photo as it is
    assert out[bw][:, 1:].abs().max() < 1e-2                     # black-and-white has no colour left


def test_params_csv_roundtrip():
    p = sample_fade_params(10, torch.Generator().manual_seed(1))
    q = params_from_df(params_to_df([f"f{i}" for i in range(10)], p))
    assert torch.equal(q["mode"], p["mode"])
    assert all(torch.allclose(q[k], p[k].float()) for k in p if k != "mode")
