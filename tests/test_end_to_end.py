"""Whole pipeline on 60 tiny photos: splits -> loaders -> all models, round 2 starting from round 1 (with resume)
-> evaluation -> interface."""
import pandas as pd
import torch

import bringitback.data as D
from bringitback.dataset import make_loaders, to_device_batch
from bringitback.infer import load_generator, restore
from bringitback.metrics import evaluate, summarize
from bringitback.rebalance import N
from bringitback.train import CONFIGS, train


def test_pipeline(image_folder, tmp_path, monkeypatch, photo):
    monkeypatch.setattr(D, "N_VAL", 10)
    monkeypatch.setattr(D, "N_TEST", 10)
    splits = D.make_splits(image_folder, tmp_path)
    assert splits.split.value_counts().to_dict() == {"train": 40, "val": 10, "test": 10}
    assert splits.equals(D.make_splits(image_folder, tmp_path))                    # same seed, same splits
    params = D.make_eval_params(splits, tmp_path)
    L = make_loaders(splits, params, image_folder, batch_size=8, num_workers=0, size=32)

    x1 = to_device_batch(next(iter(L["val"])), "cpu", L["params"]["val"])[0]
    x2 = to_device_batch(next(iter(L["val"])), "cpu", L["params"]["val"])[0]
    assert torch.equal(x1, x2)                                                    # validation inputs are fixed

    for name in CONFIGS:
        hist = train(name, L, tmp_path / "runs", "cpu", epochs=1, max_steps=2, log=lambda s: None,
                     pretrained_vgg=False, colour_table=torch.ones(N, N))          # round 4 needs a colour table
        assert len(hist) == 1 and (tmp_path / "runs" / f"{name}_G.pt").exists()
    hist = train("div_cgan", L, tmp_path / "runs", "cpu", epochs=2, max_steps=2, log=lambda s: None,
                 pretrained_vgg=False)
    assert list(hist.epoch) == [1, 2]                                             # resumed after epoch 1

    G = load_generator(tmp_path / "runs" / "div_cgan_G.pt")
    df = evaluate(G, L["test"], L["params"]["test"], "cpu", n_versions=3)
    s = summarize(df)
    assert len(df) == 10 and {"psnr", "psnr_damage", "iou", "diversity"} <= set(s.columns)
    assert summarize(df, "damage").loc["all", "images"] == 10
    assert len(restore(G, photo)["versions"]) == 3
