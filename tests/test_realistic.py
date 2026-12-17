"""Realistic damage (round 3): the same rules as damage.py."""
import numpy as np

from bringitback.damage import DAMAGES, VISIBLE
from bringitback.realistic import (BIT, REAL_DAMAGES, names, realistic, realistic_only, train_damage)


def test_same_seed_same_damage(photo):
    a, b = (realistic_only(photo, np.random.default_rng(7)) for _ in range(2))
    assert all(np.array_equal(u, v) for u, v in zip(a[:2], b[:2])) and a[2] == b[2]


def test_every_visible_change_is_in_the_map(photo):
    for seed in range(60):
        out, m, code = realistic(photo, np.random.default_rng(seed))
        changed = np.abs(out.astype(int) - photo.astype(int)).max(axis=2)
        assert not ((changed > VISIBLE) & (m == 0)).any(), f"seed {seed}: {names(code)}"


def test_each_kind_does_something_at_every_scale(photo, monkeypatch):
    for f in (1, 4):
        monkeypatch.setattr("bringitback.realistic.SCALES", (f,))
        for k in REAL_DAMAGES:
            out, m, code = realistic(photo, np.random.default_rng(3), chosen=[k])
            assert code == BIT[k] and m.mean() > 0.001, (k, f)
            assert np.abs(out.astype(int) - photo).max() > VISIBLE, (k, f)


def test_training_mix(photo):
    real, codes = 0, []
    for seed in range(200):
        out, m, code = train_damage(photo, np.random.default_rng(seed))
        assert out.dtype == np.uint8 and out.shape == photo.shape and set(np.unique(m)) <= {0, 1}
        real += code >> len(DAMAGES) > 0
        codes.append(code)
    assert 0.35 < real / 200 < 0.65                               # about half also get realistic damage
    assert names(BIT["flakes"] | 0b1) == "water + flakes"

