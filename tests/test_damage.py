import numpy as np

from bringitback.damage import ADD, DAMAGES, VISIBLE, damage, damage_names


def test_same_seed_same_damage(photo):
    a = damage(photo, np.random.default_rng(7))
    b = damage(photo, np.random.default_rng(7))
    assert all(np.array_equal(u, v) for u, v in zip(a[:2], b[:2])) and a[2] == b[2]


def test_every_visible_change_is_in_the_map(photo):
    for seed in range(100):
        out, m, code = damage(photo, np.random.default_rng(seed), scan=False)
        visible = np.abs(out.astype(int) - photo.astype(int)).max(axis=2) > VISIBLE
        assert not (visible & (m == 0)).any(), f"seed {seed}: {damage_names(code)}"


def test_each_damage_type_does_something(photo):
    for k in DAMAGES:
        out = photo.astype(np.float32)
        m = np.zeros(photo.shape[:2], bool)
        ADD[k](out, m, np.random.default_rng(3))
        assert m.mean() > 0.002, k
        assert np.abs(out - photo).max() > VISIBLE, k


def test_outputs_and_codes(photo):
    codes = []
    for seed in range(300):
        out, m, code = damage(photo, np.random.default_rng(seed))
        assert out.dtype == np.uint8 and out.shape == photo.shape and m.shape == photo.shape[:2]
        assert set(np.unique(m)) <= {0, 1}
        assert (code == 0) == (m.sum() == 0)                     # intact photo <=> empty damage map
        codes.append(code)
    intact = np.mean([c == 0 for c in codes])
    assert 0.03 < intact < 0.2
    assert damage_names(0) == "intact" and damage_names(0b101) == "water + fold"
