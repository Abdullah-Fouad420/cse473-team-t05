import numpy as np
from src.generation.eval_gen import classifier_agreement, nearest_train, to_uint8


def test_agreement_perfect_and_partial():
    y = np.repeat(np.arange(10), 5)
    g = np.zeros((50, 64, 64, 3), np.float32)
    r = classifier_agreement(lambda x: y, g, y)
    assert r["agreement_pct"] == 100.0 and r["n"] == 50
    pred = y.copy(); pred[:5] = 9          # class 0 all wrong
    r = classifier_agreement(lambda x: pred, g, y)
    assert r["per_class_pct"][0] == 0.0 and abs(r["agreement_pct"] - 90.0) < 1e-9


def test_nearest_train_exact_copy_has_zero_distance():
    rng = np.random.default_rng(0)
    tr = rng.integers(0, 256, (300, 64, 64, 3), dtype=np.uint8)
    gen = tr[[7, 123, 299]].astype(np.float32) / 255.0
    idx, d = nearest_train(gen, tr, chunk=64)
    assert list(idx) == [7, 123, 299] and np.all(d < 1e-3)


def test_nearest_train_far_sample_positive_distance():
    tr = np.zeros((50, 64, 64, 3), np.uint8)
    d = nearest_train(np.ones((1, 64, 64, 3), np.float32), tr)[1]
    assert abs(d[0] - 1.0) < 1e-4


def test_to_uint8_roundtrip():
    x = np.array([0.0, 0.5, 1.0, 1.2, -0.1])
    assert list(to_uint8(x)) == [0, 128, 255, 255, 0]
