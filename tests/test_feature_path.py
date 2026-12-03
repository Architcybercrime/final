"""Training and live inference must share one feature path."""
import numpy as np
import pytest

pytest.importorskip('librosa')
features = pytest.importorskip('features')


def test_shape_and_finite():
    x = np.random.default_rng(0).standard_normal(16000).astype('float32') * 0.1
    f = features.prepare(x)
    assert f.shape == features.INPUT_SHAPE[:2] and np.isfinite(f).all()


def test_mfcc_is_prepare():
    x = np.random.default_rng(1).standard_normal(16000).astype('float32') * 0.1
    assert np.array_equal(features.mfcc(x), features.prepare(x))


def test_level_invariance_from_peak_normalisation():
    x = np.random.default_rng(2).standard_normal(16000).astype('float32') * 0.05
    a, b = features.prepare(x), features.prepare(x * 4.0)
    assert np.allclose(a, b, atol=1e-4)


def test_short_and_long_clips_fit():
    for n in (8000, 16000, 24000):
        assert features.prepare(np.ones(n, 'float32') * 0.1).shape == features.INPUT_SHAPE[:2]


def test_training_and_live_use_the_same_function():
    import ast, os
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    live = open(os.path.join(root, 'demo', 'live_demo.py')).read()
    train = open(os.path.join(root, 'tools', 'train_model.py')).read()
    assert 'from features import mfcc' in live or 'import mfcc' in live
    assert 'prepare' in train and 'librosa.feature.mfcc' not in live + train
    ast.parse(live), ast.parse(train)
