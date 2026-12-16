"""Unit tests for preprocessing and validation."""
import numpy as np
import pytest

from lab10.app.preprocess import InputError, drift_feature, input_hash, load_config, normalize, validate

CFG = load_config()


def test_normalize_values_and_shape():
    img = np.zeros((28, 28), np.uint8)
    img[0, 0] = 255
    x = normalize(img, CFG)
    assert x.shape == (1, 28, 28) and x.dtype == np.float32
    assert x[0, 0, 0] == pytest.approx((1 - 0.2860) / 0.3530, abs=1e-5)
    assert x[0, 1, 1] == pytest.approx((0 - 0.2860) / 0.3530, abs=1e-5)


def test_normalize_uint8_equals_float_input():
    img = np.random.default_rng(0).integers(0, 256, (28, 28), dtype=np.uint8)
    assert np.allclose(normalize(img, CFG), normalize(img / 255.0, CFG), atol=1e-6)


def test_validate_accepts_hw_and_chw():
    x = normalize(np.zeros((28, 28), np.uint8), CFG)
    assert validate(x[0].tolist(), CFG).shape == (1, 28, 28)
    assert validate(x.tolist(), CFG).shape == (1, 28, 28)


@pytest.mark.parametrize("bad", [np.zeros((27, 28)), np.zeros((3, 28, 28)), np.zeros(784)])
def test_validate_rejects_wrong_shape(bad):
    with pytest.raises(InputError, match="shape"):
        validate(bad.tolist(), CFG)


def test_validate_rejects_raw_pixels_out_of_range():
    with pytest.raises(InputError, match="normalized"):
        validate(np.full((28, 28), 255.0).tolist(), CFG)          # forgot to normalize


def test_validate_rejects_nan_and_text():
    x = np.zeros((28, 28))
    x[3, 3] = np.nan
    with pytest.raises(InputError, match="NaN"):
        validate(x.tolist(), CFG)
    with pytest.raises(InputError):
        validate([["a"] * 28] * 28, CFG)


def test_hash_and_feature_deterministic():
    x = normalize(np.full((28, 28), 128, np.uint8), CFG)
    assert input_hash(x) == input_hash(x.copy())
    assert drift_feature(x) == pytest.approx(float(x.mean()))
