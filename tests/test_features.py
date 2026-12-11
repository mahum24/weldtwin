import numpy as np

from weldtwin import features


def _crop(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((features.CROP, features.CROP, 3)).astype(np.float32)


def test_describe_length_matches_names():
    vector = features.describe(_crop(), 100, 50)
    assert len(vector) == len(features.names())
    assert np.isfinite(vector).all()


def test_describe_is_deterministic():
    crop = _crop(3)
    assert np.allclose(features.describe(crop, 10, 10), features.describe(crop, 10, 10))


def test_lbp_histogram_sums_to_one():
    grey = _crop(1)[..., 0]
    histogram = features._lbp_histogram(grey)
    assert len(histogram) == features.LBP_BINS
    assert np.isclose(histogram.sum(), 1.0)


def test_flat_crop_has_no_gradient_energy():
    flat = np.full((features.CROP, features.CROP, 3), 0.4, dtype=np.float32)
    stats, histogram = features._orientation_histogram(flat[..., 0])
    assert stats[0] == 0.0
    assert np.isclose(histogram.sum(), 0.0) or np.isclose(histogram.sum(), 1.0)


def test_shape_features_carry_the_original_box():
    wide = features.describe(_crop(2), 400, 50)
    tall = features.describe(_crop(2), 50, 400)
    aspect = features.names().index("aspect")
    assert wide[aspect] > tall[aspect]
