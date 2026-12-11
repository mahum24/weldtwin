"""Hand-made features for a weld crop.

These exist to give the learned image features something honest to beat. They
are cheap enough to run on the kind of machine a fabrication shop actually has
on the floor -- no GPU, no accelerator -- which is the deployment the KTP's
company end would have to live with.

Everything is computed from a crop resized to a fixed square, so a 30 px bead
and a 500 px bead are described on the same footing. The size and shape of the
original box are added back as explicit features, because they carry real
information that resizing throws away.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

#: Side length every crop is resized to before features are taken.
CROP = 64

#: Orientation bins for the gradient histogram.
ORIENTATIONS = 9

#: Uniform local binary patterns for an 8-neighbour ring: 58 of the 256 codes
#: are uniform, and the rest are pooled into one bin.
LBP_BINS = 10


def load_crop(path: str, x0: int, y0: int, x1: int, y1: int, size: int = CROP) -> np.ndarray:
    """Cut one box out of its photograph and resize it. Returns RGB in [0, 1]."""
    with Image.open(path) as image:
        crop = image.convert("RGB").crop((x0, y0, x1, y1))
        crop = crop.resize((size, size), Image.BILINEAR)
    return np.asarray(crop, dtype=np.float32) / 255.0


def _grey(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _lbp_histogram(grey: np.ndarray) -> np.ndarray:
    """Rotation-sensitive uniform LBP, pooled into ``LBP_BINS`` bins.

    The eight neighbours of each pixel are compared with the centre; the eight
    bits are read as a number; codes with at most two 0-1 transitions are
    'uniform' and are binned by how many bits they set, which is what makes the
    histogram robust to lighting. Everything else lands in the last bin.
    """
    padded = np.pad(grey, 1, mode="edge")
    centre = grey
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    code = np.zeros(centre.shape, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        neighbour = padded[1 + dy : 1 + dy + centre.shape[0], 1 + dx : 1 + dx + centre.shape[1]]
        code |= ((neighbour >= centre).astype(np.uint8) << bit)

    lookup = np.empty(256, dtype=np.int64)
    for value in range(256):
        bits = [(value >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        lookup[value] = sum(bits) if transitions <= 2 else LBP_BINS - 1

    binned = lookup[code]
    histogram = np.bincount(binned.ravel(), minlength=LBP_BINS).astype(np.float32)
    return histogram / max(histogram.sum(), 1.0)


def _orientation_histogram(grey: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradient magnitude statistics and a magnitude-weighted angle histogram."""
    gy = ndimage.sobel(grey, axis=0, mode="reflect")
    gx = ndimage.sobel(grey, axis=1, mode="reflect")
    magnitude = np.hypot(gx, gy)
    angle = np.mod(np.arctan2(gy, gx), np.pi)
    bins = np.clip((angle / np.pi * ORIENTATIONS).astype(int), 0, ORIENTATIONS - 1)
    histogram = np.bincount(bins.ravel(), weights=magnitude.ravel(), minlength=ORIENTATIONS)
    histogram = histogram.astype(np.float32)
    histogram /= max(histogram.sum(), 1e-6)
    stats = np.array(
        [
            magnitude.mean(),
            magnitude.std(),
            np.percentile(magnitude, 90),
            float((magnitude > magnitude.mean() + magnitude.std()).mean()),
        ],
        dtype=np.float32,
    )
    return stats, histogram


def describe(rgb: np.ndarray, box_width: int, box_height: int) -> np.ndarray:
    """Turn one resized crop into a fixed-length feature vector."""
    grey = _grey(rgb)
    intensity = np.array(
        [
            grey.mean(),
            grey.std(),
            np.percentile(grey, 10),
            np.percentile(grey, 50),
            np.percentile(grey, 90),
            float(np.percentile(grey, 90) - np.percentile(grey, 10)),
        ],
        dtype=np.float32,
    )
    colour = np.concatenate([rgb.reshape(-1, 3).mean(0), rgb.reshape(-1, 3).std(0)]).astype(
        np.float32
    )
    gradient_stats, orientations = _orientation_histogram(grey)
    lbp = _lbp_histogram(grey)
    shape = np.array(
        [
            np.log1p(box_width * box_height),
            box_width / max(box_height, 1),
            np.log1p(box_width),
            np.log1p(box_height),
        ],
        dtype=np.float32,
    )
    return np.concatenate([intensity, colour, gradient_stats, orientations, lbp, shape])


def names() -> list[str]:
    """Human-readable names for the vector ``describe`` returns, in order."""
    out = [
        "grey_mean",
        "grey_std",
        "grey_p10",
        "grey_p50",
        "grey_p90",
        "grey_spread",
        "r_mean",
        "g_mean",
        "b_mean",
        "r_std",
        "g_std",
        "b_std",
        "grad_mean",
        "grad_std",
        "grad_p90",
        "grad_edge_density",
    ]
    out += [f"orient_{i}" for i in range(ORIENTATIONS)]
    out += [f"lbp_{i}" for i in range(LBP_BINS)]
    out += ["log_area", "aspect", "log_width", "log_height"]
    return out


def matrix(rows, size: int = CROP) -> np.ndarray:
    """Feature matrix for a crop table, one row per box."""
    out = np.empty((len(rows), len(names())), dtype=np.float32)
    for i, row in enumerate(rows.itertuples(index=False)):
        rgb = load_crop(row.path, row.x0, row.y0, row.x1, row.y1, size=size)
        out[i] = describe(rgb, int(row.box_width), int(row.box_height))
    return out
