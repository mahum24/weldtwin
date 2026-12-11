"""Frozen image-model features.

The backbone is never fine-tuned. Its ImageNet weights are used as they come
and only the final classifier is fitted, for three reasons that matter to this
project rather than to a leaderboard:

* it runs on a laptop CPU in minutes, which is the hardware the work would
  actually be deployed on;
* with a few thousand crops, fine-tuning a whole backbone mostly memorises;
* a frozen backbone makes the comparison against hand-made features fair --
  both sides hand the same classifier a fixed vector.

Embeddings are cached to ``data/cache`` keyed by backbone and crop size, so the
evaluation can be re-run without paying for the forward passes again.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .features import load_crop

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"

#: Backbone name -> (torchvision builder, weights enum name, embedding width).
BACKBONES: dict[str, tuple[str, str, int]] = {
    "resnet18": ("resnet18", "ResNet18_Weights", 512),
    "mobilenet_v3_small": ("mobilenet_v3_small", "MobileNet_V3_Small_Weights", 576),
}

#: Side length fed to the backbone. ImageNet models expect 224.
INPUT = 224

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def available() -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except Exception:
        return False
    return True


def _build(name: str):
    import torch
    import torchvision

    builder_name, weights_name, _ = BACKBONES[name]
    weights = getattr(torchvision.models, weights_name).DEFAULT
    model = getattr(torchvision.models, builder_name)(weights=weights)
    if name.startswith("resnet"):
        model.fc = torch.nn.Identity()
    else:
        model.classifier = torch.nn.Identity()
    model.eval()
    return model


def _key(rows, name: str) -> str:
    digest = hashlib.sha256()
    digest.update(name.encode())
    digest.update(str(INPUT).encode())
    for row in rows.itertuples(index=False):
        digest.update(f"{row.file}|{row.x0},{row.y0},{row.x1},{row.y1}".encode())
    return digest.hexdigest()[:16]


def embed(rows, name: str = "resnet18", batch: int = 32, use_cache: bool = True) -> np.ndarray:
    """Embed every crop in ``rows`` with a frozen backbone."""
    if name not in BACKBONES:
        raise KeyError(f"unknown backbone {name!r}; have {sorted(BACKBONES)}")
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"embed-{name}-{_key(rows, name)}.npy"
    if use_cache and path.exists():
        return np.load(path)

    import torch

    model = _build(name)
    width = BACKBONES[name][2]
    out = np.empty((len(rows), width), dtype=np.float32)
    buffer: list[np.ndarray] = []
    written = 0

    def flush() -> None:
        nonlocal written, buffer
        if not buffer:
            return
        stack = np.stack(buffer)
        stack = (stack - _MEAN) / _STD
        tensor = torch.from_numpy(stack.transpose(0, 3, 1, 2))
        with torch.no_grad():
            features = model(tensor).numpy()
        out[written : written + len(buffer)] = features
        written += len(buffer)
        buffer = []

    for row in rows.itertuples(index=False):
        buffer.append(load_crop(row.path, row.x0, row.y0, row.x1, row.y1, size=INPUT))
        if len(buffer) == batch:
            flush()
    flush()

    if use_cache:
        np.save(path, out)
    return out
