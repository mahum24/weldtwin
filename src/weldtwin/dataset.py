"""Reading the weld images and turning the boxes into a crop table.

The publisher ships YOLO labels: one line per box, ``class cx cy w h`` with the
four numbers normalised to the image. Three classes are used:

* ``Bad Weld``  -- a weld bead judged unacceptable
* ``Good Weld`` -- a weld bead judged acceptable
* ``Defect``    -- a specific defect site

The decision a fabrication shop actually makes is *accept or rework this weld*,
so the modelling task here is Good Weld against Bad Weld on the cropped bead.
``Defect`` boxes are kept in the table because they say where on a bead the
problem is, and the planner uses how many of them a bead carries.

Many images are augmented copies of the same photograph: the file name carries
the source name followed by ``.rf.<hash>``. Those copies must never be split
across training and test, so every row carries a ``source`` key and all
splitting is done on that key.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
from PIL import Image

from . import sources

CLASS_NAMES: tuple[str, ...] = ("Bad Weld", "Good Weld", "Defect")
BAD, GOOD, DEFECT = 0, 1, 2

#: Boxes smaller than this on either side are dropped: below roughly this size
#: the crop carries no usable texture once resized.
MIN_BOX_PIXELS = 16

_SUFFIX = re.compile(r"\.rf\.[0-9a-f]+$")
_FORMAT = re.compile(r"(_jpg|_jpeg|_png)$")


def source_key(filename: str) -> str:
    """The original photograph a file came from, ignoring augmentation."""
    stem = Path(filename).stem
    stem = _SUFFIX.sub("", stem)
    return _FORMAT.sub("", stem)


@dataclass(frozen=True)
class Box:
    image: Path
    split: str
    source: str
    cls: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def _read_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = parts
        rows.append((int(cls), float(cx), float(cy), float(w), float(h)))
    return rows


def to_pixels(
    cx: float, cy: float, w: float, h: float, width: int, height: int
) -> tuple[int, int, int, int]:
    """YOLO centre/size in [0, 1] to integer pixel corners, clamped to the image."""
    x0 = int(round((cx - w / 2) * width))
    y0 = int(round((cy - h / 2) * height))
    x1 = int(round((cx + w / 2) * width))
    y1 = int(round((cy + h / 2) * height))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    return x0, y0, x1, y1


def boxes(split: str) -> list[Box]:
    """Every labelled box in one of the publisher's splits."""
    images = sources.require(sources.IMAGES / split / "images")
    labels = sources.IMAGES / split / "labels"
    out: list[Box] = []
    for image_path in sorted(images.glob("*.jpg")):
        label_path = labels / (image_path.stem + ".txt")
        if not label_path.exists():
            continue
        with Image.open(image_path) as image:
            width, height = image.size
        key = source_key(image_path.name)
        for cls, cx, cy, w, h in _read_labels(label_path):
            x0, y0, x1, y1 = to_pixels(cx, cy, w, h, width, height)
            if x1 - x0 < MIN_BOX_PIXELS or y1 - y0 < MIN_BOX_PIXELS:
                continue
            out.append(Box(image_path, split, key, cls, x0, y0, x1, y1))
    return out


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    """One row per usable box across all three published splits."""
    rows = []
    for split in sources.SPLITS:
        for box in boxes(split):
            rows.append(
                {
                    "path": str(box.image),
                    "file": box.image.name,
                    "published_split": box.split,
                    "source": box.source,
                    "cls": box.cls,
                    "label": CLASS_NAMES[box.cls],
                    "x0": box.x0,
                    "y0": box.y0,
                    "x1": box.x1,
                    "y1": box.y1,
                    "box_width": box.width,
                    "box_height": box.height,
                }
            )
    frame = pd.DataFrame(rows)
    frame["area"] = frame["box_width"] * frame["box_height"]
    return frame


def leak_report(frame: pd.DataFrame | None = None) -> dict[str, object]:
    """Check the publisher's split for source photographs that cross it.

    Augmented copies of one photograph on both sides of a split would make the
    test score flattering and meaningless, so this runs before any training and
    its result is written into the report.
    """
    frame = table() if frame is None else frame
    by_source = frame.groupby("source")["published_split"].agg(lambda s: tuple(sorted(set(s))))
    crossing = by_source[by_source.map(len) > 1]
    offending_files = sorted(frame.loc[frame["source"].isin(crossing.index), "file"].unique())
    return {
        "sources": int(by_source.size),
        "sources_crossing_split": int(crossing.size),
        "crossings": {str(k): list(v) for k, v in crossing.items()},
        "files_involved": offending_files,
    }


def quality_rows(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """The accept-or-rework task: Good Weld against Bad Weld crops only."""
    frame = table() if frame is None else frame
    rows = frame[frame["cls"].isin((GOOD, BAD))].copy()
    rows["y"] = (rows["cls"] == BAD).astype(int)  # 1 means rework
    return rows.reset_index(drop=True)


def split_assignment(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """The publisher's split, repaired so no source photograph crosses it.

    A source that appears on both sides is given wholly to training: it is the
    side where a duplicate costs nothing, and it keeps the held-out set honest.
    """
    frame = table() if frame is None else frame
    frame = frame.copy()
    spread = frame.groupby("source")["published_split"].nunique()
    crossing = set(spread[spread > 1].index)
    frame["split"] = frame["published_split"]
    frame.loc[frame["source"].isin(crossing), "split"] = "train"
    return frame
