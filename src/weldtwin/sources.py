"""Where every input comes from, and how to fetch it.

Nothing here is bundled with the repository. Each file is downloaded from its
publisher at the URL recorded below, so a reader can re-fetch it and check that
the numbers in the reports come from the data and not from this code.

Two independent public sources are used:

1. A weld-defect image set with bounding boxes, for the vision model.
2. The buildingSMART reference IFC models, for the digital twin.

Checked 11 December 2026.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
IMAGES = RAW / "welds"
IFC_DIR = RAW / "ifc"

USER_AGENT = "weldtwin/0.1 (research prototype; contact via repository)"

HF_DATASET = "rikkarth/welding-defect-object-detection"
HF_TREE = "https://huggingface.co/api/datasets/{repo}/tree/{rev}/{path}"
HF_FILE = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"


@dataclass(frozen=True)
class Source:
    """One public input, named so the reports can cite it."""

    name: str
    url: str
    publisher: str
    licence: str
    note: str = ""


WELD_IMAGES = Source(
    name="weld_images",
    url=f"https://huggingface.co/datasets/{HF_DATASET}",
    publisher="rikkarth on Hugging Face, mirroring sukmaadhiwijaya on Kaggle",
    licence="CC0 1.0 Public Domain",
    note=(
        "2,028 photographs of welds with 5,686 bounding boxes in YOLO and COCO "
        "format, three classes: Bad Weld, Good Weld, Defect. Split train/valid/test "
        "by the publisher; this project keeps that split rather than reshuffling, so "
        "the test images stay unseen."
    ),
)

IFC_MODELS = Source(
    name="ifc_models",
    url="https://github.com/buildingSMART/Sample-Test-Files",
    publisher="buildingSMART International",
    licence="Published by buildingSMART as reference sample files",
    note=(
        "The official IFC 4 ADD2 TC1 Simple-Scene reference models. Building-Structural "
        "and Infra-Bridge carry the beams, columns, members and plates that a steel "
        "fabricator would weld, so they are the two models read here."
    ),
)

SOURCES: tuple[Source, ...] = (WELD_IMAGES, IFC_MODELS)

IFC_BASE = (
    "https://raw.githubusercontent.com/buildingSMART/Sample-Test-Files/master/"
    "IFC%204.0.2.1%20(IFC%204%20ADD2%20TC1)/Simple-Scene"
)
IFC_FILES = ("Building-Structural.ifc", "Infra-Bridge.ifc")

SPLITS = ("train", "valid", "test")


def _get(url: str, timeout: int = 120, attempts: int = 6) -> bytes:
    """Fetch one URL, backing off when the host asks us to slow down."""
    delay = 2.0
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            retryable = error.code in (429, 500, 502, 503, 504)
            if not retryable or attempt == attempts:
                raise
            wait = float(error.headers.get("Retry-After") or delay)
            time.sleep(min(wait, 60.0))
            delay *= 2
        except (urllib.error.URLError, TimeoutError):
            if attempt == attempts:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"unreachable: {url}")


def _hf_list(path: str, rev: str = "main") -> list[dict]:
    """List one directory of the Hugging Face dataset repository."""
    out: list[dict] = []
    cursor = None
    while True:
        url = HF_TREE.format(repo=HF_DATASET, rev=rev, path=path) + "?limit=1000"
        if cursor:
            url += "&cursor=" + urllib.parse.quote(cursor, safe="")
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            page = json.loads(response.read())
            link = response.headers.get("Link", "")
        out.extend(page)
        cursor = None
        if 'rel="next"' in link:
            start = link.find("cursor=") + len("cursor=")
            end = link.find(">", start)
            cursor = urllib.parse.unquote(link[start:end])
        if not cursor or not page:
            break
    return out


def _download(path: str, destination: Path) -> bool:
    """Fetch one repository file. Returns True if it was downloaded now."""
    if destination.exists() and destination.stat().st_size > 0:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = _get(HF_FILE.format(repo=HF_DATASET, rev="main", path=path))
    destination.write_bytes(data)
    return True


def fetch_images(workers: int = 4) -> dict[str, int]:
    """Download the weld images, their YOLO labels and the class list."""
    IMAGES.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    _download("data.yaml", IMAGES / "data.yaml")

    jobs: list[tuple[str, Path]] = []
    for split in SPLITS:
        for kind in ("images", "labels"):
            entries = _hf_list(f"{split}/{kind}")
            files = [e for e in entries if e.get("type") == "file"]
            counts[f"{split}/{kind}"] = len(files)
            for entry in files:
                jobs.append((entry["path"], IMAGES / entry["path"]))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda job: _download(*job), jobs))

    return counts


def fetch_ifc() -> list[Path]:
    """Download the buildingSMART reference models."""
    IFC_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in IFC_FILES:
        destination = IFC_DIR / name
        if not destination.exists() or destination.stat().st_size == 0:
            destination.write_bytes(_get(f"{IFC_BASE}/{urllib.parse.quote(name)}"))
        paths.append(destination)
    return paths


def fetch_all(workers: int = 4) -> dict[str, object]:
    return {"images": fetch_images(workers=workers), "ifc": [p.name for p in fetch_ifc()]}


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `weldtwin fetch` first.")
    return path
