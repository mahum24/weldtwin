#!/usr/bin/env bash
# Everything, from an empty checkout to the README.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -e ".[dev,deep]"

weldtwin fetch
pytest -q
weldtwin report
python scripts/make_charts.py
python scripts/make_readme.py

echo "Reports in reports/, tables in exports/, README regenerated."
