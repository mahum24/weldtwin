"""Three figures, drawn from the report files so they cannot disagree with them."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

INK = "#1f2933"
MUTED = "#9aa5b1"
ACCENT = "#0b6e4f"
WARM = "#b5611d"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    ax.set_xlabel(xlabel, fontsize=9, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=INK)
    ax.tick_params(labelsize=8, colors=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.grid(axis="y", color=MUTED, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)


def method_comparison() -> None:
    report = json.loads((REPORTS / "vision.json").read_text())
    scores = sorted(report["selection"]["scores"], key=lambda s: s["average_precision"])
    shipped = report["selection"]["winner"]
    names = [s["method"] for s in scores]
    values = [s["average_precision"] for s in scores]
    colours = [ACCENT if n == shipped else MUTED for n in names]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.barh(names, values, color=colours, height=0.6)
    for name, value in zip(names, values):
        ax.text(value + 0.005, name, f"{value:.3f}", va="center", fontsize=8, color=INK)
    _style(
        ax,
        "Cross-validated average precision, grouped by source photograph",
        "Average precision",
        "",
    )
    ax.set_xlim(0, max(values) * 1.15)
    fig.text(
        0.01,
        0.02,
        f"Shipped: {shipped}. Methods statistically tied with the leader were "
        "candidates; the one needing no neural network was taken.",
        fontsize=7.5,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(REPORTS / "method_comparison.png", dpi=170)
    plt.close(fig)


def coverage() -> None:
    report = json.loads((REPORTS / "plan.json").read_text())
    curves: dict[str, list[tuple[float, float]]] = {}
    for row in report["curves"]:
        curves.setdefault(row["order"], []).append(
            (row["capacity_share"], row["risk_retired_share"])
        )
    labels = {
        "risk": "Risk order (twin + detector)",
        "longest_weld": "Longest weld first",
        "as_modelled": "Order the model happens to list",
    }
    colours = {"risk": ACCENT, "longest_weld": WARM, "as_modelled": MUTED}

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for order, points in curves.items():
        points.sort()
        xs = [p[0] * 100 for p in points]
        ys = [p[1] * 100 for p in points]
        ax.plot(xs, ys, label=labels.get(order, order), color=colours.get(order, INK), lw=2)
    capacity = report["parameters"]["capacity_share"] * 100
    ax.axvline(capacity, color=INK, lw=0.8, ls="--", alpha=0.5)
    ax.text(capacity + 1, 4, f"planned capacity {capacity:.0f}%", fontsize=8, color=INK)
    _style(
        ax,
        "How much weld risk each inspection order retires",
        "Share of joints inspected (%)",
        "Share of total risk retired (%)",
    )
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORTS / "coverage.png", dpi=170)
    plt.close(fig)


def sensitivity() -> None:
    report = json.loads((REPORTS / "plan.json").read_text())
    rows = report["sensitivity"]
    xs = [row["defect_rate_per_m"] for row in rows]
    found = [row["expected_defects_found"] for row in rows]
    present = [row["expected_defects_present"] for row in rows]

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(xs, present, marker="o", color=MUTED, lw=2, label="Defects present")
    ax.plot(xs, found, marker="o", color=ACCENT, lw=2, label="Defects the plan finds")
    ax.set_xscale("log")
    _style(
        ax,
        "The one number public data cannot supply, varied twenty-fold",
        "Assumed defects per metre of weld (log scale)",
        "Expected defects across the structure",
    )
    ax.legend(frameon=False, fontsize=8)
    fig.text(
        0.01,
        0.02,
        "The shortlist of joints is unchanged up to 0.02/m; above that the ordering "
        "starts to move, which the report states.",
        fontsize=7.5,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(REPORTS / "sensitivity.png", dpi=170)
    plt.close(fig)


def main() -> None:
    method_comparison()
    coverage()
    sensitivity()
    print("wrote method_comparison.png, coverage.png, sensitivity.png")


if __name__ == "__main__":
    main()
