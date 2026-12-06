#!/usr/bin/env python3
"""Render the benchmark charts and original animated coup from its JSON report."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import colors as mpl_colors, font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
INK = "#101716"
DARK = "#141e1b"
PANEL = "#1a2824"
GRID = "#31453f"
MUTED = "#b1c2b9"
CREAM = "#f4efe0"
TEAL = "#63d8c6"
AQUA = "#287f73"
COPPER = "#df9a83"
SIZE = (960, 540)
FRAME_MS = 80
MARKERS = tuple(range(10))


def load_report(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = report["ties"]
    if tuple(row["total"] for row in rows) != MARKERS:
        raise ValueError("The report must include original tie totals 0–9 in order.")
    for row in rows:
        estimate, lower, upper = (row[key] for key in ("simulated_probability", "lower_95", "upper_95"))
        if not 0 <= lower <= estimate <= upper <= 1:
            raise ValueError(f"Invalid Monte Carlo interval for total {row['total']}.")
    if np.shape(report["removal_effects_bp"]) != (10, 10):
        raise ValueError("Expected 10 removed point values by 10 tie totals.")
    example = report["example"]
    player, banker = example["player"], example["banker"]
    order = [player[0], banker[0], player[1], banker[1], *player[2:], *banker[2:]]
    if example["draw_order"] != order:
        raise ValueError("Example draw order differs from the alternating coup sequence.")
    for hand, total in ((player, example["player_total"]), (banker, example["banker_total"])):
        if len(hand) not in (2, 3) or sum(hand) % 10 != total:
            raise ValueError("Reported example totals do not match the card points.")
    if not example["tie_total"] == example["player_total"] == example["banker_total"]:
        raise ValueError("The showcase coup must end in a tie.")
    return report


def style_axis(ax) -> None:
    ax.set_facecolor(DARK)
    ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def figure_heading(fig, section: str, heading: str, subhead: str) -> None:
    fig.text(.087, .944, section, color=TEAL, fontsize=11, weight="bold")
    fig.text(.087, .883, heading, color=CREAM, fontsize=27, family="DejaVu Serif")
    fig.text(.087, .831, subhead, color=MUTED, fontsize=11)


def draw_probability_chart(report: dict, output: Path) -> None:
    rows = report["ties"]
    totals = np.array([row["total"] for row in rows])
    exact = np.array([row["exact_probability"] for row in rows])
    simulated = np.array([row["simulated_probability"] for row in rows])
    lo = np.array([row["lower_95"] for row in rows])
    hi = np.array([row["upper_95"] for row in rows])
    error = np.stack((simulated - lo, hi - simulated))
    n = sum(row["hands"] for row in report["runs"])
    peak = int(np.argmax(exact))

    fig = plt.figure(figsize=(10.7, 7.2), facecolor=INK)
    fig.subplots_adjust(left=.103, right=.969, top=.742, bottom=.145, hspace=.34)
    body = fig.add_gridspec(2, 1, height_ratios=(2.25, 1))
    top = fig.add_subplot(body[0])
    diff = fig.add_subplot(body[1], sharex=top)
    figure_heading(
        fig, "BACCARAT TIE LAB  /  PROBABILITY",
        f"Total {peak} is the most frequent tie",
        f"Fresh {report['configuration']['decks']}-deck shoe · {n:,} simulated coups · exact vs Monte Carlo",
    )

    for ax in (top, diff):
        style_axis(ax)
        ax.set_xlim(-.58, 9.58)
    top.bar(totals, exact * 100, width=.63, color=AQUA, zorder=2)
    top.errorbar(totals, simulated * 100, yerr=error * 100, fmt="o", markersize=4.5,
                 color=CREAM, capsize=3, linewidth=1.4, zorder=3)
    top.set_ylim(0, max(hi) * 100 * 1.15)
    top.set_ylabel("Tie probability", color=CREAM, fontsize=11)
    top.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    top.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
    top.tick_params(labelbottom=False)
    fig.legend(
        handles=(
            Patch(facecolor=AQUA, label="Exact"),
            Line2D([], [], color=CREAM, marker="o", linewidth=1.3, label="Monte Carlo · 95% interval"),
        ),
        loc="upper left", bbox_to_anchor=(.086, .814), frameon=False, labelcolor=CREAM,
        fontsize=10, ncols=2, handlelength=2,
    )

    observed_diff = 10_000 * (simulated - exact)
    diff.axhline(0, color=TEAL, linewidth=.9)
    diff.errorbar(totals, observed_diff, yerr=error * 10_000, fmt="o",
                  markersize=4, color=CREAM, capsize=3, linewidth=1.3)
    misses = (exact < lo) | (exact > hi)
    if misses.any():
        diff.errorbar(totals[misses], observed_diff[misses], yerr=error[:, misses] * 10_000,
                      fmt="o", markersize=4.5, color=COPPER, capsize=3, linewidth=1.5)
    maximum = max(abs(10_000 * (lo - exact)).max(), abs(10_000 * (hi - exact)).max())
    bound = max(1, math.ceil(maximum * 1.1))
    diff.set_ylim(-bound, bound)
    diff.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
    diff.set_ylabel("MC − exact (bp)", color=CREAM, fontsize=11)
    diff.set_xticks(totals)
    diff.set_xlabel("Final tied total", color=CREAM, fontsize=11, labelpad=9)
    fig.text(.103, .056, "Wilson intervals are pointwise. One basis point (bp) is 0.01 percentage points.",
             fontsize=10, color=MUTED)
    if misses.any():
        exceptions = ", ".join(str(total) for total in totals[misses])
        fig.text(.103, .025, f"Exact value outside the interval highlighted at: {exceptions}.",
                 fontsize=10, color=COPPER)
    fig.savefig(output, dpi=116, facecolor=fig.get_facecolor())
    plt.close(fig)


def draw_removal_chart(report: dict, output: Path) -> None:
    effects = np.asarray(report["removal_effects_bp"], dtype=float)
    if not np.isfinite(effects).all():
        raise ValueError("Composition effects must be finite.")
    maximum = max(float(np.max(np.abs(effects))), 1e-5)
    scale = mpl_colors.TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum)
    cmap = mpl_colors.LinearSegmentedColormap.from_list(
        "composition", ["#d19879", "#20322e", "#6bd5c2"], N=257,
    )
    fig = plt.figure(figsize=(10.9, 7.5), facecolor=INK)
    figure_heading(
        fig, "BACCARAT TIE LAB  /  COMPOSITION",
        "What changes when one card is removed?",
        f"Exact change in tie probability from a fresh {report['configuration']['decks']}-deck shoe",
    )
    ax = fig.add_axes((.113, .145, .709, .639))
    plot = ax.imshow(effects, cmap=cmap, norm=scale, aspect="auto", interpolation="none")
    ax.set_xticks(MARKERS)
    ax.set_yticks(MARKERS)
    ax.set_xlabel("Final tied total", color=CREAM, fontsize=11, labelpad=9)
    ax.set_ylabel("Removed card value", color=CREAM, fontsize=11, labelpad=13)
    ax.tick_params(colors=CREAM, labelsize=10, length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(-.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 10, 1), minor=True)
    ax.grid(which="minor", color=INK, linewidth=1.25)
    ax.tick_params(which="minor", length=0)
    decimal_places = 3 if maximum < 1 else 2
    for (row, column), value in np.ndenumerate(effects):
        rgba = cmap(scale(value))
        brightness = sum(rgba[i] * weight for i, weight in enumerate((.2126, .7152, .0722)))
        foreground = INK if brightness >= .51 else CREAM
        label = f"{value:+.{decimal_places}f}" if abs(value) >= .5 * 10 ** -decimal_places else "0"
        ax.text(column, row, label, ha="center", va="center", color=foreground, fontsize=9.4,
                fontfamily="DejaVu Sans Mono")
    colorbar_ax = fig.add_axes((.855, .243, .020, .427))
    colorbar = fig.colorbar(plot, cax=colorbar_ax, ticks=(-maximum, 0, maximum))
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=7)
    colorbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:+.2f}" if value else "0"))
    colorbar.set_label("Change (bp)", color=CREAM, fontsize=10, labelpad=9)
    fig.text(.113, .049, "0 represents 10, Jack, Queen and King. One basis point equals 0.01 percentage points.",
             fontsize=10, color=MUTED)
    fig.savefig(output, dpi=116, facecolor=fig.get_facecolor())
    plt.close(fig)


@lru_cache(maxsize=None)
def font(size: int, style: str = "sans") -> ImageFont.FreeTypeFont:
    family = "DejaVu Serif" if style == "serif" else "DejaVu Sans"
    weight = "bold" if style == "bold" else "normal"
    file = font_manager.findfont(font_manager.FontProperties(family=family, weight=weight))
    return ImageFont.truetype(file, size)


def label(draw, pos, text, size, color=CREAM, *, style="sans", anchor="lt") -> None:
    draw.text(pos, text, font=font(size, style), fill=color, anchor=anchor)


def matte(size, *, accent=True):
    frame = Image.new("RGB", size, INK)
    draw = ImageDraw.Draw(frame)
    width, height = size
    for x in range(40, width, 40):
        draw.line((x, 0, x, height), fill="#19231f", width=1)
    for y in range(40, height, 40):
        draw.line((0, y, width, y), fill="#19231f", width=1)
    if accent:
        draw.rectangle((0, 0, 8, height), fill=TEAL)
    return frame, draw


def draw_card(draw, x, y, value, *, w=91, h=117, fresh=False) -> None:
    draw.rounded_rectangle((x + 3, y + 4, x + w + 3, y + h + 4), radius=11, fill=INK)
    draw.rounded_rectangle((x, y, x + w, y + h), radius=11, fill=CREAM, outline=TEAL if fresh else None, width=3)
    label(draw, (x + w / 2, y + h * .45), str(value), round(h * .50), INK, style="serif", anchor="mm")
    dot = max(2, round(w * .034))
    center = (round(x + w * .5), round(y + h * .81))
    draw.ellipse((center[0] - dot, center[1] - dot, center[0] + dot, center[1] + dot), fill=AQUA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "results" / "benchmark.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "media")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = load_report(args.report)
    draw_probability_chart(report, args.out / "tie-probabilities.png")
    draw_removal_chart(report, args.out / "removal-effects.png")


if __name__ == "__main__":
    main()
