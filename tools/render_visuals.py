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


def steps_for(example: dict) -> list[tuple[str, int, int]]:
    return [(side, count, example[side][count]) for count in range(3)
            for side in ("player", "banker") if count < len(example[side])]


def caption_for(step, example):
    side, position, value = step
    if position < 2:
        return f"{side.title()} receives {value}."
    prior = sum(example[side][:2]) % 10
    if side == "player":
        return f"Player draws on {prior}."
    if len(example["player"]) == 3:
        return f"Banker on {prior} draws against Player’s {example['player'][2]}."
    player = example["player_total"]
    return f"Player stands on {player}. Banker draws on {prior}."


def coup_frame(report, revealed, progress, *, result=False):
    example = report["example"]
    order = steps_for(example)
    steps = order[:revealed]
    frame, draw = matte(SIZE)
    label(draw, (48, 36), "Baccarat Tie Lab", 45, style="serif")
    label(draw, (912, 41), "SIMULATED COUP", 14, TEAL, style="bold", anchor="rt")
    draw.line((48, 98, 912, 98), fill=GRID, width=1)

    for side, x in (("player", 48), ("banker", 494)):
        cards = [points for name, _, points in steps if name == side]
        draw.rounded_rectangle((x, 170, x + 418, 380), radius=18, fill=DARK, outline=GRID, width=2)
        label(draw, (x + 23, 194), side.upper(), 16, MUTED, style="bold")
        label(draw, (x + 392, 194), f"TOTAL {sum(cards) % 10}" if cards else "TOTAL —", 15,
              TEAL if cards else MUTED, style="bold", anchor="rt")
        for index in range(3):
            xx = x + 30 + index * 120
            if index < len(cards):
                value = cards[index]
                fresh = bool(steps) and steps[-1][:2] == (side, index) and not result
                offset = 14 * (1 - progress) ** 2 if fresh else 0
                draw_card(draw, xx, 231 + offset, value, fresh=fresh)
            else:
                draw.rounded_rectangle((xx, 231, xx + 91, 348), radius=11, outline=GRID, width=2)
                label(draw, (xx + 45, 290), "–", 24, GRID, anchor="mm")

    if result:
        total = example["tie_total"]
        label(draw, (480, 115), f"Tie on {total}", 32, TEAL, style="serif", anchor="mt")
        player = " + ".join(map(str, example["player"]))
        banker = " + ".join(map(str, example["banker"]))
        label(draw, (480, 411), f"({player}) mod 10 = ({banker}) mod 10 = {total}",
              19, CREAM, style="bold", anchor="mt")
    else:
        text = caption_for(steps[-1], example) if steps else "Deal alternates between Player and Banker."
        label(draw, (480, 122), text, 21, CREAM, anchor="mt")
        label(draw, (480, 411), f"{revealed} / {len(order)} cards revealed", 18, MUTED, anchor="mt")
    for number in range(len(order)):
        x = 420 + number * 24
        draw.ellipse((x - 3, 463, x + 3, 469), fill=TEAL if number < revealed else GRID)
    draw.line((48, 497, 912, 497), fill=GRID)
    label(draw, (48, 508), "Card point values · hand totals modulo 10", 13, MUTED)
    label(draw, (912, 508), "PUNTO BANCO", 13, MUTED, anchor="rt")
    return frame


def draw_histogram(draw, rows, bounds, *, progress=1.0, example_total=None, ticks=True):
    left, top, right, bottom = bounds
    ceiling = math.ceil(max(row["exact_probability"] for row in rows) * 200) / 200
    tick_width = (right - left) / len(rows)
    for step in (0, .5, 1):
        y = round(bottom - step * (bottom - top))
        draw.line((left, y, right, y), fill=GRID)
        if ticks:
            label(draw, (left - 12, y), f"{ceiling * step:.1%}", 12, MUTED, anchor="rm")
    for i, row in enumerate(rows):
        x = left + (i + .5) * tick_width
        height = (bottom - top) * row["exact_probability"] / ceiling * progress
        if height > 0:
            draw.rounded_rectangle((x - tick_width * .30, bottom - height, x + tick_width * .30, bottom),
                                   radius=3, fill=TEAL if row["total"] == example_total else AQUA)
        label(draw, (x, bottom + 12), str(row["total"]), 13, CREAM, anchor="mt")


def data_frame(report, progress):
    frame, draw = matte(SIZE)
    label(draw, (48, 36), "How often does each tie occur?", 38, style="serif")
    label(draw, (912, 44), "EXACT ENUMERATION", 13, TEAL, style="bold", anchor="rt")
    draw.line((48, 98, 912, 98), fill=GRID)
    label(draw, (112, 121), "Unconditional tie probability by total", 18, CREAM, style="bold")
    draw_histogram(draw, report["ties"], (112, 171, 902, 342), progress=progress,
                   example_total=report["example"]["tie_total"])
    label(draw, (507, 390), "Final tied total", 17, MUTED, anchor="mt")
    label(draw, (49, 433), f"{report['outcomes']['tie']:.2%}", 38, TEAL, style="serif")
    label(draw, (211, 439), "Overall exact tie probability", 17, CREAM, style="bold")
    n = sum(row["hands"] for row in report["runs"])
    label(draw, (211, 466), f"Compared with {n:,} simulated coups", 15, MUTED)
    draw.line((48, 497, 912, 497), fill=GRID)
    label(draw, (48, 508), f"Fresh {report['configuration']['decks']}-deck shoe", 13, MUTED)
    label(draw, (912, 508), "BACCARAT TIE LAB", 13, MUTED, anchor="rt")
    return frame


def render_animation(report, output):
    order = steps_for(report["example"])
    frames = [coup_frame(report, 0, 1)] * 10
    for index in range(1, len(order) + 1):
        for tick in range(1, 9):
            frames.append(coup_frame(report, index, min(1, tick / 5)))
    tie = coup_frame(report, len(order), 1, result=True)
    frames.extend([tie] * 19)
    for tick in range(1, 13):
        frames.append(data_frame(report, min(1, tick / 12)))
    end = data_frame(report, 1)
    frames.extend([end] * 36)

    samples = (frames[0], frames[20], tie, end)
    palette_input = Image.new("RGB", (480, 270 * len(samples)))
    for index, frame in enumerate(samples):
        palette_input.paste(frame.resize((480, 270), Image.Resampling.BOX), (0, 270 * index))
    palette = palette_input.quantize(colors=192, method=Image.Quantize.MEDIANCUT)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(output, save_all=True, append_images=indexed[1:], duration=FRAME_MS,
                    loop=0, disposal=1, optimize=True)

    with Image.open(output) as gif:
        assert gif.is_animated and gif.info["loop"] == 0 and gif.size == SIZE
        delays = []
        for n in range(gif.n_frames):
            gif.seek(n)
            gif.load()
            delays.append(gif.info["duration"])
        assert sum(delays) == len(frames) * FRAME_MS
        print(f"{output.name}: {gif.n_frames} frames, {sum(delays) / 1000:.2f} s, {output.stat().st_size:,} bytes")


def render_social(report, output):
    example = report["example"]
    frame, draw = matte((1200, 630))
    draw.line((63, 96, 1137, 96), fill=GRID, width=2)
    label(draw, (63, 54), "PROBABILITY  /  EXACT ANALYSIS", 17, TEAL, style="bold")
    label(draw, (1137, 54), "PUNTO BANCO", 17, MUTED, style="bold", anchor="rt")
    label(draw, (62, 132), "Baccarat", 73, style="serif")
    label(draw, (62, 222), "Tie Lab", 73, style="serif")
    label(draw, (64, 330), "Exact odds, simulation", 28)
    label(draw, (64, 370), "and shoe composition.", 28)
    draw.rounded_rectangle((64, 454, 463, 533), radius=13, fill=PANEL, outline=GRID, width=2)
    label(draw, (86, 473), f"{report['outcomes']['tie']:.2%}", 35, TEAL, style="serif")
    label(draw, (218, 489), "Overall tie probability", 17, CREAM)

    for side, y in (("player", 124), ("banker", 253)):
        draw.rounded_rectangle((565, y, 1137, y + 113), radius=15, fill=DARK, outline=GRID, width=2)
        label(draw, (587, y + 22), side.upper(), 14, MUTED, style="bold")
        label(draw, (587, y + 54), str(example[f"{side}_total"]), 32, TEAL, style="serif")
        for count, value in enumerate(example[side]):
            draw_card(draw, 783 + count * 92, y + 14, value, w=63, h=81)
    label(draw, (568, 394), "Tie probability by total", 19, CREAM, style="bold")
    draw_histogram(draw, report["ties"], (570, 433, 1137, 526), example_total=example["tie_total"], ticks=False)
    draw.line((63, 577, 1137, 577), fill=GRID, width=2)
    label(draw, (63, 592), "Simulated coup · point values shown", 15, MUTED)
    label(draw, (1137, 592), f"{report['configuration']['decks']}-deck shoe", 15, MUTED, anchor="rt")
    frame.save(output, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "results" / "benchmark.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "media")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = load_report(args.report)
    draw_probability_chart(report, args.out / "tie-probabilities.png")
    draw_removal_chart(report, args.out / "removal-effects.png")
    render_animation(report, args.out / "baccarat-tie-lab.gif")
    render_social(report, args.out / "social-preview.png")


if __name__ == "__main__":
    main()
