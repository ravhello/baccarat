#!/usr/bin/env python3
"""Render the counting study from measured probabilities and holdout results."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from render_visuals import AQUA, COPPER, CREAM, DARK, GRID, INK, MUTED, PANEL, TEAL, draw_card, font, label, matte


ROOT = Path(__file__).resolve().parents[1]
SIZE = (960, 540)
FRAME_MS = 60


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    def __post_init__(self):
        if not (math.isfinite(self.low) and math.isfinite(self.estimate) and math.isfinite(self.high)
                and self.low <= self.estimate <= self.high):
            raise ValueError(f"Invalid measured interval {self!r}")


@dataclass(frozen=True)
class Stratum:
    name: str
    figures: Interval


@dataclass(frozen=True)
class Wager:
    name: str
    figures: Interval
    detail: str


@dataclass(frozen=True)
class Study:
    tie_total: int
    break_even: float
    payout: float
    weight_name: str
    weights: tuple[float, ...]
    removal_order: tuple[int, ...]
    starting_count: float
    starting_inventory: int
    strata: tuple[Stratum, ...]
    wagers: tuple[Wager, ...]
    test_shoes: int
    rate_caption: str
    roi_caption: str
    signal_caption: str


def load_study(report_path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    example = report["exact_examples"]
    weights = tuple(example["tags"])
    first, second = example["states"][:2]
    history = first["previous_coup"]
    points = tuple(history["point_values"])
    starting = history["running_count_before"]
    ending = starting + sum(weights[value] for value in points)
    cards_before = history["remaining_before"]
    cards_after = cards_before - len(points)
    if (ending != first["running_count"] or ending != history["running_count_after"]
            or cards_after != first["remaining_cards"]
            or not math.isclose(ending * 52 / cards_after, first["true_count"])):
        raise ValueError("The preceding coup does not reconstruct the reported count.")
    threshold = example["threshold"]
    if not (starting * 52 / cards_before < threshold <= first["true_count"]):
        raise ValueError("The illustrated coup must cross the reported threshold.")

    compositions = [("Fresh shoe", example["fresh_probability"])]
    compositions.extend((f"Shoe {row['shoe']} trigger", row["probability"]) for row in (first, second))
    strata = tuple(Stratum(name, Interval(value, value, value)) for name, value in compositions)
    sensitivity = {row["base_ratio"]: row for row in report["sensitivity"]}
    controls = report["controls"]
    comparisons = (
        ("Tie + Banker", sensitivity[1], "1 per signaled tie + 1 Banker per triggered coup"),
        ("Tie signals only", sensitivity[0], "1 unit per signaled tie"),
        ("Triggered Banker", controls["triggered_banker"], "1 Banker unit per triggered coup"),
        ("Flat tie control", controls["flat_active_ties"], "Same tie totals on every coup"),
    )
    wagers = tuple(
        Wager(name, Interval(result["roi"], result["lower_95"], result["upper_95"]), detail)
        for name, result, detail in comparisons
    )
    cutoff = example["break_even_probability"]
    qualifying = sum(row["probability"] > cutoff for row in (first, second))
    return Study(
        tie_total=example["total"], break_even=cutoff, payout=example["net_payout"],
        weight_name="Running count", weights=weights, removal_order=points,
        starting_count=starting, starting_inventory=cards_before, strata=strata, wagers=wagers,
        test_shoes=report["configuration"]["shoes"],
        rate_caption=f"Both examples trigger. {qualifying} of 2 clear break-even.",
        roi_caption="The combined strategy stakes one unit per signaled tie and one Banker unit per triggered coup.",
        signal_caption=(f"True count moves from {sign(starting * 52 / cards_before)} "
                        f"to {sign(first['true_count'])}, crossing the {sign(threshold)} trigger."),
    )


def panel(draw, bounds, *, fill=DARK, edge=GRID, radius=14):
    draw.rounded_rectangle(bounds, radius=radius, fill=fill, outline=edge, width=1)


def wraps(draw, text, bounds, size, color=MUTED, *, style="sans", spacing=5):
    x, y, width = bounds
    current = ""
    ft = font(size, style)
    for word in text.split():
        trial = f"{current} {word}".strip()
        if current and draw.textlength(trial, font=ft) > width:
            label(draw, (x, y), current, size, color, style=style)
            y += size + spacing
            current = word
        else:
            current = trial
    if current:
        label(draw, (x, y), current, size, color, style=style)
    return y + size + spacing


def header(draw, page, heading, subtitle):
    label(draw, (47, 33), "BACCARAT TIE LAB", 13, TEAL, style="bold")
    label(draw, (912, 33), page, 13, MUTED, style="bold", anchor="rt")
    label(draw, (47, 64), heading, 36, CREAM, style="serif")
    label(draw, (47, 110), subtitle, 14)
    draw.line((47, 141, 912, 141), fill=GRID)


def footer(draw, detail):
    draw.line((47, 490, 912, 490), fill=GRID)
    label(draw, (47, 505), detail, 12, MUTED)
    label(draw, (912, 505), "SIMULATED SHOES", 12, TEAL, style="bold", anchor="rt")


def progressive_path(values, left, top, right, bottom):
    low, high = min(values), max(values)
    spread = high - low
    slack = spread * .20 if spread else .1
    low, high = low - slack, high + slack
    points = [
        (left + i * (right - left) / max(1, len(values) - 1), bottom - (v - low) * (bottom - top) / (high - low))
        for i, v in enumerate(values)
    ]
    baseline = bottom - (0 - low) * (bottom - top) / (high - low)
    return points, baseline


def sign(value):
    return f"{value:+.2f}" if abs(value) >= .0005 else "0.00"


def count_values(study):
    values = [study.starting_count]
    for card in study.removal_order:
        values.append(values[-1] + study.weights[card])
    return values


def signal_frame(study, reads, travel):
    frame, draw = matte(SIZE)
    header(draw, "01  /  COUNT SIGNAL", "One card changes the count",
           f"Tie target {study.tie_total} · cards from the preceding coup update the count")
    counts = count_values(study)
    panel(draw, (47, 160, 283, 403))
    label(draw, (65, 182), "CARD REMOVED", 14, MUTED, style="bold")
    if reads:
        value = study.removal_order[reads - 1]
        draw_card(draw, 115 + (1 - travel) * 11, 211, value, w=98, h=120, fresh=True)
        label(draw, (165, 354), f"Weight {sign(study.weights[value])}", 19, TEAL, style="bold", anchor="mt")
    else:
        draw.rounded_rectangle((115, 211, 213, 331), radius=13, outline=GRID, width=2)
        label(draw, (164, 272), "—", 40, MUTED, style="serif", anchor="mm")
        label(draw, (165, 354), "Previous count", 19, MUTED, anchor="mt")

    panel(draw, (299, 160, 912, 403))
    label(draw, (322, 184), study.weight_name.upper(), 14, MUTED, style="bold")
    label(draw, (888, 182), sign(counts[reads]), 29, TEAL, style="serif", anchor="rt")
    cards_left = study.starting_inventory - reads
    true_count = 52 * counts[reads] / cards_left
    label(draw, (322, 207), f"{cards_left} cards left  ·  true count {sign(true_count)}", 14, MUTED)
    points, baseline = progressive_path(counts, 326, 239, 884, 361)
    for y in (246, 281, 316, 351):
        draw.line((326, y, 886, y), fill=GRID)
    if 239 <= baseline <= 361:
        draw.line((326, baseline, 886, baseline), fill=MUTED)
    if reads:
        draw.line(points[:reads + 1], fill=TEAL, width=4, joint="curve")
    for pos, (x, y) in enumerate(points):
        on = pos <= reads
        shade = TEAL if pos == reads else AQUA if on else GRID
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=shade)
        if pos:
            label(draw, (x, 374), str(study.removal_order[pos - 1]), 13, CREAM if on else MUTED, anchor="mt")
    signal_summary = study.signal_caption if reads == len(study.removal_order) else "Each exposed point value adds its preset tag to the running count."
    wraps(draw, signal_summary, (48, 427, 860), 14)
    footer(draw, "True count = running count divided by decks remaining")
    return frame


def interval_colors(values, threshold=0.0):
    if values.low > threshold:
        return TEAL
    if values.high < threshold:
        return COPPER
    return CREAM


def probability_panel(draw, study, bounds, revealed):
    left, top, right, bottom = bounds
    low = min(study.break_even, *(item.figures.low for item in study.strata))
    high = max(study.break_even, *(item.figures.high for item in study.strata))
    gap = max(high - low, .001)
    low = max(0, low - gap * .22)
    high = min(1, high + gap * .22)
    scale = lambda value: bottom - (value - low) / (high - low) * (bottom - top)
    width = right - left
    dy = (high - low) / 4
    reference_y = scale(study.break_even)
    for i in range(5):
        val = low + dy * i
        y = scale(val)
        draw.line((left, y, right, y), fill=GRID)
        label(draw, (left - 8, y), f"{val:.2%}", 12, MUTED, anchor="rm")
    for x in range(round(left), round(right), 11):
        draw.line((x, reference_y, min(right, x + 6), reference_y), fill=TEAL, width=1)
    for i, item in enumerate(study.strata):
        x = left + (i + .5) * width / len(study.strata)
        vals = item.figures
        if i < revealed:
            upper_y, lower_y, est_y = scale(vals.high), scale(vals.low), scale(vals.estimate)
            color = interval_colors(vals, study.break_even)
            draw.line((x, upper_y, x, lower_y), fill=color, width=2)
            for y in (upper_y, lower_y):
                draw.line((x - 6, y, x + 6, y), fill=color, width=2)
            draw.ellipse((x - 5, est_y - 5, x + 5, est_y + 5), fill=color)
            label(draw, (x, est_y - 11), f"{vals.estimate:.4%}", 12, color, anchor="mb")
        label(draw, (x, bottom + 12), item.name, 12, CREAM, anchor="mt")
    label(draw, (right, top - 8), "Exact hit probability", 14, MUTED, anchor="rb")


def probability_frame(study, revealed):
    frame, draw = matte(SIZE)
    header(draw, "02  /  CONDITIONAL ODDS", "How far is the hit rate from break-even?",
           f"Tie on {study.tie_total} · exact probabilities with different cards left in the shoe")
    panel(draw, (47, 160, 659, 428))
    probability_panel(draw, study, (106, 202, 639, 387), revealed)
    panel(draw, (676, 160, 912, 428))
    label(draw, (696, 185), "BREAK-EVEN", 13, MUTED, style="bold")
    label(draw, (696, 211), f"{study.break_even:.3%}", 42, TEAL, style="serif")
    label(draw, (696, 271), f"Net payout {study.payout:g}:1", 16, CREAM)
    wraps(draw, study.rate_caption, (696, 305, 192), 14)
    label(draw, (48, 452), "The dots show exact probabilities for the three displayed compositions.", 14, MUTED)
    footer(draw, "Dashed line marks the hit rate implied by the payout")
    return frame


def roi_panel(draw, study, bounds, revealed):
    left, top, right, bottom = bounds
    low = min(0.0, *(item.figures.low for item in study.wagers))
    high = max(0.0, *(item.figures.high for item in study.wagers))
    gap = max(high - low, .01)
    low, high = low - gap * .14, high + gap * .14
    scale = lambda value: left + (value - low) / (high - low) * (right - left)
    zero = scale(0)
    draw.line((zero, top, zero, bottom), fill=TEAL, width=2)
    label(draw, (zero, bottom + 9), "0%", 13, MUTED, anchor="mt")

    row_size = (bottom - top) / len(study.wagers)
    for number, item in enumerate(study.wagers):
        y = top + (number + .5) * row_size
        label(draw, (left - 11, y), item.name, 13, CREAM, anchor="rm")
        vals = item.figures
        if number >= revealed:
            continue
        lo, hi, middle = (scale(value) for value in (vals.low, vals.high, vals.estimate))
        color = interval_colors(vals)
        draw.line((lo, y, hi, y), fill=color, width=3)
        for x in (lo, hi):
            draw.line((x, y - 5, x, y + 5), fill=color, width=2)
        draw.ellipse((middle - 5, y - 5, middle + 5, y + 5), fill=color)
    label(draw, (left, bottom + 9), f"{low:+.1%}", 12, MUTED, anchor="mt")
    label(draw, (right, bottom + 9), f"{high:+.1%}", 12, MUTED, anchor="mt")


def roi_frame(study, revealed):
    frame, draw = matte(SIZE)
    header(draw, "03  /  HELD-OUT SHOES", "What happened across independent shoes?",
           f"{study.test_shoes:,} held-out simulated shoes · ROI = net return per unit staked")
    panel(draw, (47, 157, 669, 431))
    roi_panel(draw, study, (187, 186, 641, 386), revealed)
    panel(draw, (684, 157, 912, 431))
    label(draw, (700, 178), "ROI AND 95% INTERVAL", 11, MUTED, style="bold")
    for index, row in enumerate(study.wagers):
        y = 205 + 51 * index
        values = row.figures
        label(draw, (700, y), row.name, 13, CREAM, style="bold")
        label(draw, (891, y), f"{values.estimate:+.2%}", 15, interval_colors(values), style="bold", anchor="rt")
        label(draw, (700, y + 23), f"{values.low:+.2%} to {values.high:+.2%}", 12, MUTED)
    wraps(draw, study.roi_caption, (48, 450, 858), 13)
    footer(draw, "Confidence intervals use whole shoes as the sampling unit")
    return frame


def render_animation(study, path):
    frames = [signal_frame(study, 0, 1)] * 12
    for read in range(1, len(study.removal_order) + 1):
        for tick in range(1, 8):
            frames.append(signal_frame(study, read, min(1.0, tick / 5)))
    frames.extend([signal_frame(study, len(study.removal_order), 1)] * 16)
    for reveal in range(1, len(study.strata) + 1):
        frames.extend([probability_frame(study, reveal)] * 5)
    frames.extend([probability_frame(study, len(study.strata))] * 38)
    for reveal in range(1, len(study.wagers) + 1):
        frames.extend([roi_frame(study, reveal)] * 8)
    frames.extend([roi_frame(study, len(study.wagers))] * 54)

    samples = (frames[0], frames[min(22, len(frames) - 1)], frames[len(frames) // 2], frames[-1])
    tile = Image.new("RGB", (480, 270 * len(samples)))
    for index, sample in enumerate(samples):
        tile.paste(sample.resize((480, 270), Image.Resampling.BOX), (0, 270 * index))
    palette = tile.quantize(colors=192, method=Image.Quantize.MEDIANCUT)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(path, save_all=True, append_images=indexed[1:], duration=FRAME_MS,
                    disposal=1, loop=0, optimize=True)
    with Image.open(path) as decoded:
        assert decoded.is_animated and decoded.size == SIZE and decoded.info["loop"] == 0
        delay = 0
        for index in range(decoded.n_frames):
            decoded.seek(index)
            decoded.load()
            delay += decoded.info["duration"]
        assert delay == len(frames) * FRAME_MS
        print(f"{path.name} · {decoded.n_frames} stored frames · {delay/1000:.2f}s · {path.stat().st_size:,} bytes")

def render_social(study, path):
    frame, draw = matte((1200, 630))
    label(draw, (60, 53), "BACCARAT TIE LAB", 17, TEAL, style="bold")
    label(draw, (1140, 53), "SIMULATED SHOE EXPERIMENT", 14, MUTED, style="bold", anchor="rt")
    draw.line((60, 87, 1140, 87), fill=GRID, width=2)
    label(draw, (60, 110), "Can a count", 53, CREAM, style="serif")
    label(draw, (60, 176), "find a tie edge?", 53, CREAM, style="serif")
    wraps(draw, "Exact composition snapshots and a holdout test across independent shoes.",
          (64, 261, 430), 23, MUTED)
    feature = study.wagers[0]
    panel(draw, (60, 357, 472, 540), fill=PANEL)
    label(draw, (81, 378), f"HELD-OUT ROI  /  {feature.name.upper()}", 16, MUTED, style="bold")
    label(draw, (81, 413), f"{feature.figures.estimate:+.2%}", 42, interval_colors(feature.figures), style="serif")
    label(draw, (81, 466), f"95% interval {feature.figures.low:+.2%} to {feature.figures.high:+.2%}",
          17, CREAM)
    label(draw, (81, 501), f"{study.test_shoes:,} simulated shoes", 15, MUTED)

    panel(draw, (500, 106, 1140, 540))
    label(draw, (530, 131), f"Tie on {study.tie_total}", 25, CREAM, style="bold")
    label(draw, (530, 167), f"{study.break_even:.3%} break-even at {study.payout:g}:1", 17, TEAL)
    probability_panel(draw, study, (565, 237, 1114, 486), len(study.strata))
    draw.line((60, 574, 1140, 574), fill=GRID, width=2)
    label(draw, (60, 593), "Independent shoes · specified payouts · fixed stakes", 14, MUTED)
    label(draw, (1140, 593), "COUNT → CONDITIONAL ODDS → ROI", 13, TEAL, style="bold", anchor="rt")
    frame.save(path, optimize=True)


def render_static(study, path):
    frame, draw = matte((1440, 900))
    label(draw, (68, 51), "BACCARAT TIE LAB  /  COUNTING STUDY", 17, TEAL, style="bold")
    label(draw, (1372, 51), f"{study.test_shoes:,} HELD-OUT SHOES", 17, MUTED, style="bold", anchor="rt")
    label(draw, (68, 83), "From shoe composition to measured return", 44, CREAM, style="serif")
    draw.line((68, 154, 1372, 154), fill=GRID, width=2)
    panel(draw, (68, 180, 698, 584))
    panel(draw, (719, 180, 1372, 584))
    label(draw, (95, 205), f"Exact hit probability · tie on {study.tie_total}", 22, CREAM, style="bold")
    label(draw, (95, 241), f"Break-even {study.break_even:.3%} at {study.payout:g}:1", 16, TEAL)
    probability_panel(draw, study, (135, 308, 675, 530), len(study.strata))
    label(draw, (744, 205), "Observed ROI and whole-shoe intervals", 22, CREAM, style="bold")
    label(draw, (744, 241), "Horizontal bars show 95% confidence intervals.", 16, MUTED)
    roi_panel(draw, study, (900, 292, 1341, 530), len(study.wagers))

    panel(draw, (68, 610, 1372, 824), fill=PANEL)
    for index, row in enumerate(study.wagers):
        x = 95 + index * 320
        if index:
            draw.line((x - 24, 637, x - 24, 757), fill=GRID)
        label(draw, (x, 641), row.name, 16, CREAM, style="bold")
        label(draw, (x, 672), f"{row.figures.estimate:+.2%}", 33, interval_colors(row.figures), style="serif")
        label(draw, (x, 716), f"95% interval {row.figures.low:+.2%} to {row.figures.high:+.2%}", 14, MUTED)
        wraps(draw, row.detail, (x, 742, 287), 13, MUTED)
    wraps(draw, study.roi_caption, (95, 787, 1210), 15)
    draw.line((68, 850, 1372, 850), fill=GRID)
    label(draw, (68, 866), "Illustrated compositions and held-out returns come from the reproducible report.", 14, MUTED)
    label(draw, (1372, 866), "PUNTO BANCO", 14, TEAL, style="bold", anchor="rt")
    frame.save(path, optimize=True)


def render(study, out):
    out.mkdir(parents=True, exist_ok=True)
    render_animation(study, out / "baccarat-tie-lab.gif")
    render_social(study, out / "social-preview.png")
    render_static(study, out / "counting-study.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "results" / "counting-study.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "media")
    args = parser.parse_args()
    render(load_study(args.report), args.out)


if __name__ == "__main__":
    main()
