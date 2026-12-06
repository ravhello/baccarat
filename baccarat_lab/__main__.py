"""Command-line entry points for the fresh-shoe benchmark and counting backtest."""

import argparse
import json
from pathlib import Path
import sys

from .analysis import build_report


def write_json(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


def counting_main(args: list[str]) -> int:
    from .conditional import conditional_examples
    from .counting import backtest

    parser = argparse.ArgumentParser(
        prog="python -m baccarat_lab counting",
        description="Backtest the historical count tags and thresholds on independently shuffled shoes.",
    )
    parser.add_argument("--shoes", type=int, default=20_000, help="Number of independent shoes")
    parser.add_argument("--seed", type=int, default=20261206, help="Seed for the shoe stream")
    parser.add_argument("--cut-mean", type=int, default=52, help="Mean cards behind the cut")
    parser.add_argument("--cut-sd", type=float, default=3, help="Standard deviation of the cut position")
    parser.add_argument("--visible-burn", action="store_true", help="Count the exposed indicator and burn cards")
    parser.add_argument("--base-ratios", nargs="+", type=float, default=[0, 1, 2, 5, 10],
                        help="Banker stake per triggered coup, in units of one side wager")
    parser.add_argument("--json", type=Path, help="Write the simulation and exact examples to JSON")
    options = parser.parse_args(args)
    try:
        report = backtest(
            options.shoes, options.seed, tuple(options.base_ratios),
            cut_mean=options.cut_mean, cut_sd=options.cut_sd, visible_burn=options.visible_burn,
        )
        report["exact_examples"] = conditional_examples()
        if options.json:
            write_json(options.json, report)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    counts = report["counts"]
    shoe_label = "shoe" if options.shoes == 1 else "shoes"
    print(f"{options.shoes:,} independent {shoe_label} | {counts['coups']:,} coups | "
          f"{counts['triggered_coups']:,} coups with a signal")
    print("Main stake   Net return     95% shoe-level interval")
    for row in report["sensitivity"]:
        if row["roi"] is None:
            print(f"{row['base_ratio']:>10g}   No exposure")
        elif row["lower_95"] is None:
            print(f"{row['base_ratio']:>10g}   {row['roi']:>+9.3%}      Need at least two shoes")
        else:
            print(f"{row['base_ratio']:>10g}   {row['roi']:>+9.3%}"
                  f"      [{row['lower_95']:+.3%}, {row['upper_95']:+.3%}]")
    if options.json:
        print(f"Wrote {options.json}")
    return 0


def main(args: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if args is None else args)
    if args and args[0] == "counting":
        return counting_main(args[1:])

    parser = argparse.ArgumentParser(
        description="Run the fresh-shoe tie benchmark.",
        epilog="Use 'python -m baccarat_lab counting --help' for the counting backtest.",
    )
    parser.add_argument("--decks", type=int, default=8, help="Standard decks per fresh shoe (default: 8)")
    parser.add_argument("--hands", type=int, default=100_000, help="Simulated coups per seed (default: 100000)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1729, 1730, 1731], help="Independent random seeds")
    parser.add_argument("--json", type=Path, help="Write exact, simulated, and sensitivity results to a JSON file")
    options = parser.parse_args(args)
    try:
        report = build_report(options.decks, options.hands, tuple(options.seeds))
        if options.json:
            write_json(options.json, report)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    configuration = report["configuration"]
    print(f"{configuration['decks']}-deck Punto Banco | {options.hands * len(options.seeds):,} simulated coups")
    print(f"Exact probability of any tie: {report['outcomes']['tie']:.6%}")
    print("Total  Net payout      Exact  Monte Carlo           95% interval  Exact net return")
    for row in report["ties"]:
        print(f"{row['total']:>5}  {row['net_payout']:>7}:1  {row['exact_probability']:>9.4%}"
              f"  {row['simulated_probability']:>11.4%}  [{row['lower_95']:>7.4%}; {row['upper_95']:>7.4%}]"
              f"  {row['net_return']:>15.2%}")
    if options.json:
        print(f"Wrote {options.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())