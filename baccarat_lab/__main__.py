"""Run a reproducible baccarat tie experiment."""

import argparse
import json
from pathlib import Path

from .analysis import build_report


def main(args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decks", type=int, default=8, help="Standard decks per fresh shoe (default: 8)")
    parser.add_argument("--hands", type=int, default=100_000, help="Simulated coups per seed (default: 100000)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1729, 1730, 1731], help="Independent random seeds")
    parser.add_argument("--json", type=Path, help="Write exact, simulated, and sensitivity results to a JSON file")
    options = parser.parse_args(args)
    try:
        report = build_report(options.decks, options.hands, tuple(options.seeds))
        if options.json:
            options.json.parent.mkdir(parents=True, exist_ok=True)
            with options.json.open("w", encoding="utf-8", newline="\n") as output:
                json.dump(report, output, indent=2)
                output.write("\n")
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