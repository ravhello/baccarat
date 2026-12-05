# Baccarat Tie Lab

A reproducible probability study of **Punto Banco baccarat**. The project computes the exact probability of each of the ten **UR Way Égalité** ties, compares the results with seeded Monte Carlo experiments, and measures how those probabilities change when one known card is removed from the shoe.

![Baccarat Tie Lab replay. A six-card coup ties at seven, followed by the exact tie distribution.](docs/media/baccarat-tie-lab.gif)

## Reproduce the benchmark

Python 3.11 or newer. The simulator and tests use only the standard library.

```bash
python -m baccarat_lab --hands 250000 --seeds 1729 1730 1731 --json docs/results/benchmark.json
python -m unittest discover -s tests -v
```

The benchmark simulates 250,000 independent coups per seed, a total of 750,000. For a smaller run, pass `--hands 10000 --seeds 1729`. The original entry point `python baccarat_simulation_modular.py` opens the same CLI. Run either command with `--help` for the available settings.

## What the numbers say

A fresh eight-deck shoe yields an exact **9.515597%** chance of any tie. The total **7** is the most common individual tie at **2.035003% per coup**. With the reference net payouts, the expected net return for each fixed-total side wager is negative at the start of a fresh shoe.

![Exact probabilities for each tie total, compared with simulated rates and pointwise Wilson intervals.](docs/media/tie-probabilities.png)

The plotted intervals are pointwise 95% Wilson intervals for the simulated probabilities. The exact rate for total 4 falls just outside its interval in this run. Individual intervals do not provide simultaneous coverage across all ten totals.

![Heatmap of the change in each tie probability after removing one known card, in basis points.](docs/media/removal-effects.png)

The heatmap changes one card count at a time. A basis point here is 0.01 percentage points of absolute probability. Positive cells mean the tie appears more often under that specific condition. A starting shoe has 16 zero-value cards per deck (10, J, Q, K) and four cards of each other point value.

[Download the benchmark, per-seed counts and sensitivity matrix](docs/results/benchmark.json)

## How the calculation works

| Component | Method |
| --- | --- |
| [Drawing rules](baccarat_lab/rules.py) | Deal P–B–P–B, stop on a natural, and apply the Banker third-card table after the Player's decision. |
| [Exact engine](baccarat_lab/analysis.py) | Enumerate ordered point-value sequences and weight each draw by the remaining physical cards of that value. Extend terminal four- and five-card deals to a common six-draw denominator using their unused continuations. |
| [Monte Carlo](baccarat_lab/analysis.py) | Sample six physical-card positions without replacement for each independent coup. Resolve the coup from the first four, five or six draws as called for by the rules. |
| [Tests](tests/test_baccarat.py) | Validate the drawing table, natural outcomes, probability mass, deterministic seeds, a toy-shoe brute-force check, and published eight-deck counts. |

The payouts are net odds to one. For probability `p` and net payout `a`, the theoretical net return per unit staked is `p × (a + 1) − 1`. The model covers independent fresh-shoe coups and exact single-card sensitivity. Table-specific side-wager eligibility, initial burns, multi-coup cut procedures and bankroll decisions are outside this model.

The [Massachusetts Gaming Commission rules](https://massgaming.com/wp-content/uploads/RULES-Baccarat-4-11-2024.pdf#page=6) document the drawing procedure. Reference payouts follow the [Hippodrome Baccarat rules](https://www.hippodromecasino.com/hippodrome-casino/baccarat/) and [Les Ambassadeurs rules](https://www.lesambassadeurs.com/wp-content/uploads/2019/10/Baccarat.pdf#page=2). Exact eight-deck tie counts are checked against [Michael Shackleford's computation](https://wizardofodds.com/games/baccarat/side-bets/egalite/). Published payout schedules can differ across variants.

## Regenerate the visuals

The media dependencies below use the tested Python 3.12 toolchain.

```bash
python -m pip install -r requirements-media.txt
python tools/render_visuals.py --report docs/results/benchmark.json --out docs/media
```

The replay uses the same deterministic six-draw example stored in the benchmark JSON.

## Project history

The [original revision](https://github.com/ravhello/baccarat/tree/53643af87c9c76d3630dcf117603c344fbb738bc) contains the original team and bankroll experiment, spreadsheet, optimizer and paper. This edition replaces that experimental pipeline with independently reproducible probability measurements and validated rules. The original optimizer and legacy bankroll results are retained in Git history.

[MIT license](LICENSE)