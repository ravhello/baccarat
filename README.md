# Baccarat Tie Lab

A reproducible study of **card counting on UR Way Égalité**, the Punto Banco side wager on a specific tied score. Can the historical count-trigger policy turn a negative flat-betting return into a positive long-run return?

**Under the tested rules, yes.** Across 100,000 independently shuffled eight-deck shoes, the policy returned **+5.99% per unit staked** including the accompanying Banker wager. The 95% shoe-level interval is **+5.50% to +6.49%**. Betting the same eight ties on every coup returned **−10.83%** on the same simulated shoes.

![Card counting replay showing a real threshold crossing, exact break-even probabilities, and the positive modeled return after the Banker wager.](docs/media/baccarat-tie-lab.gif)

## How the count can create an edge

Cards are drawn without replacement. As cards are exposed, the remaining composition changes and so does the chance of any particular tie. The policy tracks the eight totals enabled in the original default configuration (7, 6, 0, 8, 9, 5, 4 and 2). Before the next coup, it divides the running total of observed tags by decks remaining and checks the corresponding threshold. [Archived implementation](https://github.com/ravhello/baccarat/blob/53643af87c9c76d3630dcf117603c344fbb738bc/baccarat_simulation_modular.py) · [Eliot Jacobson's original counting analysis](https://www.888casino.com/blog/side-bets/card-counting-the-ur-way-egalite-baccarat-side-bet/)

Take **Tie 7**. The net payout is 45 to 1, so a hit rate above **1 ÷ 46 = 2.1739%** gives positive expected return on that side wager. In the first triggering state of the first qualifying example shoe, the true count rises above +4 before the next deal. Exact enumeration shows how the expected return changes.

| Tie 7 state | Chance of a 7–7 tie | Expected net return on the side wager |
| --- | ---: | ---: |
| Fresh eight-deck shoe | 2.0350% | −6.39% |
| Example shoe 1, first signal (+4.22) | 2.2195% | +2.10% |
| Example shoe 2, first signal (+4.33) | 2.1685% | −0.25% |

Both examples were selected by the trigger alone, before the next outcome. Across the main backtest, there were **1,533,674 Tie 7 signals**, with a **2.3658%** hit rate. The count is a proxy for the composition, so qualifying shoes can differ on either side of break-even.

## Backtest with the main wager included

The backtest shuffles eight decks per shoe, samples the cut once per shoe (mean **52 cards**, standard deviation **3**), and stops before the next coup when the cut is reached. The main run follows the archive's no-burn convention. Only completed coups contribute to the count for the next wager. Stakes are fixed at one unit for each signaled side and one Banker unit per coup with any signal. Banker wins pay 0.95 units net and ties push. The reported return divides the sum of net units by the sum of all units staked. [Rules and reference payouts](https://www.hippodromecasino.com/hippodrome-casino/baccarat/) · [Side-wager eligibility rules](https://www.metropolitancasinos.com/assets/images/Metropolitan%20Casinos/2024/10/Files/double-chance-baccarat-rog-english.pdf#page=1)

| Policy on the same 100,000 shoes | Net return | 95% shoe-level interval |
| --- | ---: | ---: |
| Flat stake on each of the same eight ties | −10.83% | −11.07% to −10.59% |
| Historical count signals, side stakes only | +10.07% | +9.29% to +10.85% |
| **Historical count signals + one Banker unit per triggered coup** | **+5.99%** | **+5.50% to +6.49%** |
| Same signal policy with 40% expected Banker exposure on untriggered coups | +5.24% | +4.79% to +5.68% |
| Signal policy with ten Banker units per triggered coup | +0.58% | +0.44% to +0.72% |

![Exact probabilities around break-even and the simulated net returns with shoe-level uncertainty.](docs/media/counting-study.png)

The **1-unit Banker policy** also returned **+6.84%** (95% interval **+6.13% to +7.54%**) on 50,000 shoes with a different seed. A separate 40,000-shoe variant that includes a visible opening burn returned **+6.13%** (**+5.35% to +6.92%**). In the replication, increasing the main stake to 20 units made the interval span zero. [Primary study](docs/results/counting-study.json) · [Independent replication](docs/results/counting-replication.json) · [Visible-burn sensitivity](docs/results/counting-visible-burn.json) · [Published burn procedure](https://massgaming.com/wp-content/uploads/RULES-Baccarat-4-11-2024.pdf#page=3)

### What the long-run result means

In this fixed-stake model with independent shoes, cumulative net return per unit staked converges to the ratio of expected net units per shoe to expected staked units per shoe. The above-zero intervals provide statistical evidence that this modeled policy has a positive expected return. Intervals use one observation per shoe and the ratio residual `netᵢ − estimated ROI × stakeᵢ`, so correlated coups inside a shoe are kept together.

The conclusion applies to the reported stakes, payouts, cut and visibility rules. Actual table limits, count accuracy and finite bankrolls can change the outcome. The archived experiment used team allocations, randomized wager sizes and bankroll redistribution. The fixed-stake results quantify the count-trigger policy under the stated assumptions.

## Reproduce the study

Python 3.11 or newer. The simulator and tests use the standard library.

```bash
python -m baccarat_lab counting --shoes 100000 --seed 20261206 --json docs/results/counting-study.json
python -m baccarat_lab counting --shoes 50000 --seed 661417 --base-ratios 0 1 2 5 10 20 --json docs/results/counting-replication.json
python -m baccarat_lab counting --shoes 40000 --seed 418404 --visible-burn --json docs/results/counting-visible-burn.json
python -m unittest discover -s tests -v
```

For a quick run, pass `--shoes 1000`. Use `counting --help` for cut parameters, the burn variant and stake ratios. The original `python baccarat_simulation_modular.py` entry point also supports the same subcommand.

## Fresh-shoe reference

The exact engine enumerates ordered deals, weighting each draw by the remaining cards of that value. It uses a common six-draw denominator to combine four-, five- and six-card coups. The opening-shoe probability of any tie is **9.515597%**. All fixed-total wagers have negative expected net return at that starting point. [Exact count reference](https://wizardofodds.com/games/baccarat/side-bets/egalite/)

![Exact tie probabilities and simulated estimates with pointwise Wilson intervals.](docs/media/tie-probabilities.png)

![Change in tie probability after removing a known card, in basis points.](docs/media/removal-effects.png)

```bash
python -m baccarat_lab --hands 250000 --seeds 1729 1730 1731 --json docs/results/benchmark.json
```

## Generate the visuals

Use the media dependencies with Python 3.12. The animation and cover read the primary counting study. The baseline graphs read the fresh-shoe benchmark.

```bash
python -m pip install -r requirements-media.txt
python tools/render_visuals.py --report docs/results/benchmark.json --out docs/media
python tools/render_counting_visuals.py --report docs/results/counting-study.json --out docs/media
```

[Original team experiment and optimizer](https://github.com/ravhello/baccarat/tree/53643af87c9c76d3630dcf117603c344fbb738bc) · [MIT license](LICENSE)