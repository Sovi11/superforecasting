# superforecasting

Notes and a small experiment on one question I got stuck on:

> **Is the best forecaster in a group also the most useful one to have in the group?**

It sounds like it should be. If you're averaging a bunch of forecasts together, surely you want
the most accurate people in the room. But an average only improves when someone is right *where
the others are wrong*. A forecaster who is very accurate but always agrees with everyone else
adds almost nothing. So "how good are you alone" and "how much better do you make the crowd"
are two different questions, and every forecasting leaderboard I could find only asks the first.

This matters more now that there are lots of AI models giving forecasts. If they all make the
same mistakes, adding more of them doesn't get you closer to the truth.

## What I found

I took ForecastBench's public data, which includes individual forecasts from 40
superforecasters (4,797 forecasts on 578 questions that have since resolved). For each person I
measured two things:

- **accuracy** — their own Brier score
- **contribution** — how much worse the group's combined forecast gets if you remove them

Then I compared the two rankings.

- **They barely line up.** The rank correlation is about 0.2–0.4, depending on how you combine
  the forecasts. Being one of the most accurate people doesn't mean you're one of the most
  useful.
- **About half the group makes the group worse.** Between 16 and 23 of the 39 superforecasters
  (depending on the method) have a negative contribution: the combined forecast is more accurate
  without them.
- **Everyone is very similar.** Each person's errors correlate 0.85–0.99 with the rest of the
  group. Even superforecasters mostly make the same mistakes as each other.

Caveats, honestly: this is one round of questions and one group of people, the effects are small
in absolute terms, and people answered different subsets of questions (I control for that in
`robustness.py`). What holds up across every version of the analysis is that the two rankings
diverge. Which specific person comes out "most useful" does *not* hold up; that changes depending
on the method, so don't read anything into it.

## Run it yourself

No dependencies beyond Python 3. The first run downloads the data (~7 MB).

```bash
python3 analysis/contribution_poc.py   # accuracy vs. contribution for each forecaster
python3 analysis/robustness.py         # same thing with per-question controls + bootstrap
```

## What's in here

- [`research/01-state-of-the-field.md`](research/01-state-of-the-field.md) — my notes on where AI
  forecasting is as of late 2026: the benchmarks, how close models are to human
  superforecasters, what seems to work, and the ways evaluations go wrong. About 45 sources.
- [`research/02-proposal.md`](research/02-proposal.md) — an idea I'd like to test: train a
  forecasting model to be rewarded for improving the group's forecast, rather than for its own
  accuracy, and see whether it learns to catch the mistakes everyone else makes.
- [`research/03-benchmark-spec.md`](research/03-benchmark-spec.md) — how you'd turn the
  measurement above into a proper benchmark for AI forecasters, plus the full results tables.
- [`analysis/`](analysis/) — the code.

None of the proposals have been run yet. The analysis on human forecasters has.

## Next

The obvious next step is doing the same thing with a group of AI models instead of people. If
models turn out to be even more alike than superforecasters are, that's a fairly direct argument
for training them differently.

## Data and credit

All data comes from [ForecastBench](https://www.forecastbench.org/) by the Forecasting Research
Institute, released under CC BY-SA 4.0 at
[forecastingresearch/forecastbench-datasets](https://github.com/forecastingresearch/forecastbench-datasets).
The data isn't copied into this repo; the scripts download it.

```bibtex
@inproceedings{karger2025forecastbench,
  title={ForecastBench: A Dynamic Benchmark of AI Forecasting Capabilities},
  author={Karger, Ezra and Bastani, Houtan and Yueh-Han, Chen and Jacobs, Zachary
          and Halawi, Danny and Zhang, Fred and Tetlock, Philip E.},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025}
}
```
