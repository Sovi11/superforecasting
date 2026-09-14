# Superforecasting

Research notes and a first experiment on AI forecasting: where the field actually is, whether
"superforecaster LLMs" are underpriced, and one idea worth building.

## The thesis

As more models produce more opinions, converging on truth matters more than any single model's
answer. Every forecaster today is trained and ranked by an **absolute** score (Brier, log). But
forecasts are consumed as **aggregates**, and value in an aggregate comes from being right where
the others are wrong. Those two things are not the same, and the gap between them is unclaimed.

## Contents

| File | What it is |
|---|---|
| [research/01-state-of-the-field.md](research/01-state-of-the-field.md) | Literature map: benchmarks, results timeline, who is building, what works, evaluation pitfalls, experiment-prediction literature, market pricing. ~45 linked sources. |
| [research/02-proposal.md](research/02-proposal.md) | **Alpha-RL** — RL-train a forecaster whose reward is its marginal contribution to a frozen panel's aggregate score, not its own Brier. MVP is a two-arm ablation, ~4 weeks, <$3k. |
| [research/03-benchmark-spec.md](research/03-benchmark-spec.md) | **AlphaBench** — the matching leaderboard: rank forecasters by what they add to a published reference panel. Includes the first result below. |
| [analysis/contribution_poc.py](analysis/contribution_poc.py) | Computes solo accuracy vs. crowd contribution on real data. |
| [analysis/robustness.py](analysis/robustness.py) | Within-question controls + bootstrap CIs for the same. |

## First result

On ForecastBench's published individual superforecaster forecasts (4,797 forecasts, 578 resolved
binary questions, 40 forecasters):

- **Accuracy rank and contribution rank are only modestly related.** Spearman ρ ≈ 0.2–0.4 across
  four specifications; bootstrap P(ρ < 0.5) = 0.88–0.998.
- **Roughly half of a superforecaster panel makes the panel worse** — 16 to 23 of 39 members have
  negative marginal contribution.
- Every member's errors correlate 0.85–0.99 with the rest of the panel. Even human
  superforecasters are highly redundant.

Reproduce:

```bash
python3 analysis/contribution_poc.py     # downloads the public data on first run
python3 analysis/robustness.py           # within-question control + bootstrap
```

Caveats are in [the spec](research/03-benchmark-spec.md#first-result-real-data-not-a-mock-up):
one round, one panel, small absolute effects. The stable claim is that the ranks diverge, not any
particular forecaster's position.

## Data

ForecastBench datasets, CC BY-SA 4.0 —
[forecastingresearch/forecastbench-datasets](https://github.com/forecastingresearch/forecastbench-datasets).

```bibtex
@inproceedings{karger2025forecastbench,
  title={ForecastBench: A Dynamic Benchmark of AI Forecasting Capabilities},
  author={Karger, Ezra and Bastani, Houtan and Yueh-Han, Chen and Jacobs, Zachary
          and Halawi, Danny and Zhang, Fred and Tetlock, Philip E.},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025}
}
```
