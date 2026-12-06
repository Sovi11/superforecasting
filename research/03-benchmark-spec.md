# AlphaBench: ranking forecasters by what they add, not by what they score

Status: draft spec + a first result computed on real public data.
Companion to [02-proposal.md](02-proposal.md) (Alpha-RL trains for this; AlphaBench measures it).

## The gap

Every public forecasting leaderboard ranks by an absolute proper score:

| Benchmark | Ranks by |
|---|---|
| ForecastBench | difficulty-adjusted Brier → Brier Index |
| Metaculus FutureEval / AIB | peer/spot peer score vs the field |
| Prophet Arena | Brier, ECE, simulated return |
| Prediction Arena | trading P&L |

None of them answer the question an actual buyer of forecasts has: *if I already have a panel, which forecaster should I add?* That is not the same question, because a forecaster's value to an aggregate depends on being right **where the panel is wrong**, and the ensemble literature keeps finding the two ranks come apart:

- *Diversity is the Strength of the AI Crowd* (2606.29661): the least replaceable member was the 3rd-best solo model.
- *Wisdom of LLM Crowds* (2607.18269): learned aggregators upweight models with independent errors, not the most accurate ones.
- *Beyond forecast leaderboards* (2412.08916): in epidemic hubs, "the best individual model is not necessarily the most important to the ensemble." Proposes leave-one-out importance as an **evaluation** idea — for epidemic models, not for LLMs, and not as a benchmark.

So the observation exists in pieces. Nobody runs a leaderboard on it.

## First result (real data, not a mock-up)

`analysis/contribution_poc.py` computes it on ForecastBench's published **individual superforecaster forecasts** (2024-07-21 round, CC BY-SA 4.0) joined to the official resolution set: 4,797 forecasts, 578 resolved binary questions, 40 forecasters, ~15 per question.

For each forecaster i: solo Brier on the questions they answered, and

```
contribution_i = mean over i's questions of [ Brier(aggregate without i) − Brier(aggregate with i) ]
```

positive meaning the crowd gets better when i is included. `analysis/robustness.py` re-runs it two ways (raw, and standardised within each question to strip out question difficulty) under two aggregators, with a 2,000-sample bootstrap over questions.

| Aggregator | Spec | Spearman(accuracy rank, contribution rank) | 95% CI | Members who make the crowd **worse** |
|---|---|---|---|---|
| Median | raw | +0.20 | [−0.00, +0.41] | 20 / 39 |
| Median | within-question | +0.40 | [+0.15, +0.55] | 21 / 39 |
| Log-odds mean | raw | +0.40 | [+0.19, +0.57] | 16 / 39 |
| Log-odds mean | within-question | +0.37 | [+0.23, +0.54] | 23 / 39 |

Two findings are stable across all four specifications:

1. **Accuracy rank and contribution rank are only modestly related** (ρ ≈ 0.2–0.4). P(ρ < 0.5) ranges 0.88–0.998. Solo skill explains a minority of crowd value.
2. **Roughly half of a superforecaster panel is net-negative** — 16 to 23 of 39 members make the aggregate worse by being in it.

One finding is *not* stable and should not be quoted: the solo rank of the single most valuable member swings between #4 and #22 depending on aggregator and spec. The *distribution* separates; the argmax is noise at this sample size.

Also worth noting: error correlation with the rest of the panel runs 0.85–0.99 for every member. Even human superforecasters are highly redundant with each other. That is the headroom.

Caveats: one round of data, one panel, forecasters answer different subsets (which the within-question spec controls for), and contributions are small in absolute terms (1e-3 to 1e-2 Brier). This is a proof that the metric is computable and the ranks diverge — not yet a published finding.

## What AlphaBench would be

A leaderboard where a submission is scored by its marginal value to a **published reference panel**, not by its solo score.

**Reported per entrant**

| Metric | Definition | Answers |
|---|---|---|
| Solo Brier | standard | How good is it alone? |
| LOO contribution | ΔBrier of the reference aggregate with vs without it | What does it add? |
| Shapley contribution | average marginal contribution over panel subsets (sampled) | What does it add, order-independently? |
| Alpha | log-score P&L against the panel aggregate as an LMSR price | What would it win betting against the panel? |
| Redundancy | corr(its signed error, panel's signed error) | Is it just another copy? |
| Replacement cost | drop in aggregate score if replaced by its nearest substitute | Is it irreplaceable or fungible? |

**Design decisions that matter**

- *Reference panel must be frozen and published* (e.g. 5 named frontier models at pinned versions, forecasts released after resolution). Contribution is meaningless without saying "contribution to what" — a model that is valuable to a weak panel is redundant in a strong one.
- *Aggregator is part of the spec.* Median and log-odds mean give different answers, as the table above shows. Publish both; make the primary one a pre-registered choice.
- *Panel forecasts stay hidden until resolution.* Otherwise the metric is trivially gamed by copying the panel and nudging. (Note: gaming by pure contrarianism is already self-defeating — the score is proper, so wrong disagreement is punished harder than agreement.)
- *Missingness.* Entrants must answer the full question set, or be scored only on a declared subset with the panel restricted to the same subset.
- *Report contribution per question class* (market vs dataset, domain, horizon). The interesting claim is not "model X adds 0.003" but "model X is the only one that adds anything on sports and near-resolution updates."

**Data it could run on, in order of cost**

1. **Free, today:** ForecastBench individual human forecasts (what the PoC uses). Establishes the metric and the human baseline.
2. **Cheap:** Metaculus AIB/FutureEval bot forecasts are per-question and public on the site; the API needs a free account token. ~50 bots × 300–500 questions per season is a ready-made panel.
3. **Full control:** run your own reference panel of 5–8 frontier models over a question set. At published API forecasting rates ($0.15–$2/question) a 500-question round costs a few hundred dollars and makes you the owner of the reference data.

Start at 1, publish the human result, then do 3 for the model leaderboard.

## Why this seems worth doing

- It is the leaderboard that matches how forecasts are actually consumed (aggregated), and it is the only one whose ranking you cannot infer from existing leaderboards.
- It creates a reason to build *complementary* models rather than one more model that agrees with the consensus — which is exactly the training objective in [02-proposal.md](02-proposal.md). Benchmark and training method are the same idea from two ends.
- It is cheap. The v1 result already exists (above) and cost nothing but public data.
- The first result is easy to state and easy to check: **about half of a superforecaster panel makes the panel worse.**

## Risks

- **Noise.** Contributions are small differences of small numbers. Every claim needs bootstrap CIs — see the unstable argmax above. Large question sets are mandatory.
- **Panel dependence** makes cross-season comparison hard. Version the panel like a dataset release.
- **It may be a research result, not a product.** A one-off paper showing rank divergence is publishable; a standing leaderboard needs entrants. Mitigation: run it as an overlay on an existing benchmark's data rather than asking anyone to submit anything new.
- **Prior art risk is real but bounded.** Shapley/LOO ensemble importance is established in epidemic forecasting and the peer score is standard at Metaculus; the unclaimed combination is *LLM forecasters + published reference panel + contribution as the ranking*.

## Appendix: the other benchmark (PreRegBench)

Carried over from 02-proposal.md Extension C, still unbuilt by anyone as far as I can find. A rolling, leak-proof benchmark of **pre-registered experiment outcomes**: OSF registrations, the AEA RCT registry, ClinicalTrials.gov (CT Open covers this slice already), plus corporate experiment archives. Forecast primary-outcome direction and effect size before results exist; resolve on publication.

Design lessons already in the literature: score effect size rather than "pick the winner"; allow abstention (the CRO study got κ from 0.14 to 0.31 by abstaining on half); use chance-corrected metrics because a pick-the-variant baseline already scores 75–85%; recalibrate per model version (Spotify). This is the benchmark that would settle your "predicting A/B tests is a metric that doesn't exist" tweet — but it is a much bigger build than AlphaBench, because you have to wait for the world to resolve.

Sequencing: AlphaBench is a weekend of compute on data that already exists. PreRegBench is a year of patience. Do the first one first.
