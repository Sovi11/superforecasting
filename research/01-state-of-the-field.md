# AI forecasting: state of the field (as of 6 Sep 2026)

Compiled from ~45 sources (papers, benchmark posts, company write-ups). Links at the bottom.

## TL;DR

- **Parity with human superforecasters has arrived on ForecastBench, by point estimate.** As of **14 Sep 2026** the live tournament leaderboard has three Google DeepMind systems ahead of the "Superforecaster median forecast" entry, which sits at rank 4 (69.3 / 69.0 / 68.9 vs 68.8 Brier Index). The gap is not statistically significant (p = 0.72, 0.60, 0.58 for "Supers > Forecaster?"), so this is parity, not dominance. Metaculus Pro forecasters have still won every head-to-head FutureEval season.
- **Scaffolded agents now finish in the top 1% of open human tournaments.** Preseen placed 3rd of 1,283 in the Spring 2026 Metaculus Cup; AI systems held 5 of the top 10 in the Summer 2026 Cup; Mantic was 8th of 549 in Sept 2025 (first bot in a top 10).
- **No model is profitable against liquid prediction markets.** In Prediction Arena (Jan–Mar 2026) every frontier model lost money on Kalshi (−16% to −31%). Markets beat LLM ensembles by 1.6–2.6× on Brier. The AI edge is on long horizons and on questions that have no market.
- **The recipe is public:** frontier reasoning model + agentic search + 3–7 decorrelated models + Platt scaling + RL on outcomes (Brier reward) + synthetic "future-as-label" questions + cross-question reconciliation. Scaffolding is worth ~9 months of base-model progress.
- **Ensemble value comes from decorrelation, not solo skill.** Frontier models make tightly correlated errors; the "least replaceable" member of Mantic's ensemble was the 3rd-best solo model (Grok 4) purely because it disagreed differently.
- **Bottlenecks are reasoning, not retrieval:** synthesis of evidence, strategic/incentive modeling, updating near resolution, coherence across related questions, and product integration.
- **Evaluation is a minefield.** Google's date filter leaks post-cutoff pages for 71% of questions and the answer itself for 41%. Several "superhuman" claims (539, Silicon Crowd equivalence bound) do not survive scrutiny.

## 1. Benchmarks and venues

| Benchmark | Run by | Type | Notes |
|---|---|---|---|
| Metaculus AI Benchmark → FutureEval | Metaculus | Live quarterly bot tournaments + ongoing model leaderboard; Pros vs bots head-to-head | Pros won every season (Q3 2024–Spring 2026). $50k/season. Summer 2026 ran May 18–Sep 1. |
| ForecastBench | Forecasting Research Institute (Karger, Tetlock et al.) | Live, dynamic; "market" vs "dataset" questions; difficulty-adjusted Brier → Brier Index | Tournament board open to scaffolded submissions; baseline board = raw models. |
| Prophet Arena | UChicago (Xu et al.) | Live, identical context for all models, scored on Brier/ECE/return vs Kalshi | Finds reasoning synthesis is the bottleneck once retrieval is fixed. |
| Prediction Arena | (arXiv 2604.07355) | Real-money autonomous trading on Kalshi/Polymarket, $10k per model, 57 days | No model profitable. |
| Bench to the Future (BTF-3) | FutureSearch | 1,907 resolved "pastcasting" questions with a frozen 15M-doc web corpus | Reproducible, offline, leak-resistant. |
| FutureX, Foresight Arena, CT Open | various | Live agent benchmark; on-chain agent benchmark; live clinical-trial outcome prediction (COLM 2026) | CT Open decontaminates by finding the earliest public mention of each trial's outcome. |
| Metaculus Cup | Metaculus | Open human tournaments where bots are allowed | Where the "top 1%" results come from. ~60 questions/season, so noisy. |

There is now an ICML 2026 AI Forecasting Workshop (organizers from UChicago, CMU, FRI). Topics: architectures, evaluation, probabilistic/causal reasoning, retrieval credibility, scoring rules, markets.

## 2. Results timeline (human vs AI)

| When | Result | Source |
|---|---|---|
| Feb 2024 | Halawi et al. (Berkeley): retrieval + reasoning system "nears the crowd aggregate, in some settings surpasses it." | arXiv 2402.18563 |
| 2024 | "Wisdom of the Silicon Crowd": 12-LLM ensemble statistically equivalent to a 925-person crowd. GPT-4 alone did not beat a 50% baseline. Equivalence bound later criticized as so wide that a constant 50% would also pass. | Science Advances |
| Q3 2024–Q2 2025 | Metaculus AIB: Pros beat bots by 11.3, 8.9, 17.7, 20.0 points per quarter. | Metaculus |
| Sept 2025 | Mantic 8th of 549 in Metaculus Cup (first bot in top 10); top bot scored >80% of top humans vs 40% expected. | Time |
| Fall 2025 | Metaculus template bot (Gemini 2.5 Pro + AskNews) 23rd of 539 humans. | Metaculus |
| Spring 2026 | Preseen 3rd of 1,283; Claude 4.5 Sonnet template bot 33rd of 1,130. | Metaculus, ACX |
| May 2026 | ForecastBench gap ~2–3 Brier Index points (superforecasters ~70.4 vs best AI ~67.9). Pros still lead FutureEval. | Parallect, Metaculus |
| July 2026 | FRI: Cassi AI, xAI, DeepMind "statistically indistinguishable from superforecasters" (p = 0.41, 0.15, 0.14). Cassi ranks above superforecasters on market questions for the first time; 17 submissions beat them on dataset questions. Caveat: superforecaster baseline is from 2024, extrapolated. | FRI Substack |
| Summer 2026 | FutureSearch first in FutureEval bot tournament; AI holds 5 of top 10 in Summer Metaculus Cup incl. first place (per de Neufville). | FutureSearch, Telling the Future |
| **14 Sep 2026** | ForecastBench tournament leaderboard (334 entries, pulled live): #1 DeepMind "fire hedgehog" 69.3, #2 "ceramic-kettle" 69.0, #3 "blue croc" 68.9, **#4 Superforecaster median 68.8**, #5 Cassi-AI 68.6 and Torchcast 68.6. Every top entry beats the public by p<0.001; none beats supers significantly. | leaderboard_tournament.csv |
| Projections | FRI trend: parity ~Nov 2026 (95% CI Dec 2025–Jan 2028). Metaculus trend: single-prompt bots beat Pros ~June 2027. | 11 Analyses |

Absolute numbers to anchor on (binary questions, lower is better): superforecasters ~0.08–0.10 Brier; GPT-4.5 raw 0.101 on ForecastBench; o3 on Metaculus H2-2024 questions 0.135 vs hired experts 0.0225 (that gap is on a harder, expert-selected set).

## 3. Who is building

| Team | Approach | Evidence | Stage |
|---|---|---|---|
| Mantic (London) | RL-finetuned gpt-oss-120b (Brier reward, GRPO, ~10k questions) + 4-model ensemble, backtesting infra | Q1 2025 AIB prize; 8th Metaculus Cup; Thinking Machines write-up | $4M pre-seed (Aug 2025) |
| FutureSearch | Multi-agent scaffold; "shared world model" that discovers drivers and reconciles related forecasts; conditional & decision questions; API $0.15–$2/question; live trading on Kalshi/Polymarket/S&P | #1 Summer 2026 FutureEval; #18/427 ForecastBench; BTF-3 0.122 | Customers listed: Amazon, OpenAI, Google, xAI, Anthropic |
| Preseen | Scaffolded frontier models | 3rd of 1,283 Spring 2026 Cup | South Park Commons |
| Lightning Rod Labs | "Foresight" small models trained with Future-as-Label (auto-generated questions from timestamped news, resolved from later news) + Foresight Learning (RLVR with proper scoring rule) | #1 on Prophet Arena overall (Foresight V3); ICML 2026 spotlight | API product |
| Torchcast (Singapore) | Multi-agent + structured evidence + reinforced calibration | Claims #1–3 ForecastBench 16 July 2026 | B2B |
| Cassi AI | Sub-question generation, retrieval, filtering, ensemble | Top of ForecastBench tournament board July 2026 | Enterprise |
| AIA Forecaster | Agents + aggregation + calibration | 0.1002 Brier on a live 64-market test; acknowledges 1.65% leaky searches | Tech report |
| OpenForecaster (Chandak, Goel, Hardt, Geiping) | Open 8B Qwen3 trained with RL on 52k synthetic questions from news, offline CommonCrawl corpus | Matches much larger proprietary models; calibration gains transfer to SimpleQA/GPQA/MMLU-Pro; +44% on arbitrage-consistency | Open (CC BY 4.0) |
| Metaculus template bots | One search + one prompt on a frontier model | Consistently top-5 among bots | Open source |

## 4. What works (evidence-backed)

1. **Pick the newest frontier reasoning model.** The single biggest differentiator in every season.
2. **Agentic search.** Removing it degrades Brier ~3.6×. No single search provider is consistently better.
3. **Ensemble 3–7 decorrelated models.** 86% of tournament winners aggregate. A learned logistic-regression aggregator beat the arithmetic mean by 23% on clean data; two contrasting models capture most of the gain.
4. **Post-hoc calibration.** Platt scaling improves Brier by 0.016 (binary), p < 0.001.
5. **RL on real outcomes.** Mantic: 38.6 → 45.8 baseline points on gpt-oss-120b; the gain was +7 with their research tools vs +3 without. Chandak et al.: accuracy + Brier reward beats either alone and cut "Unknown" answers from 40% to 4%. Reward choice shapes behavior (log → calibration, Brier → discrimination, Beta(8,8) → hugging 50%).
6. **Synthetic questions from timestamped corpora ("future-as-label").** Unlimited leak-controlled supervision; both Lightning Rod and OpenForecaster rely on it. Leakage scrubbing of the generated question text is essential; without it training *hurts*.
7. **Cross-question reconciliation.** FutureSearch's world model improved all nine base forecasters tested (avg +0.0014 Brier; +0.0048 on questions with related forecasts).
8. **Scaffolding ≈ 9 months of base-model progress.** Top scaffolded bots beat template baselines by 5–11 points.

## 5. What fails, and evaluation pitfalls

- **Temporal leakage.** Google `before:` filter: major post-cutoff leakage on 71% of questions, direct answer on 41%; DuckDuckGo 81%/55%. Leaky retrieval produced Brier 0.108 vs 0.24 with clean documents, a fake 0.14 improvement. Fix: frozen snapshots (BTF, CommonCrawl monthly), Wayback, offline corpora. Also: pages get updated, "related content" modules inject the present, and absence of expected info leaks outcomes.
- **Contaminated retrodiction.** Cloud vs local model gap was 35.8% on all questions but only 8.9% on uncontaminated ones.
- **Non-replicating superhuman claims.** The CAIS "539" result did not replicate on other question sets; it applied Platt scaling to the LLM but not the human crowd; flat or decreasing probabilities across decades; extreme miscalibration on trick questions.
- **Optimizing against community forecasts backfired live.** Bots tuned to match Metaculus community priors lost when the community was wrong.
- **"Bayesian" prompts underperformed.** Naive Bayesian framing in prompts was significantly worse.
- **Prompt-optimization gains do not transfer to reasoning models** and failed live replication.
- **Small samples.** Metaculus Cups have ~60 questions; 64-market live tests "cannot statistically distinguish" from baselines.

## 6. Where models still fail (mechanisms)

- **Reasoning synthesis, not retrieval.** Prophet Arena: "once models attain proficiency in retrieval and evidence extraction, further gains depend on higher-order reasoning."
- **Updating near resolution.** Models beat markets at long horizons but lag badly in the final window when markets absorb breaking news.
- **Systematic conservatism.** LLMs rarely go to extremes; better calibrated than markets on average, yet unprofitable.
- **Strategic reasoning.** Agents read rhetorical maximalism as commitment (union strike threats) and miss incentive context (Brazil bill passing because of hosting COP30).
- **Domain unevenness.** Strong on geopolitics/politics (64–88% accuracy with no news); weak on entertainment/finance/sports (40–72%). Adding news *hurts* entertainment and tech via recency bias, rumor overweighting, and definition drift.
- **Coherence.** "Dutch Books for Language Models" (Sept 2026): incoherence varies ~100× across models; coherence differences are more statistically significant than accuracy differences; irrelevant context raises incoherence 10×; presenting all linked events together nearly eliminates it. Coherence is not yet used as a training signal (flagged as future work).
- **Belief entrenchment.** Martingale Score: models update toward their priors; higher entrenchment correlates with worse Brier.
- **Unfaithful reasoning.** Probes on internal activations of fine-tuned forecasters are better calibrated than the verbalized probability; ablating an influential source changes the forecast while leaving the chain-of-thought untouched. Probes predict the direction of the change 84% of the time.

## 7. Predicting experiments (the "A/B test" question)

| Setting | Result | Source |
|---|---|---|
| 70 pre-registered US survey experiments, 476 effects | GPT-4 simulated samples correlate r = 0.85 with real treatment effects (r = 0.90 on unpublished studies); equals human forecasters; overestimates effect sizes | Hewitt, Ashokkumar, Ghezae, Willer, Nature 2026 |
| SocSci210: 2.9M responses, 210 experiments | Fine-tuned Qwen2.5-14B 26% better distributional alignment than base, 13% better than GPT-4o; generalizes to unseen conditions | arXiv 2509.05830 |
| Centaur / Psych-101: 10M choices, 160 experiments | Fine-tuned Llama predicts held-out participants and novel tasks better than cognitive models | Nature 2025 |
| Upworthy: 17,681 headline A/B tests | Prompting ≤65% at picking the winner; embeddings or fine-tuned Llama-3-8B 82–84% | LOLA, Marketing Science |
| Spotify on Upworthy | Raw LLM recovers only 39% of the human treatment effect; random-forest calibration on historical experiments recovers it; fails on novel interventions, layouts, algorithms, and new model versions need recalibration | Spotify Engineering, Aug 2026 |
| 546 real CRO A/B tests (screenshots) | Unconditional skill κ ≈ 0.14 (near zero on significant tests); abstaining on ~51% raises κ to 0.31; LLM judges agree with each other (κ 0.74–0.88) far more than with outcomes (~0.2); 15 human CRO pros scored at chance | arXiv 2608.07517 |
| Clinical trials | CT Open live benchmark; classical ML still competitive with LLMs | COLM 2026 |
| Replication of published findings | Human markets 73% accurate; hybrid human+AI markets match or beat AI-only in most fields | DARPA SCORE, arXiv 2605.27394 |

Takeaways: text-and-attitude effects are predictable; product/UI effects are close to irreducible even for humans. Statistically valid use of LLM predictions requires a surrogacy framework calibrated on real experiments (arXiv 2606.17165). There is no live, rolling, leak-proof benchmark of product experiments or pre-registered studies comparable to what exists for world events.

## 8. Market pricing

| Entity | Valuation / funding | Note |
|---|---|---|
| Kalshi | $22B (Mar 2026), seeking ~$40B | Venue. IPO eyed 2027 |
| Polymarket | ~$21B (Sep 2026) | Venue. AI agents >30% of wallet activity; 14 of 20 most profitable wallets are bots |
| Aaru | ~$1B "headline" Series A | Synthetic-audience simulation |
| Simile | $100M Series A (Index) | Simulation |
| Mantic | $4M pre-seed | Forecasting engine |
| FutureSearch, Lightning Rod, Preseen, Torchcast, Cassi | small / undisclosed | Forecasting engines, API pricing $0.15–$2 per question |

Reading: the market prices *venues* and *simulated audiences* richly, and *forecasting engines* as pre-seed tooling. The engines' listed customers are the frontier labs themselves, which suggests the capability is being absorbed upstream. Two independent reviewers (Metaculus' 11-analysis synthesis, ACX) say the bottleneck has moved from accuracy to product integration.

## 8b. What is publicly downloadable (checked 14 Sep 2026)

- **ForecastBench datasets** (`forecastingresearch/forecastbench-datasets`, CC BY-SA 4.0, updated nightly): question sets, resolution sets, nightly leaderboard CSVs, and **individual human forecasts** (7,693 superforecaster forecasts with user ids, reasoning, searches and consulted URLs for the 2024-07-21 round). Per-model forecasts are **not** published — only aggregate leaderboard rows.
- **Metaculus**: bot and human forecasts are per-question and public on the site, but the API now requires a free account token.
- **Bench to the Future**: frozen 15M-document corpus, run by FutureSearch.
- Implication: a contribution-based analysis of *humans* is free today; for *models* you either need a Metaculus token or you run your own panel.

## 9. Open problems worth owning

1. Training objectives are absolute proper scores, while value is marginal contribution to an aggregate (see proposal).
2. Coherence as a label-free reward at scale.
3. Strategic/incentive reasoning and near-resolution updating.
4. A live, leak-proof benchmark for experiments and product decisions.
5. Conditional and decision-relevant forecasting ("if we do X") rather than spectator questions.
6. Faithfulness: verbalized probabilities lag what the model internally knows.

## Sources

- AI Forecasting in 2026: What 11 Analyses Say — https://www.lesswrong.com/posts/a82q6yd8zKpYk56cF/ai-forecasting-in-2026-what-11-analyses-say
- Metaculus FutureEval / Spring & Summer 2026 — https://www.metaculus.com/aib/2026/spring/ , https://forum.effectivealtruism.org/posts/ZfLAN557rGWACKtmc/announcing-metaculus-summer-2026-futureeval-bot-tournament
- FRI: AI models have likely reached parity — https://forecastingresearch.substack.com/p/ai-models-have-likely-reached-parity
- ForecastBench paper — https://arxiv.org/abs/2409.19839 ; site https://www.forecastbench.org/
- Parallect parity status (May 2026) — https://parallect.ai/reports/ai-superforecasters-parity-may-2026-fb32ac
- Scott Alexander, The AI Superforecasters Are Here — https://www.astralcodexten.com/p/the-ai-superforecasters-are-here
- Robert de Neufville, Tetlock Among the Machines — https://tellingthefuture.substack.com/p/tetlock-among-the-machines
- Time on Mantic — https://time.com/7318577/ai-model-forecasting-predict-future-metaculus/
- Mantic launch — https://www.mantic.com/launch ; Thinking Machines guest post — https://thinkingmachines.ai/news/training-llms-to-predict-world-events/
- FutureSearch — https://futuresearch.ai/ ; world model — https://futuresearch.ai/blog/world-modeling/
- Lightning Rod: How we built the #1 AI forecaster — https://blog.lightningrod.ai/p/how-we-built-the-number-1-ai-forecaster ; Outcome-based RL — https://arxiv.org/abs/2505.17989
- Scaling Open-Ended Reasoning to Predict the Future (OpenForecaster) — https://arxiv.org/abs/2512.25070
- Halawi et al., Approaching Human-Level Forecasting — https://arxiv.org/abs/2402.18563
- Wisdom of the Silicon Crowd — https://www.science.org/doi/10.1126/sciadv.adp1528
- Diversity is the Strength of the AI Crowd — https://arxiv.org/abs/2606.29661
- Wisdom of LLM Crowds: Aggregation and Contamination — https://arxiv.org/abs/2607.18269
- Prophet Arena — https://arxiv.org/abs/2510.17638 ; https://www.prophetarena.co/
- Prediction Arena — https://arxiv.org/abs/2604.07355
- Bench to the Future — https://arxiv.org/abs/2506.21558 ; Strategic reasoning in forecasting agents — https://arxiv.org/abs/2604.26106
- Pitfalls in Evaluating LM Forecasters — https://arxiv.org/abs/2506.00723 ; Temporal leakage in date-filtered retrieval — https://arxiv.org/abs/2602.00758
- Future Is Unevenly Distributed — https://arxiv.org/abs/2511.18394
- Evaluating LLMs vs Expert Forecasters — https://arxiv.org/abs/2507.04562
- Consistency Checks for LM Forecasters — https://arxiv.org/abs/2412.18544 ; Dutch Books for Language Models — https://arxiv.org/abs/2609.02797 ; Revealed Rationality — https://arxiv.org/abs/2608.05015 ; From Drift to Coherence — https://arxiv.org/abs/2606.17832 ; Martingale Score — https://arxiv.org/abs/2512.02914
- How Proper Scoring Rules Shape LLM Forecasting — https://arxiv.org/abs/2608.28482 ; RL for LLM-based Event Forecasting — https://arxiv.org/abs/2606.15917
- Advancing Event Forecasting through Massive Training (position paper) — https://arxiv.org/abs/2507.19477
- What LLM Forecasters Know but Don't Say — https://arxiv.org/abs/2607.08046
- Feature steering for time-awareness — https://arxiv.org/abs/2606.27199
- Automating forecasting question generation — https://arxiv.org/abs/2601.22444
- AIA Forecaster tech report — https://arxiv.org/abs/2511.07678
- Is superhuman AI forecasting BS? (539 critique) — https://titotal.substack.com/p/is-superhuman-ai-forecasting-bs-some
- Hewitt et al., LLMs can predict the results of social science experiments — https://www.nature.com/articles/s41586-026-10742-x
- SocSci210 fine-tuning — https://arxiv.org/abs/2509.05830 ; Centaur — https://www.nature.com/articles/s41586-025-09215-4
- LOLA / Upworthy — https://arxiv.org/abs/2406.02611 ; Spotify: When can LLMs replace humans in A/B tests — https://engineering.atspotify.com/2026/8/when-can-llms-replace-humans-in-a-b-tests ; Calibrated abstention for A/B prediction — https://arxiv.org/abs/2608.07517 ; Surrogacy framework — https://arxiv.org/abs/2606.17165
- CT Open — https://arxiv.org/abs/2604.16742 ; Human-AI replicability markets — https://arxiv.org/abs/2605.27394
- Beyond forecast leaderboards (LOO model importance) — https://arxiv.org/abs/2412.08916
- ICML 2026 AI Forecasting Workshop — https://forecasting-workshop.github.io/about.html
- Market: Kalshi $22B — https://finance.yahoo.com/markets/stocks/articles/kalshi-raises-1b-22b-valuation-131717311.html ; Kalshi $40B target — https://www.coindesk.com/business/2026/06/24/kalshi-targets-a-massive-usd40-billion-valuation-widening-lead-over-rival-polymarket ; Polymarket $21B — https://defirate.com/news/polymarket-21b-valuation-new-funding-round/ ; AI agents on Polymarket — https://www.coindesk.com/tech/2026/03/15/ai-agents-are-quietly-rewriting-prediction-market-trading ; Aaru — https://fish.dog/news/aaru-ai-review-2026-the-prediction-startup-and-where-it-fits ; Mantic pre-seed — https://tech.eu/2025/08/27/mantic-which-claims-to-forecast-world-events-emerges-from-stealth/
