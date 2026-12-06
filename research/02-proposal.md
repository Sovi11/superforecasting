# Proposal: train forecasters for contribution, not accuracy

Working name: **Alpha-RL** (the reward is the forecast's "alpha" over the crowd).

## One-paragraph version

Every forecasting model today is trained against an absolute proper score (Brier or log) on real outcomes. But forecasts are consumed as aggregates, and the ensemble literature shows a model's value is its *marginal contribution* to the aggregate, which depends on being right where the others are wrong. Frontier models are converging on the same errors, so absolute-score training makes each new model a slightly better copy of the consensus and adds little to it. Proposal: make the RL reward the model's marginal improvement to a frozen panel's aggregate score, so the model is trained to find and correct the crowd's mistakes. Because outcomes are real and the score is proper, disagreement is only rewarded when it is correct. This turns "many models converging on truth" from an aggregation trick into a training objective.

## The gap (from the literature)

- *Diversity is the Strength of the AI Crowd* (arXiv 2606.29661): frontier LLMs make tightly correlated predictions; Grok 4 was the least replaceable ensemble member despite ranking third solo; more samples from the same model add little.
- *Wisdom of LLM Crowds* (arXiv 2607.18269): learned aggregators upweight models with independent error patterns, not the most accurate ones; two contrasting models capture most of the gain; ensemble size alone does not help.
- Mantic / Thinking Machines write-up: the fine-tuned model's value in the ensemble was decorrelation, not solo score.
- *Beyond forecast leaderboards* (arXiv 2412.08916, epidemic hubs): the best individual model is not the most important to the ensemble; proposes leave-one-out importance as an evaluation metric only.
- All published RL forecasters (Mantic, Lightning Rod Foresight, OpenForecaster, *How Proper Scoring Rules Shape LLM Forecasting*, *RL for LLM-based Event Forecasting*) use absolute rewards: Brier, log, accuracy+Brier, or distance to market price. None reward contribution relative to other forecasters. GRPO's group-relative baseline compares the model's own samples, not other models.

The field measures value by contribution but trains for solo accuracy.

## The method

Notation: question q, outcome y in {0,1}, proper score S (negative Brier), frozen panel P = {p_1..p_K} of diverse forecasters' probabilities, cached once per question.

- Aggregator A(.) = trimmed mean in log-odds with fitted extremization, or a logistic-regression stacker fit on a held-out slice.
- Panel aggregate without trainee: a_minus = A(p_1..p_K). With the trainee's sample p_hat: a_plus = A(p_1..p_K, p_hat).
- Reward: r = [S(a_plus, y) - S(a_minus, y)] + lambda * S(p_hat, y) - mu * Incoherence(bundle)  (mu term optional, see Extension A).

Properties:

- If the panel is already right, r is about 0 whatever p_hat is: no gradient, no wasted compute. Learning concentrates on questions where the consensus is wrong, an automatic curriculum for "where and why is the crowd wrong".
- Contrarianism is not rewarded as such: moving the aggregate away from truth is penalized by the proper score. Only correct disagreement pays.
- In an LMSR market, P&L equals a log-score difference, so this reward is literally the money the model would take from the other models. (Scott Alexander: "the AI that takes the other AIs' money is the one you want.")
- Population version: train N trainees round-robin against each other's frozen snapshots. You get a population of complementary specialists rather than N copies of the consensus. Product = learned stacker over the population.

## Why it is new, and what it is not

- Ancestor: Negative Correlation Learning (Liu & Yao, 1999) trains neural ensemble members with a correlation penalty. Differences here: (1) the "ensemble" is a frozen panel of heterogeneous frontier models you do not control; (2) the signal is real-world outcomes via RL over reasoning traces, not a gradient through a shared loss; (3) the reward is a proper-score contribution, which is what forecasting practice actually values; (4) first application to LLM forecasting.
- Related but different: RLOO (leave-one-out baseline over the model's own samples); RL for dynamic ensemble selection (selects and weights existing models, never trains members to be diverse); contribution-weighted aggregation (Budescu & Chen) is post-hoc weighting; the Metaculus peer score is a tournament rule, not a training reward.
- Not claiming: that this beats the best solo model on solo Brier. Claiming: the ensemble that contains it is better, and the model becomes the least replaceable member.

## Hypotheses (falsifiable)

- H1. Ensemble Brier: panel + Alpha-RL model < panel + Brier-RL model (same init, data, steps) on held-out live questions.
- H2. Leave-one-out importance of the Alpha-RL model > that of the Brier-RL model; its correlation with the panel mean is lower.
- H3. Solo Brier of the Alpha-RL model stays within about 0.005 of the Brier-RL model (lambda controls the trade-off).
- H4. The Alpha-RL model specializes: gains concentrate where frontier models are known to be weak (entertainment, sports, finance, rumor and recency traps) and in near-resolution updates.
- H5. Coherence (arbitrage metric) does not degrade; with Extension A it improves.

## MVP: four weeks, one person, under $3k

Week 1, data and panel.
- Questions: OpenForesight (52k synthetic, CC BY 4.0, ships with an offline CommonCrawl news corpus) plus resolved Metaculus and Polymarket binaries (the ~10k sets used by Mantic and Lightning Rod are reproducible from public APIs). Hold out the Metaculus AIB Q2 2025 set (113 binaries) to compare directly with the Diversity paper.
- Retrieval: offline corpus only. No live search, no date filters. Same context served to panel and trainee.
- Panel: four frontier models, one to three samples each, cached. About 15k questions x 4 models, a few hundred dollars.

Week 2, training.
- Init: OpenForecaster-8B (already RL-tuned on Brier) or Qwen3-8B. GRPO via TRL or verl on two H100s, or Tinker.
- Two arms: (a) Brier reward; (b) contribution reward + lambda * Brier, lambda in {0.25, 0.5}. Same steps, same data.
- Aggregator: log-odds mean with extremization fit on a validation slice; also report a logistic stacker.

Week 3, evaluation.
- Held-out: AIB Q2 2025 (113 questions), a BTF-3 slice, and 200 fresh questions generated from post-training news.
- Metrics: solo Brier, ensemble Brier with and without the trainee, LOO importance, correlation with the panel, arbitrage consistency on Paleka's checks, per-domain breakdown.

Week 4, live.
- Enter the ensemble in Metaculus Fall 2026 FutureEval and Prophet Arena. Publish a short write-up with all code and data.

Cost drivers: panel API calls (one-off) and about ten 8B GRPO runs at $50 to $150 each on rented GPUs.

## Extension A: label-free coherence reward from an LLM arbitrageur

- *Dutch Books for Language Models* (Sept 2026) shows incoherence is large, varies about 100x across models, and leaves training with coherence as future work. Lee et al.'s position paper proposes consistency auxiliary rewards. OpenForecaster found outcome-RL incidentally improved arbitrage consistency by 44%.
- Idea: an adversary model generates bundles of logically linked questions from a seed question (negation, conjunction, conditional, nested deadlines, mutually exclusive outcomes). The trainee prices the bundle. A linear program computes the maximum guaranteed profit (Paleka's arbitrage metric), which becomes a penalty. The adversary is rewarded by the profit it finds, so it learns to hunt the trainee's incoherence: self-play.
- Why it matters: it is verifiable without waiting for the world to resolve anything, so it scales to unlimited questions and to long horizons (2030 and beyond) where outcome rewards do not exist. It must be paired with an outcome reward, since "50% for everything" is perfectly coherent.

## Extension B: combine the models through a market instead of an average

- Serve the population of specialists through an internal combinatorial market (LMSR over a driver graph, in the style of graphical-model market makers). Each model trades; the price is the forecast; P&L is the live contribution score, which feeds back into training data.
- Same goal as FutureSearch's world model (reconcile related questions), but with prices instead of a reconciliation pass, and with model P&L as an automatically learned, per-domain track record.

## Extension C: an experiment benchmark ("PreRegBench")

- Answers the second tweet directly. Build a rolling, leak-proof benchmark from pre-registrations: OSF registrations, the AEA RCT registry, ClinicalTrials.gov (CT Open already covers this slice), and one or two corporate experiment archives (Upworthy-style). Forecast primary-outcome direction and effect size before results exist; resolve when the paper or readout appears.
- Design lessons from Spotify and the CRO paper: score effect size, not "pick the winner"; include an abstain option; report chance-corrected skill; recalibrate per model version.
- This also generates future-as-label training data for experiment prediction, which nobody has at scale outside SocSci210.

## Risks

- Reward variance: contribution rewards are near zero on most questions. Mitigate with lambda * Brier, reward normalization, and oversampling questions where the panel disagrees internally.
- Panel overfitting: the model could learn panel quirks. Outcomes are real, so this only helps when the quirks are real errors; rotate panel members between runs.
- Small live samples: 60-question Cups cannot distinguish systems. Rely on BTF-3 and the 113-question AIB set for the paper-grade claim; use live entries for credibility.
- Someone ships it first: the ingredients are public and the idea is one reward-function change away from the Mantic recipe. Speed matters more than secrecy.

## Decision

Do the MVP. It is a two-arm ablation with a clear falsifier, costs under $3k, reuses open data, and produces a publishable result and a live tournament entry either way. If H1 and H2 hold, the natural follow-up is the population-plus-market version (Extensions A and B): a group of models trained to disagree with each other only when they're right.
