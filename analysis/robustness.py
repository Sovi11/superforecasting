#!/usr/bin/env python3
"""
Robustness checks for contribution_poc.py.

Two worries about the headline result:
  1. Forecasters answer different question subsets, so contribution and accuracy
     are measured on different (harder/easier) questions.
     -> fix: standardise each forecaster's contribution WITHIN each question
        (z-score across the panel answering that question), which removes any
        question-level difficulty effect, then average.
  2. The rank disagreement could be noise.
     -> fix: bootstrap over questions and report the distribution of the
        accuracy-vs-contribution rank correlation.
"""
import math, random, statistics
from collections import defaultdict
from contribution_poc import build_rows, median, logodds_mean, spearman, pearson

MIN_Q = 15
B = 2000
random.seed(0)


def per_question_contributions(rows, aggregator):
    """question -> list of (user, contribution, solo_sq_err)"""
    by_q = defaultdict(list)
    for q, u, p, y, src in rows:
        by_q[q].append((u, p, y))
    out = {}
    for q, entries in by_q.items():
        if len(entries) < 3:
            continue
        y = entries[0][2]
        ps = [p for _, p, _ in entries]
        b_all = (aggregator(ps) - y) ** 2
        recs = []
        for idx, (u, p, _) in enumerate(entries):
            others = ps[:idx] + ps[idx + 1:]
            b_wo = (aggregator(others) - y) ** 2
            recs.append((u, b_wo - b_all, (p - y) ** 2))
        out[q] = recs
    return out


def aggregate(per_q, qs, standardise):
    contrib, solo = defaultdict(list), defaultdict(list)
    for q in qs:
        recs = per_q[q]
        vals = [c for _, c, _ in recs]
        if standardise:
            m = sum(vals) / len(vals)
            sd = statistics.pstdev(vals)
            vals = [(v - m) / sd if sd > 1e-12 else 0.0 for v in vals]
        for (u, _, s), v in zip(recs, vals):
            contrib[u].append(v)
            solo[u].append(s)
    res = []
    for u in solo:
        if len(solo[u]) < MIN_Q:
            continue
        res.append((u, len(solo[u]),
                    sum(solo[u]) / len(solo[u]),
                    sum(contrib[u]) / len(contrib[u])))
    return res


def report(rows, aggregator, name):
    per_q = per_question_contributions(rows, aggregator)
    qs = list(per_q)
    print(f"\n================ aggregate = {name} ================")

    for standardise in (False, True):
        label = "within-question standardised" if standardise else "raw"
        res = aggregate(per_q, qs, standardise)
        res.sort(key=lambda r: r[2])
        rho = spearman([r[2] for r in res], [-r[3] for r in res])
        best_c = max(res, key=lambda r: r[3])
        rank_best_c = [r[0] for r in res].index(best_c[0]) + 1
        neg = sum(1 for r in res if r[3] < 0)
        print(f"\n--- {label} ({len(res)} forecasters) ---")
        print(f"Spearman(accuracy rank, contribution rank) = {rho:+.3f}")
        print(f"most valuable member ranks #{rank_best_c}/{len(res)} on solo accuracy")
        print(f"forecasters who make the crowd worse: {neg}/{len(res)}")

        # bootstrap over questions
        rhos = []
        for _ in range(B):
            sample = [random.choice(qs) for _ in qs]
            r = aggregate(per_q, sample, standardise)
            if len(r) < 5:
                continue
            rhos.append(spearman([x[2] for x in r], [-x[3] for x in r]))
        rhos.sort()
        lo, hi = rhos[int(.025 * len(rhos))], rhos[int(.975 * len(rhos))]
        frac_below_half = sum(1 for r in rhos if r < 0.5) / len(rhos)
        print(f"bootstrap 95% CI for rho: [{lo:+.3f}, {hi:+.3f}]   "
              f"P(rho < 0.5) = {frac_below_half:.3f}")


if __name__ == "__main__":
    rows, _ = build_rows()
    print(f"rows={len(rows)}  questions={len({r[0] for r in rows})}  forecasters={len({r[1] for r in rows})}")
    report(rows, median, "median")
    report(rows, logodds_mean, "log-odds mean")
