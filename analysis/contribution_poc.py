#!/usr/bin/env python3
"""
Contribution vs. accuracy: a proof of concept on real forecasting data.

Question: is the best individual forecaster the most valuable member of the crowd?

Data: ForecastBench's published individual superforecaster forecasts
(2024-07-21 round) joined to the official resolution set.
Source: https://github.com/forecastingresearch/forecastbench-datasets (CC BY-SA 4.0)

Metrics per forecaster i:
  solo Brier      mean (p - y)^2 over the questions i answered
  contribution    mean over i's questions of
                     Brier(aggregate of panel WITHOUT i) - Brier(aggregate WITH i)
                  positive = including i makes the crowd better
  redundancy      corr(signed error of i, signed error of panel-without-i)

The aggregate is the median, which is what ForecastBench itself publishes as the
"Superforecaster median forecast" benchmark entry. Log-odds mean is reported too.

Usage: python3 contribution_poc.py [--min-questions 15]
"""
import json, os, sys, urllib.request, statistics, math, csv
from collections import defaultdict, Counter

BASE = "https://raw.githubusercontent.com/forecastingresearch/forecastbench-datasets/main"
FORECASTS_URL = f"{BASE}/datasets/forecast_sets/2024-07-21/2024-07-21.ForecastBench.human_super_individual.json"
RESOLUTIONS_URL = f"{BASE}/datasets/resolution_sets/2024-07-21_resolution_set.json"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MARKET_SOURCES = {"manifold", "polymarket", "metaculus", "infer"}


def fetch(url, name):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        print(f"downloading {name} ...", file=sys.stderr)
        urllib.request.urlretrieve(url, path)
    with open(path) as fh:
        return json.load(fh)


def qkey(rec, with_date):
    k = [rec["source"], json.dumps(rec["id"]), json.dumps(rec.get("direction"))]
    if with_date:
        k.append(rec.get("resolution_date"))
    return tuple(k)


def build_rows():
    """Join each forecast to its resolution. Returns rows of (question, user, p, y)."""
    forecasts = fetch(FORECASTS_URL, "supers.json")["forecasts"]
    resolutions = fetch(RESOLUTIONS_URL, "resolutions.json")["resolutions"]

    # Dataset questions carry an explicit horizon -> exact join including the date.
    exact = {qkey(r, True): r for r in resolutions}
    # Market questions have a null date in the forecast -> join on the question only,
    # and keep only questions with an unambiguous single resolution.
    loose = defaultdict(list)
    for r in resolutions:
        loose[qkey(r, False)].append(r)

    rows, skipped = [], Counter()
    for f in forecasts:
        if f.get("forecast") is None:
            skipped["no forecast"] += 1
            continue
        if f["source"] in MARKET_SOURCES:
            cands = loose.get(qkey(f, False), [])
            if len(cands) != 1:
                skipped["ambiguous market resolution"] += 1
                continue
            r = cands[0]
        else:
            r = exact.get(qkey(f, True))
            if r is None:
                skipped["no exact match"] += 1
                continue
        if not r.get("resolved"):
            skipped["unresolved"] += 1
            continue
        y = r.get("resolved_to")
        if y not in (0.0, 1.0):
            skipped["non-binary"] += 1
            continue
        p = min(max(float(f["forecast"]), 0.0), 1.0)
        rows.append((qkey(r, True), f["user_id"], p, y, f["source"]))
    return rows, skipped


def median(xs):
    return statistics.median(xs)


def logodds_mean(xs, eps=1e-3):
    zs = [math.log(min(max(x, eps), 1 - eps) / (1 - min(max(x, eps), 1 - eps))) for x in xs]
    m = sum(zs) / len(zs)
    return 1 / (1 + math.exp(-m))


def spearman(a, b):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    den = math.sqrt(sum((r - ma) ** 2 for r in ra) * sum((r - mb) ** 2 for r in rb))
    return num / den if den else float("nan")


def pearson(a, b):
    n = len(a)
    if n < 3:
        return float("nan")
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((x - mb) ** 2 for x in b))
    return num / den if den else float("nan")


def analyse(rows, aggregator, min_questions):
    by_q = defaultdict(list)
    for q, u, p, y, src in rows:
        by_q[q].append((u, p, y))

    solo = defaultdict(list)
    contrib = defaultdict(list)
    own_err, panel_err = defaultdict(list), defaultdict(list)

    for q, entries in by_q.items():
        if len(entries) < 3:       # need a panel that still exists after removing one
            continue
        y = entries[0][2]
        ps = [p for _, p, _ in entries]
        agg_all = aggregator(ps)
        b_all = (agg_all - y) ** 2
        for idx, (u, p, _) in enumerate(entries):
            solo[u].append((p - y) ** 2)
            others = ps[:idx] + ps[idx + 1:]
            agg_wo = aggregator(others)
            b_wo = (agg_wo - y) ** 2
            contrib[u].append(b_wo - b_all)          # positive = u improves the crowd
            own_err[u].append(p - y)
            panel_err[u].append(agg_wo - y)

    out = []
    for u in solo:
        n = len(solo[u])
        if n < min_questions:
            continue
        out.append({
            "user": u,
            "n": n,
            "solo_brier": sum(solo[u]) / n,
            "contribution": sum(contrib[u]) / n,
            "redundancy": pearson(own_err[u], panel_err[u]),
        })
    return out, by_q


def main():
    min_q = 15
    if "--min-questions" in sys.argv:
        min_q = int(sys.argv[sys.argv.index("--min-questions") + 1])

    rows, skipped = build_rows()
    print(f"joined forecasts: {len(rows)}")
    print(f"skipped: {dict(skipped)}")
    print(f"questions: {len({r[0] for r in rows})}   forecasters: {len({r[1] for r in rows})}")
    print(f"market-source rows: {sum(1 for r in rows if r[4] in MARKET_SOURCES)}\n")

    for name, agg in (("median", median), ("log-odds mean", logodds_mean)):
        res, by_q = analyse(rows, agg, min_q)
        res.sort(key=lambda r: r["solo_brier"])
        print(f"=== aggregate = {name} | forecasters with >= {min_q} questions: {len(res)} ===")
        print(f"{'rank':>4} {'user':<12} {'n':>4} {'solo Brier':>11} {'contribution':>13} {'redundancy':>11}")
        for i, r in enumerate(res, 1):
            print(f"{i:>4} {r['user']:<12} {r['n']:>4} {r['solo_brier']:>11.4f} "
                  f"{r['contribution']:>+13.5f} {r['redundancy']:>11.3f}")

        solo_rank = [r["solo_brier"] for r in res]
        contrib_rank = [-r["contribution"] for r in res]   # negate so both are "lower is better"
        rho = spearman(solo_rank, contrib_rank)
        print(f"\nSpearman(solo-accuracy rank, contribution rank) = {rho:+.3f}")

        best_solo = min(res, key=lambda r: r["solo_brier"])
        best_contrib = max(res, key=lambda r: r["contribution"])
        print(f"best solo forecaster   : {best_solo['user']} "
              f"(Brier {best_solo['solo_brier']:.4f}, contribution {best_solo['contribution']:+.5f})")
        print(f"most valuable to crowd : {best_contrib['user']} "
              f"(Brier {best_contrib['solo_brier']:.4f}, contribution {best_contrib['contribution']:+.5f})")
        rank_of_best_contrib = [r["user"] for r in res].index(best_contrib["user"]) + 1
        print(f"the most valuable member ranks #{rank_of_best_contrib} of {len(res)} on solo accuracy")
        n_negative = sum(1 for r in res if r["contribution"] < 0)
        print(f"forecasters who make the crowd WORSE: {n_negative}/{len(res)}\n")

        outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
        os.makedirs(outdir, exist_ok=True)
        fn = os.path.join(outdir, f"contribution_{name.replace(' ', '_').replace('-', '')}.csv")
        with open(fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["user", "n", "solo_brier", "contribution", "redundancy"])
            w.writeheader()
            w.writerows(res)
        print(f"wrote {fn}\n")


if __name__ == "__main__":
    main()
