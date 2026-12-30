#!/usr/bin/env python3
"""
Burn-rate fairness fix (reviewer must-fix #1).

Old M5: 90%-good SLO (success & <=500ms), burn = bad/0.10, page if 1h burn>3
AND 6h burn>2. Flaws: max possible burn is 10x, so the SRE Workbook's 14.4x
paging tier could never fire; requiring BOTH 1h and 6h windows builds in
delay (Workbook tiers are alternatives, each with a short confirmation window).

New M5 (primary): Workbook multiwindow, multi-burn-rate PAGE tiers
(Table 5-8, sre.google/workbook/alerting-on-slos/) against a 98.5% SLO
(success & <=1000ms, 1.5% budget), request-weighted:
  page   14.4x over 1h  + 5m   (2% of 30-day budget in 1h)
  page    6x   over 6h  + 30m  (5% of budget in 6h)
Ticket tiers (3x 1d/2h, 1x 3d/6h) reported separately; they do not page.

Sensitivity variant: availability-only SLI (error ratio), 99.5% SLO
(baseline error ~0.4%, normal burn ~0.8), same Workbook page tiers.
Reported so the choice of SLI is not cherry-picked.

Same evaluation seeds (2000-2019), same matching (grace 15m, flap merge 15m,
hourly repeat) as revisions.py. No employer/production data.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import simulate as sim
import revisions as rev

HERE = Path(__file__).parent
OUT = HERE / "results"
PARAMS = json.load(open(OUT / "config.json"))["params"]
# params may still contain legacy burn1/burn6 from the old config; ignore them
PARAMS = {k: v for k, v in PARAMS.items() if k in ("dyn_mult", "apdex_thr", "hybrid_thr")}


def variants(df):
    p95, err, apdex, vol = df.p95, df.err, df.apdex, df.volume
    vol_base = sim.rolling_baseline(vol)
    override = (err > 0.20) | (vol < 0.2 * vol_base) | (apdex < 0.50)
    c = {}
    # old, unfair configuration (reproduced exactly)
    bad_old = 1 - df.good
    c["burn_old_90pct"] = (bad_old.rolling(60).mean() / 0.10 > 3) & \
                          (bad_old.rolling(360).mean() / 0.10 > 2)
    # new primary: Workbook page tiers, 98.5% SLO success & <=1000ms
    c["burn_workbook_98.5pct"] = sim.workbook_burn_page(df)
    # ticket tiers only (does not page; shown for completeness)
    c["burn_workbook_ticket_only"] = sim.workbook_burn_ticket(df) & ~c["burn_workbook_98.5pct"]
    # page OR ticket (if tickets were treated as notifications)
    c["burn_workbook_page_or_ticket"] = sim.workbook_burn_page(df) | sim.workbook_burn_ticket(df)
    # sensitivity: availability-only SLI, 99.5% SLO
    c["burn_availability_99.5pct"] = sim.workbook_burn_page(df, budget=0.005, bad=df.err)
    for k in list(c):
        c[k + "+override"] = c[k] | override
    return {k: v.fillna(False).astype(bool).values for k, v in c.items()}


def evaluate_variants(df, incidents, grace=15):
    conds = variants(df)
    inc = [x for x in incidents if x["end"] > rev.WARM]
    rows, per_inc = [], []
    for method, cond in conds.items():
        eps = [e for e in sim.episodes(cond) if e["end"] > rev.WARM]
        def overlaps(e, x): return e["start"] < x["end"] + grace and e["end"] > x["start"]
        tp = [e for e in eps if any(overlaps(e, x) for x in inc)]
        m = rev.match_incidents(eps, inc, grace)
        for x, mm in zip(inc, m):
            per_inc.append(dict(method=method, type=x["type"], severity=x["severity"], **mm))
        crit = [i for i, x in enumerate(inc) if x["severity"] == "critical"]
        prec = len(tp) / len(eps) if eps else 0.0
        rec = float(np.mean([mm["detected"] for mm in m]))
        cdel = [m[i]["delay"] for i in crit if m[i]["detected"]]
        rows.append(dict(
            method=method, precision=prec, recall=rec,
            critical_recall=float(np.mean([m[i]["detected"] for i in crit])),
            crit_k=sum(m[i]["detected"] for i in crit), crit_n=len(crit),
            pages_per_day=sum(e["pages"] for e in eps) / rev.DAYS_EVAL,
            crit_mean_delay=np.mean(cdel) if cdel else np.nan,
            crit_p95_delay=np.percentile(cdel, 95) if cdel else np.nan,
            **{f"crit_recall_{t}m": float(np.mean(
                [m[i]["detected"] and m[i]["delay"] <= t for i in crit])) for t in (5, 15, 30)},
        ))
    return rows, per_inc


def cluster_bootstrap(per_seed_crit, B=10000, seed=7):
    """Resample whole runs (clusters), not incidents: incidents within a run
    share workload/seed and are not independent, so a pooled Wilson interval
    is too narrow. Returns percentile CI for pooled critical recall."""
    rng = np.random.default_rng(seed)
    k = np.array([x[0] for x in per_seed_crit], float)
    n = np.array([x[1] for x in per_seed_crit], float)
    idx = rng.integers(0, len(k), size=(B, len(k)))
    vals = k[idx].sum(1) / n[idx].sum(1)
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def main():
    rows, per_inc = [], []
    for s in rev.EVAL_SEEDS:
        df, inc, _ = sim.generate(s)
        r, pi = evaluate_variants(df, inc)
        for x in r: x["seed"] = s
        rows += r; per_inc += pi
    R = pd.DataFrame(rows); PI = pd.DataFrame(per_inc)
    agg = []
    for method, g in R.groupby("method", sort=False):
        lo, hi = cluster_bootstrap(list(zip(g.crit_k, g.crit_n)))
        agg.append(dict(method=method, precision=g.precision.mean(),
                        recall=g.recall.mean(), critical_recall=g.critical_recall.mean(),
                        crit_k=int(g.crit_k.sum()), crit_n=int(g.crit_n.sum()),
                        crit_cluster_ci_lo=lo, crit_cluster_ci_hi=hi,
                        pages_per_day=g.pages_per_day.mean(),
                        crit_mean_delay=g.crit_mean_delay.mean(),
                        crit_p95_delay=g.crit_p95_delay.mean(),
                        **{f"crit_recall_{t}m": g[f"crit_recall_{t}m"].mean() for t in (5, 15, 30)}))
    A = pd.DataFrame(agg)
    A.to_csv(OUT / "burnrate_fix_summary.csv", index=False)
    scen = PI.groupby(["method", "type"]).agg(
        n=("detected", "size"), recall=("detected", "mean"),
        mean_delay=("delay", "mean")).reset_index()
    scen.to_csv(OUT / "burnrate_fix_scenario.csv", index=False)
    print(A.round(3).to_string(index=False))
    print("\nScenario recall (key methods):")
    print(scen[scen.method.isin(["burn_old_90pct", "burn_workbook_98.5pct",
                                 "burn_workbook_98.5pct+override",
                                 "burn_availability_99.5pct"])].pivot(
        index="type", columns="method", values="recall").round(2).to_string())
    # gradual-degradation delay by method (for the buried-weakness fix)
    print("\nGradual degradation mean delay:")
    print(scen[scen.type == "gradual_degradation"][["method", "recall", "mean_delay"]]
          .round(1).to_string(index=False))


if __name__ == "__main__":
    main()
