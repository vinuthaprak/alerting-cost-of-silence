#!/usr/bin/env python3
"""
Top-5 reviewer revisions for "The Cost of Silence".
Independent lab simulation only; no employer/production data.
Reuses simulate.generate / episodes with frozen tuned params (config.json).

1. Ablation: each base method +/- identical critical overrides; hybrid no-override.
2. Deadline-aware recall (5/15/30m/eventually), critical vs noncritical delay,
   paired-delay (both-detected) selection-bias check, Wilson CI for critical recall,
   held-out unseen failure types with frozen rules.
3. Matching sensitivity: grace 0/5/15, post-resolution detections separate,
   pre-incident credit, one episode crediting multiple incidents,
   consistent-counting sensitivity sweep + pages/day vs critical-within-15m tradeoff.
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import simulate as sim

HERE = Path(__file__).parent
OUT = HERE / "results"; FIG = HERE / "figures"
PARAMS = json.load(open(OUT / "config.json"))["params"]
WARM = 2 * sim.MIN_PER_DAY
DAYS_EVAL = sim.DAYS - 2
EVAL_SEEDS = list(range(2000, 2020))

# ---------- conditions: original six + ablation variants ----------
def conditions_all(df, p):
    p95, err, apdex, vol = df.p95, df.err, df.apdex, df.volume
    base = sim.rolling_baseline(p95); vol_base = sim.rolling_baseline(vol)
    override = (err > 0.20) | (vol < 0.2 * vol_base) | (apdex < 0.50)
    c = {}
    c["M1_static"] = (p95 > 800) | (err > 0.05)
    c["M2_static_persist"] = c["M1_static"].rolling(5).sum() >= 5
    c["M3_dynamic"] = (p95 > base * p["dyn_mult"]) & (p95 > 600)
    c["M4_apdex"] = apdex.rolling(3).mean() < p["apdex_thr"]
    # Workbook multiwindow multi-burn-rate page tiers, 99% SLO (see simulate.py)
    c["M5_burnrate"] = sim.workbook_burn_page(df)
    impact = (1 - apdex.fillna(1)).clip(0, 1)
    deviation = np.log((p95 / base).clip(lower=0.2)).clip(0, 2) / 2
    err_s = (err / 0.10).clip(0, 1)
    vol_drop = (1 - vol / vol_base).clip(0, 1)
    score = 0.45 * impact + 0.25 * deviation.fillna(0) + 0.20 * err_s + 0.10 * vol_drop.fillna(0)
    c["M6_hybrid_no_override"] = score > p["hybrid_thr"]
    c["M6_hybrid"] = c["M6_hybrid_no_override"] | override
    # ablation: identical overrides added to each base method
    for base_name in ["M1_static", "M3_dynamic", "M4_apdex", "M5_burnrate"]:
        c[base_name + "+override"] = c[base_name] | override
    c["_override_only"] = override
    return {k: v.fillna(False).astype(bool).values for k, v in c.items()}

METHODS = ["M1_static", "M1_static+override", "M2_static_persist",
           "M3_dynamic", "M3_dynamic+override", "M4_apdex", "M4_apdex+override",
           "M5_burnrate", "M5_burnrate+override",
           "M6_hybrid_no_override", "M6_hybrid", "_override_only"]

# ---------- matching ----------
def match_incidents(eps, inc, grace=15):
    """Per incident: detected?, delay (first matching episode start - incident start,
    floored at 0 as in original), post_resolution_only?, pre_incident_start?"""
    out = []
    for x in inc:
        hits = [e for e in eps if e["start"] < x["end"] + grace and e["end"] > x["start"]]
        if hits:
            first = min(hits, key=lambda e: e["start"])
            out.append(dict(detected=True, delay=max(0, first["start"] - x["start"]),
                            raw_delay=first["start"] - x["start"],
                            post_resolution_only=all(e["start"] >= x["end"] for e in hits),
                            pre_incident=first["start"] < x["start"]))
        else:
            out.append(dict(detected=False, delay=np.nan, raw_delay=np.nan,
                            post_resolution_only=False, pre_incident=False))
    return out

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan, np.nan)
    ph = k / n; d = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / d
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return ph, max(0.0, centre - half), min(1.0, centre + half)

def evaluate_all(df, incidents, p, grace=15, methods=METHODS):
    conds = conditions_all(df, p)
    inc = [x for x in incidents if x["end"] > WARM]
    rows, per_inc = [], []
    for method in methods:
        eps = [e for e in sim.episodes(conds[method]) if e["end"] > WARM]
        def overlaps(e, x): return e["start"] < x["end"] + grace and e["end"] > x["start"]
        tp_eps = [e for e in eps if any(overlaps(e, x) for x in inc)]
        multi_credit_eps = sum(1 for e in eps if sum(1 for x in inc if overlaps(e, x)) > 1)
        m = match_incidents(eps, inc, grace)
        for x, mm in zip(inc, m):
            per_inc.append(dict(method=method, type=x["type"], severity=x["severity"],
                                start=x["start"], **mm))
        det = [mm["detected"] for mm in m]
        crit_idx = [i for i, x in enumerate(inc) if x["severity"] == "critical"]
        non_idx = [i for i, x in enumerate(inc) if x["severity"] != "critical"]
        def frac(idx, pred): return float(np.mean([pred(m[i]) for i in idx])) if idx else np.nan
        delays = [m[i]["delay"] for i in range(len(inc)) if m[i]["detected"]]
        cdelays = [m[i]["delay"] for i in crit_idx if m[i]["detected"]]
        ndelays = [m[i]["delay"] for i in non_idx if m[i]["detected"]]
        prec = len(tp_eps) / len(eps) if eps else 0.0
        rec = float(np.mean(det)) if inc else 0
        rows.append(dict(
            method=method, grace=grace, precision=prec, recall=rec,
            critical_recall=frac(crit_idx, lambda mm: mm["detected"]),
            f1=(2 * prec * rec / (prec + rec) if prec + rec else 0),
            pages_per_day=sum(e["pages"] for e in eps) / DAYS_EVAL,
            episodes=len(eps), incidents=len(inc), critical_incidents=len(crit_idx),
            critical_detected=sum(1 for i in crit_idx if m[i]["detected"]),
            critical_missed=sum(1 for i in crit_idx if not m[i]["detected"]),
            mean_delay=np.mean(delays) if delays else np.nan,
            p95_delay=np.percentile(delays, 95) if delays else np.nan,
            crit_mean_delay=np.mean(cdelays) if cdelays else np.nan,
            crit_p95_delay=np.percentile(cdelays, 95) if cdelays else np.nan,
            noncrit_mean_delay=np.mean(ndelays) if ndelays else np.nan,
            post_resolution_only=sum(1 for mm in m if mm["post_resolution_only"]),
            pre_incident_credit=sum(1 for mm in m if mm["pre_incident"]),
            multi_credit_episodes=multi_credit_eps,
            **{f"crit_recall_{t}m": frac(crit_idx, lambda mm, t=t: mm["detected"] and mm["delay"] <= t)
               for t in (5, 15, 30)},
            **{f"recall_{t}m": frac(list(range(len(inc))), lambda mm, t=t: mm["detected"] and mm["delay"] <= t)
               for t in (5, 15, 30)},
        ))
    return rows, per_inc

def aggregate(R, group_cols=("method",)):
    """Pool incidents across seeds for recall-type metrics; mean pages/precision."""
    out = []
    for keys, g in R.groupby(list(group_cols), sort=False):
        if not isinstance(keys, tuple): keys = (keys,)
        row = dict(zip(group_cols, keys))
        row.update(
            precision=g.precision.mean(), pages_per_day=g.pages_per_day.mean(),
            recall=g.recall.mean(), critical_recall=g.critical_recall.mean(), f1=g.f1.mean(),
            crit_n=int(g.critical_incidents.sum()), crit_k=int(g.critical_detected.sum()),
            crit_missed_per_run=g.critical_missed.mean(),
            mean_delay=g.mean_delay.mean(), p95_delay=g.p95_delay.mean(),
            crit_mean_delay=g.crit_mean_delay.mean(), crit_p95_delay=g.crit_p95_delay.mean(),
            noncrit_mean_delay=g.noncrit_mean_delay.mean(),
            post_resolution_only_per_run=g.post_resolution_only.mean(),
            pre_incident_credit_per_run=g.pre_incident_credit.mean(),
            multi_credit_episodes_per_run=g.multi_credit_episodes.mean(),
        )
        ph, lo, hi = wilson(row["crit_k"], row["crit_n"])
        row.update(crit_recall_pooled=ph, crit_wilson_lo=lo, crit_wilson_hi=hi)
        for t in (5, 15, 30):
            row[f"crit_recall_{t}m"] = g[f"crit_recall_{t}m"].mean()
            row[f"recall_{t}m"] = g[f"recall_{t}m"].mean()
        out.append(row)
    return pd.DataFrame(out)

# ---------- held-out unseen failure types ----------
UNSEEN_TYPES = [
    # name, duration, severity, latency_mult, error_add, volume_mult
    ("connection_pool_exhaustion", (45, 150), "critical", 2.8, 0.08, 1.0),
    ("dns_failure",                (20, 90),  "critical", 1.3, 0.40, 0.70),
    ("partial_auth_failure",       (60, 240), "critical", 1.10, 0.12, 0.95),  # segment-like
    ("upstream_routing_failure",   (30, 120), "critical", 1.5, 0.10, 0.30),
    ("wrong_but_fast_responses",   (60, 240), "critical", 0.70, 0.0, 1.0),   # fast, "successful", wrong
]

def generate_unseen(seed):
    """Same generator, but incident plan drawn ONLY from unseen types.
    Rules/params frozen from development; nothing retuned."""
    orig = sim.INCIDENT_TYPES
    sim.INCIDENT_TYPES = UNSEEN_TYPES
    try:
        return sim.generate(seed)
    finally:
        sim.INCIDENT_TYPES = orig

def main():
    print("frozen params:", PARAMS)
    cache = {s: sim.generate(s) for s in EVAL_SEEDS}

    # --- 1+2: ablation + deadline-aware on eval seeds, grace 15 (original) ---
    rows, per_inc = [], []
    for s in EVAL_SEEDS:
        df, inc, _ = cache[s]
        r, pi = evaluate_all(df, inc, PARAMS, grace=15)
        for x in r: x["seed"] = s
        for x in pi: x["seed"] = s
        rows += r; per_inc += pi
    R = pd.DataFrame(rows); PI = pd.DataFrame(per_inc)
    R.to_csv(OUT / "ablation_per_seed.csv", index=False)
    PI.to_csv(OUT / "ablation_per_incident.csv", index=False)
    A = aggregate(R)
    A.to_csv(OUT / "ablation_summary.csv", index=False)
    print("\n== ABLATION + DEADLINE (eval seeds 2000-2019, grace 15) ==")
    print(A[["method", "precision", "recall", "critical_recall", "crit_k", "crit_n",
             "crit_wilson_lo", "crit_wilson_hi", "pages_per_day",
             "crit_recall_5m", "crit_recall_15m", "crit_recall_30m",
             "crit_mean_delay", "crit_p95_delay", "noncrit_mean_delay"]].round(3).to_string(index=False))

    # paired delay: incidents detected by BOTH hybrid and static (selection bias)
    piv = PI.pivot_table(index=["seed", "start", "type", "severity"], columns="method",
                         values="delay", aggfunc="first")
    paired = []
    for other in ["M1_static", "M3_dynamic", "M4_apdex", "M5_burnrate", "M6_hybrid_no_override"]:
        both = piv.dropna(subset=["M6_hybrid", other])
        paired.append(dict(pair=f"M6_hybrid vs {other}", n_both_detected=len(both),
                           hybrid_mean_delay_both=both["M6_hybrid"].mean(),
                           other_mean_delay_both=both[other].mean(),
                           hybrid_only_detected=int((piv["M6_hybrid"].notna() & piv[other].isna()).sum()),
                           other_only_detected=int((piv[other].notna() & piv["M6_hybrid"].isna()).sum())))
    P = pd.DataFrame(paired); P.to_csv(OUT / "paired_delay.csv", index=False)
    print("\n== PAIRED DELAY (both-detected) =="); print(P.round(1).to_string(index=False))

    # strict bound: an episode that started BEFORE the incident earns no credit
    # (conservative: ignores that a later repeat page might still notify)
    PI["strict_detected"] = PI.detected & ~PI.pre_incident
    strict = PI.groupby(["method", "severity"]).agg(
        n=("detected", "size"), recall=("detected", "mean"),
        strict_recall=("strict_detected", "mean"),
        pre_incident_credits=("pre_incident", "sum")).reset_index()
    strict.to_csv(OUT / "strict_matching.csv", index=False)
    print("\n== STRICT MATCHING BOUND (no pre-incident credit) ==")
    print(strict.round(3).to_string(index=False))

    # --- 3: matching sensitivity grace 0/5/15 ---
    grows = []
    for grace in (0, 5, 15):
        for s in EVAL_SEEDS:
            df, inc, _ = cache[s]
            r, _ = evaluate_all(df, inc, PARAMS, grace=grace)
            grows += r
    G = aggregate(pd.DataFrame(grows), ("method", "grace"))
    G.to_csv(OUT / "matching_sensitivity.csv", index=False)
    print("\n== MATCHING SENSITIVITY ==")
    print(G[["method", "grace", "precision", "recall", "critical_recall",
             "post_resolution_only_per_run", "pre_incident_credit_per_run",
             "multi_credit_episodes_per_run"]].round(3).to_string(index=False))

    # --- 2b: held-out unseen failure types, frozen rules, fresh seeds ---
    urows, uper = [], []
    for s in range(3000, 3020):
        df, inc, _ = generate_unseen(s)
        r, pi = evaluate_all(df, inc, PARAMS, grace=15)
        for x in r: x["seed"] = s
        urows += r; uper += pi
    U = aggregate(pd.DataFrame(urows)); U.to_csv(OUT / "unseen_summary.csv", index=False)
    UP = pd.DataFrame(uper)
    scen_u = UP.groupby(["method", "type"]).agg(n=("detected", "size"),
               recall=("detected", "mean"), mean_delay=("delay", "mean")).reset_index()
    scen_u.to_csv(OUT / "unseen_scenario_recall.csv", index=False)
    print("\n== HELD-OUT UNSEEN FAILURE TYPES (seeds 3000-3019, frozen rules) ==")
    print(U[["method", "precision", "recall", "critical_recall", "crit_k", "crit_n",
             "pages_per_day", "crit_recall_15m", "crit_mean_delay"]].round(3).to_string(index=False))
    print(scen_u[scen_u.method.isin(["M1_static", "M5_burnrate+override", "M6_hybrid", "M6_hybrid_no_override"])]
          .round(2).to_string(index=False))

    # --- 3b: consistent-counting sensitivity sweep (same merging/matching/pages) ---
    sweeps = dict(hybrid_thr=([0.18, 0.22, 0.26, 0.30, 0.34, 0.38, 0.44], "M6_hybrid"),
                  apdex_thr=([0.75, 0.80, 0.85, 0.88, 0.90, 0.93], "M4_apdex"),
                  dyn_mult=([1.4, 1.6, 1.8, 2.0, 2.3], "M3_dynamic"),
                  )  # burn-rate tiers are Workbook-fixed; no threshold sweep
    srows = []
    for param, (vals, method) in sweeps.items():
        for v in vals:
            p = dict(PARAMS); p[param] = v; rr = []
            for s in EVAL_SEEDS[:10]:
                df, inc, _ = cache[s]
                r, _ = evaluate_all(df, inc, p, grace=15, methods=[method])
                rr += r
            agg = aggregate(pd.DataFrame(rr)).iloc[0]
            srows.append(dict(param=param, value=v, method=method,
                              pages_per_day=agg.pages_per_day, precision=agg.precision,
                              recall=agg.recall, critical_recall=agg.critical_recall,
                              crit_recall_15m=agg.crit_recall_15m))
    S = pd.DataFrame(srows); S.to_csv(OUT / "sensitivity_consistent.csv", index=False)
    print("\n== SENSITIVITY (consistent counting, seeds 2000-2009) ==")
    print(S.round(3).to_string(index=False))

    # --- figures ---
    # Fig: pages/day vs critical recall within 15m (ablation + sweep points)
    fig, ax = plt.subplots(figsize=(9, 6))
    for _, r in A.iterrows():
        ax.scatter(r.pages_per_day, r.crit_recall_15m, s=70)
        ax.annotate(r.method.replace("_", " "), (r.pages_per_day, r.crit_recall_15m),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    for method, g in S.groupby("method"):
        ax.plot(g.pages_per_day, g.crit_recall_15m, "--", alpha=0.5, label=f"{method} sweep")
    ax.set_xlabel("Pages per day"); ax.set_ylabel("Critical recall within 15 min")
    ax.set_title("Interruption burden vs timely critical detection\n(eval seeds; dashed = threshold sweeps, consistent counting)")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG / "tradeoff_pages_vs_timely_critical.png", dpi=150); plt.close()

    # Fig: paging reduction vs critical recall (ablation)
    static_pages = A[A.method == "M1_static"].pages_per_day.iloc[0]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for _, r in A.iterrows():
        ax.scatter(100 * (1 - r.pages_per_day / static_pages), r.critical_recall, s=70)
        ax.annotate(r.method.replace("_", " "), (100 * (1 - r.pages_per_day / static_pages), r.critical_recall),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Paging reduction vs static (%)"); ax.set_ylabel("Critical recall (eventual)")
    ax.set_title("Paging reduction vs critical recall — ablation variants included")
    ax.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(FIG / "ablation_paging_vs_critical.png", dpi=150); plt.close()

    # Fig: gradual degradation timeline (one eval seed, illustrative)
    for s in EVAL_SEEDS:
        df, inc, _ = cache[s]
        grad = [x for x in inc if x["type"] == "gradual_degradation" and x["end"] > WARM]
        if grad: break
    x0 = grad[0]; lo, hi = x0["start"] - 120, x0["end"] + 120
    conds = conditions_all(df, PARAMS)
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    t = np.arange(lo, hi)
    axes[0].plot(t, df.p95.values[lo:hi], label="p95 latency (ms)")
    axes[0].plot(t, sim.rolling_baseline(df.p95).values[lo:hi], label="dynamic baseline (24h median, lagged 1h)")
    axes[0].axhline(800, color="r", ls="--", label="static threshold 800ms")
    axes[1].plot(t, df.apdex.values[lo:hi], label="Apdex")
    axes[1].axhline(PARAMS["apdex_thr"], color="r", ls="--", label=f"Apdex alert < {PARAMS['apdex_thr']}")
    axes[2].plot(t, df.err.values[lo:hi] * 100, label="error rate %")
    for ax in axes:
        ax.axvspan(x0["start"], x0["end"], color="orange", alpha=0.15)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    for i, m in enumerate(["M1_static", "M3_dynamic", "M4_apdex", "M6_hybrid"]):
        eps = [e for e in sim.episodes(conds[m]) if e["end"] > x0["start"] and e["start"] < x0["end"] + 15]
        if eps:
            axes[0].axvline(eps[0]["start"], color=f"C{i+3}", ls=":",
                            label=f"{m} first alert (+{max(0, eps[0]['start']-x0['start'])}m)")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].set_title(f"Gradual degradation timeline (seed {s}, illustrative single run; orange = incident)")
    axes[2].set_xlabel("Minute of simulation")
    plt.tight_layout(); plt.savefig(FIG / "gradual_degradation_timeline.png", dpi=150); plt.close()
    print(f"\ngradual timeline seed={s} incident {x0}")
    print("done -> results/ablation_*, deadline in ablation_summary, matching_sensitivity, unseen_*, sensitivity_consistent, paired_delay; figures/tradeoff*, ablation*, gradual*")

if __name__ == "__main__":
    main()
