#!/usr/bin/env python3
"""
User-impact-aware adaptive alerting: controlled simulation study.
Fully independent lab simulation. No employer/production data.

Design (anti-circularity): underlying workload + injected failures are generated
FIRST, with independent incident ground truth. Six alerting strategies then run
on identical telemetry. Thresholds for tunable methods are selected on tuning
seeds only; reported metrics are from disjoint evaluation seeds.

Minute resolution, 14 simulated days per run.
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

OUT = Path(__file__).parent / "results"; FIG = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
MIN_PER_DAY = 1440; DAYS = 14; N = MIN_PER_DAY * DAYS
APDEX_T = 500.0  # ms; tolerating band T..4T

INCIDENT_TYPES = [
    # name, duration_min range, severity, latency_mult, error_add, volume_mult
    ("cpu_saturation",      (60,180),  "critical",     2.6, 0.02, 1.0),
    ("gradual_degradation", (360,600), "critical",     3.0, 0.01, 1.0),  # ramp
    ("db_latency",          (45,150),  "critical",     3.2, 0.01, 1.0),
    ("dependency_timeout",  (30,120),  "critical",     2.0, 0.15, 0.95),
    ("deployment_regression",(480,900),"noncritical",  1.8, 0.03, 1.0),
    ("network_latency",     (60,240),  "noncritical",  1.7, 0.005,1.0),
    ("regional_outage",     (60,240),  "critical",     1.15,0.10, 0.92), # 10% segment down, diluted globally
    ("complete_outage",     (20,90),   "critical",     4.0, 0.90, 0.4),
    ("traffic_disappearance",(30,120), "critical",     1.0, 0.0,  0.02),
]
BENIGN_TYPES = [
    ("flash_sale",    (60,180), 1.45, 0.004, 3.0),
    ("batch_job",     (30,90),  1.6,  0.002, 1.1),
    ("pod_restart",   (3,10),   2.2,  0.01,  0.95),
    ("benign_deploy", (15,45),  1.35, 0.005, 1.0),
]

def lognorm_cdf(x, median, sigma):
    return stats.norm.cdf((np.log(x)-np.log(median))/sigma)

def generate(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(N); hour = (t % MIN_PER_DAY)/60.0
    # diurnal volume: base 800 req/min, peak midday, trough night
    volume = 800*(0.45 + 0.55*np.exp(-((hour-13)**2)/(2*4.5**2))) 
    volume *= rng.lognormal(0, 0.08, N)
    weekly = 1 - 0.25*((t//MIN_PER_DAY) % 7 >= 5)
    volume *= weekly
    lat_med = 220*(1 + 0.35*np.exp(-((hour-13)**2)/(2*4.0**2)))  # peak-load latency rise
    lat_med = lat_med * rng.lognormal(0, 0.07, N)
    sigma = np.full(N, 0.55)
    err = np.clip(rng.normal(0.004, 0.0015, N), 0, None)

    incidents, benign = [], []
    occupied = np.zeros(N, bool)
    def place(dur):
        for _ in range(200):
            s = int(rng.integers(2*MIN_PER_DAY, N-dur-60))
            if not occupied[s:s+dur].any():
                occupied[s:s+dur] = True; return s
        return None
    # ~2 incidents/day, each type at least once per run where possible
    plan = [x[0] for x in INCIDENT_TYPES] + list(rng.choice([x[0] for x in INCIDENT_TYPES], size=16))
    spec = {x[0]: x for x in INCIDENT_TYPES}
    for name in plan:
        _, (lo,hi), sev, lm, ea, vm = spec[name]
        dur = int(rng.integers(lo, hi)); s = place(dur)
        if s is None: continue
        e = s+dur
        if name == "gradual_degradation":
            ramp = np.linspace(1.0, lm, dur)
            lat_med[s:e] *= ramp; err[s:e] += ea*np.linspace(0,1,dur)
        else:
            lat_med[s:e] *= lm * rng.lognormal(0,0.05,dur); err[s:e] += ea
        volume[s:e] *= vm
        incidents.append(dict(type=name, start=int(s), end=int(e), severity=sev))
    bspec = {x[0]: x for x in BENIGN_TYPES}
    for name in list(rng.choice([x[0] for x in BENIGN_TYPES], size=28)):
        _, (lo,hi), lm, ea, vm = bspec[name]
        dur = int(rng.integers(lo,hi)); s = place(dur)
        if s is None: continue
        e=s+dur; lat_med[s:e]*=lm; err[s:e]+=ea; volume[s:e]*=vm
        benign.append(dict(type=name,start=int(s),end=int(e)))
    err = np.clip(err,0,0.99)
    # telemetry derived from request outcomes
    p95 = lat_med*np.exp(1.645*sigma)*rng.lognormal(0,0.05,N)
    satisfied = lognorm_cdf(APDEX_T, lat_med, sigma)
    tolerating = lognorm_cdf(4*APDEX_T, lat_med, sigma)-satisfied
    apdex = satisfied + 0.5*tolerating
    apdex = np.clip(apdex + rng.normal(0,0.008,N),0,1)
    # Legacy SLO good event: success AND latency <= T (500ms). Retained only so
    # burnrate_fix.py can reproduce the old, unfair burn-rate configuration.
    good_ratio = satisfied*(1-err)
    # Fixed SLO good event: success AND latency <= 1000ms, against a 98.5% SLO
    # (1.5% error budget). Healthy bad ratio is ~1.2% request-weighted, so normal
    # burn is ~0.8 and the Workbook paging tiers (14.4x, 6x) are reachable.
    # The old 90%-good/500ms SLO capped burn at 10x, so 14.4x could never fire.
    good_slo = lognorm_cdf(1000.0, lat_med, sigma)*(1-err)
    df = pd.DataFrame(dict(t=t, volume=volume, p95=p95, err=err, apdex=apdex,
                           good=good_ratio, good_slo=good_slo))
    # low/no traffic: Apdex statistically unstable -> mark NaN below 30 req/min
    df.loc[df.volume<30, ["apdex"]] = np.nan
    return df, sorted(incidents,key=lambda x:x["start"]), benign

def rolling_baseline(s, window=1440, lag=60):
    return s.shift(lag).rolling(window, min_periods=360).median()

def _weighted_bad_ratio(df, bad, window):
    # request-weighted bad ratio over a rolling window (Workbook SLI is per-request)
    num = (df.volume*bad).rolling(window).sum()
    den = df.volume.rolling(window).sum()
    return num/den

def workbook_burn_page(df, budget=0.015, bad=None):
    if bad is None: bad = 1-df.good_slo
    burn = {w: _weighted_bad_ratio(df, bad, w)/budget for w in (5,30,60,360)}
    return ((burn[60]>14.4)&(burn[5]>14.4)) | ((burn[360]>6)&(burn[30]>6))

def workbook_burn_ticket(df, budget=0.015, bad=None):
    if bad is None: bad = 1-df.good_slo
    burn = {w: _weighted_bad_ratio(df, bad, w)/budget for w in (120,360,1440,4320)}
    return ((burn[1440]>3)&(burn[120]>3)) | ((burn[4320]>1)&(burn[360]>1))

def conditions(df, p):
    p95, err, apdex, vol = df.p95, df.err, df.apdex, df.volume
    base = rolling_baseline(p95)
    vol_base = rolling_baseline(vol)
    c = {}
    c["M1_static"] = (p95>800)|(err>0.05)
    raw = c["M1_static"]
    c["M2_static_persist"] = raw.rolling(5).sum()>=5
    c["M3_dynamic"] = (p95 > base*p["dyn_mult"]) & (p95>600)
    c["M4_apdex"] = apdex.rolling(3).mean() < p["apdex_thr"]
    # M5: Google SRE Workbook multiwindow, multi-burn-rate PAGE tiers [1, Table 5-8]
    # against a 98.5% SLO (success and <=1000ms; 1.5% budget; healthy bad ratio ~1.2%, so healthy burn ~0.8), request-weighted:
    #   page: burn 14.4 over 1h AND 5m  (2% of 30-day budget in 1h)
    #   page: burn 6    over 6h AND 30m (5% of budget in 6h)
    # Ticket tiers (3x 1d/2h, 1x 3d/6h) do not page, so they are not counted
    # as pages here; burnrate_fix.py reports them separately.
    c["M5_burnrate"] = workbook_burn_page(df)
    # hybrid score
    impact = (1-apdex.fillna(1)).clip(0,1)
    deviation = np.log((p95/base).clip(lower=0.2)).clip(0,2)/2
    err_s = (err/0.10).clip(0,1)
    vol_drop = (1-vol/vol_base).clip(0,1)
    score = 0.45*impact + 0.25*deviation.fillna(0) + 0.20*err_s + 0.10*vol_drop.fillna(0)
    override = (err>0.20)|(vol < 0.2*vol_base)|(apdex<0.50)
    c["M6_hybrid"] = (score>p["hybrid_thr"])|override
    return {k: v.fillna(False).astype(bool).values for k,v in c.items()}

def episodes(cond, repeat_min=60, merge_gap=15):
    """Page at episode start, repeat every repeat_min while firing.
    Episodes separated by <=merge_gap minutes are merged (notification grouping /
    flap suppression), so brief condition flicker is one incident notification."""
    eps=[]; i=0; n=len(cond)
    while i<n:
        if cond[i]:
            s=i
            while i<n and cond[i]: i+=1
            e=i; pages=1+int((e-s-1)//repeat_min)
            eps.append(dict(start=int(s),end=int(e),pages=pages))
        else: i+=1
    merged=[]
    for e in eps:
        if merged and e["start"]-merged[-1]["end"]<=merge_gap:
            merged[-1]["end"]=e["end"]
            merged[-1]["pages"]=1+int((merged[-1]["end"]-merged[-1]["start"]-1)//repeat_min)
        else: merged.append(dict(e))
    return merged

def evaluate(df, incidents, p):
    conds = conditions(df,p); rows=[]; per_type=[]
    for method, cond in conds.items():
        eps = episodes(cond)
        # ignore first 2 days (baseline warm-up) for both alerts and incidents
        warm = 2*MIN_PER_DAY
        eps = [e for e in eps if e["end"]>warm]
        inc = [x for x in incidents if x["end"]>warm]
        def overlaps(e,x): return e["start"] < x["end"]+15 and e["end"] > x["start"]
        tp_eps = [e for e in eps if any(overlaps(e,x) for x in inc)]
        detected, delays = [], []
        for x in inc:
            hits=[e for e in eps if overlaps(e,x)]
            detected.append(bool(hits))
            if hits: delays.append(max(0,min(e["start"] for e in hits)-x["start"]))
            per_type.append(dict(method=method,type=x["type"],severity=x["severity"],detected=bool(hits),
                                 delay=(max(0,min(e["start"] for e in hits)-x["start"]) if hits else np.nan)))
        crit=[x for x in inc if x["severity"]=="critical"]
        crit_det=[d for d,x in zip(detected,inc) if x["severity"]=="critical"]
        pages=sum(e["pages"] for e in eps); days=DAYS-2
        prec=len(tp_eps)/len(eps) if eps else 0.0
        rec=np.mean(detected) if inc else 0; crec=np.mean(crit_det) if crit else 0
        f1=2*prec*rec/(prec+rec) if prec+rec else 0
        rows.append(dict(method=method,precision=prec,recall=rec,critical_recall=crec,f1=f1,
            pages_per_day=pages/days, episodes=len(eps), fp_episodes=len(eps)-len(tp_eps),
            incidents=len(inc), missed=len(inc)-sum(detected),
            critical_missed=len(crit)-sum(crit_det),
            mean_delay=np.mean(delays) if delays else np.nan,
            p95_delay=np.percentile(delays,95) if delays else np.nan,
            dup_per_incident=(len(tp_eps)/sum(detected) if sum(detected) else np.nan)))
    return rows, per_type

DEFAULT = dict(dyn_mult=1.8, apdex_thr=0.85, hybrid_thr=0.32)  # burn-rate tiers are Workbook-fixed, not tuned

def tune():
    """Grid-select tunable thresholds on tuning seeds 1000-1007 only, by F1."""
    grids = dict(dyn_mult=[1.5,1.8,2.1], apdex_thr=[0.80,0.85,0.90],
                 hybrid_thr=[0.26,0.32,0.38])
    data=[generate(s) for s in range(1000,1008)]
    best=dict(DEFAULT)
    # tune one parameter at a time (coordinate ascent, documented)
    method_of=dict(dyn_mult="M3_dynamic",apdex_thr="M4_apdex",hybrid_thr="M6_hybrid")
    for param, vals in grids.items():
        scores=[]
        for v in vals:
            p=dict(best); p[param]=v; f1s=[]
            for df,inc,_ in data:
                rows,_=evaluate(df,inc,p)
                f1s.append([r["f1"] for r in rows if r["method"]==method_of[param]][0])
            scores.append(np.mean(f1s))
        best[param]=vals[int(np.argmax(scores))]
    return best

def ci95(x):
    x=np.asarray(x,float); x=x[~np.isnan(x)]
    if len(x)<2: return (float(np.mean(x)) if len(x) else np.nan,)*3
    m=x.mean(); h=1.96*x.std(ddof=1)/np.sqrt(len(x)); return m,m-h,m+h

def main():
    params=tune(); print("tuned params (tuning seeds only):",params)
    all_rows=[]; all_types=[]
    for seed in range(2000,2020):  # evaluation seeds, disjoint from tuning
        df,inc,ben=generate(seed)
        rows,pt=evaluate(df,inc,params)
        for r in rows: r["seed"]=seed
        all_rows+=rows; all_types+=pt
    R=pd.DataFrame(all_rows); R.to_csv(OUT/"per_seed_metrics.csv",index=False)
    T=pd.DataFrame(all_types); T.to_csv(OUT/"per_incident_detection.csv",index=False)
    summary=[]
    static_pages=R[R.method=="M1_static"].pages_per_day.mean()
    for method,g in R.groupby("method",sort=False):
        row=dict(method=method)
        for col in ["precision","recall","critical_recall","f1","pages_per_day","mean_delay","p95_delay","dup_per_incident","critical_missed"]:
            m,lo,hi=ci95(g[col]); row[col]=m; row[col+"_ci_lo"]=lo; row[col+"_ci_hi"]=hi
        row["paging_reduction_vs_static"]=1-row["pages_per_day"]/static_pages
        summary.append(row)
    S=pd.DataFrame(summary); S.to_csv(OUT/"summary_metrics.csv",index=False)
    # scenario breakdown
    scen=T.groupby(["method","type"]).agg(n=("detected","size"),recall=("detected","mean"),
        mean_delay=("delay","mean")).reset_index()
    scen.to_csv(OUT/"scenario_recall.csv",index=False)
    # sensitivity: hybrid + apdex thresholds on eval seeds (analysis, not selection)
    sens=[]
    for param,vals in dict(hybrid_thr=[0.22,0.26,0.32,0.38,0.44],apdex_thr=[0.75,0.80,0.85,0.90,0.93],dyn_mult=[1.4,1.6,1.8,2.0,2.3]).items():
        for v in vals:
            p=dict(params); p[param]=v; rr=[]
            for seed in range(2000,2010):
                df,inc,_=generate(seed); rows,_=evaluate(df,inc,p); rr+=rows
            d=pd.DataFrame(rr)
            for method,g in d.groupby("method"):
                sens.append(dict(param=param,value=v,method=method,precision=g.precision.mean(),
                    recall=g.recall.mean(),critical_recall=g.critical_recall.mean(),pages_per_day=g.pages_per_day.mean()))
    pd.DataFrame(sens).to_csv(OUT/"sensitivity.csv",index=False)
    json.dump(dict(params=params,tuning_seeds=list(range(1000,1008)),eval_seeds=list(range(2000,2020)),
        days_per_run=DAYS,warmup_days=2,apdex_T_ms=APDEX_T),open(OUT/"config.json","w"),indent=2)
    # markdown table
    lines=["| Method | Precision | Recall | Critical recall | F1 | Pages/day | Paging Δ vs static | Mean delay (min) | p95 delay | Critical missed/run |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for _,r in S.iterrows():
        lines.append(f"| {r.method} | {r.precision:.2f} | {r.recall:.2f} | {r.critical_recall:.2f} | {r.f1:.2f} | {r.pages_per_day:.1f} | {-r.paging_reduction_vs_static:+.0%} | {r.mean_delay:.0f} | {r.p95_delay:.0f} | {r.critical_missed:.1f} |")
    (OUT/"summary_table.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
    # charts
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    x=np.arange(len(S))
    axes[0].bar(x,S.precision,label="Precision"); axes[0].bar(x,S.recall,alpha=.6,label="Recall")
    axes[0].bar(x,S.critical_recall,alpha=.6,label="Critical recall")
    axes[0].set_xticks(x,[m.split('_')[0] for m in S.method]); axes[0].set_ylim(0,1); axes[0].legend(); axes[0].set_title("Precision / recall (eval seeds, mean)")
    axes[1].bar(x,S.pages_per_day); axes[1].set_xticks(x,[m.split('_')[0] for m in S.method]); axes[1].set_title("Pages per day")
    axes[2].bar(x,S.mean_delay); axes[2].set_xticks(x,[m.split('_')[0] for m in S.method]); axes[2].set_title("Mean detection delay (min)")
    plt.tight_layout(); plt.savefig(FIG/"method_comparison.png",dpi=150); plt.close()
    piv=scen.pivot(index="type",columns="method",values="recall")
    fig,ax=plt.subplots(figsize=(10,6)); im=ax.imshow(piv.values,vmin=0,vmax=1,cmap="RdYlGn")
    ax.set_xticks(range(len(piv.columns)),[c.split('_')[0] for c in piv.columns])
    ax.set_yticks(range(len(piv.index)),piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]): ax.text(j,i,f"{piv.values[i,j]:.2f}",ha="center",va="center",fontsize=8)
    ax.set_title("Incident recall by scenario"); plt.colorbar(im); plt.tight_layout()
    plt.savefig(FIG/"scenario_recall_heatmap.png",dpi=150); plt.close()
    print("done")

if __name__=="__main__": main()
