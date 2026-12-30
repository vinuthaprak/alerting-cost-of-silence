# The Cost of Silence — adaptive alerting experiment

Independent lab simulation. **No employer/production data, metrics, incidents, or architecture.**
Nothing here has been published or pitched.

## Rerun
```bash
cd workspace/articles-eb1a/research-alerting
python3 simulate.py   # numpy, pandas, matplotlib, scipy; ~20s
```
Outputs: `results/summary_metrics.csv`, `per_seed_metrics.csv`,
`per_incident_detection.csv`, `scenario_recall.csv`, `sensitivity.csv`,
`summary_table.md`, `config.json`; charts in `figures/`.

## Reviewer revisions (top-5)
```bash
python3 revisions.py   # ~25s; frozen tuned params from results/config.json
```
Ablation (identical critical overrides on each base method; hybrid without
overrides; overrides only), deadline-aware recall (5/15/30m, critical and all),
paired-delay selection-bias check, Wilson CI for critical recall, held-out
unseen failure types (seeds 3000–3019, rules frozen), matching sensitivity
(grace 0/5/15, post-resolution, pre-incident credit, multi-credit episodes,
strict no-pre-incident-credit bound), and consistent-counting threshold sweeps.
Outputs: `results/ablation_summary.csv`, `ablation_per_seed.csv`,
`ablation_per_incident.csv`, `paired_delay.csv`, `matching_sensitivity.csv`,
`strict_matching.csv`, `unseen_summary.csv`, `unseen_scenario_recall.csv`,
`sensitivity_consistent.csv`; figures `ablation_paging_vs_critical.png`,
`tradeoff_pages_vs_timely_critical.png`, `gradual_degradation_timeline.png`.

## Design (fixes the peer-review flaws)
1. **Workload first, alerts second.** Diurnal/weekly request volume, lognormal
   latency, benign events (flash sale, batch job, pod restart, benign deploy)
   and injected failures are generated before any alerting rule runs.
   Incident ground truth (start/end/severity/type) is independent of alerts —
   no assumed "actionable probability" per category, so the result is not
   the generator's assumptions read back.
2. **Tuning ≠ evaluation.** Thresholds selected by F1 (coordinate ascent) on
   seeds 1000–1007; all reported metrics from disjoint seeds 2000–2019,
   14 days each, first 2 days warm-up excluded. 95% CIs across seeds in CSV.
3. **Six strategies, identical telemetry:** M1 static (p95>800ms or err>5%),
   M2 static+5min persistence, M3 rolling dynamic (p95 > 1.8× 24h median
   baseline lagged 1h, and >600ms), M4 Apdex (3-min mean < tuned 0.80;
   Apdex_T=(satisfied+0.5·tolerating)/total, T=500ms, tolerating T–4T),
   M5 Workbook multiwindow multi-burn-rate PAGE tiers (14.4x 1h/5m or
   6x 6h/30m; 98.5% SLO success & ≤1000ms, request-weighted; ticket tiers
   reported separately in burnrate_fix.py — the old 90%-good config was
   unfair, max burn 10x, and is reproduced there for comparison), M6 hybrid score (0.45·(1−Apdex)+0.25·deviation+
   0.20·error+0.10·volume-drop > 0.26, OR critical override: err>20%,
   volume <20% of baseline, or Apdex<0.50).
4. **Matching:** an alert episode (flaps ≤15min merged; repeat page hourly)
   is a true positive if it overlaps an incident window (+15min grace).
   Recall is per-incident, so 10 alerts for one outage count once.
   Precision is per-episode. Detection delay = first overlapping episode
   start − incident start.
5. **Scenarios:** cpu_saturation, gradual_degradation (ramp), db_latency,
   dependency_timeout, deployment_regression, network_latency,
   regional_outage (10% segment, diluted globally), complete_outage,
   traffic_disappearance; benign flash_sale/batch_job/pod_restart/benign_deploy.

## Honest limits
Simulation only: effect sizes, noise, and incident mix are assumptions;
absolute numbers will not transfer to any real system. Relative method
trade-offs and failure modes are the claim. No human alert-fatigue
measurement — conclusions are about paging burden/noise, not fatigue.
Hybrid weights are hand-set, not learned; novelty vs prior work is
unestablished pending literature review. See manuscript threats section.

## Files
- `blog-version.md` — ~1,000-word IEEE Computer Society Tech News version.
- `manuscript-draft.md` — fuller IEEE Software version.
- `burnrate_fix.py` — old vs Workbook burn-rate, ticket tiers, availability-SLI variant, cluster bootstrap.
