# Alerting: The Cost of Silence

Reproducible simulation comparing static, dynamic, Apdex, SLO burn-rate, and hybrid alerting — precision, critical recall, deadline-aware detection, and paging cost.

Independent lab simulation. **No employer/production data, metrics, incidents, or architecture.**

Article: "What Did Your Quieter Pager Stop Telling You?"

## Rerun

Python 3.12. Dependencies: numpy, pandas, matplotlib, scipy.

```bash
git clone https://github.com/vinuthaprak/alerting-cost-of-silence.git
cd alerting-cost-of-silence
python3 simulate.py      # main experiment, ~20s
python3 revisions.py     # ablation, deadline-aware recall, matching sensitivity, unseen failures
python3 burnrate_fix.py  # fair Workbook burn-rate tiers vs old unfair config
```

Seeds: tuning 1000–1007, evaluation 2000–2019 (14 days each, 2-day warm-up excluded), held-out unseen failures 3000–3019. Thresholds tuned on tuning seeds only and frozen before evaluation.

Outputs are written to `results/` and `figures/`. Key files in this repo: `results/summary_table.md`, `results/ablation_summary.csv`, `results/burnrate_fix_summary.csv`, `figures/blog_pages_vs_timely.png`.

## Design

Workload and injected failures are generated before any alerting rule runs; incident ground truth is independent of alerts. Six strategies on identical telemetry, each with and without identical critical overrides. Matching: alert episodes merged within 15 minutes, true positive on overlap with incident window (+15min grace), recall per incident.

This is a simulation — absolute numbers will not transfer to a production system; the trade-offs are the point.
