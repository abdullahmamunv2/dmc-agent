# Checks every result must pass

Run from the repo root. Each exits 1 on failure.

| Check | Catches | Run |
|---|---|---|
| `metrics_consistent.py` | R² / RPD pairs that cannot both be true (typed numbers) | `python research-pack/checks/metrics_consistent.py results.json` |
| `selection_rule.py` | winner not picked on validation, PLSR capped below 30 LVs, unequal tuning budgets | `python research-pack/checks/selection_rule.py candidates.json` |
| `stage_breakdown.py` | pooled score hiding within-stage failure (prints model vs stage-mean oracle per stage) | `python research-pack/checks/stage_breakdown.py preds.csv` |

Input formats are in each script's docstring. Standard library only.

`examples/` holds the earlier report's own numbers. Both checks fail on them,
on purpose:
- `metrics_consistent.py examples/report_benchmark.json`: 7 of 15 rows inconsistent.
- `selection_rule.py examples/report_selection.json`: the "Qwen champion"
  had the worst validation RMSE of the CNNs, PLSR was capped at 10 LVs, and
  the budgets were unequal.

Reference run (PLSR, SNV + SG1, LV chosen on val = 29, fit on cal + val, test
N = 37): pooled RMSE 0.108, R² 0.86. Within every stage the model's RMSE is
2–40× the stage-mean oracle's.
