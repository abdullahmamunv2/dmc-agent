# Project code to call (instead of rewriting it)

| Need | Use |
|---|---|
| Preprocessing (raw, snv, msc, sg_smooth, sg_deriv1, snv_sg1, msc_sg1) | `agentic_dmc/scientific_tools/preprocessing.py` → `PreprocessingTool(method).fit(X_cal).transform(X)` (MSC reference fitted on calibration only) |
| Cube → mushroom mask | `agentic_dmc/scientific_tools/segmentation.py` → `SegmentationTool.segment_cube(cube, method="noise_floor", band_idx=100)` |
| Mask → mean ROI spectrum (glare dropped) | `agentic_dmc/scientific_tools/extraction.py` → `ExtractionTool.extract_spectrum(cube, mask)` |
| Per-pixel DMC map | `agentic_dmc/scientific_tools/spatial.py` → `SpatialTool.generate_spatial_maps(...)` |
| Regression metrics | `agentic_dmc/evaluation/metrics.py` → `compute_regression_metrics(y_true, y_pred)` |
| Single-access holdout | `agentic_dmc/orchestration/guarded_accessor.py` → `GuardedHoldoutAccessor` |
| 1D-CNN | `agentic_dmc/scientific_tools/modeling.py` → `CNN1D` |
| Stage-aware baselines (nested CV, oracle, within-stage R²) | `analysis/check_baselines.py SpectroFood_dataset.csv out.json` (about 1 min) |

Do not use `ModelingTool.train_plsr` as a baseline as it stands: it caps
`max_lv=10`. Do not use `ModelingTool.train_cnn1d`'s `rmsecv`: it is the
validation RMSE of the early-stopping set, not a cross-validated score.

The old agent layer (`agents/`, `agentic_dmc/agents/`, `qwen_llm/`,
`orchestrator.py`, the gate cells in `final_trial.ipynb`) is retired: it is
kept only as history, and nothing should import it.
