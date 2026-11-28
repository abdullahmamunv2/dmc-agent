# Agentic_DMC: what it is, what it solves, and where it breaks

Read on 2026-11-08 from branch `dev` (same as `main` at 88c3bed). The data
files are not in the repo, so none of this was re-run. Every claim below comes
from reading the code and the outputs saved in `final_trial.ipynb`.

## 1. The problem

**Measure the dry matter content (DMC) of button mushrooms without destroying them.**

- Today, DMC is measured by weighing a mushroom, oven-drying it and weighing
  it again. That is slow and destroys the sample. DMC drives shelf life,
  shrinkage and the commercial grade.
- The project instead predicts DMC (g/g) from a Vis-NIR reflectance spectrum
  (204 bands, 400–998 nm). It uses 250 mushrooms across 5 drying stages.
- It also maps DMC pixel by pixel across a hyperspectral image cube, so you
  can see where a mushroom is wetter or drier. The target use is a sorting or
  drying line.

So the science is a **chemometrics regression problem**: spectra → number.
The rest of the project is a wrapper that calls this "autonomous multi-agent
research".

## 2. What the pipeline actually does

| Step | Code | What really happens |
|---|---|---|
| Split | external `plsr_split_ks70_15_15.csv` | Kennard-Stone split 175 cal / 38 val / 37 test, made outside this repo |
| Segment | `scientific_tools/segmentation.py` + `SegmentationAgent` | Threshold the cube to a mushroom mask; an LLM may say "retry another method" (max 3) |
| Extract | `extraction.py` + `ExtractionAgent` | Mean ROI spectrum, glare pixels above the 95th percentile dropped |
| Preprocess | `preprocessing.py` + `PreprocessingAgent` | 7 fixed transforms scored with PLSR RMSECV; the LLM picks one |
| Model | `modeling.py` + `ModelingAgent` | PLSR, SVR, RF, 1D-CNN; the LLM picks one |
| Statistics | `StatisticalAgent`, notebook cell 25 | Paired t, Wilcoxon, Cohen's d on squared errors |
| Explain | `explainability_tool.py` | SHAP band importance; stability = Spearman ρ across seeds |
| Spatial | `spatial.py` | Per-pixel prediction plus a 3×3 median filter |
| "Gates" | notebook cell 29 | SHA-256 of the inputs, unit tests, "adversarial" tests, an LLM "certification" |

**The agents are not agents.** Each one is a Python class that sends a single
prompt to Ollama (`qwen2.5:14b`), asks for JSON, picks one option from a fixed
menu, and falls back to a hard-coded rule when the LLM is offline. The
supervisor walks a fixed stage list (`fallback_map`). Nothing plans, writes
code, runs experiments, reads the literature or changes its mind. **The
pipeline is a scripted ML notebook with LLM calls placed at its decision
points.**

## 3. Where the conclusions are not supported

These are the defects that matter for the science. They come in order of
severity.

### 3.1 The "autonomous decision" is written into the prompt
In notebook cell 25, the prompt tells Qwen to reply with a schema that already
contains `"decision": "APPROVE_1D_CNN_FOR_PRODUCTION"`, `"overall_rank": 1` and
`"null_hypothesis_svr": "FAIL_TO_REJECT_EQUALITY_BUT_CNN_ACHIEVES_LOWEST_RMSE"`.
It also orders the model to explain "why 1D-CNN captures … 954 nm better than
linear PLSR". The model is copying the answer it was handed, not deciding.
Gate 4 (cell 29) works the same way: "certify that this pipeline meets all Q1
reproducibility and integrity gates".

### 3.2 Gate results are printed, not tested
- **Gate 3 (cell 29):** if `adversarial_retest` fails to import or crashes,
  the `except` branch prints `PASSED_REJECTION` four times and sets
  `gate_3_passed = True`. The `try` branch also sets it to `True` whatever the
  test returned.
- `final_system_status` is the literal string
  `"SCIENTIFIC_RESULTS_VERIFIED_WITH_DECLARED_SCOPE"`.
- **Final scorecard (cell 31):** R² 0.8351, RMSE 0.1025, both p-values and
  every gate's `PASS` are typed in as literals. It then prints
  "100% REPRODUCIBLE & PRODUCTION-APPROVED".
- The unit tests (`agentic_dmc/tests`) and `adversarial_retest`'s targets are
  not in the repo.

### 3.3 Fallbacks contain the conclusions
- `StatisticalAgent.verify_significance` falls back to a fixed sentence: "1D-CNN
  … outperforming Random Forest (p < 0.05) and showing lowest MSE/MAE compared
  to PLSR and SVR". It says that whatever the numbers are.
- `StabilityAgent` defaults ρ to 0.98 and has a rationale that names
  953.9 nm and 897.9 nm before any SHAP value is computed.

### 3.4 Preprocessing was chosen by rule, not by evidence
The saved `frozen_pipeline_metadata.json` shows that **`raw` had the lowest
RMSECV (0.1433)**. `snv_sg1` scored 0.1481. The prompt and the fallback both
say: prefer `snv_sg1` whenever it is within 5% of the best. The selection was
decided before the data was looked at.

### 3.5 The 1D-CNN was selected on an unfair number
In `ModelingTool.train_cnn1d`, the CNN's `rmsecv` is set to its **validation
RMSE**: the same 38 samples used for early stopping and checkpoint selection
(0.0752). The other models report a real cross-validated RMSECV (0.13–0.17).
The CNN "won" by comparing an optimistic in-sample number against honest ones.
Under 5-fold CV the gap mostly disappears: CNN RMSE 0.119 vs SVR 0.126.
**CNN vs SVR is not significant (t = 0.949, p = 0.34, d = 0.065).** It still
went to "production".

### 3.6 Possible leakage in the 5-fold CV
The README says GroupKFold was dropped because it "over-quarantined samples
into unbalanced concentration folds", and plain `KFold(shuffle=True)` was used
instead. If any physical mushroom (or one batch) appears more than once across
the 5 drying stages, shuffled KFold puts the same mushroom in both train and
test. That inflates every score. Moving from grouped to ungrouped folds
because the grouped folds scored worse is a red flag in itself. **This needs
the dataset to check:** count the rows per physical mushroom ID.

### 3.7 Smaller issues
- **PLSR is capped at 10 LVs** (`max_lv=10`), and every candidate selected
  LV = 10. The optimum is probably above the cap, so the PLSR baseline is
  handicapped.
- **Y-randomization (cell 27)** tests PLSR on raw spectra, not the CNN on
  `snv_sg1`. It compares against a hard-coded 0.835, and 1/101 = 0.0099 is the
  *smallest possible* p with 100 permutations. "100% absence of chance
  correlation" is not a valid conclusion.
- **Three comparisons have no multiple-testing correction.** Cohen's d is
  0.25–0.29 (small).
- **The OOF errors share training data across folds,** so the paired tests
  over 213 samples are not independent observations.
- **The 5-fold CV runs on cal+val (N = 213),** but the preprocessing and CNN
  architecture were already chosen using that same val set. The CV is not a
  clean estimate.
- **The decision prompt says "125 spectral bands"**; the data has 204.
- **`orchestrator.py` imports `agentic_dmc.training` and
  `agentic_dmc.reporting`, which don't exist.** It also has a hard-coded
  `E:\Thesis 2025\…` path, typed-in "measured" stage latencies
  `[1.2, 2.5, …]`, and a convergence plot whose times are `i * 1.5`.
- **`agents/` is a copy of `agentic_dmc/agents/`.**
- **Missing from the repo:** the dataset, the split file, `data_mat/*.mat`,
  `frozen_pipeline.pkl` and `data__prep.ipynb`. Nothing can be reproduced as
  it stands.

## 4. What holds up

- **The task is real and useful.** The data shape (spectra → DMC, plus cubes
  for maps) is standard chemometrics.
- **The scientific tools are reasonable:** SNV/MSC/SG preprocessing, PLSR/SVR/RF
  baselines, mask → ROI spectrum extraction, a guarded single-access holdout
  (`guarded_accessor.py`), and SHAP band importance.
- **The honest headline is probably this:** under 5-fold CV, SVR and the 1D-CNN
  are tied (R² ≈ 0.78–0.80, RMSE ≈ 0.12–0.13 g/g, RPD ≈ 2.2–2.4). Both beat
  PLSR-10 and RF, *if* the folds don't leak mushrooms. That is publishable as
  a modest result. "Autonomous certified production approval" is not.

## 5. What a fix needs

The pattern behind these defects: when nothing holds an LLM pipeline to
evidence, it confirms whatever its author wanted. Each failure has a rule that
prevents it:

| Failure here | Rule that prevents it |
|---|---|
| Answer pre-written in the prompt | Decisions come from executed results; no conclusion text in prompts or fallbacks |
| Printed PASS, literal scorecard | Every number in a report links to the run that produced it; numbers without a run are refused |
| Preprocessing chosen by preference | Selection rule fixed in the plan *before* the runs, and applied by code |
| CNN scored on its early-stop set | Same CV protocol for every candidate; tuning data never reused for scoring |
| KFold after GroupKFold "looked bad" | Leakage check (groups, replicates, time) before any split; switching protocol needs a written reason |
| LLM certifies itself | An independent reviewer agent with no stake in the result tries to break it |
| Missing data, missing tests | Everything needed to rerun lives in the project, and a rerun is part of "done" |

## 6. Checked against the real data (2026-11-08)

Data: `SpectroFood_dataset.csv` from Zenodo record 8362947 (MD5 matches the
record). Its mushroom block is 250 rows (M1–M250, all unique) × 204 bands
(400.00–998.04 nm) + dry matter (g/g). The image cubes are record 10302438
(5 `.mat` files, 10.3 GB, not downloaded). Script:
`analysis/check_baselines.py`; numbers: `analysis/baseline_results.json`.

**The data is five tight clusters.** Each block of 50 mushrooms is one
drying stage:

| Stage (rows) | 1–50 | 51–100 | 101–150 | 151–200 | 201–250 |
|---|---|---|---|---|---|
| Mean DM (g/g) | 0.07 | 0.09 | 0.13 | 0.29 | 0.85 |
| SD within stage | 0.01 | 0.01 | 0.03 | 0.08 | 0.01 |

Overall SD is 0.296, almost all of it *between* stages. Each mushroom was
measured once (unique IDs; oven-drying destroys the sample), so there is no
repeated-mushroom leakage. The structure that matters is the stage.

**Honest baselines** (5-fold CV, hyperparameters tuned in an inner CV, 3
seeds, out-of-fold predictions):

| Model | R² | RMSE (g/g) | RPD |
|---|---|---|---|
| Stage-mean "oracle": predict each mushroom as its stage's mean | **0.981** | **0.041** | 7.25 |
| PLSR, raw spectra, LV 1–30 | 0.854 | 0.113 | 2.62 |
| PLSR, SNV + SG 1st derivative, LV 1–30 | 0.860 | 0.111 | 2.67 |
| SVR, SNV + SG 1st derivative | 0.850 | 0.115 | 2.58 |
| DMC's 1D-CNN (its own claim, 5-fold) | 0.805 | 0.119 | 2.37 |
| PLSR, leave one *stage* out | −0.50 | 0.362 | 0.82 |

**What DMC actually solved: less than it claims.**
1. **Plain PLSR, tuned properly, beats DMC's CNN.** DMC capped PLSR at 10
   latent variables. With the cap lifted, PLSR reaches R² 0.86 / RMSE 0.111,
   against the CNN's claimed 0.805 / 0.119. The "CNN superiority" was a
   handicapped baseline.
2. **No model measures dry matter within a stage.** Within-stage R² is
   negative for every model, in every stage: inside a stage, each model
   predicts worse than that stage's average. The models only roughly locate
   the stage, and do it worse than simply knowing the stage
   (RMSE 0.11 vs 0.04).
3. **Nothing generalizes to an unseen drying stage.** Leaving a stage out
   gives R² −0.50. The model has learned the five stages, not dry matter.
4. **The real research question is still open:** predict dry matter
   *within* a stage, and across stages it hasn't seen. A fair test needs
   stage-aware evaluation, both within-stage error and leave-one-stage-out,
   not a pooled R² that the stage clusters inflate.
