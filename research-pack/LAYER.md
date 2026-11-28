# Mushroom dry matter from Vis-NIR spectra

## The question
Predict the dry matter content (DMC, g/g) of intact *Agaricus bisporus* caps
from Vis-NIR diffuse reflectance (204 bands, 400–998 nm), and map it pixel by
pixel on hyperspectral image cubes. The reference method is oven drying at
105 °C to constant mass, which destroys the sample and takes 24–48 h.

The open research question is **not** pooled R². The data is five drying
stages, and knowing the stage alone scores R² 0.99 on the fixed split. What is
open:
1. Can a spectrum predict DMC **within** a drying stage?
2. Does a model trained on some stages work on a stage it has **never seen**?
3. Can a per-pixel DMC map be trusted, and how would we know?

## What "good" means
- Metrics: RMSE (g/g), R², RPD (SD / RMSE, sample SD), RPIQ, bias. Always with
  a confidence interval (bootstrap over samples) and the N it was computed on.
- Every result reports three views: pooled, **within-stage** (per stage), and
  **leave-one-stage-out**. Pooled alone is not a result.
- A model only counts as better if it beats the **stage-mean oracle** on
  within-stage error, and the best-tuned baseline by more than the
  confidence interval.

## Standard methods and baselines
- Preprocessing: raw, SNV, MSC (reference from calibration only), Savitzky-Golay
  smoothing / 1st derivative, and the SNV + SG1 combination.
- Models: PLSR with the number of latent variables **searched over at least
  1–30**, SVR (RBF), random forest, 1D-CNN. Same tuning budget and the same
  nested CV for every candidate.
- Explainability: band importance (SHAP or PLSR VIP / regression
  coefficients), checked for stability across seeds and folds.

## Known pitfalls (from earlier work on this data)
- **The drying stages carry almost all the variance.** Overall SD 0.296 g/g;
  within-stage SD 0.01–0.08. Pooled R² mostly measures stage recognition.
  Within-stage R² has been negative for every model tried; leave-one-stage-out
  PLSR scored R² −0.50.
- **Weak baselines.** PLSR was capped at 10 latent variables; tuned PLSR
  (R² 0.86, RMSE 0.111 in 5-fold CV) beats the earlier 1D-CNN claim
  (R² 0.805, RMSE 0.119).
- **Selection on the wrong set.** The CNN was scored on the same validation
  samples used for its early stopping, and a later "champion" was picked by
  test score. Selection uses CV or validation only; test is read once.
- **Preprocessing chosen by preference.** `raw` had the lowest RMSECV (0.1433)
  but `snv_sg1` (0.1481) was picked by a prewritten rule. The selection rule is
  fixed in `protocol.md` before any run.
- **Test set is small.** 37 samples: the 95% bootstrap interval on test RMSE is
  about ±0.035 g/g. Differences of 0.005 g/g between models are noise.
- **SHAP on derivative spectra.** Attribution sign on SG1 input is not
  "reflectance up → drier". Band assignments need the real wavelength grid
  (see `data.md`). Water's O-H second overtone is near 960–980 nm.
- **Per-pixel maps have no ground truth.** A model trained on whole-cap mean
  spectra, applied to single pixels, is a domain shift. Maps are illustrations
  until validated.
- **Numbers typed, not computed.** Earlier reports had R²/RMSE/RPD triples that
  cannot all be true. `checks/metrics_consistent.py` catches this.

## Vocabulary
- cal / val / test: the fixed Kennard-Stone split (175 / 38 / 37).
- stage: drying stage 0–4, from the sample number (blocks of 50).
- LV: PLSR latent variable.
- RMSECV: RMSE from cross-validation on the calibration data.
