# Data

## Files
| File | What it is |
|---|---|
| `SpectroFood_dataset.csv` | Mushroom block of the SpectroFood meta-dataset (Zenodo record 8362947). 250 rows × 206 columns. Starts with a UTF-8 BOM: read with `encoding="utf-8-sig"`. |
| `plsr_split_ks70_15_15.csv` | Fixed Kennard-Stone split: columns `Mush No`, `split` (`cal` 175, `val` 38, `test` 37). |
| Hyperspectral cubes | Zenodo record 10302438: 5 `.mat` files, about 10.3 GB. Not in the repo. Ask before downloading. |

## Columns of `SpectroFood_dataset.csv`
- `Mush No`: sample ID, `M1` … `M250`. **The split file uses bare numbers
  (`1` … `250`)**: strip the `M` to join them.
- `Dry matter`: reference DMC in g/g (oven drying).
- 204 band columns, named by wavelength in nm: **400.00 to 998.04 nm, steps of
  about 2.95 nm**. Band index i (0-based) is wavelength `400 + 2.947·i`; e.g.
  953.85 nm is index 188, 962.69 nm is index 191. Always look wavelengths up
  from the column names, never from a formula in a report.

## Structure that matters
Each block of 50 samples is one drying stage (stage = (number − 1) // 50):

| Stage | Samples | Mean DMC (g/g) | SD within stage |
|---|---|---|---|
| 0 | 1–50 | 0.07 | 0.01 |
| 1 | 51–100 | 0.09 | 0.01 |
| 2 | 101–150 | 0.13 | 0.03 |
| 3 | 151–200 | 0.29 | 0.08 |
| 4 | 201–250 | 0.85 | 0.01 |

Whole set: mean 0.2887, median 0.1251, SD 0.2959, min 0.0565 (M13),
max 0.8686 (M248).

Stages in the fixed split:

| | Stage 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| cal | 38 | 32 | 38 | 37 | 30 |
| val | 6 | 9 | 4 | 6 | 13 |
| test | 6 | 9 | 8 | 7 | 7 |

## Groups and repeats
Every sample ID is unique and each mushroom was measured once (oven drying
destroys it), so there is no repeated-mushroom leakage. What is not known:
whether stages share a harvest batch or tray. The stage is the grouping to
respect in evaluation.

## What stays held out
The 37 `test` samples are read **once**, for the final model chosen by the
rule in `protocol.md`. Use `agentic_dmc/orchestration/guarded_accessor.py`
for single-access reads.
