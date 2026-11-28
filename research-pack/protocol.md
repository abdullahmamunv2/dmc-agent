# Protocol (fixed before any run)

1. **Split.** Use `plsr_split_ks70_15_15.csv` as is. Tuning and selection use
   `cal` (inner CV) and `val` only. `test` is read once, at the end.
2. **Evaluation views, all required:**
   - pooled metrics on the evaluated set;
   - within-stage metrics for each of the 5 stages, against the stage-mean
     oracle (each sample predicted as its stage's calibration mean);
   - leave-one-stage-out: train on four stages, test on the fifth, for all five.
3. **Selection rule.** The winner is the candidate with the lowest validation
   (or inner-CV) RMSE. Ties within the bootstrap interval go to the simpler
   model (fewer parameters). A preference for a preprocessing or model family
   is never a selection rule.
4. **Equal budgets.** Every model family gets the same number of tuning trials
   and the same CV. PLSR searches LV 1–30 at least.
5. **Seeds and intervals.** At least 3 seeds for anything stochastic. Report
   mean ± SD across seeds and a bootstrap 95% interval on test.
6. **Checks.** Every reported result passes everything in `checks/` before it
   is written up.
