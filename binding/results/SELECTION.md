# Final selection (frozen 2026-11-30 17:26, before any sealed-test evaluation)

Selected on **val only**:

* **Final config: `R1_curric+rope`** = baseline ResearchModel/loss/optimizer (AdamW lr 5e-4, wd 0.01, batch 32)
  + 20,000 steps + pair-count curriculum (1 pair for steps <1k, 2 pairs <5k, then 4) + RoPE in every attention in place
  of the learned absolute position table. 671,365 params.
  Val EM on seeds 7/17/27: 0.998 / 1.000 / 1.000.
* **Baseline on the same seeds: `A1_long20k`** = unchanged baseline trained for the same 20,000 steps.
  Val EM 0.487 / 0.249 / 0.236. The original 60 s-budget baseline already has sealed numbers (0.2293 ± 0.0081,
  autoresearch/logs/confirmation_and_sealed_test.json) and is cited, not re-run.

Not eligible: the 3-stage curriculum (R3) did not replicate (seed 7 0.931, seed 17 0.230), so the R3 + RoPE
combination (C1, still running at the time of selection) is a logged follow-up, not a selection candidate.
Sealed test is evaluated once, for these two groups only.
