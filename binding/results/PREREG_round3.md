# Pre-registration: round 3 (robust, length-general binder)

Written 2026-12-01 ~08:10, after the determinism probe (D_* runs) and before any other round-3 run.
Post-hoc changes are appended at the bottom with a timestamp. All decisions use val only. The sealed test is used
only for frozen final configs. Seeds are 7/17/27. Every run is logged in `runs.jsonl` / `RESULTS_TABLE.md`.

## Determinism probe (done before writing this)
* The same seed and config were run twice per device for 300 steps.
* Data stream: batch hashes are identical across repeats and devices.
* GPU: weights diverge from the first update (step-1 loss differs in the 7th digit).
* CPU: bit-identical, about 2.8× slower.

## A. Escape stochasticity (4 pairs, alphabet 8)
* **Reference config.** `E12k` = curriculum + RoPE, proportional curriculum `1:0.05,2:0.25,4`, 12k steps, GPU.
* **Repeat measurement.** For each of seeds 7/17/27, 3 fresh GPU repeats (9 runs). Report per seed:
  * the final val EM spread;
  * escapes out of 3 (escape := final official val EM ≥ 0.90);
  * the first step with val EM ≥ 0.9 on the 1k-step curve;
  * batch_sha (must be equal within a seed) and param_sha.
* **CPU check.** One CPU repeat pair of `E12k` seed 7 (2 runs). This confirms that the full 12k-step run is deterministic on CPU.
* **Levers (at most 2), each run as 3 seeds × 3 GPU repeats at 12k:**
  * **L1: LR schedule.** Linear warmup over 500 steps, then cosine decay to 0, with peak lr unchanged at 5e-4.
  * **L2: replay 0.5.** Same proportional curriculum, but after stage 1 each row is the stage N with p = 0.5, otherwise N ~ U{1..stage N}. Replay was chosen over the "lower gate threshold + dwell" suggestion because it is also part B's mechanism. The gate/dwell lever is not run.
* **Success.** A lever that escapes on **9/9** runs at 12k. If one succeeds, that lever is also tested at 8k (9 runs).
  If none reaches 9/9, the answer is "no".

## B. One model for all lengths (alphabet 16)
* **Target.** One model per seed with **val EM ≥ 0.95 at every N ∈ {2, 4, 6, 8, 12, 16}**, on all 3 seeds.
* **B-ft: mixed-length fine-tune** of the frozen round-2 `N16_gated_60k_s{7,17,27}` checkpoints, with `--mix-ns 1..16`
  (uniform) for 10k steps. This is cheap, so it runs first.
* **B-replay: gated curriculum 1,2,4,8,16 @0.9 from scratch, plus replay 0.5,** with 60k steps (as N16_gated_60k plus replay).
* **Selection (val).** The arm meeting the target on 3/3 seeds wins. If both meet it, the higher mean over seeds of the
  min-over-grid EM wins. If neither meets it, the best by that statistic is frozen as "final, target not met".
* **Sealed** is evaluated for the frozen arm on the full grid.

## C. 16-pair robustness and pilot
* **Success.** 3/3 seeds with val EM ≥ 0.95 at N=16 (from part B's frozen arm).
* **Fallback.** If B misses this only at N=16, run the B-replay config with a 90k budget (one extra arm).
* **Pilot.** N=24 with alphabet 26 (keys a–z, values A–Z; in-prompt baseline 1/24, global chance 1/26). Seed 7 only, val only.
  Gated curriculum 1,2,4,8,16,24 @0.9 + replay 0.5, 60k steps. Clearly labelled as a pilot; no sealed test.

## Post-hoc changes
(see list below)
* Post-hoc (09:42): A2_replay_s27_r{1,2,3} never started (disk full on the shared Mac at 09:38); logged as failed and rerun as *_rerun.
* Post-hoc (11:45): the shared Mac rebooted at 11:41; Breplay_gated16_60k_s17 was killed at ~42k/60k (logged as failed, partial curve kept) and is rerun from scratch as *_rerun; s27 and the C pilot had not started and are queued after it.
