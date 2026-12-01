# Round 3: escape stochasticity, one model for all lengths, 16-pair robustness

* Follow-up to [`REPORT.md`](REPORT.md) and [`SCALE_REPORT.md`](SCALE_REPORT.md).
* Pre-registration, including the post-hoc log: [`results/PREREG_round3.md`](results/PREREG_round3.md).
* Selection: [`results/SELECTION_round3.md`](results/SELECTION_round3.md).
* Per-seed tables: [`results/ROUND3_TABLES.md`](results/ROUND3_TABLES.md).
* Every run, including failures: [`results/RESULTS_TABLE.md`](results/RESULTS_TABLE.md).

All models are the RoPE variant of the unchanged ResearchModel, **671,365 params**. Seeds are 7/17/27. Decisions use val; sealed is used only for the frozen final.

## Verdict

{{VERDICT}}

## A. Escape stochasticity (4 pairs, alphabet 8)

**Is the stochasticity real, and where does it come from?** Yes, and it comes entirely from GPU kernel nondeterminism.

* **Data order is fixed.** The batch-stream hash is identical across repeats, and between GPU and CPU.
* **GPU runs diverge from the first optimizer update.** The step-1 loss differs in the 7th significant digit, and final weight hashes always differ.
* **On CPU the same 12k-step run is bit-identical.** Same weight hash, val EM 0.999 both times, at 444 s against about 160 s on GPU.

So a deterministic path exists: CPU with the fixed data order. It makes each seed's outcome reproducible, but it doesn't make escape *reliable*. It only freezes whichever outcome that seed gets.

**Repeat spread, reference config** (curriculum + RoPE, proportional curriculum, 12k steps, 3 GPU repeats per seed):

| seed | repeat 1 | repeat 2 | repeat 3 |
| ---: | ---: | ---: | ---: |
| 7 | 1.000 | 0.413 | 0.261 |
| 17 | 1.000 | 0.998 | 1.000 |
| 27 | 0.244 | 0.264 | 0.262 |

* **4/9 runs escape** (val EM ≥ 0.90).
* For comparison, the round-2 single runs of this config scored 0.898 / 1.000 / 1.000. Same seed and data, different outcome.

**Levers** (single factor, 3 seeds × 3 repeats at 12k):

| lever | escaped | per seed (escapes / 3) | min val EM |
| --- | ---: | --- | ---: |
| reference | 4/9 | 1 / 3 / 0 | 0.244 |
| warmup 500 + cosine to 0 | 3/9 | 3 / 0 / 0 | 0.240 |
| **replay 0.5** (each row draws N ~ U{1..stage N} with p = 0.5) | **7/9** | 2 / 3 / 2 | 0.244 |

* **Replay helps** (4/9 → 7/9), but nothing reaches the pre-registered 9/9 at ≤ 12k. The answer to "a budget below 20k that escapes on 3/3 seeds and 3/3 repeats" is **no**.
* **Warmup + cosine made outcomes more seed-consistent but not better.** All three repeats of a seed agreed (seed 7 always escaped; seeds 17 and 27 never did). That fits the idea that the decaying LR freezes whichever basin the early steps fell into.
* Per the pre-registration, the 8k follow-up only applied to a lever that reached 9/9, so it was not run.

## B. One model for all lengths (alphabet 16; target val EM ≥ 0.95 at every N ∈ {2, 4, 6, 8, 12, 16} on 3/3 seeds)

| arm | seed | N=2 | N=4 | N=6 | N=8 | N=12 | N=16 | train s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B-ft: mixed-length (N ~ U{1..16}) 10k fine-tune of round-2 `N16_gated_60k` | 7 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 805 |
| | 17 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 658 |
| | 27 | 0.993 | 0.989 | 0.970 | 0.958 | **0.944** | **0.922** | 458 |
| **B-replay: gated 1,2,4,8,16 @0.9 + replay 0.5, from scratch, 60k** | 7 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2,193 |
| | 17 (rerun after reboot) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2,770 |
| | 27 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2,158 |

(Val EM; the table shows the trained model's own N grid. Params are 671,365 throughout.)

* **B-ft is the cheap fix.** Ten thousand mixed-length steps on top of the round-2 16-pair models restore every short length for
  seeds 7 and 17. Seed 27 started from a partially-bound model (0.867 sealed at N=16 in round 2) and stays partial (0.92 at N=16):
  fine-tuning repairs forgetting, but it does not complete a binding circuit that never formed.
* **B-replay is the frozen final, and it meets the target on 3/3 seeds.** After every gate, each training row is the stage N
  with probability 0.5, otherwise N ~ U{1..stage N}.
  * Gate transitions to 16 pairs: steps 17.5k / 4.0k / 16.75k.
  * First val ≥ 0.95 at every grid N (3k-step eval cadence): 21k / 15k / 24k steps.
  * At the off-grid lengths N = 3, 5, 7 (val, not used for any decision) all three models also score 1.000
    ([`results/offgrid_val_Breplay.json`](results/offgrid_val_Breplay.json)).

**Sealed test** (frozen B-replay final, N = 1,000 per cell, evaluated once):

| seed | N=2 | N=4 | N=6 | N=8 | N=12 | N=16 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 17 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 27 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

* Every cell is 1000/1000, with a 95% Wilson CI of [0.9962, 1.0] per cell and [0.9987, 1.0] pooled over the 3 seeds at each N.
* All 18 cells together are 18,000/18,000, CI [0.99979, 1.0].
* The in-prompt baselines are 1/N (0.5 at N=2 down to 0.0625 at N=16).

Compared with round 2: the 8-pair model scored 0.539 / 0.645 / 0.998 at N=4. Plain mixed-length training from scratch
failed on 3/3 seeds. So the fix is ordering plus replay: binding is learned short-first behind the accuracy gate, and
the shorter lengths are never dropped afterwards.

## C. 16-pair robustness and the N=24 pilot

{{C_SECTION}}

## Incidents (all logged)

* **Disk full.** The shared Mac ran out of disk at 09:38. Three A2 runs never started: the shell could not create their log files. They are logged as failed and were rerun as `*_rerun`. My own footprint was small (about 270 MB of checkpoints).
* **Deadlocked queue chaining.** Two of my queue-chaining waiters used `pgrep -f <pattern>`, which also matched their own shell, so they deadlocked. About 10 minutes of GPU time was lost and no runs were affected. Chaining now waits on a PID ([`queue_after.sh`](queue_after.sh)), and long chains run detached from the tool's 2-hour background limit.
* **Shared machine.** Another thread's training job and headless browsers ran at the same time, so wall times are approximate. My own training stayed strictly one job at a time.
