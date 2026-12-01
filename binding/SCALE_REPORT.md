# Scale-up, length generalization and compute efficiency

Follow-up to [`REPORT.md`](REPORT.md), where curriculum + RoPE broke the 25% plateau on 4-pair recall.
Every run, including failures, is in [`results/RESULTS_TABLE.md`](results/RESULTS_TABLE.md). Per-seed deliverable tables are in
[`results/SCALE_EFFICIENCY_TABLES.md`](results/SCALE_EFFICIENCY_TABLES.md). The pre-registration (with post-hoc additions marked) is
[`results/PREREG_scale_efficiency.md`](results/PREREG_scale_efficiency.md), and the selections, frozen before each sealed
evaluation, are in [`results/SELECTION_scale.md`](results/SELECTION_scale.md). All models are the RoPE variant of the
unchanged ResearchModel (**671,365 params**, < 1M) with the shared recurrent core, controller and 2-step masked-diffusion decode.

## Verdict

| question | answer |
| --- | --- |
| Does the 4-pair model generalize **zero-shot** to longer lists? | **Partially, and unreliably.** Sealed EM at N=6 is 0.207 / 0.641 / 0.595 (in-prompt baseline 0.167). At N=8 it is 0.160 / 0.482 / 0.471 (baseline 0.125). That is above baseline on 2/3 seeds and far from solved. At N=16 (new alphabet) it is 0.061 / 0.102 / 0.123 (baseline 0.0625). Unseen tokens alone break it: 4 pairs drawn from the 16-symbol alphabet give 0.32–0.38. |
| Does it **train** to 8 pairs? | **Yes, with an accuracy-gated curriculum.** Sealed EM at N=8 is **1.000 / 1.000 / 1.000** (pooled 3000/3000, 95% CI [0.9987, 1.0]), with 40k steps and about 14–15 min of training per seed. The fixed schedule (1 seed) and mixed-length training (3 seeds) stayed at about 1/8. Warm start worked on 2/3 seeds. |
| Does it **train** to 16 pairs? | **On 2/3 seeds within 60k steps.** With the same gated curriculum (1,2,4,8,16, alphabet 16), sealed EM at N=16 is **1.000 / 1.000 / 0.867** (mean 0.9557 ± 0.0768, pooled 95% CI [0.9477, 0.9625]; baseline 0.0625). Seed 27 misses the pre-registered 0.90 bar: it was still at 0.87 on val when the budget ran out. Training took 23–40 min per seed. |
| Do the trained models still solve shorter lists? | **Not reliably.** The gated curricula end on N_max-only data, so shorter lengths are partly forgotten. The 8-pair models score sealed 0.539 / 0.645 / 0.998 at N=4. The 16-pair models hold up better: sealed 0.984 / 0.857 / 0.913 at N=4 and 0.997 / 0.965 / 0.901 at N=8 (alphabet 16). |
| Smallest step budget that **reliably** escapes the plateau (3/3 seeds, final val EM ≥ 0.9)? | **20k steps (~276 s of training).** Every 8k–16k budget escaped on only 1–2 of 3 seeds, for both the fixed and the accuracy-gated curriculum (9/15 runs). ≤ 3k steps never escaped (0/9), and that includes the original 60 s / ~2k-step budget. |

## 1. What changed in the code

* **[`tasks.py`](tasks.py)** contains the N-pair generator (same `k=v ...; q=?` format), an explicit alphabet rule, and held-out splits.
  * **Alphabet "8"**: keys `a–h`, values `1–8` (the original task; N ≤ 8).
  * **Alphabet "16"**: keys `a–p`, values `0–9A–F` (needed for N = 16; global chance 1/16).
  * Keys and values are distinct within a prompt. The **in-prompt baseline is 1/N** and the global chance is 1/|values|. At N = |alphabet| the two coincide.
  * Prompt length is now 4N + 4 bytes (it was a fixed 20).
  * Val and sealed splits (1,000 rows each, fixed seeds) exist for N ∈ {3,…,8} (alphabet 8) and N ∈ {4, 8, 16} (alphabet 16). N=4 / alphabet 8 still uses the frozen `prepare.py` splits.
  * Training rows are generated on the fly and **rejected if they appear in any eval split**. Sanity checks: answers correct, 0 val/sealed overlap, and "always answer pair 0" ≈ 1/N on every split.
* **[`train_exp.py`](train_exp.py)** gained these options; the defaults still reproduce the earlier runs:
  * `--alphabet`, `--max-length`, `--eval-ns/--target-n` (per-N val curves and headline metric)
  * fractional curriculum ends (`1:0.05,2:0.25,4` scales the schedule to the budget)
  * `--gate`: an accuracy-gated curriculum. It advances to the next stage only when EM on 256 *freshly generated training-distribution* rows at the current N reaches ≥ 0.9. It never looks at val.
  * `--init-from` (warm start) and `--mix-ns` (mixed-length rows)
  * `train_seconds` now excludes periodic val evaluation.
* **The RoPE model has no position table**, so `max_length` (128 for 16 pairs) does not change the parameter count. Val and sealed EM for N ≠ 4 use the batched decoder from [`common.py`](common.py), which is identical to `prepare.generate_answer`. The official function's `max_length` guard would otherwise reject 16-pair prompts for the 4-pair checkpoint.

## 2. Zero-shot length generalization (no fine-tuning)

The 4-pair final model `R1_curric+rope`, trained on 1, 2 and 4 pairs, is evaluated at other N. Full table: [`results/zeroshot_R1.json`](results/zeroshot_R1.json).

| N (alphabet) | in-prompt baseline | val EM s7 / s17 / s27 | **sealed** EM s7 / s17 / s27 |
| --- | ---: | --- | --- |
| 3 (8) | 0.333 | 0.740 / 0.999 / 0.642 | — |
| 4 (8), trained length | 0.250 | 0.998 / 1.000 / 1.000 | 0.993 / 1.000 / 0.999 (PR #1) |
| 5 (8) | 0.200 | 0.368 / 0.805 / 0.788 | — |
| 6 (8) | 0.167 | 0.235 / 0.654 / 0.607 | **0.207 / 0.641 / 0.595** |
| 7 (8) | 0.143 | 0.182 / 0.591 / 0.530 | — |
| 8 (8) | 0.125 | 0.160 / 0.518 / 0.476 | **0.160 / 0.482 / 0.471** |
| 4 (16) | 0.250 | 0.321 / 0.381 / 0.374 | — |
| 16 (16) | 0.0625 | 0.068 / 0.096 / 0.098 | **0.061 / 0.102 / 0.123** |

The gated 8-pair models, zero-shot at 16 pairs (alphabet 16), score sealed 0.181 / 0.200 / 0.203 (baseline 0.0625).
See [`results/zeroshot_N8_gated.json`](results/zeroshot_N8_gated.json).

**Reading.**

* **The binding circuit transfers to longer lists only partially.** Accuracy decays smoothly with N, and seed 7 barely transfers at all. Even N=3 (shorter, but never seen) is imperfect on 2/3 seeds.
* **A new alphabet is a separate failure.** Unseen key/value bytes never received gradient during training, so their embeddings are untrained. Zero-shot at N=16 therefore conflates length with vocabulary shift, and should not be read as a pure length test.

## 3. Trained scale-up

### 8 pairs (alphabet 8; val EM at N=8, seeds 7 / 17 / 27)

| recipe | steps | val EM @8 | val EM @4 (forgetting) | train s / seed |
| --- | ---: | --- | --- | ---: |
| fixed curriculum 1→2→4→8 (ends 1k/5k/10k) | 40k | 0.119 (s7 only) | 0.000 | 848 |
| warm start from 4-pair R1 + 8 pairs only | 20k + 10k | 0.291 / 1.000 / 1.000 | 0.270 / 0.981 / 0.766 | ~238 |
| **accuracy-gated curriculum 1,2,4,8 @0.9** | 40k | **1.000 / 1.000 / 1.000** | 0.531 / 0.623 / 1.000 | 838–890 |
| mixed-length rows N ~ U{1..8} | 40k | 0.112 / 0.243 / 0.137 | 0.246 / 0.364 / 0.246 | ~930 |

* **Gated curriculum.** It moved to 8 pairs at 6.3k / 7.3k / 9.8k steps and first reached val ≥ 0.9 at N=8 at 14k / 8k / 10k steps.
  **Sealed N=8: 1.000 / 1.000 / 1.000.** Cross-length sealed results for the same models are in the tables file.
* **Why the fixed schedule failed.** It switched to 8 pairs at 10k before the 4-pair stage had bound on seed 7. Once there, 8-pair data alone never left 1/8. Mixed-length training (N ~ U{1..8}) never escaped on any seed. A plausible but untested explanation: the easy 1–2-pair
  rows are only a quarter of each batch, so the binding signal is diluted.
* **Warm start** is fast (1k steps to 1.000 on seeds 17 and 27). It failed on seed 7, the seed whose 4-pair model generalized worst zero-shot.

### 16 pairs (alphabet 16; val EM at N=16)

| recipe | steps | val EM @16 | val EM @8 / @4 (alphabet 16) | gate transitions (step → N) | first val ≥ 0.9 @16 | train s |
| --- | ---: | --- | --- | --- | --- | ---: |
| gated curriculum 1,2,4,8,16 @0.9, seed 7 | 60k | **1.000** | 0.999 / 0.988 | 500→2, 2,750→4, 6,250→8, 10,250→16 | 12k | 2,399 |
| same, seed 17 | 60k | **1.000** | 0.950 / 0.873 | 500→2, 6,250→4, **40,250**→8, 42,000→16 | 48k | 1,405 |
| same, seed 27 | 60k | 0.870 | 0.897 / 0.922 | 500→2, 11,250→4, 20,000→8, 39,750→16 | never | 1,610 |

* **Sealed N=16: 1.000 / 1.000 / 0.867.**
  * Cross-length sealed, alphabet 16: N=8 0.997 / 0.965 / 0.901 and N=4 0.984 / 0.857 / 0.913.
* **The gated curriculum carries the 4-pair recipe up to 16 pairs.** Once a stage binds, the next stage follows quickly: seed 7 went from 8 to 16 pairs in 4k steps and was at 0.93 on 16-pair val by 12k. The cost is the same stochastic plateau escape at the **4-pair stage**. Seed 17 sat in the 4-pair stage for 34k steps before passing the gate, and seed 27 spent its time in the 8-pair stage, where it stayed at about 0.6 at N=16 until 39.75k. That leaves seed 27 short of the bar at 60k.
* **The wall times differ because stages differ in length.** Short-prompt stages are fast (about 70 steps/s at 4 pairs) and 16-pair steps are slow (about 22 steps/s). Seeds that stall early spend most of the budget on cheap steps.
* **Planned warm-start runs were dropped.** Warm-start 16-pair runs from the 8-pair models were planned but dropped before running, once the from-scratch pilot (seed 7) worked. Their queue file is kept and annotated.

## 4. Compute efficiency (4 pairs, curriculum + RoPE)

* **Escape** is defined as final official val EM ≥ 0.90, pre-registered. The curriculum ends scale with the budget.
* The 16k budget and the gated-curriculum budgets were **added after** seeing the 1k–8k results. They are marked as post-hoc.

| budget | train s (mean) | val EM s7 / s17 / s27 | escaped |
| ---: | ---: | --- | ---: |
| 1k | 18 | 0.244 / 0.252 / 0.264 | 0/3 |
| 2k (≈ original 60 s budget) | 28 | 0.259 / 0.259 / 0.263 | 0/3 |
| 3k | 42 | 0.241 / 0.241 / 0.252 | 0/3 |
| 5k | 72 | 0.837 / 0.265 / 0.251 | 0/3 |
| 8k | 127 | 0.245 / 1.000 / 0.249 | 1/3 |
| 12k | 192 | 0.898 / 1.000 / 1.000 | 2/3 |
| 16k (post-hoc) | 224 | 0.873 / 0.951 / 0.997 | 2/3 |
| **20k** (R1, PR #1) | 276 | 0.998 / 1.000 / 1.000 | **3/3** |
| 8k, gated 1,2,4 (post-hoc) | 104 | 0.617 / 1.000 / 0.953 | 2/3 |
| 12k, gated 1,2,4 (post-hoc) | 152 | 0.983 / 0.602 / 1.000 | 2/3 |

* **The minimum reliable budget is 20k steps,** about 4.6 min of training on the shared M4 Pro. That is 10× the original 60 s (~2k-step) budget, which never escapes. A 2k-step run is still at ln 4.
* **Escape is a stochastic event.** The 8k–16k budgets escape on about 60% of runs (9/15). Results are non-monotonic in budget for the same seed label (seed 7: 0.837 at 5k, 0.245 at 8k), because MLX GPU kernels are nondeterministic. Two runs with the same seed and config diverge: `G08k_s17` passed its 4-pair gate at 3,250 steps and `G12k_s17` at 6,750.
* **Gating helps the curriculum, not the 3/3 budget.** It reaches the 4-pair stage only once 2-pair binding is solid. Several runs then sit in a partial-binding state around 0.6 (2 of 4 slots), which is the same slot-wise trap described in [`REPORT.md`](REPORT.md).
* **The 0.90 cut is noisy at the final step.** Seed 7's 20k curve, for example, reads 0.91 → 0.99 → 0.89 → 0.98 between 14k and 17k.

## 5. Caveats

* **Three seeds per cell.** "Reliable" is 3/3, which is weak evidence on its own. The failure rate at 8k–16k is better estimated by pooling (6/15 failed).
* **Seed labels fix the data order and initialisation, not the trajectory** (GPU nondeterminism, see §4).
* **Post-hoc additions:** the 16k budget, the gated-budget rows, and three of the 8-pair levers (warm start, gated, mixed). They were added after the fixed-schedule 8-pair pilot failed. All are logged. Planned warm-start 16-pair runs were **dropped before running** once the gated from-scratch pilot worked ([`queues/q5b.txt`](queues/q5b.txt)).
* **No runs were lost** when queue runners were stopped or hit the 2 h tool limit. The in-flight child processes finished and logged normally.
* **The 16-pair task uses a different alphabet,** so it is not directly comparable with the 8-pair numbers.
* **Wall times come from a shared machine** and are approximate.
