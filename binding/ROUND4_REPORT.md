# Round 4: reliable cheap escape, N=24 sealed, N=32 probe, efficiency per length

Follow-up to [`ROUND3_REPORT.md`](ROUND3_REPORT.md).

* Pre-registration, including the timestamped post-hoc log: [`results/PREREG_round4.md`](results/PREREG_round4.md).
* Selection: [`results/SELECTION_round4.md`](results/SELECTION_round4.md).
* Tables: [`results/ROUND4_TABLES.md`](results/ROUND4_TABLES.md) and [`results/EFFICIENCY_round4.md`](results/EFFICIENCY_round4.md).
* Every run, including failures: [`results/RESULTS_TABLE.md`](results/RESULTS_TABLE.md).

All models are the RoPE variant of the unchanged ResearchModel, **671,365 params**. `max_length` goes up to 160 (N=32); RoPE has no position table, so the count is unchanged. Seeds are 7/17/27. Decisions use val, and the sealed test is used only for frozen finals.

## Verdict

| part | pre-registered question | answer |
| --- | --- | --- |
| **A** | Does some single lever escape the 4-pair plateau on **9/9** runs (3 seeds × 3 GPU repeats) at ≤ 12k? | **No.** A1 (replay + warmup/cosine) 0/1, A2 (replay + lr 2.5e-4) 1/2, A3 (replay + clip 1.0) 1/2. Each stopped at its first non-escape. A2b was not triggered. |
| **A4** | Can training be made deterministic? | **Yes, on GPU too.** A one-hot-matmul embedding (in place of the gather, whose scatter-add backward was the nondeterministic op) gives bit-identical weights over 2 × 3,000 GPU steps. There is no speed cost and no parameter change. CPU is also bit-identical, but about 2.8× slower. |
| A5 (post-hoc) | Replay + deterministic GPU at 12k | 6/6 escapes (3 seeds × 2 bit-identical repeats). Not the pre-registered success: it shows the variance was kernel nondeterminism, not that fresh seeds escape. |
| **B1** | N=24 (alphabet 26): val ≥ 0.95 at every N ∈ {2, 4, 8, 16, 24} on 3/3 seeds, then sealed once | **Val target met on 2/3** (seed 17: 0.922 at N=24 after late instability; it was 1.000 at 30–36k). **Sealed N=24: 1.000 / 0.927 / 0.979**, pooled 2906/3000 [0.962, 0.974]. All 15 cells together: 14,677/15,000 [0.976, 0.981]. |
| **B2** | N=32 probe (alphabet 32; val only) | **Binds on 3/3 seeds at 60k:** val 1.000 at every N ∈ {2, 4, 8, 16, 24, 32} for seeds 7, 17 and 27. Not sealed (not pre-registered). Note: the first seed-7 attempt was lost in the worktree incident and rerun. |
| **C** | How does cost scale with N? | **Roughly linear.** Per-step compute is about linear in N (the attention share is ≤ 14% at N=32). Steps to first val ≥ 0.95 stay flat: medians 21k / 18k / 21k at N = 16 / 24 / 32. They are dominated by the seed-dependent early-gate wait. |

**Now solved:**
* A single gated + replay recipe, unchanged except for the alphabet and the final stage, learns associative recall up to 32 pairs (val 1.000 on 3/3 seeds) with under 1M params.
* Training can be made bit-reproducible on Apple GPU.

**Not solved:**
* A *reliable* small-budget (≤ 12k) escape under nondeterministic kernels.
* A pre-registered test of the deterministic recipe on fresh seeds.
* Late-training stability at long N with a constant LR (B1 seed 17).
* Sealed evidence at N=32.

## A. Escape stochasticity at 4 pairs (alphabet 8, 12k steps)

**Pre-registered arms** (escape := final official val EM ≥ 0.90; an arm stops at its first non-escape):

| arm (single factor vs replay 0.5) | runs | result | per run |
| --- | ---: | --- | --- |
| reference: replay 0.5 (round 3) | 9 | 7/9 | |
| A1: + warmup 500 + cosine | 1 | **stopped, 0/1** | s7 r1 0.239 |
| A2: + lr 2.5e-4 | 2 | **stopped, 1/2** | s7 r1 1.000, s17 r1 0.271 |
| A2b: + lr 1e-4 | 0 | not run (pre-registered condition: A2 must escape ≥ 4 runs first; it escaped 1) | |
| A3: + grad clip 1.0 | 2 | **stopped, 1/2** | s7 r1 1.000, s17 r1 0.261. Pre-clip norm mean about 1.0, max 28–94, clipped on 37–38% of steps |

**Answer to "a budget ≤ 12k that escapes 9/9": no.** None of the three levers survived even two seeds.

### A4. Determinism (pre-registered)

Same seed and config, 2 repeats each. The batch-stream hash was identical across every pair.

| variant | device | steps | weight hashes equal | first differing per-step loss |
| --- | --- | ---: | --- | --- |
| default | CPU (seeds 7, 17, 27) | 300 | **yes** (3/3 seeds) | none |
| default kernels | GPU | 300 | no | step index 1 |
| explicit attention (`--det-attn`) | GPU | 300 | no | step index 2 |
| **one-hot embedding (`--det-embed`)** | GPU | 300 | **yes** | none |
| both | GPU | 300 | yes | none |
| **one-hot embedding, confirmation** | GPU | 3,000 | **yes** (val EM 0.267 and value NLL 1.453609 in both repeats) | none |

* **The GPU nondeterminism comes from the embedding lookup's backward pass.** A gather's gradient is a scatter-add, which accumulates in nondeterministic order on Metal.
* **The fix keeps the math identical.** Replacing the lookup with a one-hot × weight matmul produces the same forward outputs (max abs diff 0.0) and the same parameter tree (671,365 params). Training becomes bit-reproducible on GPU, with no measurable slowdown (300 steps: 4.7 s vs 4.8 s).
* **The fused attention kernel is not the source.** Switching it to explicit attention alone does not help.
* The CPU path is also deterministic, but about 2.8× slower.

### A5. POST-HOC: replay + deterministic GPU at 12k (not pre-registered; not counted as the A success)

| seed | val EM repeat a / b | weight hashes a == b | escape step (first 1k eval ≥ 0.9) |
| ---: | --- | --- | ---: |
| 7 | 1.000 / 1.000 | yes | 4,000 |
| 17 | 1.000 / 1.000 | yes | 4,000 |
| 27 | 0.977 / 0.977 | yes | 9,000 |

* **6/6 runs escape, and each seed's repeats are bit-identical.** With the deterministic kernel, "escape" is a fixed property of the seed (initialisation + data order) rather than a lottery, and all three seeds escape at 12k.
* **The honest reading is narrower than "reliable at 12k".**
  * It does show that the run-to-run variance seen in rounds 3–4 came from kernel nondeterminism.
  * It does **not** show that a fresh seed would escape. Under nondeterministic kernels, the same seeds escaped about 70% of the time with replay.
  * Confirming "reliable" needs a pre-registered test on fresh seeds, for example 10 new seeds with replay + `--det-embed` at 12k.


## B. Long lists

### B1. N = 24 (alphabet 26)

* **Alphabet 26:** keys `a–z`, values `A–Z`. The in-prompt baseline is 1/24 and global chance is 1/26.
* **Length:** prompts are 100 bytes, with `max_length` 128. Params: 671,365.
* **Recipe:** gated curriculum 1,2,4,8,16,24 @0.9 + replay 0.5, 60k steps.

| seed | run | gate → 24 pairs at step | final val N=2 / 4 / 8 / 16 / 24 | val target | train s |
| ---: | --- | ---: | --- | --- | ---: |
| 7 | round-3 pilot `Cpilot_N24_alph26_60k_s7_rerun` | 14,250 | 0.998 / 1.000 / 1.000 / 1.000 / 1.000 | met | 3,277 |
| 17 | `B1_N24_alph26_60k_s17` | 12,500 | 0.963 / 0.957 / 0.957 / **0.939** / **0.922** | **missed** | 3,533 |
| 27 | `B1_N24_alph26_60k_s27` | 31,750 | 0.997 / 0.986 / 0.982 / 0.987 / 0.974 | met | 2,507 |

**Seed 17 learned the task and then destabilized.**

* It was at 1.000 on every N at 30k–36k steps. Two loss spikes (around 24k, and 39k onward) then left it at 0.96–0.97 on N=24, and the final eval at 60k caught a dip (0.922).
* The constant learning rate is the likely culprit. A decaying LR, or checkpoint averaging at the end, would probably fix it, but that is untested here.
* No mid-run checkpoint was saved or selected. The pre-registered frozen final is the 60k step.

**Sealed** (frozen finals = final 60k checkpoints, N = 1,000 per cell, evaluated once):

| seed | N=2 | N=4 | N=8 | N=16 | N=24 |
| ---: | --- | --- | --- | --- | --- |
| 7 | 0.999 [0.994, 1.000] | 1.000 [0.996, 1.000] | 1.000 [0.996, 1.000] | 1.000 [0.996, 1.000] | 1.000 [0.996, 1.000] |
| 17 | 0.967 [0.954, 0.976] | 0.968 [0.955, 0.977] | 0.956 [0.941, 0.967] | 0.929 [0.911, 0.943] | 0.927 [0.909, 0.942] |
| 27 | 0.996 [0.990, 0.998] | 0.993 [0.986, 0.997] | 0.980 [0.969, 0.987] | 0.983 [0.973, 0.989] | 0.979 [0.968, 0.986] |

* **Pooled over the 3 seeds:**
  * N=2: 2962/3000 [0.983, 0.991]
  * N=4: 2961/3000 [0.982, 0.990]
  * N=8: 2936/3000 [0.973, 0.983]
  * N=16: 2912/3000 [0.964, 0.976]
  * N=24: 2906/3000 [0.962, 0.974]
  * All 15 cells together: 14,677/15,000 [0.976, 0.981]
* The in-prompt baselines run from 0.5 (N=2) to 0.042 (N=24).

### B2. N = 32 probe (val only; never sealed)

* **Alphabet 32.**
  * Keys: `a–z` plus `! # $ % & *`.
  * Values: `A–Z` plus `0–5`.
  * All are single ASCII bytes that avoid the format characters.
* **Baselines and length.** In-prompt baseline 1/32; global chance 1/32. Prompts are 132 bytes (135 tokens). `max_length` 160 is the largest used this round; RoPE adds no parameters, and the count is 671,365.
* **Recipe.** Gated curriculum 1,2,4,8,16,24,32 @0.9 + replay 0.5, 60k steps.
* **The first seed-7 run was lost** in the worktree loss (see Incidents). Its partial curve was transcribed: 32 pairs at 21.75k steps, val 0.949 at N=32 at 27k. Everything below is the from-scratch rerun.

| seed | gate → 32 pairs at step | first val ≥ 0.95 at N=32 | final val N=2 / 4 / 8 / 16 / 24 / 32 | binds (≥ 0.95 at N=32) | train s |
| ---: | ---: | ---: | --- | --- | ---: |
| 7 | 15,500 | 21,000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | yes | 4,479 |
| 17 | 25,750 | 27,000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | yes | 3,536 |
| 27 | 13,250 | 15,000 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | yes | 6,496 (overnight; heavier machine load) |

* **Seed 7 bound at 60k, so the 90k retry was not needed.** Per the pre-registration, seeds 17 and 27 then ran on val. N=32 sealed was not pre-registered and was not run.



## C. Efficiency per length

Full table: [`results/EFFICIENCY_round4.md`](results/EFFICIENCY_round4.md). Chart: [`results/efficiency_round4.svg`](results/efficiency_round4.svg), drawn as pure-python SVG with no plotting dependency.

**How the numbers are measured.**
* Steps are taken from logged eval curves (cadence 1k–3k), so "first ≥ 0.95" is quantised to the eval cadence.
* Train seconds exclude periodic evaluation. The exception is round-1 `R1`, where they include it.
* FLOPs are an **estimate**: 3 × forward × batch 32, on the padded stage length L = 4N+7. A forward pass is 9 block applications plus 4 output heads, and dense 12·d² per token per block plus 2·L²·d attention per block. The stage schedule is taken from the logged gate transitions.
* All runs were on the shared, loaded Mac mini, so seconds are approximate.

**Per-step cost:**

| N | tokens L | est. GFLOP / training step | attention share of FLOPs |
| ---: | ---: | ---: | ---: |
| 4 | 23 | 8.6 | 2.7% |
| 8 | 39 | 14.9 | 4.5% |
| 16 | 71 | 28.2 | 7.9% |
| 24 | 103 | 42.3 | 11.1% |
| 32 | 135 | 57.4 | 14.1% |

**Steps to first val ≥ 0.95 at the target N** (gated curriculum + replay 0.5; per seed 7 / 17 / 27):

| N | steps | train s for the full 60k run |
| ---: | --- | --- |
| 16 (alphabet 16, round 3) | 21k / 15k / 24k | 2,193 / 2,770 / 2,158 |
| 24 (alphabet 26) | 18k / 15k / 39k | 3,277 / 3,533 / 2,507 |
| 32 (alphabet 32, B2 probe) | 21k / 27k / 15k | 4,479 / 3,536 / 6,496 |

**Reading.**
* **Per-step compute grows roughly linearly in N.** The dense part dominates, and the quadratic attention term is still under 15% at N=32. Per-step FLOPs at N=32 are 2.0× those at N=16.
* **Steps-to-0.95 do not grow with N.** The median is 21k at N=16, 18k at N=24 and 21k at N=32. Step counts are dominated by the seed-dependent wait for the early (2- and 4-pair) gates. Once a stage binds, the longer stages pass their gates within a few hundred to a few thousand steps.
* **Total cost to reach 0.95 therefore scales roughly linearly in N** (time and FLOPs), with large seed variance on top. It is neither quadratic nor worse in this range.
* Wall-clock for a full 60k run grew from 2.2–2.8k s (N=16, 3 seeds) to 3.5–6.5k s (N=32, 3 seeds). The 6.5k s seed-27 run ran overnight under heavier machine load, so wall-clock is a noisy proxy here. The FLOP estimate gives 2.0× per step from N=16 to N=32.


## Incidents

* **Worktree loss (major).** The B2 N=32 probe (seed 7, 60k) was running when the shared Mac rebooted (2026-12-03 12:19). On 2026-12-05 20:33 the worktree was recreated from the pushed branch, deleting everything uncommitted:
  * the probe's log and result;
  * the driver logs;
  * all git-ignored checkpoints, including the frozen B1 finals (`B1_N24_alph26_60k_s17`, `_s27`, and the seed-7 pilot `Cpilot_N24_alph26_60k_s7_rerun`).

  What survived and what was done about it:
  * The B1 **sealed numbers** had already been committed (`results/sealed_round4_B1.json`), so the result stands, but its weights are not reproducible.
  * The lost probe is logged as failed. Its partial curve, read from the live log during the session, is attached in `runs.jsonl` and labelled as transcribed.
  * B2 was rerun from scratch under the same pre-registered rules.
  * From then on, every finished run is committed and pushed immediately by the driver (`commit_unit.sh`), and the probe checkpoints are tracked in git.
* **PR state.** PR #4 was switched to "ready for review" at 2026-12-05 20:33, coinciding with the worktree recreation; I did not do it. It triggered a Codex review. Per the brief, I set it back to draft.
* **Driver mistakes (no effect on results):**
  * A stray placeholder waiter process was launched and killed within a minute.
  * The first split of the part-B driver would have rerun B1; this was caught and fixed before the chain reached it.
* **Disk guard (new this round).** Free space stayed between 12 and 26 GB, and the guard never paused a run.
* **Shared machine.** The JGAR thread's training job ran during parts of A and B, so wall times are approximate. My own training stayed strictly one job at a time.
* **Commit identity.** The configured git email is personal. All round-4 commits use the GitHub noreply identity, and a grep guard blocks personal paths and emails before each commit.
  * Earlier-round branches on the remote still carry the personal email in 22 of my commits (`exp/break-recall-baseline`, `exp/scale-and-efficiency`, `exp/robust-length-general`; already squash-merged). This is flagged to the owner; nothing was rewritten or deleted.
