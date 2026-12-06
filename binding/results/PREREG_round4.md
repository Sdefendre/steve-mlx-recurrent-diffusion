# Pre-registration: round 4 (reliable cheap escape, N=24 sealed, N=32 probe, efficiency per length)

* Written 2026-12-01 ~15:50, on branch `exp/round4-reliable-and-long` off main `e17a933`, before any round-4 run (smoke tests included).
* Post-hoc changes are appended at the bottom with timestamps.
* Seeds are 7/17/27. Every decision uses val. The sealed test is used only for frozen finals, once, N = 1,000 per cell, with 95% Wilson CIs per cell and pooled.
* Params must stay 671,365 (RoPE variant). Any change will be flagged.
* Every run is logged in `runs.jsonl` / `RESULTS_TABLE.md`.

## Infrastructure (new this round; stated plainly)

* **Disk guard (new).** `binding/queue.sh` now checks free space on the repo's volume before every run, and pauses (re-checking every 60 s) while it is below `MIN_FREE_GB` = 5.
  * Round 3 had **no** automatic guard. It only logged the disk-full incident and reran the affected runs. This guard is new in round 4.
* **Chaining.** Queues are chained only by PID (`binding/queue_after.sh <pid> <queue>`), never by `pgrep -f` patterns.
* **Long chains** run detached, in their own session. After any reboot, the queue waits for the post-boot load to settle (`binding/queue_when_idle.sh`). Interrupted runs are logged as failed with their partial curve kept.
* **Paths.** `binding/scrub_paths.py` rewrites absolute paths to repo-relative form, and failure tracebacks are scrubbed at write time. A grep check for personal paths, usernames and emails runs before every commit and push.
* **Commit identity.** Commits use the GitHub noreply identity (the configured personal email is not used).
* **Forbidden set.** It now also contains the new alphabet-32 eval prompts. A handful of short alphabet-8 prompts can coincide with alphabet-32 eval prompts and are rejected from training. The effect on the training stream is negligible next to GPU nondeterminism.

## A. Escape stochasticity at 4 pairs (alphabet 8)

* **Reference.** Round 3 `A2_replay` = curriculum + RoPE, proportional curriculum `1:0.05,2:0.25,4`, replay 0.5, 12k steps. It escaped on 7/9 runs.
* **Escape** := final official val EM (frozen 4-pair val, `prepare.evaluate_candidate`) ≥ 0.90.
* **Success** := **9/9** runs (3 seeds × 3 fresh GPU repeats) at ≤ 12k.
* **Arms.** Each is single-factor against the reference, 12k steps, 9 runs, run in this order:
  * **A1:** replay 0.5 + warmup 500 + cosine decay to 0 (peak lr 5e-4).
  * **A2:** replay 0.5 + peak lr 2.5e-4 (constant). **A2b** (lr 1e-4, 9 runs) runs only if A2 "helps": A2 escapes on ≥ 4 runs before its first failure, and has not already reached 9/9.
  * **A3:** replay 0.5 + global gradient clipping at norm 1.0. The pre-clip norms are logged: mean, max and fraction clipped, per 1k-step window and per run.
* **Run order within an arm:** interleaved by seed (s7 r1, s17 r1, s27 r1, s7 r2, …).
* **Early stop.** An arm stops after its first non-escaping run, since 9/9 is then impossible. The stop is logged, and the partial result (escapes / runs completed) is reported.
* **Budget follow-up.** If an arm reaches 9/9 at 12k, the same arm runs at 8k (9 runs). If 8k is also 9/9, it runs at 5k (9 runs). The curriculum is proportional at every budget.
* **Report:**
  * per run: final val EM with 95% CI, escaped yes/no, and the escape step (first 1k-step eval with val ≥ 0.9);
  * per arm: escapes / runs, and the smallest budget with 9/9.
* **A frozen final (only if some arm reaches 9/9).** The 9 checkpoints of that arm at its smallest 9/9 budget get one evaluation on the frozen 4-pair sealed test. If no arm reaches 9/9, the answer is "no", and nothing in A is sealed.
* **A4: determinism.**
  1. **CPU.** Seeds 7/17/27 × 2 repeats at 300 steps (replay-0.5 config). Expectation: identical param hashes within each seed.
  2. **GPU, fixed seed 7, 2 repeats × 300 steps per variant:**
     * default kernels;
     * `--det-embed` (one-hot matmul instead of embedding gather, so the backward is a matmul, not a scatter-add);
     * `--det-attn` (explicit softmax attention instead of the fused SDPA kernel);
     * both.

     All variants are fp32 on the default single stream.
  3. **Claim rule.** A variant counts as deterministic only if both repeats give identical param hashes. If one does, confirm it with 2 × 3,000-step repeats.
  4. **If no variant matches,** report "the GPU path could not be made deterministic with these knobs" and stop. No determinism claim is made without matching hashes.

## B. Long lists

### B1: N = 24, alphabet 26

* **Alphabet 26.** Keys `a–z`, values `A–Z`. The in-prompt baseline is 1/N and global chance is 1/26. Prompts are 4N+4 bytes (100 at N=24), with `max_length` 128.
* **Recipe.** The round-3 pilot recipe: gated curriculum 1,2,4,8,16,24 @0.9 + replay 0.5, 60k steps.
* **Seeds.**
  * **Seed 7** reuses the round-3 pilot run `Cpilot_N24_alph26_60k_s7_rerun` (same recipe; final 60k checkpoint, no checkpoint selection). Its missing val cell at N=2 is filled in by evaluating that final checkpoint on val.
  * **Seeds 17 and 27** are new runs with `--eval-ns 2,4,8,16,24`.
* **Target.** Val EM ≥ 0.95 at every N ∈ {2, 4, 8, 16, 24} on 3/3 seeds.
* **Frozen final per seed** := the final-step (60k) checkpoint of that seed's run. The sealed evaluation runs once on the grid {2, 4, 8, 16, 24} (alphabet 26), whether or not the val target is met, and is reported as is.

### B2: N = 32 probe (seed 7 only, val only, no sealed)

* **Alphabet 32.**
  * Keys: `a–z` plus `! # $ % & *`.
  * Values: `A–Z` plus `0–5`.
  * All are single ASCII bytes, avoiding the format characters space, `=`, `;` and `?`.
* **Baselines and length.** In-prompt baseline 1/32; global chance 1/32. Prompts are 132 bytes, 135 tokens with SEP and 2 answer slots. `max_length` is 160, which adds no parameters for RoPE (checked: 671,365).
* **Recipe.** Gated curriculum 1,2,4,8,16,24,32 @0.9 + replay 0.5, 60k steps, eval N ∈ {4, 8, 16, 24, 32}.
* **"Binds"** := val EM ≥ 0.95 at N = 32 at the final step. If it fails, one retry at 90k steps, with the failure recorded.
* **If seed 7 binds,** seeds 17 and 27 run on val only. N = 32 sealed is **not** pre-registered and will not be run.

## C. Efficiency per length (analysis only; no extra training unless a quantity is missing)

* **Sources.** For N ∈ {4, 8, 16, 24, 32}, per seed, from the existing runs:
  * N=4: R1 (round 1) and the round-3 replay runs;
  * N=8: `N8_gated_40k`;
  * N=16: `N16_gated_60k` and `Breplay_gated16_60k`;
  * N=24: B1;
  * N=32: B2.
* **Quantities.**
  * gate-transition steps;
  * the first eval step with val EM ≥ 0.95 at the target N (eval cadence stated);
  * total steps and training seconds;
  * an approximate FLOP count.
* **FLOP estimate (stated method, an estimate).** Training ≈ 3 × forward. Forward FLOPs per sequence ≈ 2 × (dense MACs per token × tokens) + attention-score FLOPs, using:
  * 9 block applications per forward (prelude + 4 core + 4 coda), plus 4 output-head applications;
  * dense MACs per block per token ≈ 4d² + 8d² (attention projections + MLP), with d = 128;
  * attention FLOPs per block ≈ 4 · L² · d;
  * tokens per row L = 4N+4+3.

  The expected row length uses the stage schedule (from the logged gate transitions) and the replay mix. It is not a measured token count; the true per-step mix was not logged.
* **Scaling statement.** Whether steps-to-0.95 and train seconds scale roughly linearly, quadratically or worse in N.
* **Load caveat.** Runs on a loaded or shared machine are marked (all of them were on the shared Mac; known incidents are listed).

## Selection

`SELECTION_round4.md` is written and committed before any sealed evaluation. It applies the rules above mechanically.

## Post-hoc changes
* 16:08: A1, A2 and A3 each stopped early under the pre-registered rule. A1: 0/1. A2: 1/2. A3: 1/2. A2b was skipped because A2 escaped only 1 run before its first failure. **No pre-registered arm can reach 9/9.**
* 16:08: in A4, two GPU variants were bit-identical across 2 × 300-step repeats: `--det-embed` alone, and `--det-embed --det-attn`. `--det-attn` alone and the default were not. Per the pre-registration, the confirmation (2 × 3,000 steps, `--det-embed`, seed 7) runs next.
* 16:10, **POST-HOC (not pre-registered):** **A5** = replay 0.5 + `--det-embed` at 12k, seeds 7/17/27 × 2 repeats (6 runs, no early stop). It measures whether *deterministic* GPU training escapes on every seed, and whether the repeat hashes match at full length. A5 is reported as a post-hoc finding. It does **not** count as the pre-registered A success, and nothing from A5 gets sealed.
* 16:10, ordering: the part-B driver was split. B1 (seeds 17, 27) was already running and continues unchanged. After it, the A4 confirmation and A5 run, then B2 (`binding/round4_chain2.sh`, `round4_B2.sh`). This keeps one training job at a time. A bug in the first split, which would have rerun B1, was caught and fixed before the chain reached it.
* 2026-12-05 20:35: **Worktree loss.** The B2 N=32 probe (seed 7, 60k) was running when the machine rebooted (2026-12-03 12:19). The worktree was then recreated from the pushed branch (2026-12-05 20:33).
  * Everything uncommitted was deleted: the probe's log and result, driver logs, and the git-ignored checkpoints.
  * The lost checkpoints include the frozen B1 finals for seeds 17 and 27 and the seed-7 pilot. Their sealed results had already been committed.
  * The lost run is logged as failed. Its partial curve, read from the live log during the session, is attached and labelled as transcribed.
  * **B2 is rerun from scratch** with the same pre-registered logic (`round4_B2_rerun.sh`, `*_rerun` ids).
  * Every finished run is now committed and pushed immediately by the driver (`commit_unit.sh`), and the B2 checkpoints are tracked.
* 2026-12-05 20:35: PR #4 had been switched from draft to "ready" at 2026-12-05 20:33 (not by me; it coincided with the worktree recreation). I switched it back to draft per the brief.
