# Breaking the 25% associative-recall plateau

**Verdict:** the plateau is broken. A curriculum on the number of pairs combined with rotary (relative) position
embeddings learns key→value binding reliably. The model stays under 1M parameters and keeps the shared
recurrent core, quality controller and masked-diffusion decoding. It reaches **sealed-test EM 0.9973 ± 0.0038**
(mean ± SD over seeds 7/17/27; pooled 2,992/3,000, 95% Wilson CI [0.9947, 0.9986]). The unchanged baseline trained for the
same 20k steps on the same seeds scores **0.320 ± 0.122** (pooled CI [0.304, 0.337]), and the original 60 s baseline
scored 0.2293 ± 0.0081. The in-prompt baseline is 25%. Neither ingredient works alone: RoPE alone never left the plateau
(3/3 seeds), and the curriculum alone was erratic (val EM 0.47–0.99).

* Follow-up (8/16 pairs, zero-shot length generalization, minimum step budget): [`SCALE_REPORT.md`](SCALE_REPORT.md)
* Round 3 (escape stochasticity, one model for all lengths, 16-pair robustness): [`ROUND3_REPORT.md`](ROUND3_REPORT.md)
* Diagnosis written before any tuning: [`DIAGNOSIS.md`](DIAGNOSIS.md)
* Every run, including smoke tests and failures: [`results/RESULTS_TABLE.md`](results/RESULTS_TABLE.md)
  (raw: [`results/runs.jsonl`](results/runs.jsonl), per-run logs with val curves: [`logs/`](logs/))
* Selection record, frozen before the sealed test: [`results/SELECTION.md`](results/SELECTION.md)
* Sealed-test output: [`results/sealed_test.json`](results/sealed_test.json)

## 1. Setup

* **Task.** 4-pair associative recall: keys from `a..h`, values from `1..8`, then a query key. Baselines are 12.5%
  (any digit) and **25%** (any in-prompt digit). The latter is the bar: every query-independent strategy scores about 25%
  ([`DIAGNOSIS.md`](DIAGNOSIS.md) §2).
* **Harness.** The frozen [`autoresearch/prepare.py`](../autoresearch/prepare.py) splits and evaluator (SHA-256
  `aad470b3…784`, unchanged): train 100k, val 1k (seed 52002), sealed test 1k (seed 62003), all disjoint.
  EM is the official 2-step masked-diffusion decode at fixed depth. *val value-NLL* is the cross-entropy on the answer
  value byte given `[prompt, SEP, MASK, MASK]`.
* **Baseline.** The retained [`autoresearch/train.py`](../autoresearch/train.py) model, loss, noise schedule and optimizer
  (AdamW lr 5e-4, wd 0.01, MLX default no bias correction, batch 32, constant lr, 4 loops, width 128, 679,557 params).
* **Trainer.** [`train_exp.py`](train_exp.py) reproduces that baseline by default, with one difference: it uses a fixed
  **step** budget instead of 60 s of wall clock. The machine was shared with another job, so a wall-clock budget is not
  reproducible. 2k steps ≈ the old 60 s budget. Dynamic padding is also used, but it doesn't change the math, because
  PAD keys are masked and carry no loss.
* **Protocol.** Each experiment changes one factor against the current incumbent. Selection uses val only. The sealed
  test was run once, after [`results/SELECTION.md`](results/SELECTION.md) was written, and only for the selected config
  and the baseline on the same seeds.

## 2. What the plateau was (summary of [`DIAGNOSIS.md`](DIAGNOSIS.md))

The 25% models **ignore the query**. Swapping the query key across all 4 keys in a prompt leaves the prediction
unchanged on 91.5–99% of prompts. p(true value)/p(in-prompt values) is 0.244–0.252, and no attention head reads the
queried pair. There is no first/last-pair shortcut and no pipeline bug (targets aligned, no label leak, splits disjoint).
The loss was already answer-only. Trial 1's NLL gain (1.72 → 1.40 ≈ ln 4) only concentrated mass on the 4 in-prompt
digits.

## 3. Experiments (val EM, N=1,000; all runs 20k steps unless noted)

### Round 0/1: single factors vs the baseline

| factor (vs baseline) | params | seed 7 | seed 17 | seed 27 |
| --- | ---: | ---: | ---: | ---: |
| baseline @ 2k steps (≈ old 60 s budget) | 679,557 | 0.250 | — | — |
| **steps 2k → 20k** (`A1`) | 679,557 | **0.487** | 0.249 | 0.236 |
| **curriculum: 1 pair (<1k) → 2 pairs (<5k) → 4** (`S1`) | 679,557 | **0.746** | **0.473** | **0.993** |
| lr 1e-3 | 679,557 | 0.257 | | |
| warmup 1k + cosine decay | 679,557 | 0.248 | | |
| weight decay 0.1 | 679,557 | 0.238 | | |
| fresh random data every step | 679,557 | 0.258 | | |
| loss on value token only | 679,557 | 0.000 † | | |
| batch 64 | 679,557 | 0.255 | | |
| loops 8 (shared core, so same params) | 679,557 | 0.237 | | |
| AdamW bias correction | 679,557 | 0.246 | | |
| train-time random position shift 0–40 | 679,557 | 0.258 | | |
| RoPE instead of learned absolute positions (`P2`) | 671,365 | 0.251 | 0.231 | 0.238 |

† Without EOS supervision the official decoder never emits EOS, so EM is 0 by construction. Its value-NLL (1.42 ≈ ln 4)
shows no binding either.

### Round 2: single factors on top of the curriculum incumbent (`S1`)

| factor (vs `S1`) | params | seed 7 | seed 17 | seed 27 |
| --- | ---: | ---: | ---: | ---: |
| `S1` (incumbent) | 679,557 | 0.746 | 0.473 | 0.993 |
| **+ RoPE** (`R1`) | 671,365 | **0.998** | **1.000** | **1.000** |
| + random position shift 0–24 (`R2`) | 679,557 | 0.251 | 0.233 ‡ | |
| extra 3-pair stage, 1→2→3(<9k)→4 (`R3`) | 679,557 | 0.931 | 0.230 | 0.515 |

‡ The first attempt at this run was killed at about 5k steps when the queue runner hit a 2-hour tool limit. That kill
is logged as failed in the table. The value shown is the rerun.

### Follow-up, logged after selection, not eligible: `R3` (3-stage curriculum) + RoPE (`C1`)

`C1` scored 0.874 / 0.981 / 0.998 (671,365 params). That is worse than or equal to `R1` on every seed, so the extra
3-pair stage does not help.

## 4. Final result (sealed test, N=1,000 per seed, evaluated once)

| config | params | steps | seed 7 | seed 17 | seed 27 | mean ± SD | 95% CI (t over seeds) | pooled 95% Wilson CI | value-NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| **curriculum + RoPE (`R1`)** | 671,365 | 20,000 | 0.993 [0.986, 0.997] | 1.000 [0.996, 1.000] | 0.999 [0.994, 1.000] | **0.9973 ± 0.0038** | [0.988, 1.000] | **[0.9947, 0.9986]** | 0.012 |
| baseline, same steps (`A1`) | 679,557 | 20,000 | 0.460 [0.429, 0.491] | 0.267 [0.241, 0.295] | 0.234 [0.209, 0.261] | 0.320 ± 0.122 | [0.017, 0.624] | [0.304, 0.337] | 1.339 |
| original baseline, 60 s budget (prior session) | 679,557 | 1.4k–1.8k | 0.234 | 0.234 | 0.220 | 0.2293 ± 0.0081 | | | 1.736 |

Per-seed brackets are 95% Wilson CIs. For `R1`, the exact binomial p vs 25% underflows to 0 (< 1e-300) on every seed. The quality
controller is now confident, so adaptive halting (t = 0.8) exits after 2 loops with EM 0.995 / 1.000 / 1.000. EOS
accuracy is 1.000 and the in-prompt rate is ≥ 0.998.

Final-model checks (val; [`diag/`](diag/)):

* **Binding is uniform across slots.** Accuracy by queried pair is 1.00/0.99/1.00/1.00 (seed 7) and 1.00 on every pair
  (seed 17). The prediction changes when the query is swapped on 100% of prompts.
* **Recurrence is not what solves it.** Val EM by fixed loop count is 0.997–1.000 at 1–4 loops and 0.986–1.000 at 6–8
  loops ([`diag/R1_depth_sweep_val.json`](diag/R1_depth_sweep_val.json)). A single core pass suffices; extra loops add
  latency, not accuracy.

## 5. Interpretation: what worked and why

1. **Training length was the first blocker, but not a reliable fix.** At 2k steps no run can bind. With 20k steps the
   baseline escaped the plateau on 1 of 3 seeds (seed 7: 0.487, sealed 0.460). The escape is an abrupt, stochastic phase
   transition (seed 7 at roughly 13–16k steps).
2. **With learned absolute positions, binding is learned one slot at a time.** Every partially escaped model showed the
   same pattern. Baseline seed 7 is 95% correct when the query hits pair 1 and about 33% on the other pairs. The
   curriculum on seed 17 learns only pair 1; on seed 7, pairs 0 and 3. Because positions are fixed (every prompt is
   20 bytes), the model builds a separate position-specific comparator for each slot. Each one is its own phase
   transition, and solving all four depends on luck.
3. **The curriculum makes the query→value dependence discoverable.** With 1–2 pairs, ignoring the query costs much more:
   the in-prompt guess is worth 50–100% rather than 25%. All 3 seeds of `S1` escaped the plateau, versus 1/3 for the
   baseline. One seed of the 3-stage variant `R3` did not escape. Alone, it still mostly learns slot-specific circuits (0.47–0.99).
4. **RoPE makes the circuit position-invariant, but it can't start the escape alone.** With relative positions, "read
   the value two tokens after the key that matches the query" is the same computation at every slot. A circuit learned
   on 1–2-pair prompts therefore transfers to all four slots. RoPE without the curriculum stayed at about ln 4 on 3/3
   seeds, because the baseline-style 4-pair objective never gave it enough signal to leave the plateau within 20k
   steps. The combination is what works: 3/3 seeds ≥ 0.998 on val.
5. **What did not help, and why.** lr 1e-3, cosine/warmup, weight decay 0.1, batch 64, bias correction, fresh data,
   8 loops and train-time position shifts all stayed at or near the ln 4 plateau on seed 7. Several of them (cosine, wd,
   batch 64, bias correction) only sharpened the "uniform over in-prompt digits" solution (NLL → 1.39–1.42).
   Position shifting on top of the curriculum *hurt* (2/2 seeds stuck at about 25%): it makes the absolute-position
   embedding noisy without making the circuit relative. The extra 3-pair curriculum stage was inconsistent.

## 6. Caveats (read before citing)

* **Batch-1 negatives are single-seed (seed 7).** The plateau escape is stochastic (baseline: 1/3 seeds), so a factor
  that "failed" on seed 7 might escape on another seed. They show those factors are not a reliable fix within 20k
  steps, not that they can never help. The winners (curriculum, curriculum + RoPE) and RoPE alone have 3 seeds each.
* **The final config differs from the original baseline in three factors:** steps 2k → 20k, curriculum, RoPE. Each was
  accepted one at a time against its incumbent. RoPE was rejected alone in round 1 and accepted on top of the curriculum
  in round 2, so the gain is an interaction, not two additive effects. The fair compute-matched comparison is the 20k-step
  baseline (sealed 0.320 ± 0.122).
* **Compute.** 20k steps × batch 32 is about 4.5–5.5 min of training on a shared M4 Pro (`train s` column), about 10×
  the old 60 s budget.
* **Seeds are not bit-reproducible.** MLX GPU kernels are nondeterministic: two baseline runs with seed 7 differed by step
  1,000. Seed labels fix the data order and initialisation, not the exact trajectory.
* **Curriculum prompts.** 1- and 2-pair prompts are generated on the fly. They can never equal a 4-pair val/sealed prompt.
  4-pair training still draws only from the frozen 100k pool.
* **Attention probe is limited.** The probe only measures *direct* attention from the value MASK to the true value byte.
  The binding route can pass through other positions: seed 17's final model has a head with +0.25 selectivity, while
  seed 7's has only +0.06. The behavioural tests (query swap, per-slot accuracy) are the primary evidence.
* **What did not change.** No symbolic lookup and no label leakage. The quality controller, shared recurrent core,
  prelude/coda and 2-step masked-diffusion decoding are all unchanged. The RoPE variant
  ([`models.py`](models.py)) only replaces the learned absolute position table (−8,192 params) with rotary q/k rotations
  and is text-only; its image/audio prefix path raises an error.

## 7. Reproduce

```sh
# diagnosis (val only) and task sanity checks
python3.11 binding/sanity_check.py
python3.11 binding/diagnose.py --ckpt autoresearch/checkpoints/baseline_seed7 --out binding/diag/baseline_seed7.json
# final config, one seed (≈5 min on M4 Pro)
python3.11 binding/train_exp.py --run-id R1_curric+rope_s7 --steps 20000 --eval-every 1000 \
    --curriculum 1:1000,2:5000,4 --pos rope --seed 7
# matched baseline
python3.11 binding/train_exp.py --run-id A1_long20k_s7 --steps 20000 --eval-every 1000 --seed 7
# whole queue (serial, one job at a time): binding/queue.sh binding/queues/q2.txt
# sealed test (only after selection is frozen)
python3.11 binding/eval_sealed.py --group final_curric_rope=R1_curric+rope --group baseline_20k=A1_long20k --seeds 7 17 27
python3.11 binding/make_table.py
```

Checkpoints for the six sealed-evaluated models are committed under `binding/checkpoints/` (`R1_curric+rope_s{7,17,27}`,
`A1_long20k_s{7,17,27}`). All other checkpoints are git-ignored.
