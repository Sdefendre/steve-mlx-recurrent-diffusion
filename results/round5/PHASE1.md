# Round 5 · Phase 1 verification

[Pre-registration](../../docs/ROUND5_JEPA_PREREG.md) committed at `a7795be` before training. [Timings and run records](TABLE.md) use seed 99, target N = 4 and MLX 0.30.3 on Metal. No grid runs or sealed scoring took place in Phase 1. No Phase 1 weights were retained. The reference trainer wrote its usual final checkpoint inside a temporary directory.

## Validation-only pilot

The sole pilot used the registered λ = 0.10 and regularizer weight 0.05. The 256-row training probe passed the first gate at step 500 with EM 1.000. The model stayed at two pairs. Final four-pair EM was 253/1,000, close to the in-prompt chance rate of 0.25 (global chance 0.125). The pilot gives no comparison of escape reliability or speed. No tuning followed.

| Step | Training pairs at step | Four-pair val EM |
| ---: | ---: | ---: |
| 500 | 1 | 0.000 |
| 1,000 | 2 | 0.244 |
| 1,500 | 2 | 0.152 |
| 2,000 | 2 | 0.173 |
| 2,500 | 2 | 0.224 |
| 3,000 | 2 | 0.253 |

[Raw pilot log](R5_pilot_N4_s99_C.log) and [JSON](R5_pilot_N4_s99_C.json) include loss components for the last batch of each window. The first 50 losses match the C smoke exactly.

## Timing estimate

Extrapolating the three 300-step wall times (3.6, 4.1, 6.1 seconds) directly to 108,000 steps per arm gives **82.8 minutes**. Each smoke included startup and validation, and every training row had only one fact.

For a length-aware estimate, the [earlier run records](../../binding/results/runs.jsonl) give cumulative seconds through step 12,000 including periodic evaluation. Use A5 deterministic repeat a for N=4, N8 gated for N=8 and Breplay gated for N=16, including the seed 17 rerun.

| Target | Seed 7 | Seed 17 | Seed 27 |
| ---: | ---: | ---: | ---: |
| 4 | 171.3 | 171.7 | 170.6 |
| 8 | 225.5 | 209.7 | 189.5 |
| 16 | 162.5 | 523.2 | 164.7 |

Scale the 1,988.7-second total by the smoke training-time ratios, 1 + 3.3/2.8 + 5.3/2.8. That gives **about 2 h 15 min** for all 27 serial runs. Allow roughly 2–3 h, excluding pushes, sealed scoring and reporting. The older schedules and validation cadences differed. Cost depends on how early each arm reaches longer sequences and on other use of the Mac.

## Verification

- [Reference](R5_parity_round4.json) and [arm A](R5_parity_A.json) ran for 200 GPU steps each with identical options, including clip 1.0 and deterministic embedding. Batch hashes, first 50 losses and all final parameter bytes matched. The sorted parameter SHA-256 was `88e52f148e5d3ed44df5ed4ff97aae77720de278e8ebd355b80e6901246f86e6`.
- The three smokes had identical batch hashes before replacing B's masked batch with shifted inputs. The curriculum can cause later training streams to diverge when gates open at different times.
- Checks covered 1,536 view pairs across both alphabets and all replay lengths, including exact prompt exclusion after restoring ordinary separators, both masked suffixes, zero target gradient, nonzero context and predictor gradients, NumPy agreement, causal prefix isolation, greedy feedback, disk and lock checks, grid order and the incomplete-grid scoring guard.
- 16 distinct tests passed across the runs below. The lock test initially encountered the running pilot's lock during a repeat. The test now uses a separate temporary lock. Training kept its shared lock throughout.

```sh
python3.11 -m unittest discover -s . -v
(cd binding && python3.11 -m unittest -v test_jepa test_next_token test_round5.RunnerTests)
python3.11 binding/test_round5.py ParityTests -v
```

The last command reproduces the GPU comparison and requires the pinned commit in local history. The original evidence was captured with `python3.11 binding/test_round5.py -v --record`. A repeat without that flag leaves the committed evidence untouched.
