# Round 5 · JEPA views objective (pre-registered experiment 1)

Registered before training on the round-4 code at `fed05ac7c21eaa221b8d4d68518a1d1fbdf0dcb2`.

**Hypothesis.** At 12,000 updates, predicting a second rendering of the same facts helps C escape the key-value recall plateau more often than A or reach target validation exact match (EM) 0.95 sooner, without sacrificing final validation or sealed EM. A null result is informative. The motivation is the paired-view hypothesis of [Balestriero & LeCun](https://arxiv.org/abs/2610.39302). This experiment measures recall on synthetic text.

## Matched design

| Target pairs | Stages | Keys | Values | Max length |
| ---: | --- | --- | --- | ---: |
| 4 | 1, 2, 4 | abcdefgh | 12345678 | 64 |
| 8 | 1, 2, 4, 8 | abcdefgh | 12345678 | 64 |
| 16 | 1, 2, 4, 8, 16 | abcdefghijklmnop | 0123456789ABCDEF | 128 |

Use each row's alphabet at every stage, including replay. Run targets in table order, then seeds 7, 17, 27, then A, B, C within each seed. All 27 runs start from scratch and get 12,000 steps apiece (324,000 total). No early exits for missed gates or low scores. One GPU training process at a time. Abort before each run below 3 GiB free. Keep only final grid weights for sealed scoring and push each run's log and JSON.

All arms use the 260-token byte vocabulary and **671,365 parameters each** (A = B = C). Use the RoPE ResearchModel, width 128, 4 heads, 4 shared-core loops, MLX GPU with A4 one-hot matmul embedding and fused attention. Batch 32, constant AdamW learning rate 0.0005, weight decay 0.01, no bias correction or warmup. Clip the global gradient norm to **1.0** before each update in all arms. Round 4's A4 and A5 used no clipping and a proportional schedule. A3 tested clip 1.0. Here we combine the A4 kernel with the gated long-list recipe and common clipping.

Advance one stage at EM ≥ 0.90 on 256 fresh training-distribution probes, tested every 250 steps after at least 500 steps in the stage. Replay 0.5 means each row has probability 0.5 of drawing uniformly from 1 through the current stage inclusive, otherwise use the current stage. Use the existing frozen 100k pool for 4 pairs on alphabet 8, generated rows otherwise. Use the same initialization and row/corruption RNG seed per matched run. B consumes the same corruption draws and discards the corruption. C has a separate view RNG. Probe RNG seed is seed + 3,000,017. The shared stream is identical while gate histories agree. Model-dependent transitions can change subsequent rows and lengths. Record transitions and hashes. Expect deterministic results per seed on this MLX/GPU stack.

## Objectives and decoding

- **A** uses the existing random masking of value and EOS, with at least one hidden. At each depth the loss is mean cross-entropy on selected tokens plus 0.1 times the mean squared error of predicted quality against detached per-row selected-token accuracy. Average over depths. Use the final depth's two-step, confidence-first masked decoder.
- **B** uses causal attention including the diagonal and excluding PAD keys in the prelude, every core iteration and the coda. Teacher-force the prompt, SEP and value. Predict value at SEP and EOS at value. Supervise only these shifted targets with A's depth averaging and quality term, pooling quality at SEP. Greedily decode from SEP then the generated first token, stopping at EOS or two tokens. Use this decoder for probes, validation and sealed scoring.
- **C** retains A's entire supervised batch and decoder. Add two separate, fully answer-masked passes of the same trunk at training time only. No cross-row attention. The extra compute is part of the intervention. Compare at equal steps and report timing.

### Paired training views

For each training prompt, independently shuffle its key-value pairs for each view. View 1 uses the original keys and format, e.g. `a=1 b=3; a=?`. For view 2 draw one uniform random bijection over the entire key alphabet and apply it consistently to all keys and the query. Keep the values and their associations. Use existing ASCII bytes for alternate separators, e.g. `h:3|c:1!|c:?`. These bytes require no vocabulary expansion. Both inputs end with SEP, MASK, MASK before right padding. Neither pass sees a target suffix token or uses the answer label. The queried value is necessarily present among the facts.

Use only training rows and a dedicated RNG seeded with seed + 4,000,037. Reject held-out prompts via `tasks.forbidden_prompts()` for generation and probes. Check each transformed prompt in ordinary syntax before rendering alternate separators, retrying the transformation on collision. Test sampled views against held-out prompt sets both literally and after restoring separators. This guards exact prompt overlap, without excluding equivalent facts in different orders. No views of validation or sealed rows. The frozen 4-pair train/val/sealed seeds are 42001/52002/62003. For the other targets use `tasks.split` with validation/sealed bases 7,100,000/8,200,000 plus 1,000 × N plus alphabet size. Held-out prompt membership is used for exclusion only. No sealed scoring before the grid is complete.

### Latent objective

Let X and Y be the batch of final normalized coda states at the unique SEP after loop 4 in views 1 and 2. Stop gradients into Y. The same online network gives a matched target without an EMA schedule or another set of weights. Use a tied 128 → 32 → 128 predictor P(X) = GELU(XW) Wᵀ + b. W and b belong to the existing text-unused audio adapter (128 × 32 and 128). Only C uses these 4,224 parameters for prediction. No audio is supplied. The predictor is absent from decoding.

For batch size m = 32 and dimension d = 128, use row-wise normalization u(v) = v / sqrt(max(sum(v²), 1e-12)). Apply the [VICReg](https://arxiv.org/abs/2105.04906) variance and covariance penalties to X before row normalization.

```text
J = mean_i [1 − dot(u(P(X_i)), u(stop_gradient(Y_i)))]
H = X − column_mean(X)
S = Hᵀ H / (m − 1)
V = mean_j max(0, 1 − sqrt(S_jj + 1e-4))
K = sum_{j ≠ k} S_jk² / d
R = V + 0.04 K
L_C = L_A + 0.10 J + 0.05 R
```

Fix λ = 0.10 and regularizer weight 0.05 now. Run one validation-only sanity pilot at this single λ for 3,000 steps, target 4, seed 99, reporting all 500-step readings. No coefficient selection or retuning. Also run 300-step smoke tests for A/B/C at target 4, seed 99, and a 200-step GPU weight comparison of A against unchanged code using seed 99. These are excluded from the grid. No tuning on grid seeds or sealed data. Stop for independent review before the grid.

## Endpoints and verdict

Evaluate 1,000 fixed target-N validation rows every 500 steps, even before reaching that stage. Escape means **final** target validation EM ≥ 0.90. Report escapes x/3 per arm per N, each final validation EM and the first scheduled step at EM ≥ 0.95. Record “not reached” if absent. Rank these above 12,000 for the three-seed median, with two unreached medians tied. A transient crossing counts for speed only.

After all 27 runs are logged, use `binding/eval_sealed.py` once on the final weights, 1,000 sealed rows per run at its target N. Report exact correct counts, EM and two-sided Wilson 95% intervals per run. No selection of checkpoints or reranking by sealed scores. Three seeds are a small descriptive sample. Wilson intervals measure prompt uncertainty, not seed variability.

Compare C against A only. Count escapes across all nine seed/target combinations per arm. Compare median steps separately at each N. For accuracy compare the three-seed mean at each N separately for final validation and sealed EM, using unrounded counts. Apply loss first if criteria conflict.

1. **Loss** if C escapes fewer times, is slower at two or more targets, or trails A by more than 0.01 on any of the six accuracy comparisons.
2. **Win** if C passes those guards and either escapes more often or is faster at two or more targets.
3. **Mixed** otherwise, including ties. B is a reference only.

Publish per-run data, curves, time-to-threshold plots, caveats and deviations. Keep the PR in draft through Phase 1. Do not merge.
