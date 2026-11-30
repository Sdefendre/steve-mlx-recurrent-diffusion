# Validation Record

## 1. Original Build-Session Validation (November 30, 2026 — Restricted Codex Sandbox)

- Host architecture: `arm64`.
- MLX and NumPy packages found in the existing Python 3.9 environment.
- All project Python source parses and compiles with a workspace-local cache.
- Three portable tests passed: UTF-8/EOS tokenization, synthetic task labels,
  and durable idempotent memory insertion/retrieval across connections.
- CLI help and explicit memory writes work without importing MLX.
- Installed MLX source was checked for attention, gradient and loss API usage.
- Importing `mlx.core` aborted with an Objective-C `NSRangeException` during
  `mlx::core::metal::Device` initialization because no Metal device was exposed
  to the restricted session. Hardware model and RAM could not be read via
  restricted `sysctl`.

---

## 2. Native Local Metal Verification (November 30, 2026)

Verified natively on Apple M4 Pro (`24.0 GB` unified memory, macOS `27.3`,
`/opt/homebrew/bin/python3.11` `3.11.18`, `mlx 0.30.3`, `numpy 2.2.6`,
`Device(gpu, 0)`, `mx.metal.is_available() == True`; `/usr/bin/python3` `3.9.6`
with `mlx 0.29.3` also confirmed Metal access natively outside the sandbox).

### Verified Passing
- **Portable unit tests** (`test_data.py`): `3/3` tests pass (`0.004s`) without importing MLX.
- **GPU smoke test** (`run.py smoke`): passed on Metal (`loss=6.0975`, `58,981` smoke parameters; [`results/smoke.json`](results/smoke.json)).
- **Default parameter count**: measured `679,557` parameters (`width=128, max_length=64, loops=4`; [`results/environment.json`](results/environment.json)).
- **Bounded training runs** (6 runs, `721.35s` total; [`results/training_runs.json`](results/training_runs.json)):
  - `tiny_200` (200 steps, batch 8, lr `3e-4`, 2k data, `2.61s`)
  - `recurrent_l4` (3,000 steps, batch 32, lr `1e-3`, 2k data, `102.49s`)
  - `recurrent_l4_lr5e4` (3,000 steps, batch 32, lr `5e-4`, 2k data, `100.17s`)
  - `recurrent_l4_6k` (6,000 steps, batch 32, lr `5e-4`, 2k data, `224.75s`)
  - `recurrent_l4_6k_20k` (6,000 steps, batch 32, lr `5e-4`, 20k data, `209.83s`)
  - `baseline_l1_20k` (6,000 steps, batch 32, lr `5e-4`, `loops=1`, 20k data, `81.48s`)
- **Disjoint held-out evaluation** (`benchmark.py`, `N=500` `final_test` with `0` overlap against train & pilot pools; [`results/benchmark_results.json`](results/benchmark_results.json)):
  - Trained models learned in-prompt digit extraction (`94.2%–100.0%` vs `12.5%` 8-way chance), **but did not exceed the `25.0%` in-prompt random baseline** on `final_test` (`0.258` `[0.222, 0.298]` for `recurrent_l4_6k_20k` vs `0.226` `[0.192, 0.265]` for `baseline_l1_20k`).
  - `recurrent_l4_6k` memorized the 2,000-row pool (`0.658` train fit vs `0.244` `final_test`), which disappeared on 20,000 rows (`0.250` train vs `0.258` test).
- **Checkpoint round-trip**: `max_logit_abs_diff = 0.0`, `max_quality_abs_diff = 0.0`.
- **SQLite memory persistence**: verified deduplication and cross-process retrieval; `generate --memory` ran cleanly (output `"33"`, as model was not trained on `\n`-prepended prompts).
- **Continued training (`--resume`)**: 100 steps on 16 synthetic novel-key `'z'` rows reached `1.000` on those rows while dropping `final_test` from `0.258` to `0.208` (`-0.050` forgetting).
- **Multimodal CLI shape flow**: `[2, 48]` image + `[3, 32]` audio `.npy` inputs executed end-to-end (untrained adapters).

### Remaining Unverified
- Convergence of key-value associative recall beyond the 25% in-prompt value baseline.
- Any advantage of recurrent depth (`loops=4` vs `loops=1`) once key-value binding converges.
- Paired multimodal training/understanding, open-ended English behavior, or memory-conditioned prompt training.

See [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md) for complete methodology, tables, raw sample outputs, and analysis.

---

## 3. Bounded Karpathy-Style Autoresearch Hill Climb (November 30, 2026)

Implemented in [`autoresearch/`](autoresearch/) on branch `autoresearch/2026-11-30` (credited to `karpathy/autoresearch@228791fb` and `trevin-creator/autoresearch-mlx@766a25ff`), using a 60.0s local budget (`AUTORESEARCH_TIME_BUDGET=300` for upstream 5-min parity) and frozen `autoresearch/prepare.py` (`SHA-256: aad470b3c074917e5c7e7c700d686cfb130d2d7267358cb4007738d5e7245784`).

### Verified
- **Immutable splits (`0` overlap):** `train=100,000` (`seed=42001`), `val=1,000` (`seed=52002`), `sealed_test=1,000` (`seed=62003`), disjoint from all archival splits (`7`, `92831`, `20261130`).
- **4 sequential 60s trials (`seed=7`):**
  - `trial_00_baseline` (`keep`): `val_value_nll=1.719200`, `val_exact_match=0.236`, `1,847` steps.
  - `trial_01_opt_obj` (`keep`, unablated bundle: unpadded batch + cosine bias-corrected AdamW + grad clip + 3x value/depth-weighted loss): `val_value_nll=1.395957`, `val_exact_match=0.269`, `3,264` steps, `197.3 MB` peak VRAM.
  - `trial_02_reinject_qknorm` (`discard`, reverted): `val_value_nll=1.411202`, `val_exact_match=0.247`, `2,340` steps.
  - `trial_03_rope_swiglu_gate` (`discard`, reverted): `val_value_nll=1.396849`, `val_exact_match=0.268`, `3,262` steps.
- **3-seed confirmation (`seeds 7, 17, 27`) on untouched `sealed_test` (`N=1,000`):**
  - Baseline `sealed_value_nll`: `1.7360 ± 0.0561`, `val_exact_match`: `0.2523 ± 0.0142` (`0.236, 0.259, 0.262`), `sealed_exact_match`: `0.2293 ± 0.0081`.
  - Trial 1 bundle `sealed_value_nll`: `1.4012 ± 0.0060` (`-0.3348` nats, `1.000` in-prompt rate, `1.000` EOS acc), `val_exact_match`: `0.2387 ± 0.0242` (`0.266, 0.230, 0.220`), `sealed_exact_match`: `0.2363 ± 0.0263` (no significant gain over `25.0%` in-prompt random baseline).
  - **Guardrail verdict:** Because `val_exact_match` regressed on 2/3 seeds (`17, 27`) and in mean (`0.2523 -> 0.2387`), Trial 1 failed exact-match confirmation and was **not** promoted; conservative baseline (`3079d75`) is retained in `autoresearch/train.py`, while Trial 1 is preserved separately under `autoresearch/candidates/trial_01_opt_obj.py`.
- **Portable PyTorch Colab port (`colab/`) & JGAR (`RESEARCH_DIRECTIONS.md`):**
  - PyTorch CPU behavioral tests (`2/2`) and a 3-update end-to-end smoke run passed locally; Google Drive upload was rejected by automatic approval review (user approval pending) and no Google cloud training has occurred.
  - JGAR is documented strictly as an untested future research hypothesis.

See [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md#9-karpathy-style-autoresearch-hill-climb) for complete tables, [`RESEARCH_DIRECTIONS.md`](RESEARCH_DIRECTIONS.md) for JGAR future directions, and [`colab/COLAB_STATUS.md`](colab/COLAB_STATUS.md) for the separately validated PyTorch Colab port.

