# Technical Report: `steve_mlx` Recurrent Masked-Diffusion Prototype

**Date:** November 30, 2026  
**Repository / Project:** `steve_mlx` (`<1M` parameter research prototype on Apple Silicon / MLX)  
**Primary Result Summary:** Native Metal GPU execution, gradient training, checkpoint round-trip, SQLite episodic persistence, `--resume` fine-tuning, and multimodal tensor flow all work as engineered. On the synthetic associative-recall task (`11,289,600` possible prompts), extended training learns to extract digits present in the prompt (`94.2%–100.0%` in-prompt value rate vs `12.5%` 8-way chance), **but does not generalize key-value binding above the `25.0%` in-prompt random baseline** on an untouched disjoint `N=500` test set (`0.258` `[0.222, 0.298]` for 4-loop recurrent vs `0.226` `[0.192, 0.265]` for 1-loop baseline; `p = 0.356` vs 25%).

---

## 1. Hardware, OS, and Runtime Environment

All experiments ran natively on local Apple Silicon hardware with Metal GPU access (without cloud GPUs or relaxed security settings).

| Property | Measured Value |
| --- | --- |
| Machine / Architecture | `arm64`, Apple M4 Pro (`applegpu_g16s`) |
| Unified Memory | `25,769,803,776` bytes (`24.0 GB`), max recommended working set `19,069,665,280` bytes |
| OS | macOS `27.3` (Build `26C5047e`), Darwin Kernel `27.3.0` |
| Primary Python Runtime | `/opt/homebrew/opt/python@3.11/bin/python3.11` (`Python 3.11.18`) |
| MLX / NumPy Versions | `mlx 0.30.3`, `numpy 2.2.6` |
| MLX Device | `Device(gpu, 0)`, `mx.metal.is_available() == True` |
| Secondary System Python | `/usr/bin/python3` (`Python 3.9.6`, `mlx 0.29.3`, `numpy 2.0.2`, Metal available natively outside restricted Codex sandbox) |

Full environment JSON: [`results/environment.json`](results/environment.json).

---

## 2. Architecture Mapping & Parameter Breakdown

The model in [`model.py`](model.py) has **679,557** parameters under the default training dimensions (`width=128`, `heads=4`, `max_length=64`, `loops=4`, `vocab=260`) and **58,981** parameters in the `smoke` configuration (`width=32`, `max_length=48`, `loops=3`).

### Diagram-to-Implementation Mapping

| Proposed Component | Implemented Code (`file:symbol`) | Exact Behavior & Shapes | Observed Limitations |
| --- | --- | --- | --- |
| **Multimodal perception** | [`model.py:ResearchModel`](model.py#L30-L58) (`tokens`, `modality`, `image_adapter`, `audio_adapter`) | UTF-8 byte embeddings (`vocab=260`: bytes `0..255` + `PAD=256, MASK=257, SEP=258, EOS=259`), `Linear(48, 128)` for `[B, P, 48]` image patches, `Linear(32, 128)` for `[B, F, 32]` audio frames, summed with `modality` embedding (`0/1/2`) and concatenated as prefix `[image, audio, text]`. | Text-only CLI trainer never trains `image_adapter` or `audio_adapter`; no pretrained encoder or multimodal dataset. |
| **Transformer attention** | [`model.py:Block`](model.py#L18-L28) | Pre-norm bidirectional transformer block: `LayerNorm -> MultiHeadAttention(128, 4) -> residual -> LayerNorm -> Linear(128,512) -> GELU -> Linear(512,128) -> residual` with additive padding mask (`0.0` valid, `-1e9` `PAD`). | Fixed learned positional embeddings (`max_length=64` in runs, `256` default in `Config`), no KV cache, quadratic attention cost. |
| **Recurrent reasoning** | [`model.py:ResearchModel.__call__`](model.py#L44-L79) (`prelude`, `core`, `coda`) | Input passes once through `prelude`, then `self.core(x, attention_mask)` is applied `loops` times (reusing the exact same `197,760` weights), followed at each depth by `norm(coda(x))` and `output`. | Weight-tied recurrence works mechanically, but no statistically significant generalization gain over `loops=1` was observed in 6,000 steps. |
| **Metacognitive controller** | [`model.py:ResearchModel.__call__`](model.py#L68-L78), [`run.py:loss_fn`](run.py#L34-L43) | Mean-pools `coda` hidden states over `MASK` positions, applies `sigmoid(Linear(128, 1))`, trained via `0.1 * MSE(q, masked_token_acc)` at every depth. Adaptive mode halts when `depth >= 1` (`>=2` loops) and `min(q) >= threshold`. | Estimates per-step masked-token accuracy (inflated by trivial `EOS` prediction), not reasoning confidence; `float(mx.min(q).item())` triggers host-device sync overhead (`+1.8–2.0 ms/prompt`). |
| **Persistent memory** | [`data.py:Memory`](data.py#L38-L56) | SQLite table `episodes(text TEXT UNIQUE)` with `INSERT OR IGNORE` and Jaccard word-overlap retrieval (`top-k=2`) prepended with `\n` before the prompt. | External lexical lookup only; toy-trained checkpoints were never trained on `\n`-prepended episode formatting. |
| **Experience learning** | [`run.py:train`](run.py#L78-L101) (`--resume`) | Loads saved `weights.safetensors` + `config.json`, initializes a fresh `AdamW` optimizer, and runs supervised training on `--data` JSONL. | Pure supervised fine-tuning; no replay buffer, EWC, or autonomous lifelong learning; causes measurable forgetting without replay. |
| **Diffusion decoder** | [`run.py:batch`](run.py#L17-L32), [`run.py:generate`](run.py#L52-L76) | Training corrupts target bytes + `EOS` with `rate ~ U(0.15, 1.0)` (at least 1 masked token), computing cross-entropy only on masked positions. Inference initializes `[MASK]*length` and greedily unmasks the highest-confidence positions over `min(steps, length)` passes. | Every denoising pass runs the full `prelude -> core*L -> coda` stack; 2-token answers require 2 full passes (`length=2, steps=2`). |

### Default Parameter Count (`width=128, heads=4, max_length=64, loops=4`)

| Module | Parameters | Share |
| --- | ---: | ---: |
| `tokens` (`Embedding(260, 128)`) | 33,280 | 4.90% |
| `positions` (`Embedding(64, 128)`) | 8,192 | 1.21% |
| `modality` (`Embedding(3, 128)`) | 384 | 0.06% |
| `image_adapter` (`Linear(48, 128)`) | 6,272 | 0.92% |
| `audio_adapter` (`Linear(32, 128)`) | 4,224 | 0.62% |
| `prelude` (`Block`) | 197,760 | 29.10% |
| `core` (`Block`, shared across loops) | 197,760 | 29.10% |
| `coda` (`Block`) | 197,760 | 29.10% |
| `norm` (`LayerNorm(128)`) | 256 | 0.04% |
| `output` (`Linear(128, 260)`) | 33,540 | 4.94% |
| `controller` (`Linear(128, 1)`) | 129 | 0.02% |
| **Total** | **679,557** | **100.00%** |

---

## 3. Experimental Methodology

### Task & Analytical Baselines
Each example in [`data.py:synthetic`](data.py#L21-L30) samples 4 distinct keys from `a..h` and 4 distinct values from `1..8`, formats `k1=v1 k2=v2 k3=v3 k4=v4; q=?`, and asks for the matching digit (`P(8,4) * P(8,4) * 4 = 11,289,600` unique prompts).

Two distinct analytical chance baselines must be separated when interpreting scores:
1. **Global 8-way chance (`12.5%` = `1/8`):** Guessing uniformly among all 8 possible digit answers `{1..8}` without reading the prompt.
2. **In-prompt 4-way baseline (`25.0%` = `1/4`):** Learning to restrict predictions to the 4 digits present in the prompt (copying an arbitrary prompt value) **without** solving key-value binding.

To expose this distinction directly, [`benchmark.py`](benchmark.py) records both `exact_match`, `in_prompt_value_rate`, 95% Wilson confidence intervals, binomial standard errors, and exact one-sided binomial `p`-values against both `12.5%` and `25.0%`.

### Strict 3-Way Data Hygiene
To prevent selection bias from hyperparameter inspection during training:
- **`train_pool_2k`:** `synthetic(2000, seed=7)` (2,000 unique prompts).
- **`train_pool_20k`:** `synthetic(20000, seed=7)` (19,984 unique prompts; `train_pool_2k` is its exact prefix).
- **`pilot_pool`:** `synthetic(250, seed=92831)` — the first 200 disjoint rows (`pilot_val`) were used during training to diagnose `lr=0.001` oscillation and 2k-pool memorization.
- **`train_fit` (`N=500`):** First 500 rows of `train_pool_2k` (measuring training-set fit).
- **`final_test` (`N=500`):** First 500 rows of `synthetic(600, seed=20261130)` verified to have **`0` overlap** with `train_pool_20k`, `train_pool_2k`, and `pilot_pool`. `final_test` was never touched until all training runs were frozen.

### Code Changes Made for Controlled Evaluation
Minimal, backward-compatible changes were made prior to running experiments:
- [`model.py`](model.py#L44-L69): Added optional `loops=None` argument to `ResearchModel.__call__` (defaulting to `self.config.loops`) so a trained model can be evaluated across recurrent depths `1, 2, 3, 4, 6, 8`.
- [`run.py`](run.py#L52-L148): Added optional `--threshold` (default `0.8`) and `--loops` flags to `generate` and `run.py generate` for threshold sensitivity and depth sweeps.

---

## 4. Training Runs (All Preserved Outcomes)

All 6 runs used `width=128`, `context=64`, `seed=7`, totaling **721.35 seconds (~12.02 minutes)** on the M4 Pro Metal GPU.

| Run Name | Data Pool | Steps | Batch | Loops | LR | Wall Time (s) | Init -> Final Loss (Min) | Weights SHA-256 (prefix) | Raw Log |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `tiny_200` | `2k` | 200 | 8 | 4 | `3e-4` | 2.61 | `5.5983 -> 0.9777` (`0.7035`) | `e674d3443fe7...` | [`tiny_200_train.log`](results/tiny_200_train.log) |
| `recurrent_l4` | `2k` | 3,000 | 32 | 4 | `1e-3` | 102.49 | `5.6952 -> 0.9716` (`0.7628`) | `9c5ce55589bc...` | [`recurrent_l4_train.log`](results/recurrent_l4_train.log) |
| `recurrent_l4_lr5e4` | `2k` | 3,000 | 32 | 4 | `5e-4` | 100.17 | `5.6952 -> 0.7009` (`0.5676`) | `40cb75bab7c8...` | [`recurrent_l4_lr5e4_train.log`](results/recurrent_l4_lr5e4_train.log) |
| `recurrent_l4_6k` | `2k` | 6,000 | 32 | 4 | `5e-4` | 224.75 | `5.6952 -> 0.2837` (`0.2837`) | `2d01f310edc2...` | [`recurrent_l4_6k_train.log`](results/recurrent_l4_6k_train.log) |
| `recurrent_l4_6k_20k` | `20k` | 6,000 | 32 | 4 | `5e-4` | 209.83 | `5.6952 -> 0.7426` (`0.6630`) | `40a927f7e480...` | [`recurrent_l4_6k_20k_train.log`](results/recurrent_l4_6k_20k_train.log) |
| `baseline_l1_20k` | `20k` | 6,000 | 32 | 1 | `5e-4` | 81.48 | `5.6987 -> 0.6355` (`0.5596`) | `ee0871ac682b...` | [`baseline_l1_20k_train.log`](results/baseline_l1_20k_train.log) |

Each checkpoint `weights.safetensors` is `2,722,498` bytes (~2.60 MiB). Full SHA-256 hashes and metadata are recorded in [`results/training_runs.json`](results/training_runs.json).

---

## 5. Reproducible Commands

```sh
# 1. Portable unit tests (no MLX required) & Metal GPU smoke check
/opt/homebrew/bin/python3.11 -m unittest discover -s . -v
/opt/homebrew/bin/python3.11 run.py smoke

# 2. Preserved training runs (default 2,000-row synthetic pool)
/opt/homebrew/bin/python3.11 run.py train --steps 200 --batch 8 --width 128 --context 64 --loops 4 --lr 0.0003 --seed 7 --out checkpoints/tiny_200
/opt/homebrew/bin/python3.11 run.py train --steps 3000 --batch 32 --width 128 --context 64 --loops 4 --lr 0.001 --seed 7 --out checkpoints/recurrent_l4
/opt/homebrew/bin/python3.11 run.py train --steps 3000 --batch 32 --width 128 --context 64 --loops 4 --lr 0.0005 --seed 7 --out checkpoints/recurrent_l4_lr5e4
/opt/homebrew/bin/python3.11 run.py train --steps 6000 --batch 32 --width 128 --context 64 --loops 4 --lr 0.0005 --seed 7 --out checkpoints/recurrent_l4_6k

# 3. 20k-example runs (generate synthetic JSONL, train recurrent_l4_6k_20k & matched baseline_l1_20k)
/opt/homebrew/bin/python3.11 -c "import json; from pathlib import Path; from data import synthetic; Path('tmp_verify').mkdir(exist_ok=True); Path('tmp_verify/synth_20k_seed7.jsonl').write_text('\n'.join(json.dumps(r) for r in synthetic(20000, 7)) + '\n')"
/opt/homebrew/bin/python3.11 run.py train --data tmp_verify/synth_20k_seed7.jsonl --steps 6000 --batch 32 --width 128 --context 64 --loops 4 --lr 0.0005 --seed 7 --out checkpoints/recurrent_l4_6k_20k
/opt/homebrew/bin/python3.11 run.py train --data tmp_verify/synth_20k_seed7.jsonl --steps 6000 --batch 32 --width 128 --context 64 --loops 1 --lr 0.0005 --seed 7 --out checkpoints/baseline_l1_20k

# 4. Full benchmark & functional verification suite
/opt/homebrew/bin/python3.11 benchmark.py
```

---

## 6. Evaluation Results (`N=500` Train Fit vs Disjoint Held-Out `final_test`)

### 6.1 Main Model Comparison (`length=2, steps=2`, 3 warmup prompts per condition)

| Model | Mode | Split (`N=500`) | Correct | Exact Match | 95% Wilson CI | SE | In-Prompt Rate | `p` vs `25%` | Mean Loops | Mean Lat (ms) | p95 Lat (ms) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `untrained` | fixed (`d=4`) | `train_fit` | 0 | 0.000 | `[0.000, 0.008]` | 0.000 | 0.000 | `1.000` | 4.00 | 3.84 | 5.90 |
| `untrained` | fixed (`d=4`) | `final_test` | 0 | 0.000 | `[0.000, 0.008]` | 0.000 | 0.000 | `1.000` | 4.00 | 3.91 | 5.92 |
| `tiny_200` | fixed (`d=4`) | `train_fit` | 74 | 0.148 | `[0.120, 0.182]` | 0.016 | 0.632 | `1.000` | 4.00 | 3.97 | 5.84 |
| `tiny_200` | fixed (`d=4`) | `final_test` | 73 | 0.146 | `[0.118, 0.180]` | 0.016 | 0.588 | `1.000` | 4.00 | 3.87 | 5.90 |
| `recurrent_l4` (`1e-3`, 3k) | fixed (`d=4`) | `train_fit` | 145 | 0.290 | `[0.252, 0.331]` | 0.020 | 0.974 | `0.023` | 4.00 | 3.85 | 5.70 |
| `recurrent_l4` (`1e-3`, 3k) | fixed (`d=4`) | `final_test` | 137 | 0.274 | `[0.237, 0.315]` | 0.020 | 0.942 | `0.118` | 4.00 | 3.45 | 5.57 |
| `recurrent_l4_lr5e4` (`5e-4`, 3k) | fixed (`d=4`) | `train_fit` | 191 | 0.382 | `[0.340, 0.425]` | 0.022 | 0.958 | `5.1e-11` | 4.00 | 3.37 | 5.54 |
| `recurrent_l4_lr5e4` (`5e-4`, 3k) | fixed (`d=4`) | `final_test` | 131 | 0.262 | `[0.225, 0.302]` | 0.020 | 0.948 | `0.283` | 4.00 | 3.39 | 5.58 |
| `recurrent_l4_6k` (`5e-4`, 6k, 2k) | fixed (`d=4`) | `train_fit` | 329 | 0.658 | `[0.615, 0.698]` | 0.021 | 0.980 | `5.0e-82` | 4.00 | 3.34 | 5.71 |
| `recurrent_l4_6k` (`5e-4`, 6k, 2k) | adaptive (`t=0.8`) | `train_fit` | 329 | 0.658 | `[0.615, 0.698]` | 0.021 | 0.980 | `5.0e-82` | 3.02 | 3.98 | 6.27 |
| `recurrent_l4_6k` (`5e-4`, 6k, 2k) | fixed (`d=4`) | `final_test` | 122 | 0.244 | `[0.208, 0.284]` | 0.019 | 0.968 | `0.638` | 4.00 | 3.38 | 5.65 |
| `recurrent_l4_6k` (`5e-4`, 6k, 2k) | adaptive (`t=0.8`) | `final_test` | 122 | 0.244 | `[0.208, 0.284]` | 0.019 | 0.968 | `0.638` | 3.01 | 4.05 | 6.40 |
| `recurrent_l4_6k_20k` (`5e-4`, 6k, 20k) | fixed (`d=4`) | `train_fit` | 125 | 0.250 | `[0.214, 0.290]` | 0.019 | 0.980 | `0.517` | 4.00 | 3.42 | 5.57 |
| `recurrent_l4_6k_20k` (`5e-4`, 6k, 20k) | adaptive (`t=0.8`) | `train_fit` | 125 | 0.250 | `[0.214, 0.290]` | 0.019 | 0.980 | `0.517` | 4.00 | 5.22 | 7.55 |
| `recurrent_l4_6k_20k` (`5e-4`, 6k, 20k) | fixed (`d=4`) | `final_test` | 129 | 0.258 | `[0.222, 0.298]` | 0.020 | 0.972 | `0.356` | 4.00 | 3.38 | 5.52 |
| `recurrent_l4_6k_20k` (`5e-4`, 6k, 20k) | adaptive (`t=0.8`) | `final_test` | 129 | 0.258 | `[0.222, 0.298]` | 0.020 | 0.972 | `0.356` | 4.00 | 5.31 | 7.74 |
| `baseline_l1_20k` (`5e-4`, 6k, 20k, `L=1`) | fixed (`d=1`) | `train_fit` | 124 | 0.248 | `[0.212, 0.288]` | 0.019 | 1.000 | `0.558` | 1.00 | 2.51 | 4.50 |
| `baseline_l1_20k` (`5e-4`, 6k, 20k, `L=1`) | fixed (`d=1`) | `final_test` | 113 | 0.226 | `[0.192, 0.265]` | 0.019 | 1.000 | `0.903` | 1.00 | 2.55 | 4.58 |

**Key findings from Section 6.1:**
1. **12.5% vs 25.0% baseline separation:** Every 3k/6k trained model beats the 12.5% 8-way chance baseline decisively (`p < 3e-10`), because it learns `EOS` placement and extracts digits appearing in the prompt (`94.2%–100.0%` in-prompt rate). However, on `final_test` (`N=500`), **none** of the models beat the stronger `25.0%` in-prompt random baseline (`p >= 0.118`, all 95% CIs straddle `0.250`).
2. **2k-dataset memorization:** On 2,000 examples (`~96` epochs over 6,000 steps of batch 32), `recurrent_l4_6k` climbs to `0.658` (`329/500`) on `train_fit` while collapsing to `0.244` (`122/500`) on `final_test` — a `+41.4` percentage-point memorization gap.
3. **20k-dataset behavior:** Increasing the pool to 20,000 examples (`~9.6` epochs) eliminates the train/test gap (`0.250` train vs `0.258` test), confirming the 2k fit was pure memorization, while 6,000 steps at `lr=5e-4` was not sufficient to cross the associative-recall key-value binding phase transition.
4. **4-loop recurrence vs 1-loop baseline:** On the same 20k data, `recurrent_l4_6k_20k` (`0.258`, `[0.222, 0.298]`) and `baseline_l1_20k` (`0.226`, `[0.192, 0.265]`) have overlapping 95% Wilson CIs (`p = 0.356` vs `0.903` against 25%), so no recurrent-depth accuracy gain is demonstrated.

---

### 6.2 Fixed-Depth Sweep (`loops in {1, 2, 3, 4, 6, 8}`, `N=500`)

| Model | Split | `d=1` | `d=2` | `d=3` | `d=4` | `d=6` | `d=8` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `recurrent_l4_6k_20k` | `train_fit` EM | 0.260 | 0.248 | 0.250 | 0.250 | 0.248 | 0.236 |
| `recurrent_l4_6k_20k` | `final_test` EM | 0.252 | 0.248 | 0.260 | 0.258 | 0.252 | 0.252 |
| `recurrent_l4_6k_20k` | `final_test` Mean Lat (ms) | 2.54 | 2.85 | 3.33 | 3.85 | 4.43 | 5.01 |
| `recurrent_l4_6k` | `train_fit` EM | 0.626 | 0.660 | **0.672** | 0.658 | 0.614 | 0.570 |
| `recurrent_l4_6k` | `final_test` EM | 0.238 | 0.252 | 0.248 | 0.244 | 0.256 | 0.240 |
| `recurrent_l4_6k` | `final_test` Mean Lat (ms) | 2.85 | 3.27 | 3.11 | 3.70 | 4.33 | 4.81 |

- On `recurrent_l4_6k_20k`, accuracy is flat across depths `1..8` (`0.248–0.260`) while latency nearly doubles (`2.54 -> 5.01 ms`).
- On the memorized `recurrent_l4_6k` (`train_fit`), accuracy peaks inside the trained range at `d=3` (`0.672`) and degrades at extrapolated depths `d=6` (`0.614`) and `d=8` (`0.570`).

---

### 6.3 Adaptive Halting & Quality-Head Calibration (`final_test`, `N=500`)

**Threshold sweep:**

| Model | Threshold | Exact Match | Mean Loops | Min/Max Loops | Mean Lat (ms) | Mean Pred `q` |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `recurrent_l4_6k_20k` | `0.50` | 0.258 | 3.000 | 2 / 4 | 4.51 | 0.427 |
| `recurrent_l4_6k_20k` | `0.70` | 0.258 | 4.000 | 4 / 4 | 5.55 | 0.428 |
| `recurrent_l4_6k_20k` | `0.80` | 0.258 | 4.000 | 4 / 4 | 5.57 | 0.428 |
| `recurrent_l4_6k_20k` | `0.90` | 0.258 | 4.000 | 4 / 4 | 5.56 | 0.428 |
| `recurrent_l4_6k_20k` | `0.95` | 0.258 | 4.000 | 4 / 4 | 6.25 | 0.428 |
| `recurrent_l4_6k` | `0.50` | 0.246 | 2.034 | 2 / 4 | 3.55 | 0.741 |
| `recurrent_l4_6k` | `0.70` | 0.244 | 2.807 | 2 / 4 | 4.90 | 0.742 |
| `recurrent_l4_6k` | `0.80` | 0.244 | 3.013 | 2 / 4 | 5.71 | 0.743 |
| `recurrent_l4_6k` | `0.90` | 0.244 | 3.992 | 2 / 4 | 6.00 | 0.742 |
| `recurrent_l4_6k` | `0.95` | 0.244 | 4.000 | 4 / 4 | 6.08 | 0.742 |

**Per-depth controller calibration on `final_test` (`N=500`):**

| Model | Mask Condition | Depth | Mean Pred `q` | Actual Masked Acc | Signed Error (`q - acc`) | MAE | RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `recurrent_l4_6k_20k` | Both masked (`value` + `EOS`) | 1 | 0.639 | 0.629 | +0.010 | 0.196 | 0.219 |
| `recurrent_l4_6k_20k` | Both masked (`value` + `EOS`) | 4 | 0.646 | 0.627 | +0.019 | 0.199 | 0.219 |
| `recurrent_l4_6k_20k` | Value only masked (`EOS` unmasked) | 1 | 0.193 | 0.252 | -0.059 | 0.347 | 0.438 |
| `recurrent_l4_6k_20k` | Value only masked (`EOS` unmasked) | 4 | 0.210 | 0.258 | -0.048 | 0.359 | 0.441 |
| `recurrent_l4_6k` | Both masked (`value` + `EOS`) | 1 | 0.846 | 0.626 | **+0.220** | 0.297 | 0.309 |
| `recurrent_l4_6k` | Both masked (`value` + `EOS`) | 4 | 0.849 | 0.628 | **+0.221** | 0.296 | 0.310 |
| `recurrent_l4_6k` | Value only masked (`EOS` unmasked) | 1 | 0.628 | 0.238 | **+0.390** | 0.564 | 0.579 |
| `recurrent_l4_6k` | Value only masked (`EOS` unmasked) | 4 | 0.635 | 0.244 | **+0.391** | 0.561 | 0.579 |

This explains adaptive halting behavior:
- In step 1 (`[MASK, MASK]`), `EOS` is ~100% predictable and `value` is ~25% predictable, so true 2-token accuracy is `~0.625`. On `recurrent_l4_6k_20k`, `q` is well-calibrated (`0.646` step 1, `0.210` step 2), so at `t=0.8` it never halts early (`mean_loops=4.00`) and pays ~1.9 ms/prompt of GPU->CPU sync latency from `mx.min(q).item()`.
- On the overfit `recurrent_l4_6k`, `q` memorizes training accuracy (`~0.85` on 2-mask, `~0.63` on 1-mask) and generalizes that overconfidence to `final_test`, triggering early halting (`3.01` loops at `t=0.8`) even when wrong (`+0.391` error on step 2).

---

### 6.4 Raw Sample Outputs (`final_test[:5]`)

| Prompt | Exp | `untrained` | `tiny_200` | `recurrent_l4` | `baseline_l1_20k` | `recurrent_l4_6k_20k` (fixed / adaptive) | Step-1 / Step-2 `q` (`20k`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `c=6 e=3 a=1 h=2; a=?` | `1` | `\ufffd\ufffd` | `2` | `1` (✓) | `2` | `3` / `3` (✗, in-prompt) | `0.639` / `0.191` |
| `a=4 f=3 b=6 h=8; b=?` | `6` | `\ufffd` | `4` | `6` (✓) | `6` (✓) | `8` / `8` (✗, in-prompt) | `0.663` / `0.223` |
| `b=1 g=8 e=2 f=4; e=?` | `2` | `\ufffd\ufffd` | `4` | `1` | `8` | `8` / `8` (✗, in-prompt) | `0.650` / `0.217` |
| `d=4 b=3 a=1 g=7; a=?` | `1` | `\ufffd` | `4` | `1` (✓) | `3` | `7` / `7` (✗, in-prompt) | `0.632` / `0.192` |
| `e=5 h=4 b=8 a=3; h=?` | `4` | `\r\ufffd` | `5` | `2` | `5` | `5` / `5` (✗, in-prompt) | `0.681` / `0.246` |

(Examples 0–9 and 5 full failure traces are saved in [`results/benchmark_results.json`](results/benchmark_results.json); note example 5 `e=1 a=5 f=4 c=7; a=?` and example 7 `d=7 a=4 g=5 f=2; g=?` were predicted correctly as `5` by `recurrent_l4_6k_20k`.)

---

## 7. Functional Verification Results

| Check | Outcome | Measured Evidence |
| --- | --- | --- |
| Portable unit tests (`test_data.py`) | **Pass** | `3/3` tests (`test_bytes`, `test_persistence`, `test_task`) in `0.004s` without importing MLX. |
| Metal GPU smoke (`run.py smoke`) | **Pass** | `{"smoke": "passed", "loss": 6.097514629364014, "parameters": 58981}`. |
| 3-way split disjointness | **Pass** | `0` overlapping prompts across `final_test` (`500`), `train_pool_20k` (`19,984`), and `pilot_pool` (`250`). |
| Checkpoint save/load round-trip | **Pass** | Reloaded `recurrent_l4_6k_20k` matched logits & quality on `final_test[:8]` with `max_logit_abs_diff = 0.0`, `max_quality_abs_diff = 0.0`. |
| SQLite persistent memory | **Pass (mechanic)** | Deduplicated `2` unique episodes across subprocess restarts; retrieved `["a=2 b=4 c=1 d=3"]` for `b=?`. Calling `generate "b=?" --memory ...` output `"33"` (not trained on `\n`-prepended prompts). |
| Continued training (`--resume`) | **Pass (forgetting observed)** | Resuming `recurrent_l4_6k_20k` for 100 steps (`lr=3e-4`) on 16 synthetic novel-key `'z'` examples dropped loss `0.7465 -> 0.0578`, raised novel accuracy `0.1875 -> 1.000`, and reduced `final_test` (`N=500`) from `0.258 -> 0.208` (`-0.050` forgetting). |
| Multimodal CLI shape flow | **Pass (untrained)** | Synthetic `[2, 48]` image + `[3, 32]` audio float32 arrays ran end-to-end (`exit 0`), outputting `"33"` with adapters untrained. |

---

## 8. Limitations, Unverified Items, and Next Steps

### Limitations
1. **No key-value generalization yet:** Within 6,000 steps at constant `lr=5e-4` (with default MLX `AdamW` `weight_decay=0.01`, no warmup/cosine schedule, `width=128`), the model learned prompt-digit filtering (`~97%`) and `EOS` stopping, not key-value induction.
2. **2,000-row overfitting:** At `~680k` parameters, the default `synthetic(2000, seed=7)` training pool is easily memorized over thousands of steps (`0.658` train vs `0.244` test).
3. **Untrained multimodal adapters:** `image_adapter` and `audio_adapter` have zero paired multimodal training.
4. **Adaptive halting latency overhead:** Per-depth `mx.min(q).item()` forces GPU-CPU synchronization every loop, making `adaptive=True` slower (`5.31 ms`) than `adaptive=False` (`3.38 ms`) whenever early exit does not trigger.

### What Remains Unverified
- Whether longer training (>6,000 steps), cosine LR decay / warmup, lower weight decay, or a larger training pool produces the associative-recall phase transition on `ResearchModel`.
- Whether `loops=4` outperforms `loops=1` once key-value binding actually converges.
- Any real image/audio feature understanding, open-ended natural language capability, or memory-augmented prompt generalization when trained with `\n`-formatted episode prefixes.

### Concrete Next Steps
1. **Verify induction-head emergence on synthetic associative recall:** Add LR warmup + cosine decay, disable or lower `weight_decay` on embeddings/norms, and train on streaming `synthetic()` batches (never repeating a small 2,000-row pool) to confirm whether key-value binding groks to `>95%` held-out accuracy.
2. **Re-benchmark `loops=1` vs `loops=4` post-convergence:** Test harder multi-hop associative recall (e.g. 2-hop pointer chasing `a=b b=3; a=?`) where 1 transformer layer is structurally bottlenecked compared to 4 recurrent passes.
3. **Decouple `q` sync:** Batch-evaluate or move halting checks outside inner-step host sync when `threshold > 0`, and supervise `q` against non-`EOS` token accuracy or exact-sequence match rather than `EOS`-inflated averages.
