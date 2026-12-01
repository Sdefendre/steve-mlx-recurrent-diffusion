# Technical Report: `steve_mlx` Recurrent Masked-Diffusion Prototype

**Date:** November 30, 2026  
**Repository / Project:** `steve_mlx` (`<1M` parameter research prototype on Apple Silicon / MLX)  
**Update (binding study, [`binding/REPORT.md`](binding/REPORT.md)):** the 25% plateau is broken. Curriculum on pair count + RoPE (671,365 params, 20k steps) reaches sealed-test EM **0.9973 ± 0.0038** (seeds 7/17/27, pooled 95% CI [0.9947, 0.9986]). The unchanged baseline at the same 20k steps on the same seeds scores 0.320 ± 0.122. See §11. The summary below describes the earlier sessions.  
**Primary Result Summary:** Native Metal GPU execution, gradient training, checkpoint round-trip, SQLite episodic persistence, `--resume` fine-tuning, and multimodal tensor flow all work as engineered. On the synthetic associative-recall task (`11,289,600` possible prompts), extended training learns to extract digits present in the prompt (`94.2%–100.0%` in-prompt value rate vs `50.0%` expected when guessing uniformly over all eight values), **but does not generalize key-value binding above the `25.0%` in-prompt random baseline** on an untouched disjoint `N=500` test set (`0.258` `[0.222, 0.298]` for 4-loop recurrent vs `0.226` `[0.192, 0.265]` for 1-loop baseline; `p = 0.356` vs 25%).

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
| `recurrent_l4_6k_20k` | `20k` | 6,000 | 32 | 4 | `5e-4` | 209.83 | `5.5931 -> 0.7426` (`0.6231`) | `40a927f7e480...` | [`recurrent_l4_6k_20k_train.log`](results/recurrent_l4_6k_20k_train.log) |
| `baseline_l1_20k` | `20k` | 6,000 | 32 | 1 | `5e-4` | 81.48 | `5.6354 -> 0.6355` (`0.5596`) | `ee0871ac682b...` | [`baseline_l1_20k_train.log`](results/baseline_l1_20k_train.log) |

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

---

## 9. Karpathy-Style Autoresearch Hill Climb

Following the initial baseline study above, we implemented and ran a bounded autonomous hill climb in [`autoresearch/`](autoresearch/) on branch `autoresearch/2026-11-30`.

### 9.1 Upstream Attribution & Budget Deviation
- **Upstream `karpathy/autoresearch`:** <https://github.com/karpathy/autoresearch/commit/228791fb499afffb54b46200aca536f79142f117>
- **Upstream Apple Silicon port `trevin-creator/autoresearch-mlx`:** <https://github.com/trevin-creator/autoresearch-mlx/commit/766a25ff22afa799efd8d0aa450a4348e4749df2>
- **60s vs 300s deviation:** Upstream uses a 300-second (5-minute) per-trial wall-clock budget for ~50M-parameter GPT models. Because `steve_mlx` has `<1M` parameters (`657k–716k`) on Apple M4 Pro, we used a **60.0-second** steady-state training budget per trial (`DEFAULT_TIME_BUDGET`, excluding `STARTUP_EXCLUDE_STEPS=1` shader compilation step). Upstream 300s parity is directly reproducible via:
  ```sh
  AUTORESEARCH_TIME_BUDGET=300 /opt/homebrew/bin/python3.11 autoresearch/train.py --seed 7
  ```

### 9.2 Frozen Evaluation Harness & Disjoint Splits
- **Immutable harness:** [`autoresearch/prepare.py`](autoresearch/prepare.py) (`SHA-256: aad470b3c074917e5c7e7c700d686cfb130d2d7267358cb4007738d5e7245784`, verified identical across every trial and confirmation run).
- **Archival exclusion:** Archival `final_test` (`seed=20261130`), `pilot_pool` (`seed=92831`), and `train_pool_20k` (`seed=7`) are excluded from all autoresearch splits (`0` overlap).
- **Fresh splits:** `train` (`100,000` rows, `seed=42001`), `val` (`1,000` rows, `seed=52002`), and `sealed_test` (`1,000` rows, `seed=62003`), with `0` prompt overlap between any pair.
- **Primary optimization target (`val_value_nll`):** Mean cross-entropy (nats) on the masked answer VALUE position only when given `[prompt, SEP, MASK, MASK]`, **explicitly excluding the trivial `EOS` token** (`ln(8) = 2.0794` for 8-way uniform, `ln(4) = 1.3863` for 4-way in-prompt uniform).
- **Guardrails:** `val_eos_acc >= 0.99`, `val_exact_match` (secondary metric, 2-step masked diffusion), `<1,000,000` parameters, and no symbolic lookup or label leakage.

### 9.3 Sequential Hill-Climb Trials (`seed=7`, 60.0s each)

Note: Each candidate modified multiple coupled factors simultaneously and is reported as an **unablated bundle**; individual factor contributions within a kept bundle cannot be isolated without single-factor ablations.

| Trial | Commit | Params | Steps (60s) | Peak Mem (GB) | `val_value_nll` | `val_exact_match` | `val_in_prompt_rate` | `val_eos_acc` | Status | Candidate Bundle Description |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `trial_00_baseline` | `3079d75` | 679,557 | 1,847 | 0.48 | 1.719200 | 0.236 | 0.999 | 1.000 | **keep** | Baseline `ResearchModel` (`w=128, loops=4, AdamW lr=5e-4, pad=64`) |
| `trial_01_opt_obj` | `4b58605` | 679,557 | 3,264 | 0.19 | **1.395957** | **0.269** | 1.000 | 1.000 | **keep** | **Bundle:** dynamic unpadded batching + bias-corrected cosine AdamW (`2e-3 -> 1e-4`, 5% warmup) + grad clip `1.0` + 3x value & depth-weighted loss |
| `trial_02_reinject_qknorm` | `1d4fea6` | 716,421 | 2,340 | 0.20 | 1.411202 | 0.247 | 1.000 | 1.000 | **discard** | **Bundle (on Trial 1):** prelude input reinjection + per-depth embeddings + per-head QK-LayerNorm (28% slower step rate, worse NLL; reverted `train.py` to Trial 1) |
| `trial_03_rope_swiglu_gate` | `5051971` | 657,029 | 3,262 | 0.19 | 1.396849 | 0.268 | 1.000 | 1.000 | **discard** | **Bundle (on Trial 1):** `nn.RoPE` attention + `SwiGLU(320)` FFN + learnable recurrent residual gate (no NLL improvement over Trial 1; reverted `train.py` to Trial 1) |

Full ledger and diffs: [`autoresearch/results.tsv`](autoresearch/results.tsv) and [`autoresearch/logs/`](autoresearch/logs/).

### 9.4 Three-Seed Confirmation, Guardrail Verdict, & Untouched Sealed Final-Test (`N=1,000`, `seed=62003`)

After Trial 1 (`f415072`) improved single-seed `val_value_nll` on `seed=7`, both the baseline (`3079d75`) and Trial 1 bundle (`f415072`) were evaluated across 3 seeds (`7, 17, 27`) and scored once on `sealed_test` (`N=1,000`):

| Config | Seed | Steps (60s) | `val_value_nll` | `val_exact_match` | `sealed_value_nll` | `sealed_exact_match` (95% Wilson CI) | `sealed_in_prompt_rate` | `p` vs `25%` | `sealed_eos_acc` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Baseline (`3079d75`) | 7 | 1,847 | 1.7192 | 0.236 | 1.7198 | 0.234 `[0.209, 0.261]` | 1.000 | 0.886 | 1.000 |
| Baseline (`3079d75`) | 17 | 1,693 | 1.7841 | 0.259 | 1.7984 | 0.234 `[0.209, 0.261]` | 0.928 | 0.886 | 1.000 |
| Baseline (`3079d75`) | 27 | 1,364 | 1.6447 | 0.262 | 1.6897 | 0.220 `[0.195, 0.247]` | 1.000 | 0.988 | 1.000 |
| **Baseline 3-seed mean ± SD** | — | — | **1.7160 ± 0.0698** | **0.2523 ± 0.0142** | **1.7360 ± 0.0561** | **0.2293 ± 0.0081** | **0.976** | — | **1.000** |
| Trial 1 Bundle (`f415072`) | 7 | 3,229 | 1.3994 | 0.266 | 1.4052 | 0.252 `[0.226, 0.280]` | 1.000 | 0.454 | 1.000 |
| Trial 1 Bundle (`f415072`) | 17 | 3,751 | 1.4014 | 0.230 | 1.3942 | 0.251 `[0.225, 0.279]` | 1.000 | 0.483 | 1.000 |
| Trial 1 Bundle (`f415072`) | 27 | 4,496 | 1.4036 | 0.220 | 1.4041 | 0.206 `[0.182, 0.232]` | 1.000 | 1.000 | 1.000 |
| **Trial 1 3-seed mean ± SD** | — | — | **1.4015 ± 0.0021** | **0.2387 ± 0.0242** | **1.4012 ± 0.0060** | **0.2363 ± 0.0263** | **1.000** | — | **1.000** |

**Guardrail Verdict (No Unqualified Promotion):**
- Under the declared `val_exact_match` must-not-regress guardrail, **Trial 1 failed multi-seed exact-match confirmation**: `val_exact_match` regressed on 2 of 3 seeds (`0.259 -> 0.230` on seed 17; `0.262 -> 0.220` on seed 27) and in 3-seed mean (`0.252333 -> 0.238667`).
- Accordingly, the **conservative baseline (`3079d75`) is retained** in [`autoresearch/train.py`](autoresearch/train.py) for accuracy-constrained use.
- The Trial 1 bundle is preserved separately in [`autoresearch/candidates/trial_01_opt_obj.py`](autoresearch/candidates/trial_01_opt_obj.py) and [`autoresearch/checkpoints/trial_01_candidate_seed7`](autoresearch/checkpoints/trial_01_candidate_seed7) as a verified **NLL and efficiency improvement with failed exact-match confirmation**.

**Sealed-test depth sweep (`seed=7`, `N=1,000`):**
- `baseline_seed7` (`val_value_nll_by_depth = [1.705, 1.708, 1.713, 1.720]`): `d=1: 0.240`, `d=2: 0.235`, `d=3: 0.235`, `d=4: 0.234`, `d=6: 0.214`, `d=8: 0.218` (latency `1.99 -> 4.59 ms`).
- `trial_01_candidate_seed7` (`val_value_nll_by_depth = [1.416, 1.404, 1.404, 1.405]`): `d=1: 0.232`, `d=2: 0.250`, `d=3: 0.248`, `d=4: 0.252`, `d=6: 0.248`, `d=8: 0.246` (latency `2.54 -> 4.14 ms`).
- **Adaptive halting (`threshold=0.8`):** `mean_loops = 4.0` on every seed for both baseline and candidate (no early exit triggered because calibrated value confidence stayed below `0.8`).

**Honest Interpretation & Toy-Task Limitations:**
1. **What genuinely improved:** The Trial 1 optimization/objective bundle reproducibly cut masked-value NLL by **`-0.3348` nats** on `sealed_test` (`1.7360 -> 1.4012`), slashed seed-to-seed NLL variance (`0.0561 -> 0.0060`), raised 60s throughput (`1.4k–1.8k -> 3.2k–4.5k` steps), cut peak memory (`496 -> 197 MB`), and locked onto `100.0%` valid in-prompt digit predictions (`ln(4) = 1.3863` nats) across all 3 seeds.
2. **What did NOT improve:** Multi-seed `val_exact_match` regressed (`0.2523 -> 0.2387`), and `sealed_exact_match` (`0.2363 ± 0.0263` vs `0.2293 ± 0.0081`) showed **no demonstrated key-value binding above the `25.0%` 4-way in-prompt random baseline** (`p >= 0.454`). Trials 2 and 3 failed to break below `ln(4)`.
3. **Toy-task ceiling:** Because 4-pair associative recall has `11.29M` states with no intermediate supervision or curriculum, models quickly learn the `4`-candidate set filter (`ln(4)` plateau) and require a sharper learning signal or longer compute budget (`AUTORESEARCH_TIME_BUDGET=300` or multi-seed GPU runs) to break the symmetry between the 4 in-prompt values.

---

## 10. Future Research Directions & Portable Colab Backend

- **Jacobian-Guided Adaptive Recurrence (JGAR):** Documented in [`RESEARCH_DIRECTIONS.md`](RESEARCH_DIRECTIONS.md) strictly as a **future research hypothesis** (not an established result, not a claimed novel contribution, and not tested experimentally in this session).
- **Google Colab PyTorch Port:** A separately validated PyTorch port and notebook are provided in [`colab/`](colab/) (see [`colab/COLAB_STATUS.md`](colab/COLAB_STATUS.md)). Locally, PyTorch CPU behavioral tests (`2/2`) and a 3-update end-to-end smoke check passed; a Google Drive notebook upload was rejected by automatic approval review (user approval requested and pending; no alternate upload attempted), and **no Google cloud / Colab GPU training has occurred**. This is a separate PyTorch implementation, **not** MLX running on NVIDIA GPUs.

---

## 11. Breaking the 25% Plateau: Key→Value Binding Study (`binding/`)

Full write-up: [`binding/REPORT.md`](binding/REPORT.md). Pre-tuning diagnosis: [`binding/DIAGNOSIS.md`](binding/DIAGNOSIS.md). Every run, including failures: [`binding/results/RESULTS_TABLE.md`](binding/results/RESULTS_TABLE.md).

- **Diagnosis (val).** The 25% models ignore the query. Swapping the query key leaves the prediction unchanged on 91.5–99% of prompts, and p(true)/p(in-prompt) is 0.244–0.252. There is no position shortcut and no pipeline or masking bug. The 25% bar is tight: every query-independent strategy scores about 25%. Note that the task has **4** pairs; "8-way" refers to the value alphabet.
- **Single-factor results (val, 20k steps).** Longer training alone escapes on 1 of 3 seeds (0.487 / 0.249 / 0.236). With absolute positions, binding is learned one slot at a time. The curriculum (1 → 2 → 4 pairs) escapes on 3 of 3 seeds but stays slot-specific (0.746 / 0.473 / 0.993). RoPE alone never escapes (0.251 / 0.231 / 0.238). **Curriculum + RoPE: 0.998 / 1.000 / 1.000.** None of these left the plateau on seed 7: lr 1e-3, cosine/warmup, wd 0.1, fresh data, value-only loss, batch 64, 8 loops, AdamW bias correction, train-time position shifts.
- **Sealed test (N=1,000 per seed, evaluated once after selection).** Curriculum + RoPE: **0.993 / 1.000 / 0.999**, mean **0.9973 ± 0.0038**. Baseline at the same 20k steps: 0.460 / 0.267 / 0.234. Original 60 s baseline: 0.2293 ± 0.0081.
- **Recurrence.** A single loop already gives 0.997–1.000 val EM for the final model, so the recurrent core's depth is not what solves this 1-hop task. Separating depth needs a multi-hop task.

## 12. Scale-up, Length Generalization and Compute Efficiency (`binding/SCALE_REPORT.md`)

Full write-up: [`binding/SCALE_REPORT.md`](binding/SCALE_REPORT.md). Per-seed tables: [`binding/results/SCALE_EFFICIENCY_TABLES.md`](binding/results/SCALE_EFFICIENCY_TABLES.md).

- **Generalized task ([`binding/tasks.py`](binding/tasks.py)).** N-pair prompts are 4N+4 bytes, with an explicit alphabet rule: `a–h`/`1–8` for N ≤ 8, and `a–p`/`0–9A–F` for N = 16. The in-prompt baseline is 1/N. New disjoint val/sealed splits exist for each N.
- **Zero-shot (sealed), 4-pair model.** N=6: 0.207 / 0.641 / 0.595 (baseline 0.167). N=8: 0.160 / 0.482 / 0.471 (0.125). N=16 with an unseen alphabet: 0.061 / 0.102 / 0.123 (0.0625). Partial, seed-dependent length transfer; the vocabulary shift alone breaks it.
- **Trained, accuracy-gated curriculum (sealed).** 8 pairs: **1.000 / 1.000 / 1.000**. 16 pairs: **1.000 / 1.000 / 0.867** (2/3 seeds ≥ 0.90 at 60k steps). The fixed-schedule pilot and mixed-length training failed at 8 pairs, and warm start worked on 2/3 seeds.
- **Compute.** The smallest budget with 3/3 plateau escape (val EM ≥ 0.9) is **20k steps** (~276 s). 8k–16k steps escape on 9/15 runs; ≤ 3k never escapes.

## 13. Round 3: Escape Stochasticity, One Model for All Lengths (`binding/ROUND3_REPORT.md`)

Full write-up: [`binding/ROUND3_REPORT.md`](binding/ROUND3_REPORT.md). Tables: [`binding/results/ROUND3_TABLES.md`](binding/results/ROUND3_TABLES.md).

- **Escape stochasticity.** The source is MLX GPU kernel nondeterminism. The data stream is identical across repeats, GPU weights diverge from the first update, and CPU runs are bit-identical. At 12k steps on 4 pairs, 3 GPU repeats × 3 seeds escape on: reference 4/9, warmup+cosine 3/9, replay 0.5 **7/9**. No lever reached the pre-registered 9/9.
- **One model for all lengths.** Accuracy-gated curriculum 1,2,4,8,16 with replay 0.5 (alphabet 16, 60k steps, 671,365 params): **sealed EM 1.000 at every N ∈ {2,4,6,8,12,16} on seeds 7/17/27** (18,000/18,000). A mixed-length fine-tune of the round-2 16-pair models fixed seeds 7 and 17 but left seed 27 at 0.92 at N=16 (val).
- **16-pair robustness.** 3/3 seeds at 1.000 (sealed) with the replay recipe, up from 2/3 in round 2.

