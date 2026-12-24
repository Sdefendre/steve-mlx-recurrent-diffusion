# Steve's recurrent diffusion experiment on MLX

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Backend: Apple Silicon MLX + PyTorch Port](https://img.shields.io/badge/Backend-MLX%20%2B%20PyTorch%20Port-orange.svg)](colab/)
[![Contributions Welcome](https://img.shields.io/badge/Contributions-Welcome-brightgreen.svg)](CONTRIBUTING.md)

A tiny, custom, randomly initialized research model for Apple Silicon.

This is an implementation of the mechanisms in the proposed diagram, not a pretrained
chatbot or evidence that the combined architecture improves intelligence.
Default dimensions give fewer than one million parameters. No model download,
API service, or personal-data collection is involved.

> **Open-Source Research Invitation:** This repository is open source under the
> [MIT License](LICENSE). Negative results, single-factor ablations, and
> further ablations of the associative-recall binding result are all welcome.
> See [CONTRIBUTING.md](CONTRIBUTING.md) for open problems and verification rules.

## Run on your Mac

Use Terminal from this folder. Python 3.10+ is recommended for a new environment.
If your existing Python already has MLX and NumPy, skip the installation steps.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py smoke
python run.py train --steps 200 --out checkpoints/tiny
python run.py evaluate --checkpoint checkpoints/tiny --count 50
python run.py generate 'a=2 b=4 c=1 d=3; b=?' --checkpoint checkpoints/tiny
python run.py generate 'a=2 b=4 c=1 d=3; b=?' --checkpoint checkpoints/tiny --adaptive
```

The example task is associative recall: read four key/value facts and answer a
query. Chance among eight possible values is 12.5%; this implementation has not
established a trained score. Two output bytes allow a value plus EOS. 200 steps
is a starting experiment, not a promise of convergence. The model does not
understand open-ended English after training on this toy task.

`smoke` exercises gradients, one optimizer update, multimodal adapter shapes,
decoding completion, and a checkpoint round trip. `evaluate` reports fixed-depth
and adaptive-depth accuracy and actual loop counts on another random seed.
A quality predictor needs calibration before adaptive halting can be trusted.

## What corresponds to the diagram

| Proposed component | Implementation | Current limitation |
| --- | --- | --- |
| Multimodal perception | Byte embeddings plus projected image patches and audio feature frames | No pretrained perception; adapters require paired training |
| Transformer attention | Bidirectional prelude/core/coda transformer blocks | Small fixed context; no KV cache |
| Recurrent reasoning | Reuse the exact same core weights for several latent-state updates | Computation recurrence is implemented; reasoning gains are unproven |
| Metacognitive controller | Neural quality head trained against masked-token accuracy at each depth | Estimates token correctness, not self-awareness; no compute-cost optimization |
| Persistent memory | Explicit SQLite episodic writes and lexical retrieval into the prompt | External, query-dependent retrieval; no neural memory claim |
| Experience learning | Continue weight training from a checkpoint on new prompt/answer examples | Explicit supervised updates; no autonomous lifelong learning or forgetting protection |
| Diffusion decoder | Mask corruption training and confidence-based parallel unmasking | Simple discrete masked diffusion; no speed advantage demonstrated |

The decoder is a linear vocabulary head applied to recurrent states during
multiple denoising passes. It is not a separately pretrained diffusion model
attached to an existing LLM. Every denoising pass runs the recurrent backbone.
Only masked target positions contribute to the denoising loss; visible prompt
bytes stay fixed. Corrupted targets include EOS so variable-length answers can
be learned. All recurrent depths receive prediction and controller supervision.

## Memory and experience

```sh
python run.py remember 'Steve likes blue.' --memory memory.sqlite
```

Memory survives process restarts. `generate --memory memory.sqlite` prepends
matching records. The checkpoint must have been trained on similarly formatted
prompts to make productive use of those records. The tiny default context may
need increasing at training time for memory-augmented prompts.

Create a JSONL file with at least one example. Each nonblank line must be a JSON object with string values for both `prompt` and `answer`. Put each example on its own line instead of wrapping the examples in a JSON array.

```json
{"prompt":"Steve likes blue. What color does Steve like?","answer":"blue"}
{"prompt":"a=3 b=7; b=?","answer":"7"}
```

Then continue training (choose an output directory different from the original):

```sh
python run.py train --resume checkpoints/tiny --data experiences.jsonl --steps 100 --out checkpoints/experienced
```

This loads weights and configuration, with a fresh optimizer. To reduce
forgetting, mix old training examples into the new JSONL. No automatic replay is
implemented. A new model with `--context 256` is preferable for longer examples;
existing positional embeddings cannot simply be resized through this CLI.

## Experimental modality inputs

At generation time, `--image-features patches.npy` accepts a finite float array
of shape `[patches, 48]`: for example flattened 4x4 RGB patches normalized to
[0,1]. `--audio-features frames.npy` accepts `[frames, 32]` externally computed
features, such as log-mel bins. Both streams are projected into the same latent
space before text and participate in attention. Their combined token count,
text and output must fit the context limit.

The Python model API accepts these same streams while training. The included
text-only JSONL trainer does not load paired modality arrays, so it does not
train useful image/audio perception. Raw image/audio preprocessing and paired
multimodal training are future work. These inputs demonstrate interfaces and
shape flow, not image/audio understanding.

## Files

- `model.py`: native MLX architecture, shared recurrence and learned controller.
- `run.py`: training, evaluation, iterative unmasking and smoke check.
- `data.py`: byte tokenizer, synthetic task and durable explicit memory.
- `test_data.py`: portable checks without importing MLX.
- `benchmark.py`: reproducible disjoint evaluation (`N=500`), depth/threshold sweeps, calibration, and functional checks.
- `autoresearch/`: bounded Karpathy-style MLX hill-climb (`prepare.py`, `train.py`, `program.md`, `results.tsv`, `logs/`), credited to [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch/commit/228791fb499afffb54b46200aca536f79142f117) and [`trevin-creator/autoresearch-mlx`](https://github.com/trevin-creator/autoresearch-mlx/commit/766a25ff22afa799efd8d0aa450a4348e4749df2).
- `binding/`: key→value binding study (diagnosis, single-factor experiments, results table, sealed-test evaluation; `REPORT.md`), plus the scale-up, length-generalization and compute study (`SCALE_REPORT.md`, `tasks.py`), the robustness / all-lengths round (`ROUND3_REPORT.md`), round 4: escape reliability, a deterministic GPU path, N=24/32 and cost per length (`ROUND4_REPORT.md`), and round 5: the pre-registered JEPA views objective (`docs/ROUND5_JEPA_PREREG.md`, `docs/ROUND5_JEPA_REPORT.md`, `binding/jepa.py`, `binding/round5.py`, `results/round5/TABLE.md`).
- `colab/`: separately validated PyTorch port and Google Colab notebook (not MLX on NVIDIA).
- `RESEARCH_DIRECTIONS.md`: future research directions including JGAR (Jacobian-Guided Adaptive Recurrence; untested hypothesis).
- `requirements.txt`: runtime dependencies.
- `CONTRIBUTING.md`: verification rules, open problems, and how to report results.
- `LICENSE`: MIT.
- `EXPERIMENT_REPORT.md`: full technical report, architecture mapping, and measured Apple M4 Pro results.
- `VALIDATION.md`: build-session sandbox failure record and native Metal verification summary.
- `results/` and `checkpoints/`: raw training/evaluation logs, structured JSON outputs, and small (`2.6 MiB`) safetensors checkpoints.

## Validation and measured baseline results (Apple M4 Pro)

Run the portable data tests from the repository root. They cover byte encoding, synthetic examples, and SQLite memory without importing MLX.

```sh
python3 -m unittest discover -s . -v
```

For the model smoke test and benchmark, use the Apple Silicon environment from the setup above.

```sh
python run.py smoke
python benchmark.py
```

Native Metal execution, gradient training, checkpoint round-trip (`0.0` diff),
SQLite episodic persistence, `--resume` fine-tuning, and multimodal CLI shape
flow are verified on Apple M4 Pro (`mlx 0.30.3`, Python `3.11.18`). Default model
size (`width=128, context=64, loops=4`) is **679,557** parameters.

On an untouched disjoint held-out test set (`N=500`, `seed=20261130`), **12.5%**
is 8-way global chance (`1/8`) and **25.0%** is the stronger baseline of picking
one of the 4 digits present in the prompt (`1/4`) without key-value binding:

| Model / Run | Steps / Data | Train Fit (`N=500`) | Held-out `final_test` (`N=500`, 95% CI) | In-Prompt Rate |
| --- | --- | ---: | ---: | ---: |
| Untrained (`loops=4`) | 0 | 0.000 | 0.000 `[0.000, 0.008]` | 0.0% |
| `tiny_200` (`lr=3e-4`) | 200 / 2k | 0.148 | 0.146 `[0.118, 0.180]` | 58.8% |
| `recurrent_l4` (`lr=1e-3`) | 3,000 / 2k | 0.290 | 0.274 `[0.237, 0.315]` | 94.2% |
| `recurrent_l4_6k` (`lr=5e-4`) | 6,000 / 2k | 0.658 | 0.244 `[0.208, 0.284]` | 96.8% |
| `recurrent_l4_6k_20k` (`lr=5e-4`) | 6,000 / 20k | 0.250 | 0.258 `[0.222, 0.298]` | 97.2% |
| `baseline_l1_20k` (`loops=1`) | 6,000 / 20k | 0.248 | 0.226 `[0.192, 0.265]` | 100.0% |

All 3k/6k trained runs learned prompt-digit filtering (`94.2%–100.0%`), beating
`12.5%` chance, **but none exceeded the `25.0%` in-prompt random baseline on
`final_test` (`p >= 0.118`)**. The 2,000-row 6k run memorized the training pool
(`0.658` vs `0.244`), whereas 20,000 rows eliminated overfitting without yet
inducing key-value binding within 6,000 steps.

A subsequent bounded Karpathy-style `autoresearch/` hill climb (60s local budget,
configurable to 300s via `AUTORESEARCH_TIME_BUDGET=300`) saw Trial 1's unablated
optimization/objective bundle cut masked-value NLL on an untouched sealed test
set (`N=1,000`, `seed=62003`) from `1.7360 ± 0.0561` to `1.4012 ± 0.0060` nats
(`100%` in-prompt rate, `ln(4) = 1.3863` entropy floor) with `~2.3x` step
throughput and lower VRAM (`496 -> 197 MB`). However, on 3-seed confirmation
(`seeds 7, 17, 27`), `val_exact_match` regressed on 2/3 seeds (`0.2523 -> 0.2387`)
and `sealed_exact_match` (`0.2363 ± 0.0263` vs `0.2293 ± 0.0081`) showed no
demonstrated key-value binding above `25.0%`. Under the accuracy guardrail, the
conservative baseline (`autoresearch/train.py`) is retained and Trial 1 is
preserved separately in [`autoresearch/candidates/trial_01_opt_obj.py`](autoresearch/candidates/trial_01_opt_obj.py).
See [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md) for full details.

**Plateau broken ([`binding/REPORT.md`](binding/REPORT.md)).** A diagnosis showed the 25% models ignore the query,
and that with learned absolute positions binding is learned one slot at a time. The fix, still under 1M params, keeps
the shared recurrent core, controller and diffusion decoding. It adds a pair-count curriculum (1 → 2 → 4 pairs)
plus RoPE in place of the learned absolute position table, and trains 20k steps (671,365 params). It reaches
sealed-test EM **0.993 / 1.000 / 0.999** on seeds 7/17/27 (mean 0.9973 ± 0.0038, pooled 95% Wilson CI
[0.9947, 0.9986]). The unchanged baseline trained for the same 20k steps on the same seeds reaches 0.460 / 0.267 / 0.234.
Neither change works alone: RoPE alone stayed at about 25% on 3/3 seeds, and the curriculum alone gave 0.47–0.99 val EM.
Every run, including failures, is in [`binding/results/RESULTS_TABLE.md`](binding/results/RESULTS_TABLE.md).

**Scale-up, length generalization and compute ([`binding/SCALE_REPORT.md`](binding/SCALE_REPORT.md)).**
All numbers are sealed test, seeds 7/17/27, at 671,365 params.

* **8 pairs:** an accuracy-gated curriculum (1→2→4→8; a stage advances only when a fresh training probe reaches 90%)
  reaches **1.000 / 1.000 / 1.000**. The in-prompt baseline is 1/8.
* **16 pairs** (alphabet `a–p` / `0–9A–F`; baseline 1/16): **1.000 / 1.000 / 0.867** within 60k steps. That is 2 of 3 seeds
  over the 0.90 bar.
* **Zero-shot:** the 4-pair model scores 0.207 / 0.641 / 0.595 at 6 pairs and 0.160 / 0.482 / 0.471 at 8 pairs. That is partial
  and seed-dependent. At 16 pairs with an unseen alphabet it is near chance.
* **Compute:** the smallest budget that escaped the plateau on all 3 seeds (val EM ≥ 0.9) is **20k steps (~4.6 min)**.
  8k–16k escape on only 1–2 of 3 seeds, and ≤ 3k (including the old 60 s budget) never escapes.

**One model for all lengths ([`binding/ROUND3_REPORT.md`](binding/ROUND3_REPORT.md)).** The accuracy-gated curriculum
up to 16 pairs, plus **replay** of shorter lists (after each gate, half the rows draw N ~ U{1..stage N}), gives a single
alphabet-16 model per seed (671,365 params, 60k steps). It scores **sealed EM 1.000 at every N ∈ {2, 4, 6, 8, 12, 16} on
seeds 7/17/27**: 18,000/18,000 correct, 95% CI [0.99979, 1.0].

* This closes both round-2 gaps: forgetting of short lists, and 16-pair seed 27 at 0.867.
* Escaping the 4-pair plateau within ≤ 12k steps is still a lottery. The cause is MLX GPU kernel nondeterminism: same seed,
  same data, 3 repeats gave 1.000 / 0.413 / 0.261. CPU runs are bit-identical.
* The best lever tested (replay) escapes on 7/9 runs at 12k, not 9/9.
* An exploratory pilot at 24 pairs (alphabet `a–z`/`A–Z`; seed 7, val only) reached 1.000 at N = 4, 8, 16 and 24.

**Round 4 ([`binding/ROUND4_REPORT.md`](binding/ROUND4_REPORT.md)).**

* **Cheap reliable escape (pre-registered 9/9 at ≤ 12k): no.** Replay combined with warmup/cosine, a lower LR, or gradient clipping each failed by the second run.
* **GPU training can be made bit-reproducible.** Replacing the embedding gather with a one-hot matmul fixes it: the nondeterminism came from the gather's scatter-add backward. There is no speed cost and the parameters are unchanged.
  * With it (post-hoc), replay at 12k escaped on all 3 seeds × 2 identical repeats.
* **N=24 (sealed, 3 seeds):** 0.999–1.000 / 0.927–0.968 / 0.979–0.996 per seed across N = 2…24. Pooled N=24 is 2906/3000. Seed 17 destabilized late.
* **N=32 probe (alphabet 32, val only):** val 1.000 at every N ∈ {2…32} on all 3 seeds at 60k steps.
* **Cost per length:** cost per step grows about linearly in N, while steps to 0.95 stay flat, so total cost grows roughly linearly in N.

**Round 5 · JEPA views objective ([`docs/ROUND5_JEPA_REPORT.md`](docs/ROUND5_JEPA_REPORT.md), [pre-registration](docs/ROUND5_JEPA_PREREG.md)).**
Pre-registered 27-run grid comparing masked diffusion (**A**), a causal next-token reference (**B**, excluded from the win test), and masked diffusion plus a JEPA second-view cosine objective (**C**) at 12,000 steps across N ∈ {4, 8, 16} and seeds 7/17/27 (671,365 params, deterministic Metal embedding, gated replay curriculum).

* **Outcome:** **C lost under the pre-registered rule.** C produced the only escape (N=4, seed 17: val EM 0.928, sealed EM 0.925), and improved mean sealed EM at N=4 (0.6300 vs 0.2943) and N=8 (0.4267 vs 0.1190), but trailed A at N=16 by **8.03 pp on validation and 9.03 pp on sealed prompts** (0.0467 vs 0.1370), exceeding the 1 pp loss limit. No run reached 0.95 within 12,000 steps.
* **Caveat:** Only 6/27 runs received updates at their target stage (0/9 at N=16), so N=16 measures length transfer rather than direct 16-pair training. Raw records and the full run table are in [`results/round5/TABLE.md`](results/round5/TABLE.md).

Attention scales quadratically with total context; recurrent depth multiplies
compute. Start small. The project does not set a memory cap or run a background
training process. Stop training with Ctrl-C; checkpoints are saved at completion.

Research inspirations: [Huginn](https://arxiv.org/abs/2502.05171),
[Titans](https://arxiv.org/abs/2501.00663),
[PonderNet](https://arxiv.org/abs/2107.05407), and
[MMaDA](https://arxiv.org/abs/2505.15809). This is an independent simplified
experiment, not a reproduction of their trained models.

## Contributing & Open Problems

Contributions, replications, ablations, and new research directions are warmly
encouraged! Key open challenges include:

- ~~Breaking the `25.0%` key-value binding plateau~~: done in [`binding/`](binding/REPORT.md)
  (curriculum + RoPE). Open follow-ups: binding without a curriculum, more pairs, and
  multi-hop tasks where `loops=4` vs `loops=1` can actually separate.
- Single-factor ablations of Trial 1's unablated bundle in
  [`autoresearch/candidates/trial_01_opt_obj.py`](autoresearch/candidates/trial_01_opt_obj.py).
- Multi-hop associative recall (`loops=4` vs `loops=1`) and host-sync-free
  adaptive halting.
- Testing JGAR ([`RESEARCH_DIRECTIONS.md`](RESEARCH_DIRECTIONS.md)), paired
  multimodal adapters, and GPU runs on [`colab/`](colab/).

See [CONTRIBUTING.md](CONTRIBUTING.md) and [LICENSE](LICENSE) to get started.

## License

[MIT](LICENSE) © Steve Defendre
