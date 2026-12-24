# Contributing to `steve-mlx-recurrent-diffusion`

Thank you for exploring and contributing to this open-source research prototype!

This project values **honest, reproducible science** over leaderboard chasing: **negative results, null findings, and clean single-factor ablations are just as welcome as accuracy breakthroughs.**

---

## Local Verification Commands

Before opening a PR, run the checks relevant to your changes:

```sh
# 1. Portable unit tests (no MLX or GPU required)
python3 -m unittest discover -s . -v

# 2. Native Apple Silicon / Metal GPU smoke test
python3 run.py smoke

# 3. Full disjoint benchmark suite (N=500)
python3 benchmark.py

# 4. Autoresearch candidate run (60s local default, or 300s upstream parity)
python3 autoresearch/train.py --seed 7
AUTORESEARCH_TIME_BUDGET=300 python3 autoresearch/train.py --seed 7

# 5. Portable PyTorch Colab port tests (CPU/CUDA, separate from MLX)
python3 -m unittest discover -s colab -p "test_*.py" -v

# 6. Binding & Round 5 MLX tests (requires Apple Silicon / Metal GPU and >= 3 GiB free disk)
PYTHONPATH="$PWD:$PWD/binding" python3 -m unittest discover -s binding -v
```

---

## Open Problems & High-Impact Ways to Contribute

1. **Extend the key-value binding result:**
   - The `25.0%` plateau was broken in [`binding/REPORT.md`](binding/REPORT.md): curriculum on pair count + RoPE reaches sealed-test EM `0.9973 ± 0.0038` (seeds 7/17/27). Neither change works alone. Scaled in [`binding/SCALE_REPORT.md`](binding/SCALE_REPORT.md): an accuracy-gated curriculum solves 8 pairs (sealed 1.000 ×3) and 16 pairs on 2/3 seeds. Round 3 ([`binding/ROUND3_REPORT.md`](binding/ROUND3_REPORT.md)): gated curriculum + replay gives one model that scores sealed 1.000 at every N in {2,4,6,8,12,16} on 3/3 seeds. Round 4 ([`binding/ROUND4_REPORT.md`](binding/ROUND4_REPORT.md)): replacing the embedding gather with a one-hot matmul (`--det-embed`) made Metal GPU training bit-reproducible, and scaling reached N=24 sealed (`2906/3000` pooled) and N=32 val `1.000` (3/3 seeds). Round 5 ([`docs/ROUND5_JEPA_REPORT.md`](docs/ROUND5_JEPA_REPORT.md)): the JEPA views objective lost under the pre-registered rule at 12k steps. Open questions: reliable cheap escape within ≤ 12k steps, zero-shot length generalization, binding without a curriculum, and *why* RoPE alone never escapes.
   - Valid contributions must stay `<1,000,000` parameters and preserve the shared recurrent transformer core, per-depth quality controller, and masked-token diffusion decoder.
2. **Single-factor ablations of Trial 1:**
   - [`autoresearch/candidates/trial_01_opt_obj.py`](autoresearch/candidates/trial_01_opt_obj.py) bundled four changes (unpadded batching, bias-corrected cosine AdamW, gradient clipping, and 3x value/depth-weighted loss) that improved `sealed_value_nll` (`1.7360 -> 1.4012` nats) and throughput (`~2.3x`) while failing the 3-seed `val_exact_match` guardrail. Isolating which individual factor helps or hurts would be a great PR.
3. **Multi-hop / depth-separating tasks:**
   - Once 1-hop key-value lookup converges reliably, test 2-hop pointer chasing (`a=b b=3; a=?`) where `loops=4` vs `loops=1` can be separated structurally.
4. **Adaptive halting & controller calibration:**
   - Remove the per-loop `mx.min(q).item()` GPU-CPU sync bottleneck and calibrate the quality head on non-`EOS` answer tokens rather than `EOS`-inflated averages.
5. **Jacobian-Guided Adaptive Recurrence (JGAR):**
   - Experimental tests of the untested JGAR hypothesis described in [`RESEARCH_DIRECTIONS.md`](RESEARCH_DIRECTIONS.md).
6. **Paired multimodal training:**
   - `image_adapter` (`[patches, 48]`) and `audio_adapter` (`[frames, 32]`) currently have shape tests only and zero paired training.
7. **Google Colab / PyTorch GPU verification:**
   - Run and report measured NVIDIA GPU metrics from [`colab/steve_recurrent_diffusion.ipynb`](colab/steve_recurrent_diffusion.ipynb) (keeping the PyTorch port clearly distinguished from Apple Silicon MLX).

---

## Experiment & Pull Request Guardrails

To keep comparisons fair and reproducible:
- **Do NOT modify `autoresearch/prepare.py`** when submitting autoresearch results (`prepare_sha256` must remain `aad470b3c074917e5c7e7c700d686cfb130d2d7267358cb4007738d5e7245784`).
- **No shortcuts or label leakage:** No symbolic key-value lookup inside the model and no reading ground-truth labels into generation.
- **Separate both analytical baselines:** Always distinguish **`12.5%` (8-way global chance)** from **`25.0%` (4-way in-prompt random baseline)**, and report evaluation sample size (`N`), 95% Wilson confidence intervals, and multi-seed confirmation (`seeds 7, 17, 27`).
- **Keep the repo clean:** Never commit `.venv/`, `__pycache__/`, `.sqlite` memory databases, `.npy` blobs, API keys, or personal data.
