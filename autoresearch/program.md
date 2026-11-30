# steve_mlx Autoresearch Program

Autonomous hill-climbing protocol adapted from:
- **Karpathy `autoresearch`**: <https://github.com/karpathy/autoresearch/commit/228791fb499afffb54b46200aca536f79142f117>
- **MLX port `trevin-creator/autoresearch-mlx`**: <https://github.com/trevin-creator/autoresearch-mlx/commit/766a25ff22afa799efd8d0aa450a4348e4749df2>

## Scope & Rules

1. **Frozen harness (`autoresearch/prepare.py`)**: NEVER edit `prepare.py` during experiments. Verify `prepare_sha256` matches across every trial.
2. **Mutable candidate (`autoresearch/train.py`)**: All architectural, objective, batching, and optimizer changes happen exclusively inside `autoresearch/train.py`.
3. **Architecture preservation**: Must remain a `<1,000,000` parameter recurrent masked-diffusion model with a transformer prelude, shared recurrent core, coda, quality controller, and masked-token diffusion decoding. Image/audio adapters may remain explicitly untrained. No symbolic key-value lookup, no reading ground-truth labels into generation, and no model replacement with an unrelated GPT.
4. **Wall-clock budget (60s vs 300s deviation)**: Local trials use a fixed **60.0-second** training budget (`DEFAULT_TIME_BUDGET`, excluding `STARTUP_EXCLUDE_STEPS = 1` shader compilation step) to match the `<1M`-parameter Apple M4 Pro scale. Upstream's 5-minute budget is configurable via `AUTORESEARCH_TIME_BUDGET=300`.
5. **Immutable splits**:
   - `train`: 100,000 rows (`seed=42001`), strictly disjoint from all archival and eval sets.
   - `val`: 1,000 rows (`seed=52002`), used for keep/discard decisions.
   - `sealed_test`: 1,000 rows (`seed=62003`), evaluated ONLY after all hill-climb selection and 2-seed confirmation are frozen.
   - Archival `final_test` (`seed=20261130`) is excluded and never optimized against.
6. **Objective & Guardrails**:
   - **Primary objective (minimize)**: `val_value_nll` — cross-entropy (nats) on the masked answer VALUE byte only (explicitly excluding the trivial `EOS` token).
   - **Secondary metrics & guardrails**: `val_exact_match` (must not regress), `val_in_prompt_rate`, and `val_eos_acc >= 0.99`.
7. **Experiment loop**:
   - Run on branch `autoresearch/2026-11-30`.
   - Commit candidate `autoresearch/train.py`, run `train.py > autoresearch/run.log 2>&1`, record `results.tsv` + JSON log + `.diff`.
   - Keep if `val_value_nll` improves cleanly (`>= 1e-4` nats) without violating guardrails; otherwise discard and revert `autoresearch/train.py` to the incumbent commit while preserving append-only `results.tsv` and trial logs.
   - Confirm the final winning configuration against the baseline on two additional seeds (`17`, `27`) and evaluate on `sealed_test` (`N=1000`).
