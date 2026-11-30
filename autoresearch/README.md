# `autoresearch/` — Bounded Karpathy-Style MLX Hill Climb

Local adaptation of [@karpathy/autoresearch](https://github.com/karpathy/autoresearch/commit/228791fb499afffb54b46200aca536f79142f117) and its native Apple Silicon MLX port [@trevin-creator/autoresearch-mlx](https://github.com/trevin-creator/autoresearch-mlx/commit/766a25ff22afa799efd8d0aa450a4348e4749df2) for the `<1M`-parameter `steve_mlx` recurrent masked-diffusion prototype.

## Quick Run

```sh
# 60s local default budget
/opt/homebrew/bin/python3.11 autoresearch/train.py --seed 7

# Upstream 300s (5-minute) budget parity
AUTORESEARCH_TIME_BUDGET=300 /opt/homebrew/bin/python3.11 autoresearch/train.py --seed 7
```

## Files

- `prepare.py`: Frozen data split (`train=100k`, `val=1000`, `sealed_test=1000`), time-budget constants, and immutable `evaluate_candidate` (`val_value_nll`, `exact_match`, `in_prompt_value_rate`, `val_eos_acc`).
- `train.py`: Retained conservative baseline (`3079d75`) for accuracy-constrained use.
- `candidates/trial_01_opt_obj.py`: Preserved Trial 1 bundle (NLL/throughput/VRAM improvement with failed 3-seed `val_exact_match` confirmation; not promoted).
- `program.md`: Autonomous hill-climbing protocol and guardrails.
- `results.tsv` & `logs/`: Append-only experiment ledger, diffs, and per-trial/confirmation JSON metrics.
