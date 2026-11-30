"""Reproducible benchmark & verification suite for steve_mlx.

Evaluates all checkpoints and baselines on strictly disjoint splits:
  - train_pool_2k:  synthetic(2000, seed=7)
  - train_pool_20k: synthetic(20000, seed=7)
  - pilot_pool:     synthetic(250, seed=92831)  [inspected during LR selection]
  - final_test:     first 500 rows from synthetic(600, seed=20261130) disjoint
                    from both train_pool_20k and pilot_pool
  - train_fit:      first 500 rows of train_pool_2k

Computes exact match, in-prompt value selection rate, binomial SE, 95% Wilson
confidence intervals, exact one-sided binomial p-values vs the 25% in-prompt
random baseline (and 12.5% global 8-way chance), latency percentiles, per-depth
sweeps, adaptive threshold sweeps, quality-head calibration, raw sample traces,
and functional checks (checkpoint round-trip, SQLite memory, --resume forgetting,
and experimental multimodal adapter shape flow).
"""

import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from data import Memory, synthetic
from model import Config, ResearchModel
import run


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 6), round(min(1.0, center + half), 6)]


def binom_p_ge(k: int, n: int, p0: float) -> float:
    """Exact one-sided binomial P(X >= k | X ~ Bin(n, p0)) without SciPy."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    log_terms = []
    lgamma_n1 = math.lgamma(n + 1)
    log_p = math.log(p0)
    log_q = math.log(1.0 - p0)
    for i in range(k, n + 1):
        log_c = lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        log_terms.append(log_c + i * log_p + (n - i) * log_q)
    m = max(log_terms)
    total = math.exp(m) * sum(math.exp(t - m) for t in log_terms)
    return float(min(1.0, total))


def prompt_values(prompt: str) -> set[str]:
    facts = prompt.split("; ")[0]
    return {pair.split("=")[1] for pair in facts.split()}


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def evaluate_model(
    model: ResearchModel,
    rows: list[dict],
    adaptive: bool = False,
    threshold: float = 0.8,
    loops: int | None = None,
    warmup: int = 3,
) -> dict:
    for r in rows[:warmup]:
        run.generate(
            model,
            r["prompt"],
            length=2,
            steps=2,
            adaptive=adaptive,
            threshold=threshold,
            loops=loops,
        )

    correct = 0
    in_prompt_hits = 0
    loop_counts = []
    qualities = []
    latencies_ms = []

    t_total_0 = time.perf_counter()
    for r in rows:
        t0 = time.perf_counter()
        pred, trace = run.generate(
            model,
            r["prompt"],
            length=2,
            steps=2,
            adaptive=adaptive,
            threshold=threshold,
            loops=loops,
        )
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        correct += int(pred == r["answer"])
        in_prompt_hits += int(pred in prompt_values(r["prompt"]))
        loop_counts.extend(t["loops"] for t in trace)
        qualities.extend(t["quality"] for t in trace)
    t_total_1 = time.perf_counter()

    n = len(rows)
    p = correct / n
    se = math.sqrt(p * (1.0 - p) / n)
    p_in = in_prompt_hits / n
    return {
        "n": n,
        "correct": correct,
        "exact_match": round(p, 6),
        "binomial_se": round(se, 6),
        "wilson_ci_95": wilson_ci(correct, n),
        "in_prompt_value_count": in_prompt_hits,
        "in_prompt_value_rate": round(p_in, 6),
        "in_prompt_value_wilson_ci_95": wilson_ci(in_prompt_hits, n),
        "exact_binomial_p_vs_25pct": binom_p_ge(correct, n, 0.25),
        "exact_binomial_p_vs_12_5pct": binom_p_ge(correct, n, 0.125),
        "mean_loops": round(sum(loop_counts) / len(loop_counts), 6),
        "min_loops": min(loop_counts),
        "max_loops": max(loop_counts),
        "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 4),
        "p50_latency_ms": round(percentile(latencies_ms, 0.50), 4),
        "p95_latency_ms": round(percentile(latencies_ms, 0.95), 4),
        "total_time_s": round(t_total_1 - t_total_0, 4),
        "mean_predicted_quality": round(sum(qualities) / len(qualities), 6),
    }


def evaluate_calibration(model: ResearchModel, rows: list[dict], batch_size: int = 50) -> dict:
    """Measure per-depth predicted quality q vs actual masked-token accuracy."""
    depths = model.config.loops
    out = {}
    for mask_mode in ["all_masked_2tok", "one_masked_value_only"]:
        acc_by_depth = [[] for _ in range(depths)]
        q_by_depth = [[] for _ in range(depths)]
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            ids, labels, masks = [], [], []
            for r in chunk:
                prompt = run.encode(r["prompt"]) + [run.SEP]
                target = run.encode(r["answer"]) + [run.EOS]
                if mask_mode == "all_masked_2tok":
                    selected = [True, True]
                else:
                    selected = [True, False]
                corrupted = [run.MASK if h else t for t, h in zip(target, selected)]
                pad = model.config.max_length - len(prompt) - len(target)
                ids.append(prompt + corrupted + [run.PAD] * pad)
                labels.append([run.PAD] * len(prompt) + target + [run.PAD] * pad)
                masks.append([0] * len(prompt) + [int(h) for h in selected] + [0] * pad)
            x = mx.array(ids)
            y = mx.array(labels)
            m = mx.array(masks, dtype=mx.float32)
            outputs, quality = model(x)
            for d, (logits, q) in enumerate(zip(outputs, quality)):
                actual = ((mx.argmax(logits, axis=-1) == y) * m).sum(axis=1) / mx.maximum(m.sum(axis=1), 1)
                acc_by_depth[d].extend(actual.tolist())
                q_by_depth[d].extend(q.tolist())
        mode_stats = []
        for d in range(depths):
            preds = np.array(q_by_depth[d], dtype=np.float64)
            trues = np.array(acc_by_depth[d], dtype=np.float64)
            err = preds - trues
            mode_stats.append(
                {
                    "depth": d + 1,
                    "n": len(preds),
                    "mean_predicted_q": round(float(preds.mean()), 6),
                    "mean_actual_masked_acc": round(float(trues.mean()), 6),
                    "mean_signed_error": round(float(err.mean()), 6),
                    "mae": round(float(np.abs(err).mean()), 6),
                    "rmse": round(float(np.sqrt(np.mean(err ** 2))), 6),
                }
            )
        out[mask_mode] = mode_stats
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    run.runtime()

    # 1. Strict 3-way split construction & disjointness verification
    train_pool_2k = synthetic(2000, 7)
    train_pool_20k = synthetic(20000, 7)
    pilot_pool = synthetic(250, 92831)

    train_2k_prompts = {r["prompt"] for r in train_pool_2k}
    train_20k_prompts = {r["prompt"] for r in train_pool_20k}
    pilot_prompts = {r["prompt"] for r in pilot_pool}
    pilot_val = [r for r in pilot_pool if r["prompt"] not in train_20k_prompts][:200]

    candidate_test = synthetic(600, 20261130)
    final_test = [
        r
        for r in candidate_test
        if r["prompt"] not in train_20k_prompts and r["prompt"] not in pilot_prompts
    ][:500]
    train_fit = train_pool_2k[:500]

    final_prompts = {r["prompt"] for r in final_test}
    assert len(final_test) == 500
    assert len(train_fit) == 500
    assert len(final_prompts & train_20k_prompts) == 0
    assert len(final_prompts & train_2k_prompts) == 0
    assert len(final_prompts & pilot_prompts) == 0

    splits_info = {
        "train_pool_2k_size": len(train_pool_2k),
        "train_pool_20k_size": len(train_pool_20k),
        "train_pool_2k_unique_prompts": len(train_2k_prompts),
        "train_pool_20k_unique_prompts": len(train_20k_prompts),
        "pilot_pool_seed": 92831,
        "pilot_val_size": len(pilot_val),
        "final_test_seed": 20261130,
        "final_test_size": len(final_test),
        "train_fit_size": len(train_fit),
        "overlap_final_test_vs_train_20k": len(final_prompts & train_20k_prompts),
        "overlap_final_test_vs_train_2k": len(final_prompts & train_2k_prompts),
        "overlap_final_test_vs_pilot": len(final_prompts & pilot_prompts),
        "overlap_train_fit_vs_final_test": len({r["prompt"] for r in train_fit} & final_prompts),
    }

    # 2. Load models
    mx.random.seed(7)
    untrained = ResearchModel(Config(width=128, max_length=64, loops=4))
    untrained.eval()

    models = {
        "untrained": untrained,
        "tiny_200": run.load("checkpoints/tiny_200"),
        "recurrent_l4": run.load("checkpoints/recurrent_l4"),
        "recurrent_l4_lr5e4": run.load("checkpoints/recurrent_l4_lr5e4"),
        "recurrent_l4_6k": run.load("checkpoints/recurrent_l4_6k"),
        "recurrent_l4_6k_20k": run.load("checkpoints/recurrent_l4_6k_20k"),
        "baseline_l1_20k": run.load("checkpoints/baseline_l1_20k"),
    }

    # 3. Evaluate all models on train_fit (500) and untouched final_test (500)
    evaluations = {}
    for name, m in models.items():
        modes = [("fixed", False)]
        if m.config.loops >= 2:
            modes.append(("adaptive_t0.8", True))
        evaluations[name] = {}
        for split_name, rows in [("train_fit", train_fit), ("final_test", final_test)]:
            evaluations[name][split_name] = {}
            for mode_label, adaptive in modes:
                evaluations[name][split_name][mode_label] = evaluate_model(
                    m, rows, adaptive=adaptive, threshold=0.8
                )

    # 4. Fixed-depth sweep (loops in [1,2,3,4,6,8]) on recurrent_l4_6k_20k & recurrent_l4_6k
    depth_sweeps = {}
    for name in ["recurrent_l4_6k_20k", "recurrent_l4_6k"]:
        m = models[name]
        depth_sweeps[name] = {"train_fit": {}, "final_test": {}}
        for d in [1, 2, 3, 4, 6, 8]:
            depth_sweeps[name]["train_fit"][str(d)] = evaluate_model(
                m, train_fit, adaptive=False, loops=d
            )
            depth_sweeps[name]["final_test"][str(d)] = evaluate_model(
                m, final_test, adaptive=False, loops=d
            )

    # 5. Adaptive threshold sweep on final_test
    threshold_sweeps = {}
    for name in ["recurrent_l4_6k_20k", "recurrent_l4_6k"]:
        m = models[name]
        threshold_sweeps[name] = {}
        for t in [0.5, 0.7, 0.8, 0.9, 0.95]:
            threshold_sweeps[name][str(t)] = evaluate_model(
                m, final_test, adaptive=True, threshold=t
            )

    # 6. Per-depth controller calibration on final_test
    calibrations = {
        "recurrent_l4_6k_20k": evaluate_calibration(models["recurrent_l4_6k_20k"], final_test),
        "recurrent_l4_6k": evaluate_calibration(models["recurrent_l4_6k"], final_test),
    }

    # 7. Raw sample outputs on final_test[:10] + failure examples
    sample_models = [
        ("untrained", models["untrained"], False),
        ("tiny_200", models["tiny_200"], False),
        ("recurrent_l4", models["recurrent_l4"], False),
        ("baseline_l1_20k", models["baseline_l1_20k"], False),
        ("recurrent_l4_6k_20k_fixed", models["recurrent_l4_6k_20k"], False),
        ("recurrent_l4_6k_20k_adaptive", models["recurrent_l4_6k_20k"], True),
    ]
    sample_outputs = []
    for idx, r in enumerate(final_test[:10]):
        entry = {"index": idx, "prompt": r["prompt"], "expected": r["answer"], "predictions": {}}
        for label, m, adaptive in sample_models:
            pred, trace = run.generate(m, r["prompt"], length=2, steps=2, adaptive=adaptive)
            entry["predictions"][label] = {
                "predicted": pred,
                "correct": pred == r["answer"],
                "in_prompt": pred in prompt_values(r["prompt"]),
                "trace": trace,
            }
        sample_outputs.append(entry)

    failures_20k = []
    for idx, r in enumerate(final_test):
        pred, trace = run.generate(models["recurrent_l4_6k_20k"], r["prompt"], length=2, steps=2, adaptive=False)
        if pred != r["answer"]:
            failures_20k.append(
                {
                    "index": idx,
                    "prompt": r["prompt"],
                    "expected": r["answer"],
                    "predicted": pred,
                    "in_prompt": pred in prompt_values(r["prompt"]),
                    "trace": trace,
                }
            )
            if len(failures_20k) >= 5:
                break

    # 8. Functional verification suite (in isolated TemporaryDirectory)
    checkpoints_inventory = []
    for cp_name in [
        "tiny_200",
        "recurrent_l4",
        "recurrent_l4_lr5e4",
        "recurrent_l4_6k",
        "recurrent_l4_6k_20k",
        "baseline_l1_20k",
    ]:
        cp = Path("checkpoints") / cp_name
        checkpoints_inventory.append(
            {
                "name": cp_name,
                "weights_bytes": (cp / "weights.safetensors").stat().st_size,
                "weights_sha256": sha256(cp / "weights.safetensors"),
                "config_sha256": sha256(cp / "config.json"),
                "config": json.loads((cp / "config.json").read_text()),
            }
        )

    functional_checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # 8a. Checkpoint save/load round-trip
        orig = models["recurrent_l4_6k_20k"]
        rt_dir = tmp_path / "rt_ckpt"
        rt_dir.mkdir()
        orig.save_weights(str(rt_dir / "weights.safetensors"))
        (rt_dir / "config.json").write_text(
            json.dumps(json.loads(Path("checkpoints/recurrent_l4_6k_20k/config.json").read_text()))
        )
        reloaded = run.load(rt_dir)
        x_rt, _, _ = run.batch(final_test[:8], orig.config, run.random.Random(99))
        o1, q1 = orig(x_rt)
        o2, q2 = reloaded(x_rt)
        max_logit_diff = max(float(mx.max(mx.abs(a - b)).item()) for a, b in zip(o1, o2))
        max_q_diff = max(float(mx.max(mx.abs(a - b)).item()) for a, b in zip(q1, q2))
        allclose_logits = all(bool(mx.allclose(a, b).item()) for a, b in zip(o1, o2))
        allclose_q = all(bool(mx.allclose(a, b).item()) for a, b in zip(q1, q2))
        functional_checks["checkpoint_roundtrip"] = {
            "passed": allclose_logits and allclose_q,
            "max_logit_abs_diff": max_logit_diff,
            "max_quality_abs_diff": max_q_diff,
        }

        # 8b. Persistent SQLite memory across separate subprocesses
        mem_db = tmp_path / "memory.sqlite"
        subprocess.run(
            [sys.executable, "run.py", "remember", "a=2 b=4 c=1 d=3", "--memory", str(mem_db)],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [sys.executable, "run.py", "remember", "a=2 b=4 c=1 d=3", "--memory", str(mem_db)],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [sys.executable, "run.py", "remember", "x=9 y=8", "--memory", str(mem_db)],
            check=True,
            capture_output=True,
            text=True,
        )
        mem = Memory(mem_db)
        row_count = mem.db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        recalled = mem.retrieve("b=?")
        recalled_ab = mem.retrieve("a=2 b=?")
        mem.close()

        gen_mem_res = subprocess.run(
            [
                sys.executable,
                "run.py",
                "generate",
                "b=?",
                "--checkpoint",
                "checkpoints/recurrent_l4_6k_20k",
                "--memory",
                str(mem_db),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        gen_mem_json = json.loads(gen_mem_res.stdout)
        functional_checks["persistent_memory"] = {
            "passed": row_count == 2 and recalled == ["a=2 b=4 c=1 d=3"],
            "distinct_episodes_stored": row_count,
            "retrieved_for_b_query": recalled,
            "retrieved_for_ab_query": recalled_ab,
            "generate_with_memory_query": "b=?",
            "generate_with_memory_output": gen_mem_json,
        }

        # 8c. Continued supervised training (--resume) + forgetting check
        novel_rows = [
            {"prompt": "z=5 a=1 b=2 c=3; z=?", "answer": "5"},
            {"prompt": "z=8 d=4 e=6 f=7; z=?", "answer": "8"},
            {"prompt": "z=2 b=3 c=1 g=8; z=?", "answer": "2"},
            {"prompt": "z=7 a=4 h=5 d=1; z=?", "answer": "7"},
            {"prompt": "z=1 c=6 e=2 h=3; z=?", "answer": "1"},
            {"prompt": "z=4 f=8 g=5 b=2; z=?", "answer": "4"},
            {"prompt": "z=6 a=7 d=3 f=1; z=?", "answer": "6"},
            {"prompt": "z=3 e=4 g=2 h=8; z=?", "answer": "3"},
            {"prompt": "a=1 z=4 c=6 d=7; z=?", "answer": "4"},
            {"prompt": "b=2 z=1 e=5 g=8; z=?", "answer": "1"},
            {"prompt": "c=3 z=7 f=2 h=6; z=?", "answer": "7"},
            {"prompt": "d=5 z=2 a=8 e=4; z=?", "answer": "2"},
            {"prompt": "e=6 f=1 z=8 b=3; z=?", "answer": "8"},
            {"prompt": "g=4 h=2 z=3 a=5; z=?", "answer": "3"},
            {"prompt": "f=7 d=8 a=2 z=6; z=?", "answer": "6"},
            {"prompt": "h=1 g=3 b=4 z=5; z=?", "answer": "5"},
        ]
        exp_jsonl = tmp_path / "exp.jsonl"
        exp_jsonl.write_text("\n".join(json.dumps(r) for r in novel_rows) + "\n")
        exp_ckpt = tmp_path / "experienced"

        before_novel = evaluate_model(models["recurrent_l4_6k_20k"], novel_rows, adaptive=False, warmup=0)
        before_orig = evaluations["recurrent_l4_6k_20k"]["final_test"]["fixed"]

        resume_res = subprocess.run(
            [
                sys.executable,
                "run.py",
                "train",
                "--resume",
                "checkpoints/recurrent_l4_6k_20k",
                "--data",
                str(exp_jsonl),
                "--steps",
                "100",
                "--batch",
                "8",
                "--lr",
                "0.0003",
                "--seed",
                "11",
                "--out",
                str(exp_ckpt),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        resumed_model = run.load(exp_ckpt)
        after_novel = evaluate_model(resumed_model, novel_rows, adaptive=False, warmup=0)
        after_orig = evaluate_model(resumed_model, final_test, adaptive=False)
        resume_losses = [json.loads(l) for l in resume_res.stdout.splitlines() if l.strip().startswith("{")]
        functional_checks["continued_training_resume"] = {
            "passed": len(resume_losses) > 0 and (exp_ckpt / "weights.safetensors").exists(),
            "novel_examples_count": len(novel_rows),
            "steps": 100,
            "lr": 0.0003,
            "initial_loss": resume_losses[0]["loss"],
            "final_loss": resume_losses[-1]["loss"],
            "novel_exact_match_before": before_novel["exact_match"],
            "novel_exact_match_after": after_novel["exact_match"],
            "final_test_exact_match_before": before_orig["exact_match"],
            "final_test_exact_match_after": after_orig["exact_match"],
            "forgetting_delta": round(after_orig["exact_match"] - before_orig["exact_match"], 6),
        }

        # 8d. Experimental multimodal adapter CLI shape flow
        img_path = tmp_path / "img.npy"
        aud_path = tmp_path / "aud.npy"
        np.save(img_path, np.zeros((2, 48), dtype=np.float32))
        np.save(aud_path, np.zeros((3, 32), dtype=np.float32))
        mm_res = subprocess.run(
            [
                sys.executable,
                "run.py",
                "generate",
                "a=2 b=4 c=1 d=3; b=?",
                "--checkpoint",
                "checkpoints/recurrent_l4_6k_20k",
                "--image-features",
                str(img_path),
                "--audio-features",
                str(aud_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        functional_checks["multimodal_shape_flow"] = {
            "passed": mm_res.returncode == 0,
            "image_shape": [2, 48],
            "audio_shape": [3, 32],
            "adapters_trained": False,
            "cli_output": json.loads(mm_res.stdout),
        }

    result = {
        "analytical_baselines": {
            "global_uniform_8way": 0.125,
            "in_prompt_4way": 0.25,
            "total_unique_task_prompts": 8 * 7 * 6 * 5 * 8 * 7 * 6 * 5 * 4,
        },
        "splits": splits_info,
        "checkpoints": checkpoints_inventory,
        "evaluations": evaluations,
        "depth_sweeps": depth_sweeps,
        "threshold_sweeps": threshold_sweeps,
        "calibrations": calibrations,
        "sample_outputs": sample_outputs,
        "sample_failures_recurrent_l4_6k_20k": failures_20k,
        "functional_checks": functional_checks,
    }

    Path("results/benchmark_results.json").write_text(json.dumps(result, indent=2))
    print("=== SPLITS ===")
    print(json.dumps(splits_info, indent=2))
    print("\n=== MAIN EVALUATIONS (N=500) ===")
    for name, sp in evaluations.items():
        for split_name in ["train_fit", "final_test"]:
            for mode_label, m in sp[split_name].items():
                print(
                    f"{name:22s} | {split_name:10s} | {mode_label:13s} | "
                    f"EM={m['exact_match']:.3f} [{m['wilson_ci_95'][0]:.3f},{m['wilson_ci_95'][1]:.3f}] "
                    f"| in_prompt={m['in_prompt_value_rate']:.3f} | p_vs_25%={m['exact_binomial_p_vs_25pct']:.4g} "
                    f"| loops={m['mean_loops']:.2f} | lat={m['mean_latency_ms']:.2f}ms"
                )
    print("\n=== DEPTH SWEEP (final_test N=500) ===")
    for name, ds in depth_sweeps.items():
        for d, m in ds["final_test"].items():
            print(
                f"{name:22s} | d={d} | EM={m['exact_match']:.3f} [{m['wilson_ci_95'][0]:.3f},{m['wilson_ci_95'][1]:.3f}] "
                f"| in_prompt={m['in_prompt_value_rate']:.3f} | lat={m['mean_latency_ms']:.2f}ms"
            )
    print("\n=== FUNCTIONAL CHECKS ===")
    for k, v in functional_checks.items():
        print(k, "-> passed:", v["passed"])


if __name__ == "__main__":
    main()
