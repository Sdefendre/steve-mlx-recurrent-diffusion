"""Round-4 part C: steps / time / estimated FLOPs needed at each length N (analysis of logged runs only).

Writes binding/results/EFFICIENCY_round4.md, efficiency_round4.json and efficiency_round4.svg (pure-python SVG,
no plotting dependency).

FLOP estimate (an ESTIMATE, not a measurement):
  * d = 128, vocab V = 260, batch B = 32; 9 block applications per forward (prelude + 4 core + 4 coda) and 4
    output-head applications (loops = 4).
  * dense MACs per token per block = 4 d^2 (q, k, v, o projections) + 8 d^2 (MLP 128->512->128) = 12 d^2;
    attention MACs per block per sequence = 2 L^2 d (QK^T and AV); head MACs per token = d V.
  * forward FLOPs per sequence = 2 * [ L (9 * 12 d^2 + 4 d V) + 9 * 2 L^2 d ]; training step = 3 x forward x B.
  * L is the PADDED length of the step's batch. Batches are padded to their longest row, and in a stage of N pairs
    (replay or not) a batch practically always contains a stage-N row, so L = 4N + 4 (prompt) + 1 (SEP) + 2 (answer).
  * The stage at each step is reconstructed from the logged gate transitions (gated runs) or the fixed curriculum
    schedule. The per-step row mix was NOT logged; it does not change the padded-length estimate.
  * Periodic evaluation and gate-probe compute are excluded.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results"
D, V, B = 128, 260, 32
SEEDS = (7, 17, 27)
THR = 0.95


def fwd_flops(L: int) -> float:
    return 2.0 * (L * (9 * 12 * D * D + 4 * D * V) + 9 * 2 * L * L * D)


def seq_len(n: int) -> int:
    return 4 * n + 7


def stage_schedule(r: dict) -> list[tuple[int, int]]:
    """[(start_step, N)] for the run."""
    gt = r.get("gate_transitions")
    cur = r["config"].get("curriculum") or "4"
    if gt is not None:
        first = int(cur.split(",")[0].split(":")[0])
        return [(0, first)] + [(g["step"], g["to"]) for g in gt]
    sched, start = [], 0
    for part in cur.split(","):
        if ":" in part:
            n, end = part.split(":")
            end = int(round(float(end) * r["config"]["steps"])) if "." in end else int(end)
            sched.append((start, int(n)))
            start = end
        else:
            sched.append((start, int(part)))
    return sched


def total_flops(r: dict) -> float:
    steps = r["config"]["steps"]
    sch = stage_schedule(r) + [(steps, None)]
    tot = 0.0
    for (s0, n), (s1, _) in zip(sch, sch[1:]):
        if s1 > s0:
            tot += (s1 - s0) * 3 * B * fwd_flops(seq_len(n))
    return tot


def first_step(r: dict, n: int, thr: float = THR):
    for p in r.get("curve", []):
        em = p.get("val_em_by_n", {}).get(str(n), p["val_em"] if r.get("target_n", 4) == n else None)
        if em is not None and em >= thr:
            return p["step"]
    return None


FAMILIES = [
    # (label, N, alphabet, run ids per seed, shared-machine note)
    ("fixed curriculum 1->2->4 (R1, round 1)", 4, "8", {7: "R1_curric+rope_s7", 17: "R1_curric+rope_s17", 27: "R1_curric+rope_s27"},
     "train s INCLUDES periodic eval (round-1 logging)"),
    ("prop. curriculum + replay 0.5 @12k (round 3, repeat 1)", 4, "8", {7: "A2_replay_s7_r1", 17: "A2_replay_s17_r1", 27: "A2_replay_s27_r1_rerun"}, ""),
    ("gated 1,2,4,8 (round 2)", 8, "8", {s: f"N8_gated_40k_s{s}" for s in SEEDS}, ""),
    ("gated 1,2,4,8,16 (round 2)", 16, "16", {s: f"N16_gated_60k_s{s}" for s in SEEDS}, ""),
    ("gated 1..16 + replay 0.5 (round 3)", 16, "16", {7: "Breplay_gated16_60k_s7", 17: "Breplay_gated16_60k_s17_rerun", 27: "Breplay_gated16_60k_s27"},
     "seed 17 = rerun after the reboot"),
    ("gated 1..24 + replay 0.5 (round 3 pilot s7 + round 4 B1)", 24, "26",
     {7: "Cpilot_N24_alph26_60k_s7_rerun", 17: "B1_N24_alph26_60k_s17", 27: "B1_N24_alph26_60k_s27"}, ""),
    ("gated 1..32 + replay 0.5 (round 4 B2 probe, 60k; rerun after worktree loss)", 32, "32", {s: f"B2_N32_alph32_60k_s{s}_rerun" for s in SEEDS}, "probe, val only"),
    ("gated 1..32 + replay 0.5 (round 4 B2 probe, 90k retry)", 32, "32", {s: f"B2_N32_alph32_90k_s{s}_rerun" for s in SEEDS}, "probe, val only"),
]


def main():
    runs = {}
    for l in (R / "runs.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if r.get("status") == "ok":
                runs[r["run_id"]] = r
    rows = []
    for label, n, alpha, ids, note in FAMILIES:
        for s, rid in ids.items():
            r = runs.get(rid)
            if r is None:
                continue
            fs = first_step(r, n)
            sch = stage_schedule(r)
            fl = total_flops(r)
            fl_to = None
            if fs is not None:
                cut = dict(r, config=dict(r["config"], steps=fs))
                fl_to = total_flops(cut)
            rows.append({
                "family": label, "N": n, "alphabet": alpha, "seed": s, "run_id": rid,
                "stages": [[a, b] for a, b in sch], "eval_every": r["config"].get("eval_every"),
                "first_step_val_ge_0.95": fs, "total_steps": r["config"]["steps"],
                "train_seconds": r["train_seconds"], "final_val_em": r["val_em"],
                "est_train_pflop_total": round(fl / 1e15, 3),
                "est_train_pflop_to_0.95": None if fl_to is None else round(fl_to / 1e15, 3),
                "note": note if (s == 17 or "seed 17" not in note) else "",
            })
    (R / "efficiency_round4.json").write_text(json.dumps(rows, indent=2))

    out = ["# Round 4 C: efficiency per length (auto-generated by `binding/efficiency_round4.py`)", "",
           "* All runs were on the **shared, loaded Mac mini** (other threads' training jobs and apps ran concurrently), so seconds are approximate.",
           "* `first ≥0.95` is the first periodic val eval at the target N with EM ≥ 0.95, so it is quantised to the eval cadence (`every`).",
           "* PFLOP figures are **estimates**: training = 3 × forward × batch 32 on the padded stage length L = 4N+7, with 9 block applications and 4 head applications per forward. See the script docstring. They exclude eval and gate probes.", "",
           "| N | family | seed | gate/stage starts (step→N) | every | first ≥0.95 | total steps | train s | final val | est. PFLOP to ≥0.95 | est. PFLOP total | note |",
           "| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for x in rows:
        st = ", ".join(f"{a}→{b}" for a, b in x["stages"])
        out.append(f"| {x['N']} | {x['family']} | {x['seed']} | {st} | {x['eval_every']} | {x['first_step_val_ge_0.95'] or 'never'} | "
                   f"{x['total_steps']} | {x['train_seconds']:.0f} | {x['final_val_em']:.3f} | {x['est_train_pflop_to_0.95'] or '—'} | "
                   f"{x['est_train_pflop_total']} | {x['note']} |")

    # scaling summary on the replay family (16, 24, 32) and gated family (8, 16)
    def med(vals):
        import statistics
        v = [v for v in vals if v is not None]
        return None if not v else statistics.median(v)
    out += ["", "## Medians over the seeds that reached val ≥ 0.95 at N (steps / est. PFLOP to first reach)", "",
            "| family | N | seeds reaching 0.95 | median steps | median est. PFLOP | per-step FLOP ratio vs N=16 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    base = 3 * B * fwd_flops(seq_len(16))
    for label, n, *_ in FAMILIES:
        xs = [x for x in rows if x["family"] == label]
        if not xs:
            continue
        hit = [x for x in xs if x["first_step_val_ge_0.95"] is not None]
        ms = med([x['first_step_val_ge_0.95'] for x in xs])
        mf = med([x['est_train_pflop_to_0.95'] for x in xs])
        out.append(f"| {label} | {n} | {len(hit)}/{len(xs)} | {'—' if ms is None else f'{ms:,.0f}'} | "
                   f"{'—' if mf is None else f'{mf:.3f}'} | {3 * B * fwd_flops(seq_len(n)) / base:.2f} |")
    (R / "EFFICIENCY_round4.md").write_text("\n".join(out) + "\n")

    # --- pure-python SVG: steps-to-0.95 and train seconds vs N, one marker per seed
    W, H, P = 760, 300, 50
    def panel(x0, title, key, ymax):
        g = [f'<text x="{x0 + 160}" y="20" font-size="13" text-anchor="middle">{title}</text>',
             f'<line x1="{x0+P}" y1="{H-P}" x2="{x0+330}" y2="{H-P}" stroke="#555"/>',
             f'<line x1="{x0+P}" y1="{H-P}" x2="{x0+P}" y2="{30}" stroke="#555"/>']
        for n in (4, 8, 16, 24, 32):
            xx = x0 + P + (n / 32) * 270
            g.append(f'<text x="{xx}" y="{H-P+16}" font-size="11" text-anchor="middle">{n}</text>')
        for k in range(5):
            yv = ymax * k / 4
            yy = H - P - (yv / ymax) * (H - P - 30)
            g.append(f'<text x="{x0+P-6}" y="{yy+4}" font-size="10" text-anchor="end">{yv:,.0f}</text>')
        colors = {7: "#1f77b4", 17: "#d62728", 27: "#2ca02c"}
        for x in rows:
            v = x[key]
            if v is None or "replay" not in x["family"] or x["N"] == 4:
                continue
            xx = x0 + P + (x["N"] / 32) * 270
            yy = H - P - (min(v, ymax) / ymax) * (H - P - 30)
            g.append(f'<circle cx="{xx}" cy="{yy}" r="4" fill="{colors[x["seed"]]}"><title>{x["run_id"]}: {v}</title></circle>')
        g.append(f'<text x="{x0+190}" y="{H-12}" font-size="11" text-anchor="middle">N pairs (gated + replay family)</text>')
        return g
    ymax1 = max([x["first_step_val_ge_0.95"] or 0 for x in rows] + [1])
    ymax2 = max([x["train_seconds"] for x in rows if "replay" in x["family"]] + [1])
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif">',
           '<rect width="100%" height="100%" fill="white"/>']
    svg += panel(0, "steps to first val ≥ 0.95", "first_step_val_ge_0.95", ymax1)
    svg += panel(380, "train seconds (whole run, shared Mac)", "train_seconds", ymax2)
    svg += ['<text x="380" y="292" font-size="10" text-anchor="middle">seed 7 blue · seed 17 red · seed 27 green</text>', "</svg>"]
    (R / "efficiency_round4.svg").write_text("\n".join(svg))
    print("\n".join(out))


if __name__ == "__main__":
    main()
