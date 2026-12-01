# Round 4: reliable cheap escape, N=24 sealed, N=32 probe, efficiency per length

Follow-up to [`ROUND3_REPORT.md`](ROUND3_REPORT.md).

* Pre-registration, including the timestamped post-hoc log: [`results/PREREG_round4.md`](results/PREREG_round4.md).
* Selection: [`results/SELECTION_round4.md`](results/SELECTION_round4.md).
* Tables: [`results/ROUND4_TABLES.md`](results/ROUND4_TABLES.md) and [`results/EFFICIENCY_round4.md`](results/EFFICIENCY_round4.md).
* Every run, including failures: [`results/RESULTS_TABLE.md`](results/RESULTS_TABLE.md).

All models are the RoPE variant of the unchanged ResearchModel, **671,365 params**. `max_length` goes up to 160 (N=32); RoPE has no position table, so the count is unchanged. Seeds are 7/17/27. Decisions use val, and the sealed test is used only for frozen finals.

## Verdict

{{VERDICT}}

## A. Escape stochasticity at 4 pairs (alphabet 8, 12k steps)

**Pre-registered arms** (escape := final official val EM ≥ 0.90; an arm stops at its first non-escape):

| arm (single factor vs replay 0.5) | runs | result | per run |
| --- | ---: | --- | --- |
| reference: replay 0.5 (round 3) | 9 | 7/9 | |
| A1: + warmup 500 + cosine | 1 | **stopped, 0/1** | s7 r1 0.239 |
| A2: + lr 2.5e-4 | 2 | **stopped, 1/2** | s7 r1 1.000, s17 r1 0.271 |
| A2b: + lr 1e-4 | 0 | not run (pre-registered condition: A2 must escape ≥ 4 runs first; it escaped 1) | |
| A3: + grad clip 1.0 | 2 | **stopped, 1/2** | s7 r1 1.000, s17 r1 0.261. Pre-clip norm mean about 1.0, max 28–94, clipped on 37–38% of steps |

**Answer to "a budget ≤ 12k that escapes 9/9": no.** None of the three levers survived even two seeds.

{{A4A5}}

## B. Long lists

{{B_SECTION}}

## C. Efficiency per length

{{C_SECTION}}

## Incidents

{{INCIDENTS}}
