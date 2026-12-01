# Pre-registration: scale-up and compute-efficiency study (written 2026-12-01 01:37 before any sweep run)

## Compute efficiency
* Config: final curriculum + RoPE (R1), with the curriculum stage ends scaled proportionally to the budget:
  `--curriculum 1:0.05,2:0.25,4` (1 pair for the first 5% of steps, 2 pairs until 25%, then 4). At 20k this is
  exactly R1 (1:1000,2:5000,4).
* Budgets: 1k, 2k, 3k, 5k, 8k, 12k steps (20k = existing R1 runs). Seeds 7, 17, 27. Everything else as R1.
* **Escape** := final-step official val EM (frozen 4-pair val, prepare.evaluate_candidate fixed decode) **>= 0.90**.
* **Minimum reliable budget** := smallest swept budget at which all 3 seeds escape. If a smaller budget escapes
  on 3/3 but a larger one does not, report both (non-monotonicity) and take the smallest budget at and above
  which every swept budget is 3/3.
* Reference: original 60 s budget = ~1.4k-1.8k steps; baseline config @ 2k = 0.250 val EM (B0).

## Scale-up
* 8 pairs, alphabet 8 (keys a-h, values 1-8; in-prompt baseline 1/8 = global chance): R1 recipe with curriculum
  1 -> 2 -> 4 -> 8, val target N=8. 16 pairs needs alphabet 16 (keys a-p, values 0-9A-F; in-prompt 1/16 = chance):
  curriculum 1 -> 2 -> 4 -> 8 -> 16, val target N=16.
* "Trains" := val EM at the target N >= 0.90 on all 3 seeds within the chosen budget. If not reached, curves are
  reported as-is (no forcing).
* Sealed test only for the final per-N configs (3 seeds), once.
* Post-hoc addition (01:54): after 1k-8k results, a 16k budget was added to bracket the minimum between 12k and 20k.
* Post-hoc addition (04:14): gated 1,2,4 curriculum (probe EM >= 0.9) at 8k and 12k budgets, motivated by the 8-pair gated runs reaching the 4-pair gate at 6.3k-9.8k steps.
