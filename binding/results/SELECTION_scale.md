# Final selections for the scale-up / efficiency study (val only; frozen before each sealed evaluation)

## 8 pairs (frozen 2026-12-01 05:09)
Candidates (val EM at N=8, seeds 7/17/27):
fixed curriculum 1->2->4->8 (40k): 0.119 (s7 only, failed pilot);
warm start from 4-pair R1 + 10k steps on 8: 0.291 / 1.000 / 1.000;
**accuracy-gated curriculum 1,2,4,8 @0.9 (40k): 1.000 / 1.000 / 1.000**  <- selected (`N8_gated_40k`, 671,365 params);
mixed-length N~U{1..8} (40k): 0.112 / 0.243 / 0.137.
Sealed: N=8 (headline) + cross-length N=4 (frozen sealed) and N=6.

## Compute efficiency
Minimum budget with 3/3 escape (final val EM >= 0.9): **20k** (R1; already sealed in PR #1: 0.993 / 1.000 / 0.999).
Every 8k-16k budget (fixed or gated curriculum) escaped on only 1-2 of 3 seeds. No new sealed evaluation is needed.

## 16 pairs (frozen 2026-12-01 06:00)
Only completed candidate: **accuracy-gated curriculum 1,2,4,8,16 @0.9, alphabet 16, 60k steps (`N16_gated_60k`, 671,365 params)**.
Val EM at N=16: 1.000 / 1.000 / 0.870 -> meets the pre-registered "trains" bar (>= 0.90 on all 3 seeds) on only 2/3 seeds.
Planned warm-start 16-pair runs were dropped before running. Sealed: N=16 (headline) + cross-length N=4 and N=8 (alphabet 16).
