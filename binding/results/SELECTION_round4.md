# Round 4 selection (val only; frozen 2026-12-01 17:50, before any round-4 sealed evaluation)

## A. 4-pair escape at <= 12k
All pre-registered arms stopped early at their first non-escape: A1 0/1, A2 1/2, A3 1/2. A2b was not triggered.
**No arm reached 9/9, so there is no A frozen final and nothing in A is sealed.**
(A5, the post-hoc deterministic-embedding arm, is reported separately and is not eligible.)

## B1. N = 24 (alphabet 26)
Frozen final per seed = the final-step (60k) checkpoint of that seed's run (pre-registered rule; no checkpoint selection).

| seed | checkpoint | val EM N=2 / 4 / 8 / 16 / 24 | val target (>= 0.95 at every N) |
| ---: | --- | --- | --- |
| 7 | `Cpilot_N24_alph26_60k_s7_rerun` (round-3 pilot, same recipe) | 0.998 / 1.000 / 1.000 / 1.000 / 1.000 | met |
| 17 | `B1_N24_alph26_60k_s17` | 0.963 / 0.957 / 0.957 / **0.939** / **0.922** | **not met** (it was 1.000 at every N at 30k-36k, then unstable) |
| 27 | `B1_N24_alph26_60k_s27` | 0.997 / 0.986 / 0.982 / 0.987 / 0.974 | met |

**The val target is met on 2/3 seeds.** Per the pre-registration, the sealed evaluation runs once on all three frozen finals, over the grid
N in {2, 4, 8, 16, 24} (alphabet 26), and is reported as is.

## B2. N = 32
Probe: val only, never sealed.
