# Round 3 selection (val only; frozen 2026-12-01 13:20 before any round-3 sealed evaluation)

## A. Escape stochasticity
No lever met the pre-registered 9/9 at 12k (reference 4/9, warmup+cosine 3/9, replay 0.5 7/9). Nothing to freeze or seal.

## B. One model for all lengths (alphabet 16; target val EM >= 0.95 at every N in {2,4,6,8,12,16} on 3/3 seeds)
| arm | seed 7 min over grid | seed 17 | seed 27 | target met |
| --- | ---: | ---: | ---: | --- |
| B-ft: mixed-length 10k fine-tune of N16_gated_60k | 1.000 | 1.000 | 0.922 (N=16; 0.944 at N=12) | 2/3 |
| **B-replay: gated 1,2,4,8,16 @0.9 + replay 0.5, from scratch, 60k** | **1.000** | **1.000** (rerun after reboot) | **1.000** | **3/3** |

**Frozen final: B-replay** (`Breplay_gated16_60k_s7`, `Breplay_gated16_60k_s17_rerun`, `Breplay_gated16_60k_s27`; 671,365 params).
Sealed: full grid N in {2,4,6,8,12,16} (alphabet 16), 3 seeds, once.

## C. 16-pair robustness
Criterion (3/3 seeds val EM >= 0.95 at N=16) is met by the frozen B arm (1.000 / 1.000 / 1.000), so the pre-registered
90k fallback is not run. The N=24 pilot (seed 7, val only) is exploratory and not frozen or sealed.
