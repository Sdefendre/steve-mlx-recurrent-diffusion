# Round 5 · Does predicting a second view help key-value recall?

**C lost under the pre-registered rule.** At 12,000 steps the JEPA arm produced the only escape, on four pairs with seed 17. Its validation exact match (EM) was 0.928 and its sealed EM was 0.925. On 16 pairs, C trailed the masked-diffusion baseline by **8.03 percentage points on validation and 9.03 points on sealed prompts**. Each deficit exceeds the one-point limit. The [pre-registration](ROUND5_JEPA_PREREG.md) gives a loss priority when the criteria conflict.

No run reached 0.95 at a scheduled validation check. This budget gives no evidence of faster threshold crossing. It also leaves the relative speed beyond 12,000 steps unknown.

## What changed

All arms used the same 671,365-parameter RoPE recurrent model with four loops, deterministic one-hot embedding on Metal, batch 32, AdamW at 0.0005, global gradient clipping at 1.0, and a gated curriculum with 0.5 replay. Each arm received 12,000 updates per seed and target.

- **A · Masked diffusion.** The existing masked value/EOS loss and two-step confidence-first decoder.
- **B · Causal next-token reference.** Shifted value and EOS targets, causal attention throughout and greedy decoding. B is excluded from the win test.
- **C · JEPA.** A plus a cosine loss between predictions from one masked view and detached online states from a second view, with a context variance and covariance penalty. The [objective](../binding/jepa.py) uses the final SEP states and a tied predictor built from the existing audio projection. The views independently reorder the same facts. A consistent key permutation and alternate separators change the second rendering. Both answer slots stay masked in each view.

The only [pilot](../results/round5/PHASE1.md) used seed 99, target 4 and 3,000 steps. Its final validation EM was 0.253. The registered coefficients stayed fixed at 0.10 for prediction and 0.05 for regularization. No tuning used grid seeds or sealed scores.

## Applying the decision rule

An escape requires final target validation EM ≥0.90. Speed is the first target validation EM ≥0.95, measured every 500 steps. An unreached time ranks after every observed crossing. The medians tie if both are unreached. Means below give each of the three seeds equal weight.

| Pairs | Arm | Escapes | Reached 0.95 | Median first ≥0.95 | Mean final val | Mean sealed |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 4 | A | 0/3 | 0/3 | not reached | 0.2937 | 0.2943 |
| 4 | B | 0/3 | 0/3 | not reached | 0.6610 | 0.6543 |
| 4 | C | 1/3 | 0/3 | not reached | 0.6353 | 0.6300 |
| 8 | A | 0/3 | 0/3 | not reached | 0.1283 | 0.1190 |
| 8 | B | 0/3 | 0/3 | not reached | 0.1970 | 0.1990 |
| 8 | C | 0/3 | 0/3 | not reached | 0.4297 | 0.4267 |
| 16 | A | 0/3 | 0/3 | not reached | 0.1223 | 0.1370 |
| 16 | B | 0/3 | 0/3 | not reached | 0.0680 | 0.0727 |
| 16 | C | 0/3 | 0/3 | not reached | 0.0420 | 0.0467 |

**Reliability.** C escaped in 1/9 target-seed combinations and A in 0/9. This favors C by one run. Within the same four-pair setting, C ranged from 0.112 to 0.928 final validation EM. The deterministic embedding makes runs repeatable on the tested stack. Three seeds give little precision about the probability of escape on a new seed.

**Speed.** C was faster at zero targets and slower at zero. The highest of the 648 scheduled readings was 0.928. All median times are tied at “not reached” under the registered rule.

**Accuracy.** The six checks compare C minus A using the exact number correct across three equal 1,000-prompt evaluations per target and split. A deficit of more than 30 correct answers out of 3,000 on any check triggers a loss.

| Target | Final validation difference | Sealed difference | Within one point or better on both? |
| ---: | ---: | ---: | :---: |
| 4 | +1,025 / 3,000 (+34.17 pp) | +1,007 / 3,000 (+33.57 pp) | Yes |
| 8 | +904 / 3,000 (+30.13 pp) | +923 / 3,000 (+30.77 pp) | Yes |
| 16 | −241 / 3,000 (−8.03 pp) | −271 / 3,000 (−9.03 pp) | No |

The smaller targets improved on average. At 16 pairs, C scored 140/3,000 on sealed prompts and A scored 411/3,000. The loss rule applies separately at each target, so gains on shorter lists cannot offset this decline.

## What the curriculum exposed

**The N=4 and N=8 targets are not independent.** They use the same alphabet, initialization, row and corruption streams, and early gates. Eight of the nine matched arm-seed pairs shared their entire gate history, batch hash and final parameter hash across the two targets. Only C at seed 17 passed into the eight-pair stage, at step 10,750. For example, compare the matched [four-pair](../results/round5/R5_N4_s7_C.json) and [eight-pair](../results/round5/R5_N8_s7_C.json) seed 7 runs. They scored different lengths with identical weights. The [grid CSV](../results/round5/grid.csv) records 19 distinct parameter hashes for 27 runs. The registered count includes every run, but the two shorter targets provide correlated evidence.

The gate advanced after a 256-row training probe reached 0.90. Since the arms learned at different rates, their training lengths could diverge. Five of nine runs received updates at the four-pair target, one of nine at the eight-pair target, and **none at the 16-pair target**. At N=16, [A, seed 17](../results/round5/R5_N16_s17_A.log) passed from eight to 16 pairs at step 12,000, after the last update. [C, seed 17](../results/round5/R5_N16_s17_C.log) likewise advanced from two to four at the cutoff. The CSV uses the last training batch's stage from the curve. The raw JSON field `final_stage_pairs` includes a transition after the final update.

Only six of 27 runs received even one update at their target stage. The 16-pair comparison therefore measures transfer to longer lists under this fixed budget. It cannot establish what either arm would do after training on 16-pair batches. The alphabet also expands from eight to 16 symbols at this target. In-prompt chance is 25%, 12.5% and 6.25% for 4, 8 and 16 pairs respectively. Global chance is 12.5%, 12.5% and 6.25%. A decoder can emit an answer outside the allowed values.

![Validation EM at every 500-step check, faceted by target and seed. C reaches 0.928 at four pairs for seed 17.](ROUND5_JEPA_VAL.png)

![Each arm and seed was observed through 12,000 steps without reaching 95% validation EM. The right columns show peak EM.](ROUND5_JEPA_STEPS.png)

## All 27 runs

Each arm link opens the raw JSON. Each run used the same 1,000 validation prompts and 1,000 disjoint sealed prompts as the other runs at that target. Sealed scores come from [one pass over the final checkpoints](../results/round5/sealed.jsonl) after all 27 training records were pushed. Two-sided Wilson 95% intervals quantify prompt uncertainty for one checkpoint. They do not describe variation across seeds. Wall seconds include setup and validation.

| Pairs | Seed | Arm | Escape | First ≥0.95 | Final val | Sealed correct | Sealed EM [Wilson 95% CI] | Wall s |
| ---: | ---: | :---: | :---: | ---: | ---: | ---: | --- | ---: |
| 4 | 7 | [A](../results/round5/R5_N4_s7_A.json) | no | not reached | 0.308 | 286/1,000 | 0.286 [0.2589, 0.3148] | 139.3 |
| 4 | 7 | [B](../results/round5/R5_N4_s7_B.json) | no | not reached | 0.866 | 840/1,000 | 0.840 [0.8160, 0.8614] | 160.4 |
| 4 | 7 | [C](../results/round5/R5_N4_s7_C.json) | no | not reached | 0.866 | 842/1,000 | 0.842 [0.8181, 0.8633] | 288.1 |
| 4 | 17 | [A](../results/round5/R5_N4_s17_A.json) | no | not reached | 0.300 | 316/1,000 | 0.316 [0.2879, 0.3455] | 149.5 |
| 4 | 17 | [B](../results/round5/R5_N4_s17_B.json) | no | not reached | 0.268 | 259/1,000 | 0.259 [0.2328, 0.2870] | 135.6 |
| 4 | 17 | [C](../results/round5/R5_N4_s17_C.json) | yes | not reached | 0.928 | 925/1,000 | 0.925 [0.9070, 0.9397] | 257.0 |
| 4 | 27 | [A](../results/round5/R5_N4_s27_A.json) | no | not reached | 0.273 | 281/1,000 | 0.281 [0.2540, 0.3097] | 145.5 |
| 4 | 27 | [B](../results/round5/R5_N4_s27_B.json) | no | not reached | 0.849 | 864/1,000 | 0.864 [0.8414, 0.8839] | 162.6 |
| 4 | 27 | [C](../results/round5/R5_N4_s27_C.json) | no | not reached | 0.112 | 123/1,000 | 0.123 [0.1041, 0.1448] | 234.3 |
| 8 | 7 | [A](../results/round5/R5_N8_s7_A.json) | no | not reached | 0.130 | 116/1,000 | 0.116 [0.0976, 0.1373] | 157.2 |
| 8 | 7 | [B](../results/round5/R5_N8_s7_B.json) | no | not reached | 0.194 | 197/1,000 | 0.197 [0.1735, 0.2228] | 179.4 |
| 8 | 7 | [C](../results/round5/R5_N8_s7_C.json) | no | not reached | 0.521 | 508/1,000 | 0.508 [0.4770, 0.5389] | 301.3 |
| 8 | 17 | [A](../results/round5/R5_N8_s17_A.json) | no | not reached | 0.135 | 120/1,000 | 0.120 [0.1013, 0.1416] | 176.0 |
| 8 | 17 | [B](../results/round5/R5_N8_s17_B.json) | no | not reached | 0.124 | 117/1,000 | 0.117 [0.0985, 0.1384] | 162.1 |
| 8 | 17 | [C](../results/round5/R5_N8_s17_C.json) | no | not reached | 0.768 | 772/1,000 | 0.772 [0.7450, 0.7969] | 281.6 |
| 8 | 27 | [A](../results/round5/R5_N8_s27_A.json) | no | not reached | 0.120 | 121/1,000 | 0.121 [0.1022, 0.1427] | 144.3 |
| 8 | 27 | [B](../results/round5/R5_N8_s27_B.json) | no | not reached | 0.273 | 283/1,000 | 0.283 [0.2560, 0.3117] | 163.8 |
| 8 | 27 | [C](../results/round5/R5_N8_s27_C.json) | no | not reached | 0.000 | 0/1,000 | 0.000 [0.0000, 0.0038] | 244.5 |
| 16 | 7 | [A](../results/round5/R5_N16_s7_A.json) | no | not reached | 0.000 | 0/1,000 | 0.000 [0.0000, 0.0038] | 154.3 |
| 16 | 7 | [B](../results/round5/R5_N16_s7_B.json) | no | not reached | 0.065 | 77/1,000 | 0.077 [0.0620, 0.0952] | 188.4 |
| 16 | 7 | [C](../results/round5/R5_N16_s7_C.json) | no | not reached | 0.065 | 73/1,000 | 0.073 [0.0585, 0.0908] | 321.2 |
| 16 | 17 | [A](../results/round5/R5_N16_s17_A.json) | no | not reached | 0.224 | 234/1,000 | 0.234 [0.2088, 0.2612] | 205.4 |
| 16 | 17 | [B](../results/round5/R5_N16_s17_B.json) | no | not reached | 0.072 | 81/1,000 | 0.081 [0.0657, 0.0996] | 190.4 |
| 16 | 17 | [C](../results/round5/R5_N16_s17_C.json) | no | not reached | 0.061 | 67/1,000 | 0.067 [0.0531, 0.0842] | 250.2 |
| 16 | 27 | [A](../results/round5/R5_N16_s27_A.json) | no | not reached | 0.143 | 177/1,000 | 0.177 [0.1546, 0.2019] | 232.8 |
| 16 | 27 | [B](../results/round5/R5_N16_s27_B.json) | no | not reached | 0.067 | 60/1,000 | 0.060 [0.0469, 0.0765] | 144.7 |
| 16 | 27 | [C](../results/round5/R5_N16_s27_C.json) | no | not reached | 0.000 | 0/1,000 | 0.000 [0.0000, 0.0038] | 251.7 |

## Execution, costs and deviations

- The [registration](ROUND5_JEPA_PREREG.md) was committed at `a7795be`. After independent review, `1e11b55` aligned the parameter-hash sort order, added frozen-pool exclusion coverage and checked optimizer defaults when accepting runs. All 17 local tests passed, including 200-step GPU weight parity with the unchanged round 4 trainer. The grid used the same code throughout.
- [The runner](../binding/round5.py) executed 324,000 updates serially in target, seed and arm order. Free disk fell below 3 GiB before jobs 19 and 20. Both stops occurred between runs. The runner resumed from the next pending job after capacity recovered. No finished job was rerun, no intermediate checkpoint was selected, and no protocol or scoring rule changed.
- Summed run wall time was 5,421.6 seconds (90.4 minutes), excluding disk pauses, pushes and sealed scoring. A used 1,504.3 seconds, B 1,487.4 and C 2,429.9. C took about 1.62 times as long as A for equal steps. The two extra view passes, stage lengths and shared machine load all affect time.
- The [run table](../results/round5/TABLE.md) links the smoke, pilot and grid records. The [machine-readable grid](../results/round5/grid.csv) identifies arms by the actual `config.round5_arm` setting. The trainer's legacy `factor` and `loss` defaults alone do not distinguish the arms. The table can be regenerated from the saved records with `python3.11 binding/make_table.py --round5` without scoring any checkpoint again.
