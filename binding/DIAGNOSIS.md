# Diagnosis of the 25% plateau (written before any tuning)

All numbers are on the **val** split (N=1,000, seed 52002) of the frozen
autoresearch harness. The sealed test was not touched for this diagnosis.
Scripts: [`diagnose.py`](diagnose.py) and [`sanity_check.py`](sanity_check.py). Raw output is in [`diag/`](diag/).

## 0. Correction to the task description

The task is **4-pair** associative recall. It is not 8-pair. Each prompt holds 4 `key=value` pairs. The keys are drawn
without replacement from 8 letters `a..h` and the values without replacement from 8 digits `1..8`. A query
key follows the pairs, e.g. `c=6 e=3 a=1 h=2; a=?` -> `1`. "8-way" refers to the 8-symbol value
alphabet. That gives these baselines:

* 12.5% = uniform guess over the 8 digits;
* **25% = uniform guess over the 4 values that appear in the prompt**. This is the bar to beat, and it is the
  right one (see §2).

## 1. The plateau is "copy a value from the prompt, ignore the query"

Checkpoints probed: `baseline_seed7` (retained baseline, 1,847 steps), `trial_01_candidate_seed7`
(Trial 1 optimizer bundle, 3,229 steps) and the older `recurrent_l4_6k_20k` (6k steps, 20k pool).

| Probe (val) | baseline_seed7 | trial_01_seed7 | recurrent_l4_6k_20k | What binding would look like |
| --- | ---: | ---: | ---: | --- |
| EM (official 2-step decode) | 0.236 | 0.266 | 0.263 | ≫ 0.25 |
| predicted value is in the prompt | 0.999 | 1.000 | 0.974 | 1.0 |
| **prediction unchanged when the query key is swapped to each of the 4 prompt keys** | **0.990** | **0.915** | **0.970** | ≈ 0 |
| EM averaged over all 4 possible queries per prompt | 0.251 | 0.253 | 0.245 | ≫ 0.25 |
| mean p(true value) | 0.204 | 0.249 | 0.212 | → 1 |
| mean p(any in-prompt value) | 0.839 | 0.990 | 0.843 | → 1 |
| p(true) / p(in-prompt) | **0.244** | **0.251** | **0.252** | → 1 (0.25 = no binding) |
| P(predicted pair index = queried pair index) | 0.236 | 0.266 | 0.263 | → 1 |
| EOS NLL (val) | 1e-4 | 5e-5 | 2e-5 | ~0 |

* **The prediction is independent of the query.** For 91.5–99% of prompts, all 4 possible query keys produce the
  *same* predicted digit. The model splits its in-prompt probability mass almost exactly evenly: p(true)/p(in-prompt) is
  0.244–0.252 against 0.25 for an even split.
* **There is no meaningful position heuristic.** Accuracy by queried pair index is 0.21–0.29 for the baseline (n≈250 each,
  ±0.055 CI), and the predicted value's pair index is roughly uniform (225/252/243/279). There is a weak last-pair lean in
  the baseline (0.295 on pair 3, 279 predictions there). It is not a first/last shortcut. The
  model picks an essentially arbitrary in-prompt digit, determined by the facts and not by the query.
* **The 1–3 point excursions above 25% (e.g. 0.266 for Trial 1) are noise.** The query-averaged EM of the same
  checkpoint is 0.253, and the val split itself is not perfectly balanced: "always answer the value in pair 2" scores
  0.264 on val.
* **Attention.** The value-MASK position's attention was recomputed for every block application (prelude, core×4, coda×4,
  4 heads each). The largest "true value minus mean other value" attention gap is **≤ 0.023** in every checkpoint, and
  the largest "true key minus other keys" gap is ≤ 0.026. No head selectively reads the queried pair, so there is no
  induction or binding circuit.
* **Answer-token loss vs all tokens.** The training loss is *already* answer-only: it covers just the masked answer
  positions (value and/or EOS), and never the prompt. EOS is trivially solved (NLL ≈ 1e-4), so its share of the loss is
  ~0 after a few hundred steps and nearly all the gradient is on the value token. The value NLL sits at or above ln 4 = 1.386
  (baseline 1.72, Trial 1 1.40). Trial 1's NLL gain was purely concentrating mass on the 4 in-prompt digits (0.84 → 0.99);
  it bought no binding. That is why NLL improved and EM didn't.

## 2. Task, baselines and pipeline sanity checks (`diag/sanity_check.json`)

* All 100k train and 1k val prompts are well-formed, and every prompt is **exactly 20 bytes**. The query key is always at
  byte 17 and the value MASK at position 21, so absolute positions are fixed. Keys and values are distinct within
  a prompt, and the answer is always the queried key's value.
* Queried pair index and answer digit are uniform in train (each pair index 24.9–25.1%).
* Every query-independent strategy scores ≈25%: always-pair-i (train 24.9–25.1%), max/min digit, and a random
  in-prompt digit. Because the answer's position is uniform and independent of the facts, **no strategy
  that ignores the query can beat 25% in expectation**. So 25% is the correct bar, and beating it means
  the model uses the query.
* `make_batch` targets are aligned (0/4,000 misaligned). No supervised position is visible in the input
  (0 label leaks). The value token is supervised in 79% of rows and EOS in 78%. The noise schedule hides at
  least one answer token per row.
* Splits are disjoint (0 overlap among train/val/sealed/archival, per `prepare.py` asserts). The 2-step decoder
  used in the new scripts reproduces `prepare.generate_answer` exactly (300/300 agreement on 2 checkpoints).

**No bug makes binding unlearnable.** The information is present and the attention mask is correct (bidirectional,
PAD keys masked). The supervision targets the right token, and a 3-block (+3 recurrent passes) transformer with
learned absolute positions can in principle implement the 2-hop "find query key → read the value next to the
matching key" circuit.

## 3. Hypothesis going into the experiments

The models sit in the well-known associative-recall **loss plateau**. They have learned the easy
query-independent features (EOS; "answer is a digit from the prompt"; value NLL → ln 4) but not the
binding / induction circuit, and the training run ends long before such a circuit typically forms. The retained
baseline trains only 1.4k–1.8k steps × 32 = ~55k examples (a 60 s wall-clock budget). The old 6k-step runs were
also short and used a constant LR. Levers that should matter, in rough order of expected effect:

1. **training length** (escape the plateau at all);
2. **curriculum on number of pairs** (1-2 pairs make the query→value dependence much easier to discover, and
   variable-length prompts stop a purely positional solution);
3. **lr / warmup / schedule / weight decay** (plateau-escape speed, grokking-style generalisation);
4. **fresh data per step** (the 100k pool is ~3% of the 11.3M possible prompts, so memorisation is unlikely to be
   the bottleneck. This is a check, not an expected win);
5. **value-only loss** (removes the EOS share of the loss. Expected small effect, see §1);
6. **recurrent depth** (more loops = more sequential compute for the 2-hop lookup).
