# Research direction: Jacobian-Guided Adaptive Recurrence (JGAR)

Status: proposed experiment, not an established result or guaranteed novel
contribution. Added at Steve's request on November 30, 2026. No JGAR accuracy
or speedup result has been measured in the current hill-climb session.

## Question and hypothesis

Can a local sensitivity signal help predict when another recurrent pass will
improve the answer? Extend the looped Transformer with a controller that decides
whether another pass is likely to improve its prediction. A cheap estimate of
how hidden state responds to perturbations might help allocate computation to
hard inputs and stop earlier on easy ones. Sensitivity alone does not prove
useful progress: contraction can stabilize a wrong answer, and large changes
can be helpful or harmful.

## First experiment, small enough for MLX on the Mac

1. Preserve the current fixed-loop checkpoint and its task evaluation as a baseline.
2. Compare fixed depths 1, 2, 4, and 8 with a simple stopping rule based on
   consecutive output-distribution changes. Use the same backbone weights;
   separately distinguish inference beyond trained depth from models trained
   with variable depths. Do not assume an 8-loop pass is a correct oracle.
3. Add the inexpensive JGAR feature stage: relative hidden-state update norm,
   cosine alignment of consecutive updates, output-distribution change and
   entropy. These are trajectory features, not themselves Jacobian estimates.
4. If these features predict useful progress, add a directional Jacobian
   estimate on a smaller subset. Include its extra recurrent passes in compute
   and latency accounting. Never build a full hidden-state Jacobian.
5. Use small tasks with exact answers: associative recall already present,
   copying, parity and then small grid puzzles. Implement train/validation/test
   splits for every task, including held-out lengths/difficulties. First ensure
   the fixed-depth model learns the task meaningfully before interpreting a
   controller's tradeoff.
6. Plot accuracy versus actual recurrent evaluations and measured latency.
   Compare JGAR to fixed depths, simple stopping, and the existing quality head.

## Features and sensitivity estimate

Let h_(t+1) = F_theta(h_t, x), with deterministic input x held fixed, and
u_t = h_(t+1) - h_t. On non-padding, relevant token states, compute:

- Relative update: ||u_t|| / (||h_t|| + delta).
- Consecutive alignment: <u_t,u_(t-1)> / (||u_t|| ||u_(t-1)|| + delta).
- Output movement: Jensen-Shannon divergence between consecutive predictions
  (or a fixed L1 probability difference); report argmax stability separately.
- Optional directional sensitivity: choose v = u_t / (||u_t|| + delta) and
  estimate J_F(h_t) v by [F(h_t + epsilon*v, x) - F(h_t, x)] / epsilon.
  Cache F(h_t,x); a forward finite difference adds one recurrent evaluation.
  A central difference adds two. Check several epsilon scales in float32 on
  validation data. An autodiff JVP is another implementation, not automatically
  cheaper on the target hardware.

Keep relative state normalization and pooling fixed across controls. At small
update norms, use a documented fallback direction. Verify that perturbations
are applied to the actual recurrent state rather than an unrelated output
embedding. Disable stochastic behavior during probes. Record all probe costs.

## Controller training and selection

Train a small logistic regressor or MLP on a separate controller-training split.
For each depth, record whether the next pass reduces correct-answer NLL or
changes an incorrect answer into a correct one. Labels use ground truth only
while training/evaluating the controller; runtime features cannot access answers
or downstream oracle states. An oracle stopping policy is diagnostic only.

Select thresholds on validation data with a declared compute penalty or an
accuracy-loss tolerance. Freeze thresholds before evaluating the test set.
Compare: output-change-only; norm/alignment-only; output + trajectory features;
then output + trajectory + directional Jacobian estimate. Equalize capacity,
training data and tuning budgets, and count feature overhead. Use multiple
training seeds and confidence intervals; include failures and controller
miscalibration. Avoid choosing a winner repeatedly on the test set.

## Related work and positioning

- [TaH2: Improving Test-Time Scaling with Adaptive Looped Transformers](https://arxiv.org/abs/2609.35748)
  (Yichen You and colleagues): jointly post-trains a looped backbone and an
  iteration decider with lookahead supervision to allocate extra loops.
- [TAPS: Scheduling Recursive Reasoning in Looped Transformers](https://arxiv.org/abs/2609.36653)
  (Boyuan Wang and colleagues): studies terminal-loss sensitivity to update
  scale, decomposes persistent progress and fluctuations, and adapts step size.

JGAR's proposed distinction is estimated local hidden-state sensitivity used for
continue/stop decisions. TAPS already studies sensitivity, so the distinction
must be tested and located in a fuller literature review. Do not claim that
Jacobian methods, trajectory alignment, adaptive depth, or this combination are
novel without further investigation. The current plan is an independent small
experiment, not a reproduction of TaH2, TAPS or Ouro-scale pretraining.

## Mac and Colab paths

Keep MLX as the local Apple Silicon backend. `colab/` supplies a PyTorch
architecture port for hosted NVIDIA/CPU training; framework initialization,
weights, kernels and timings differ. Do not combine backend results as if
weights or seeds were numerically equivalent. Google AI Studio can help plan or
review experiments through Gemini; it is separate from a Colab training runtime.
No Gemini API key is needed to train this small model in the provided notebook.
