## Summary
Briefly describe the change, hypothesis, or ablation.

## Verification Checklist
- [ ] `python3 -m unittest discover -s . -v` passes
- [ ] `python3 run.py smoke` passes (or `colab/test_torch_prototype.py` for PyTorch changes)
- [ ] `autoresearch/prepare.py` is unmodified (`aad470b3c074917e5c7e7c700d686cfb130d2d7267358cb4007738d5e7245784`) for autoresearch runs
- [ ] Multi-seed results (`seeds 7, 17, 27`) and 95% Wilson CIs included for any accuracy/NLL claim, separating `12.5%` vs `25.0%` baselines
- [ ] No secrets, personal paths, `.sqlite` files, or large binary artifacts included
