# Colab training path

Open `steve_recurrent_diffusion.ipynb` in Google Colab (File -> Upload notebook)
or open its saved Google Drive copy. Select a free GPU if offered, then Run all.
It is self-contained and needs no repo authentication, API key or Drive mount.
The notebook does not purchase compute or request premium hardware.

- `torch_prototype.py` is a PyTorch architecture port of the original MLX model.
- `test_torch_prototype.py` checks gradients, parameter updates, recurrence,
  halting, multimodal tensor shapes, diffusion completion, checkpoint round trip,
  and prompt-disjoint data splits on CPU.
- The notebook embeds the current module and `data.py`, so it can run without
  cloning a private repository. If the module changes, regenerate the embedded
  source before distributing an updated notebook.
- Training stops after 1,000 updates or 60 seconds, whichever occurs first.
- The synthetic task is associative recall. Exact match and depth latency are
  recorded. No useful open-ended language, vision or audio capability is claimed.
- Depth 8 is inference extrapolation beyond the default training depth 4.
- `return_states=True` exposes actual recurrent states for future JGAR features;
  no sensitivity controller or JGAR result is implemented by this port.

## Local checks

From the project root:

```sh
PYTHONPATH="$PWD:$PWD/colab" python3 -m unittest discover -s colab -v
```

The port was checked on CPU using PyTorch 2.8.0. Two behavioral tests passed.
These checks do not establish numerical equivalence with MLX, checkpoint
conversion, or NVIDIA GPU correctness. Colab runtime validation is tracked
separately in `COLAB_STATUS.md`.

## Google AI Studio versus Colab

Google AI Studio is useful for exploring Gemini, planning experiments and
reviewing code. Colab hosts the Python runtime that trains this custom model.
No Gemini key is needed here, and AI Studio access alone does not establish a
Colab GPU allocation. Free GPU availability and runtime limits vary.

See [Colab FAQ](https://research.google.com/colaboratory/faq.html) and
[Google AI Studio](https://aistudio.google.com/welcome). Keep any future API keys
in runtime secrets, never notebook cells, outputs, or repository files.
