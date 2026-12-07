# `custom_peft` — vendored, modified fork of HuggingFace PEFT

This directory is a vendored copy of [HuggingFace PEFT](https://github.com/huggingface/peft),
distributed under the **Apache License, Version 2.0** (see individual file headers; the
top-level `LICENSE` of this repository, which is MIT, applies to the rest of the
codebase, not to this directory).

It is vendored rather than installed from PyPI because it has been modified to add an
`ist` tuner (`tuners/ist/`), which implements the per-layer LoRA basis-pair
plumbing used by the text/Qwen experiments in the paper (the counterpart of
`models/ist_lora_layers.py` used for the ViT experiments). Everything else in this
directory is close to upstream `peft` and is kept only so the modified tuner has a
consistent package to live in.

The rest of the codebase separately depends on the real, PyPI-installed `peft`
package for standard (non-LEAN) functionality — see `requirements.txt`. Both
coexist: `peft` for stock LoRA/PEFT usage, `custom_peft` for the LEAN-specific
`ist` tuner.
