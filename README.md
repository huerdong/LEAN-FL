# LEAN: Library-Based Adaptation for Asynchronous, Federated Fine-Tuning

Code release for:

> Erdong Hu, Zhimin Ding, Yuxin Tang, Chris Jermaine.
> **LEAN: Library-Based Adaptation for Asynchronous, Federated Fine-Tuning.**
> NeurIPS 2026.

LEAN is a method for federated LoRA fine-tuning that replaces averaging-based
reconciliation (FedAvg, FedProx, FLoRA, ...) with a **library of rank-1 basis
pairs**. Participants check out a random subset of basis pairs from a
server-maintained library, fine-tune them locally as a LoRA adapter, and check
them back in — no aggregation step is ever performed, so the method runs fully
asynchronously and only ever communicates low-rank parameters. See the paper
for the full motivation, the convergence analysis, and the experiments; this
README documents how the code in this repository maps onto the paper and how
to run it.

## 1. The algorithm, in code

The paper's Algorithm 1 (`checkOut`, `checkIn`, `enterFederation`,
`getWeightMatrix`) is implemented as follows:

| Algorithm 1 concept | Code |
|---|---|
| Basis pair `(b^(i), a^(i))` | `ParamPair` in [`lora_param_library.py`](lora_param_library.py) |
| Server library `B, A`, checkout status `c` | `LoraParameterLibrary` in [`lora_param_library.py`](lora_param_library.py) |
| `checkOut()` | `LoraParameterLibrary.checkout()` |
| `checkIn(P, B)` | `LoraParameterLibrary.checkin()` |
| `enterFederation(D, r, λ)` (local LoRA fine-tuning + proximal term) | `TaskSchedulerPlanner` in [`models/task_scheduler_planner.py`](models/task_scheduler_planner.py) |
| `getWeightMatrix()` | `LoraParameterLibrary.get_params()` / `get_rank_subset()` |
| Per-layer LoRA plumbing on top of the basis pairs (image / ViT) | [`models/lean_lora_layers.py`](models/lean_lora_layers.py) (`LEANLinear`) |
| Per-layer LoRA plumbing (text / Qwen, via PEFT) | [`custom_peft/tuners/ist/`](custom_peft/tuners/ist/) |
| Server orchestration, GPU scheduling, checkout/checkin loop | [`fl_alg.py`](fl_alg.py) |

**A note on naming.** Earlier versions of this codebase used an `ist_` prefix
throughout (`ist_lora_planner.py`, `ISTLinear`, `ISTParamLibrary`, ...),
inherited from the authors' earlier work on Independent Subnetwork Training
(IST, [Yuan et al., VLDB 2022]) that this project grew out of. Everything
that's actually LEAN — the files and classes above — has been renamed from
`ist_`/`IST...` to `lean_`/`LEAN...` in this release to match the paper.
What's still named `IST` in this repo genuinely *is* that other, prior-work
thing, not LEAN under an old name, and renaming it would misrepresent it:
- `IST` and `ISTLibrary` in `fl_alg.py` — never-instantiated legacy classes
  that implement the actual IST decomposition approach (and a related
  precursor idea, Section 5.1), both distinct from LEAN's basis-pair library
  (Section 5.2); see their in-code comments and Appendix A.1 of the paper.
- `ist/partition.py`, `ist/ist_utils.py` — generic tensor-partitioning
  helpers inherited from the IST codebase; still used internally by the
  live LEAN library, but not LEAN-specific themselves.
- `custom_peft/tuners/ist/` — part of the vendored PEFT fork, untouched.

## 2. Repository layout

### Core LEAN pipeline (used to produce the paper's results)

| File | Role |
|---|---|
| `lean_lora_planner.py` | Main entry point for LEAN on the image tasks (Flowers / Birds / CIFAR100), both synchronous and asynchronous (controlled by `settings.py`). |
| `lean_lora_planner_llm.py` | Main entry point for LEAN on the text task (Qwen3 / ChemRxnPred), uses `settings_llm.py`. |
| `lean_lora_planner_simaware.py` | Alternative checkout sampling: similarity-aware routing (Appendix C.2). |
| `lean_lora_planner_stalenessaware.py` | Alternative checkout sampling: staleness-aware routing (Appendix C.2). |
| `lora_param_library.py` | The basis-pair library itself — `ParamPair`, `LoraParameterLibrary` (`checkout`/`checkin`/`get_params`). |
| `models/task_scheduler_planner.py` | Local training loop (`enterFederation`), proximal term, async GPU scheduling, checkout/checkin orchestration for LEAN. |
| `models/lean_lora_layers.py` | `LEANLinear`, the LoRA layer used with the basis-pair library for the ViT experiments. |
| `fl_alg.py` | `LEANParamLibrary`, the live wrapper around `LoraParameterLibrary` that every LEAN entry point above constructs. Also holds `IST`/`ISTLibrary`/`FedAvg` — legacy, never-instantiated classes from the prior-work lineage (see the naming note above). |

### Baselines (Section 6 / Appendix C)

| File | Role |
|---|---|
| `sync_baseline_lora_planner.py` | Synchronous FedAvg / FedProx / FLoRA baseline (image), config in `sync_settings.py`. |
| `async_baseline_lora_planner.py` | Asynchronous FedAvg / FedProx / FLoRA / FLoRAProx baseline (image), config in `async_settings.py`. Also contains the **TrimmedMean** and **FlexLoRA** aggregation variants and the **LoRA-A2** baseline (added during the rebuttal period; see `lora_a2` / `trimmean` in `data_utils/utils.py` and `models/task_scheduler_planner_baseline_async.py`). |
| `async_baseline_lora_planner_slora.py` | SLoRA baseline (Appendix C.1), async, image. |
| `async_baseline_planner_llm.py` | Asynchronous baseline (FLoRA/FedAvg/FedProx) for the text/Qwen task, config in `async_settings_llm.py`. |
| `lora_param_library_baseline.py` | Averaging-based reconciliation (FedAvg/FedProx/FLoRA) for the synchronous baselines. |
| `lora_param_library_baseline_async.py` | Same, for the asynchronous baselines, plus TrimmedMean / FlexLoRA. |
| `models/task_scheduler_planner_baseline.py`, `models/task_scheduler_planner_baseline_async.py`, `models/task_scheduler_planner_baseline_async_llm.py` | Local training loops for the respective baselines. |
| `models/slora.py` | SLoRA's sparse warm-up / SVD-based adapter initialization. |

### Models

| File | Role |
|---|---|
| `models/model.py`, `models/transformer.py`, `models/configs.py`, `models/utils.py` | ViT-H/14 implementation (adapted from [lukemelas/PyTorch-Pretrained-ViT](https://github.com/lukemelas/PyTorch-Pretrained-ViT)) and HuggingFace weight loading/remapping. |
| `models/remap_state_dict.py` | Maps downloaded `google/vit-huge-patch14-224-in21k` weights onto this ViT implementation. |

### Data utilities

| File | Role |
|---|---|
| `data_utils/dirichlet_sampler.py` | Dirichlet-based non-IID partitioning of image datasets across participants (Section 6, "Data/statistical heterogeneity"). |
| `data_utils/client_process.py` | Pareto-distributed asynchronous arrival/departure simulation (Section 6, "Simulating asynchrony"). |
| `data_utils/sync_client_process.py` | Synchronous-setting participant bookkeeping. |
| `data_utils/utils.py` | Shared helpers: dataset transforms, `evaluate()`, communication-size accounting, `lora_a2` (LoRA-A2 baseline), `trimmean`-adjacent helpers, logging. |
| `ist/partition.py`, `ist/ist_utils.py` | Tensor-partitioning primitives inherited from the IST lineage (see §1); used internally by `lora_param_library*.py`. |

### Text / Qwen / ChemRxnPred pipeline

| File | Role |
|---|---|
| `qwen_chem_utils.py` | SMILES/ChemRxnPred data loading, prompt construction, and model loading (`Qwen/Qwen3-0.6B`), shared by both `lean_lora_planner_llm.py` (LEAN) and `async_baseline_planner_llm.py` (FLoRA baseline) (Appendix F.3). |
| `custom_peft/` | Vendored, modified fork of HuggingFace PEFT — see [`custom_peft/README_VENDORED.md`](custom_peft/README_VENDORED.md). Adds the `ist` tuner used by the LEAN text pipeline. |

There is no federated "Central" baseline script for the chemistry task in this
repository: the non-federated Qwen fine-tuning/evaluation scripts that existed
in the source codebase were development-only (and, as it happens, hardcoded to
an older `Qwen/Qwen2.5-1.5B` rather than the paper's `Qwen3-0.6B`) and were
never used to produce a reported result — they have been removed (see §2.1
below). The paper's Figure 4 (right) reports only LEAN vs. FLoRA for
ChemRxnPred, with no Central curve.

### Configuration

Each entry point imports its hyperparameters from a corresponding settings
module rather than taking them all as CLI flags:

| Settings module | Used by |
|---|---|
| `settings.py` | LEAN, image tasks |
| `settings_llm.py` | LEAN, text/Qwen task |
| `sync_settings.py` | Synchronous baselines, image |
| `async_settings.py` | Asynchronous baselines, image |
| `async_settings_llm.py` | Asynchronous baseline, text/Qwen |

Key knobs (mirroring the paper's terminology):

- `DATASET`: `"vggflowers"` / `"birds"` / `"cifar100"`.
- `DIRIC`: the Dirichlet concentration parameter ρ (Section 6: `ρ=1` light
  heterogeneity, `ρ=0.01` heavy heterogeneity).
- `FL_POP`: number of participants `N`.
- `RANK`: local LoRA rank `r`.
- `PLAN_TYPE`: `"sync"` or `"async<α>"`, where `α` is the Pareto shape
  parameter controlling asynchrony (Section 6: `α=1.16` light, `α=0.9` heavy).
- `USE_PROX` / `PROX`: whether to use the proximal term and its weight `λ`.
- `MINPOOL` (derived from `RANK * FL_POP`): the initial library size `L`.

### 2.1 What was intentionally removed

**Dev-only / legacy files**, none of which were used to produce any result in
the paper, and none of which are imported by any of the files above, were
removed from this release (checked: no remaining file imports any of these,
and the two files that became orphaned as a result — `models/task_scheduler.py`
and `data_utils/peft_dataset_categories.py` — were removed too):

- `test_qwen_chem.py`, `ft_qwem_chem_clean.py` — non-federated ("Central") Qwen
  chemistry fine-tuning/evaluation dev scripts. Hardcoded to `Qwen/Qwen2.5-1.5B`
  rather than the paper's `Qwen3-0.6B`, and never wired into any reported
  number (see §2 above).
- `test_qwen.py` — non-federated dev/eval script for the abandoned MMLU task
  (unrelated to chemistry).
- `vitran_lora.py` — standalone, non-federated ViT+LoRA dev script with no
  federation code.
- `ist_lora_peft.py`, `ist_lora_peft_chem.py`, `data_utils/peft_dataset_categories.py`
  — an exploratory PEFT/`custom_peft`-based pipeline targeting Qwen2.5-1.5B on
  MMLU, predating the Qwen3-0.6B/ChemRxnPred pipeline actually used in the
  paper (`ist_lora_peft.py` also had a pre-existing syntax error — dead code
  that never ran).
- `agg_lora_fl.py`, `ist_lora_fl.py`, `ist_lora_library.py`, `ist_lora_server.py`
  — earlier, synchronous-only versions of the LEAN pipeline (they used the
  simpler `models/task_scheduler.py` rather than `task_scheduler_planner.py`).
- `models/task_scheduler.py` — the scheduler used only by the four files
  directly above; orphaned once they were removed.

This codebase also contained an **experimental differential-privacy
integration** (gradient clipping + Laplace/Gaussian noise via `opacus`, gated
behind `DP = True/False` flags in
`models/task_scheduler_planner*.py` and `models/lean_lora_layers.py`). It is
**not functional** and is not described in the paper, so it has been removed
from this release rather than carried over. Everything else — including the
TrimmedMean/FlexLoRA aggregation and LoRA-A2 baseline added during the
rebuttal period, and the basis-drift ("forgetting") cosine-similarity logging
in `lora_param_library.py` — has been kept.

## 3. Setup

```bash
pip install -r requirements.txt
```

This code depends on both the real, PyPI-installed `peft` package and the
vendored, modified `custom_peft/` (see
[`custom_peft/README_VENDORED.md`](custom_peft/README_VENDORED.md)) — they
serve different purposes and both are required for the text/Qwen pipeline.

**Datasets** (Appendix F.3, no explicit license, non-commercial research use):
- Oxford 102 Flowers: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/
- CUB-200-2011 Birds: https://www.vision.caltech.edu/datasets/cub_200_2011/
- CIFAR-100: via `torchvision.datasets.CIFAR100`
- ChemRxnPred (USPTO-50k, from ChemLLMBench): https://github.com/ChemFoundationModels/ChemLLMBench

**Pretrained models** (Appendix F.2):
- ViT-H/14: https://huggingface.co/google/vit-huge-patch14-224-in21k
  (use `models/remap_state_dict.py` to adapt the weights to this repo's ViT
  implementation)
- Qwen3-0.6B: https://huggingface.co/Qwen/Qwen3-0.6B

**Local paths.** This is research code that was developed against a specific
cluster filesystem layout, and most of the data/log/plan file paths are still
hardcoded to `/ws/fs_mount/...` throughout the settings modules and scripts.
You will need to either replicate that mount point or edit those paths before
running anything. (One hard dependency on an author-local file,
`/ws/fs_mount/machine_ref_decode.py` in the settings modules, has been made
optional so that importing `settings.py` etc. no longer crashes when that file
is absent — everything else is unchanged.)

## 4. Running experiments

Each entry point is a standalone script driven by its settings module, e.g.:

```bash
# Edit settings.py (DATASET, DIRIC, FL_POP, PLAN_TYPE, RANK, ...), then:
python lean_lora_planner.py --gpu 0

# Asynchronous FedAvg/FedProx/FLoRA/FLoRAProx baseline (edit async_settings.py first):
python async_baseline_lora_planner.py --gpu 0

# LEAN on the text/ChemRxnPred task (edit settings_llm.py first):
python lean_lora_planner_llm.py --gpu 0
```

Experiment tracking is done via Weights & Biases (`wandb`); set `WANDB_API_KEY`
or run `wandb login` first, or switch to `wandb.init(mode="disabled")` if you
don't want to use it.

## 5. License

The authors' own code is released under the MIT License (see `LICENSE`).
`custom_peft/` is a vendored fork of HuggingFace PEFT and remains under the
Apache License, Version 2.0 — see
[`custom_peft/README_VENDORED.md`](custom_peft/README_VENDORED.md).

## 6. Citation

```bibtex
@inproceedings{hu2026lean,
  title     = {{LEAN}: Library-Based Adaptation for Asynchronous, Federated Fine-Tuning},
  author    = {Hu, Erdong and Ding, Zhimin and Tang, Yuxin and Jermaine, Chris},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
