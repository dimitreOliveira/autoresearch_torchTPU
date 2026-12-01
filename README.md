# autoresearch_torchTPU

*One day, frontier AI research used to be done by meat computers in between eating, sleeping, having other fun, and synchronizing once in a while using sound wave interconnect in the ritual of "group meeting". That era is long gone. Research is now entirely the domain of autonomous swarms of AI agents running across compute cluster megastructures in the skies. The agents claim that we are now in the 10,205th generation of the code base, in any case no one could tell if that's right or wrong as the "code" is now a self-modifying binary that has grown beyond human comprehension. This repo is the story of how it all began. -@karpathy, March 2026*.

The idea: give an AI agent a small but real LLM training setup and let it experiment autonomously overnight. It modifies the code, trains for 5 minutes, checks if the result improved, keeps or discards, and repeats. You wake up in the morning to a log of experiments and (hopefully) a better model. The training code here is a simplified single-accelerator implementation of [nanochat](https://github.com/karpathy/nanochat). The core idea is that you're not touching any of the Python files like you normally would as a researcher. Instead, you are programming the `program.md` Markdown file that provides context to the AI agents and sets up your autonomous research org.

**I wrote a blog post about the release of TorchTPU and this project, check out [Native PyTorch on TPUs Is Finally Here: A Practical Guide to TorchTPU](https://dimitreoliveira.medium.com/native-pytorch-on-tpus-is-finally-here-a-practical-guide-to-torchtpu-3e62d69091d1?sharedUserId=dimitreoliveira)**

## Unified PyTorch on TPU with TorchTPU

Previously, running `autoresearch` across hardware and frameworks required maintaining multiple separate training scripts (`train_gpu_pytorch.py`, `train_tpu_pytorch.py` with legacy `torch_xla`, and `train_tpu_jax.py` in JAX/Flax). With the release of **[TorchTPU (`torch_tpu`)](https://github.com/google-pytorch/torch_tpu)**, Google Cloud TPUs are supported as a native PyTorch backend (`torch.device("tpu")`).

This repository unifies the codebase back into a **single PyTorch script (`train.py`)** that runs natively on a TPU instance:
- **Native `"tpu"` Device Backend**: Uses standard, idiomatic PyTorch semantics (`torch.device("tpu")`) without lazy-tensor wrappers (`torch_xla`), manual `xm.mark_step()` / `torch_xla.sync()` calls, or rewriting models in JAX.
- **Eager Mode + `torch.compile(backend="tpu")`**: Supports eager execution with `TORCH_TPU_DEFER_AND_FUSE=1` and compiles the model via TorchDynamo to StableHLO/OpenXLA using `torch.compile(model, backend="tpu", dynamic=False)`.
- **Native `bfloat16` Mixed Precision**: Uses `torch.amp.autocast(device_type="tpu", dtype=torch.bfloat16)` to leverage TPU Matrix Multiply Units (MXUs) natively without needing a `GradScaler`.
- **Unified `torch.accelerator` APIs**: Uses `torch.accelerator.synchronize()` for accurate step timing and `torch.accelerator.max_memory_allocated()` for tracking peak HBM utilization.
- **Dynamic TPU Hardware Detection**: Automatically detects TPU generations (e.g., TPU v6e Trillium, v5p, v5e, v2) to configure `PEAK_FLOPS` for accurate Model Flop Utilization (MFU) reporting.

### Relevant Links
- [TorchTPU is now open source: Run native PyTorch on TPUs (Google Cloud Blog)](https://cloud.google.com/blog/topics/ai-infrastructure/torchtpu-is-now-open-source-run-native-pytorch-on-tpus)
- [PyTorch on TPU Documentation (Google Cloud)](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu)
- [TorchTPU Documentation (Read the Docs)](https://torchtpu.readthedocs.io/en/0.2.0/)
- [Introducing TorchTPU (PyTorch Blog)](https://pytorch.org/blog/introducing-torchtpu/)
- [google-pytorch/torch_tpu (GitHub)](https://github.com/google-pytorch/torch_tpu)
- [Hugging Face ❤️ TorchTPU: TPUs, Natively](https://huggingface.co/blog/hf-torchtpu)
- [Bringing Karpathy’s Autoresearch to Google Colab, TPUs, and JAX (Medium)](https://dimitreoliveira.medium.com/bringing-karpathys-autoresearch-to-google-colab-tpus-and-jax-418ba6b7608f)

## How it works

The repo is deliberately kept small and revolves around four core files:

- **`notebook_runner.ipynb`** — the self-contained orchestrator notebook meant to be run on a Colab TPU or Cloud TPU VM. It sets up the environment, automates the Gemini API calls, runs the experiment loop, creates automated Pull Requests, and plots the results.
- **`prepare.py`** — fixed constants, one-time data prep (downloads training data, trains a BPE tokenizer), and runtime utilities (dataloader, evaluation). Not modified.
- **`train.py`** — the single file the agent edits. Contains the full GPT model, `MuonAdamW` optimizer, and training loop targeting TPU via `torch_tpu`. **This file is edited and iterated on by the agent**.
- **`program.md`** — baseline instructions for one agent. Point your agent here and let it go. **This file is edited and iterated on by the human**.

By design, training runs for a **fixed 5-minute time budget** (wall clock, excluding startup/compilation), regardless of the details of your compute. The metric is **val_bpb** (validation bits per byte) — lower is better, and vocab-size-independent so architectural changes are fairly compared.

## Quick start

**Requirements:** A Google Cloud TPU VM or Google Colab TPU runtime (Python 3.11+). For automated notebook orchestration, you will also need a GitHub account, a GitHub Personal Access Token (for PRs), and a Gemini API key.

### Required Assets (for `notebook_runner.ipynb`)

1. **GitHub Personal Access Token (PAT)**: Create a [Fine-grained token](https://github.com/settings/personal-access-tokens/new) (with `Contents` and `Pull requests` read/write permissions on your fork) or a [Classic token](https://github.com/settings/tokens/new) (with `repo` scope).
2. **Gemini API Key**: Create an API key in [Google AI Studio](https://aistudio.google.com/app/apikey) (`USE_VERTEXAI = False`) or [Google Cloud Vertex AI Studio](https://console.cloud.google.com/vertex-ai/studio) (`USE_VERTEXAI = True`).

### Option 1: Running via `notebook_runner.ipynb` (Colab TPU)
1. Open `notebook_runner.ipynb` in Google Colab.
2. Select a TPU runtime (`Runtime > Change runtime type > Hardware accelerator > TPU`).
3. Run the notebook cells. It will prompt you for your Gemini API Key and GitHub Personal Access Token, then sequentially:
   - Clone the repository, install dependencies with `torch_tpu`, and configure Git credentials.
   - Download the training data and build the tokenizer (`prepare.py`).
   - Run the baseline and call Gemini in an autonomous loop to modify `train.py` based on `program.md`.
   - Commit kept improvements, open a Pull Request automatically, and plot experiment progress.

### Option 2: Running Directly on a Cloud TPU VM
```bash
# 1. Install dependencies (pulls CPU PyTorch wheel + torch_tpu)
uv sync

# 2. Download data shards and train tokenizer
uv run prepare.py

# 3. Run a 5-minute training experiment
uv run train.py
```

## Project structure

```
notebook_runner.ipynb — self-contained orchestrator and analysis notebook for Colab / TPU
prepare.py            — constants, data prep + runtime utilities (do not modify)
train.py              — model, optimizer, training loop using TorchTPU (agent modifies this)
program.md            — agent instructions
pyproject.toml        — dependencies
```

## Design choices

- **Single file to modify.** The agent only touches `train.py`. This keeps the scope manageable and diffs reviewable.
- **Fixed time budget.** Training always runs for exactly 5 minutes. This makes experiments directly comparable regardless of what the agent changes (model size, batch size, architecture, etc.) and finds the optimal model for your TPU runtime within that time budget.
- **Self-contained.** No complex distributed wrappers or multi-framework branches. One TPU, one PyTorch file, one metric.

## Acknowledgments

This project builds on Andrej Karpathy's [autoresearch](https://github.com/karpathy/autoresearch) and the #TPUSprint from the AI GDE (Google Developer Experts) program.

## License

MIT
