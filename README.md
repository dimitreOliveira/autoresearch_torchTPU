# autoresearch_torchTPU

![teaser](progress.png)

*One day, frontier AI research used to be done by meat computers in between eating, sleeping, having other fun, and synchronizing once in a while using sound wave interconnect in the ritual of "group meeting". That era is long gone. Research is now entirely the domain of autonomous swarms of AI agents running across compute cluster megastructures in the skies. The agents claim that we are now in the 10,205th generation of the code base, in any case no one could tell if that's right or wrong as the "code" is now a self-modifying binary that has grown beyond human comprehension. This repo is the story of how it all began. -@karpathy, March 2026*.

The idea: give an AI agent a small but real LLM training setup and let it experiment autonomously overnight. It modifies the code, trains for 5 minutes, checks if the result improved, keeps or discards, and repeats. You wake up in the morning to a log of experiments and (hopefully) a better model. The training code here is a simplified single-accelerator implementation of [nanochat](https://github.com/karpathy/nanochat). The core idea is that you're not touching any of the Python files like you normally would as a researcher. Instead, you are programming the `program.md` Markdown file that provides context to the AI agents and sets up your autonomous research org.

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

The repo is deliberately kept small and revolves around these core files:

- **`notebook_runner.ipynb`** — the central orchestrator notebook meant to be run on a Colab TPU or Cloud TPU VM. It automates the LLM API calls, handles the experiment execution loop, and manages creating automated Pull Requests.
- **`prepare_notebook.py`** — a utility script used by the notebook to prepare the environment (installs dependencies with `torch_tpu` via `uv` and configures Git credentials).
- **`prepare.py`** — fixed constants, one-time data prep (downloads training data, trains a BPE tokenizer), and runtime utilities (dataloader, evaluation). Not modified.
- **`train.py`** — the single file the agent edits. Contains the full GPT model, `MuonAdamW` optimizer, and training loop targeting TPU via `torch_tpu`. **This file is edited and iterated on by the agent**.
- **`program.md`** — baseline instructions for one agent. Point your agent here and let it go. **This file is edited and iterated on by the human**.

By design, training runs for a **fixed 5-minute time budget** (wall clock, excluding startup/compilation), regardless of the details of your compute. The metric is **val_bpb** (validation bits per byte) — lower is better, and vocab-size-independent so architectural changes are fairly compared.

## Quick start

**Requirements:** A Google Cloud TPU VM or Google Colab TPU runtime (Python 3.11+). For automated notebook orchestration, you will also need a GitHub account, a GitHub Personal Access Token (for PRs), and a Gemini API key.

### Required Assets (for `notebook_runner.ipynb`)

Before running the autonomous notebook workflow, make sure you have the following tokens ready:

1. **GitHub Personal Access Token (PAT)** (used to push experiment branches and open Pull Requests):
   - Go to your GitHub [**Personal Access Tokens (Fine-grained)**](https://github.com/settings/personal-access-tokens/new) (or [**Tokens (classic)**](https://github.com/settings/tokens/new)) settings.
   - **If using a Fine-grained token**:
     - Select the target repository (your fork/clone of `autoresearch_torchTPU`) under **Repository access**.
     - Under **Repository permissions**, grant **Contents** (`Read and write`) and **Pull requests** (`Read and write`).
   - **If using a Classic token**:
     - Select the **`repo`** scope (Full control of private/public repositories).
   - Click **Generate token** and copy your token (starts with `ghp_` or `github_pat_`).

2. **Gemini API Key** (supports both **Google AI Studio** and **Vertex AI**):
   - **Option A — Google AI Studio**:
     1. Go to [Google AI Studio — API Keys](https://aistudio.google.com/app/apikey).
     2. Click **Create API key**, select or create a project, and copy the generated key.
     3. In `notebook_runner.ipynb`, keep `USE_VERTEXAI = False`.
   - **Option B — Google Cloud Vertex AI**:
     1. Go to [Vertex AI Studio](https://console.cloud.google.com/vertex-ai/studio) (or [Vertex AI Express Mode](https://cloud.google.com/vertex-ai/generative-ai/docs/start/express-mode/overview) / **APIs & Services > Credentials** in the Google Cloud Console).
     2. In Vertex AI Studio, click **Get API key** (or go to **APIs & Services > Credentials > Create credentials > API key** in a project with the **Vertex AI API** enabled) and copy your key.
     3. In `notebook_runner.ipynb`, set `USE_VERTEXAI = True`.

### Option 1: Running via `notebook_runner.ipynb` (Colab TPU)
1. Open `notebook_runner.ipynb` in Google Colab.
2. Select a TPU runtime (`Runtime > Change runtime type > Hardware accelerator > TPU`).
3. Run the notebook cells. It will prompt you for your Gemini API Key and GitHub Personal Access Token, then sequentially:
   - Clone the repository and install dependencies with `torch_tpu` (`prepare_notebook.py`).
   - Download the training data and build the tokenizer (`prepare.py`).
   - Run the baseline and call Gemini in an autonomous loop to modify `train.py` based on `program.md`.
   - Commit kept improvements and open a Pull Request automatically.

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
notebook_runner.ipynb — central orchestrator for Colab / TPU notebooks
prepare_notebook.py   — sets up the TorchTPU environment and Git PR workflow
prepare.py            — constants, data prep + runtime utilities (do not modify)
train.py              — model, optimizer, training loop using TorchTPU (agent modifies this)
program.md            — agent instructions
analysis.ipynb        — experiment results analysis and plotting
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
