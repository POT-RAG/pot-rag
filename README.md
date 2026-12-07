# POT-RAG: Patch-Level Optimal Transport for Retrieval-Augmented Long Video Generation

## 💡 TL;DR

POT-RAG progressively fuses patch-level information across recent generated frames
to construct historical retrieval queries. The video generator and retrieval
encoder remain frozen, without additional retriever training.

## 🔬 Method Overview

![POT-RAG framework](assets/framework.png)

The earliest frame in a recent window initializes a virtual frame. Later frames
are integrated through optimal transport and residual updates. The fused
representation is pooled and projected into a query for historical retrieval.

## 🏁 Getting Started

### 📦 Installation

Use Linux with an NVIDIA CUDA GPU and Python 3.10. The inference environment uses
PyTorch 2.8.0 with CUDA 12.8; dependency versions are recorded in `requirements.txt`.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.3.post2 --no-build-isolation
```

### 🚀 Inference

Download the pretrained assets following the
[LongLive-RAG README](https://github.com/qiz1907/LongLive-RAG#-getting-started).
Run its download commands from the POT-RAG root, placing the released backbones,
LoRA, retrieval autoencoder, and prompt files in `checkpoints/`, and the Wan assets
in `wan_models/Wan2.1-T2V-1.3B/`.

The configurations cover three backbones and three context methods:

| Backbone | Native | LongLive-RAG | POT-RAG |
| --- | --- | --- | --- |
| Causal-Forcing | [native](configs/causal_forcing_native.yaml) | [longlive_rag](configs/causal_forcing_longlive_rag.yaml) | [pot_rag](configs/causal_forcing_pot_rag.yaml) |
| Self-Forcing | [native](configs/self_forcing_native.yaml) | [longlive_rag](configs/self_forcing_longlive_rag.yaml) | [pot_rag](configs/self_forcing_pot_rag.yaml) |
| LongLive | [native](configs/longlive_native.yaml) | [longlive_rag](configs/longlive_longlive_rag.yaml) | [pot_rag](configs/longlive_pot_rag.yaml) |

```bash
# Check downloaded assets
python inference.py --backbone longlive --method pot_rag --check-only

# Quick start: one 30s video
GPU=0 bash inference.sh longlive pot_rag --seconds 30 --limit 1 --run-root outputs/smoke

# Native and LongLive-RAG baselines
GPU=0 bash inference.sh longlive native --seconds 30 --run-root outputs/main
GPU=0 bash inference.sh longlive longlive_rag --seconds 30 --run-root outputs/main

# Main experiments: three backbones and three methods
GPU=0 bash run_experiments.sh 30 all all
GPU=0 bash run_experiments.sh 60 all all
GPU=0 bash run_experiments.sh 120 all all
```

Runs use the 128 MovieGenBench prompts by default. Add `--prompt-file FILE` for
custom prompts or `--seed N` to select a seed. Repeat the same command to resume;
choose a new `--run-root` when changing the configuration, code, or `--limit`.

## 🗂️ Repository Layout

```text
POT-RAG/
├── ae/                       # Retrieval autoencoder
├── assets/                   # Framework figure
├── configs/                  # Three backbones × three context methods
├── pipeline/                 # Causal inference pipeline
├── utils/                    # Query construction, OT fusion, and model utilities
├── wan/                      # Wan backbone components
├── checkpoints/              # Downloaded backbones, AE, LoRA, and prompts
├── wan_models/               # Downloaded Wan assets
├── outputs/                  # Generated videos
├── inference.py              # Inference entry point
├── inference.sh              # Backbone/method launcher
├── run_experiments.sh        # Main experiment launcher
├── requirements.txt
├── README.md
├── LICENSE
└── NOTICE
```

`checkpoints/`, `wan_models/`, and `outputs/` are created locally and gitignored.

## 🙏 Acknowledgements

POT-RAG builds on [LongLive-RAG](https://github.com/qiz1907/LongLive-RAG) and its
underlying video-generation codebases.

## 📝 License

See [LICENSE](LICENSE), [NOTICE](NOTICE), and the retained per-file notices.
