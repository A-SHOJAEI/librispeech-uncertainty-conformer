# Uncertainty-Aware Conformer-CTC for Robust ASR on LibriSpeech

Uncertainty-aware Conformer ASR with multiple architectures on LibriSpeech.

This repository investigates whether uncertainty-aware curriculum weighting improves Conformer-CTC robustness on LibriSpeech `test-other` without extra labeled data.

## Architectures

Three model families are implemented in `src/librispeech_uncertainty_conformer/models.py`:

- **DeepSpeech2 Baseline** (`baseline_deepspeech2`): 2-layer strided CNN + 5-layer BiLSTM + CTC head.
- **Conformer + Uncertainty Curriculum** (`conformer_uncertainty`): torchaudio Conformer encoder + CTC head with uncertainty-aware curriculum weighting via per-utterance token-entropy EMA.
- **Conformer Uniform** (`ablation_uniform_weighting`): Same Conformer architecture without uncertainty weighting (ablation).
- **Transformer CTC** (`ablation_transformer_encoder`): Parameter-matched Transformer encoder blocks + CTC head (ablation).

### Uncertainty Curriculum

Training uses CTC loss with `reduction="none"` and optional SpecAugment. The uncertainty curriculum computes normalized token-entropy EMA per utterance and derives per-sample weights:

```
progress = min(1, (epoch + 1) / warmup_epochs)
weight = clamp(1 - (1 - progress) * difficulty, 0.1, 1.0)
```

## Getting Started

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (recommended for full training)
- ~60 GB disk space for LibriSpeech data

### Setup

```bash
# Clone the repository
git clone https://github.com/A-SHOJAEI/librispeech-uncertainty-conformer.git
cd librispeech-uncertainty-conformer

# Create environment and install dependencies
make setup
```

### Download Data and Train

The pipeline automatically downloads LibriSpeech from [OpenSLR](https://www.openslr.org/12/) (train-clean-100, train-clean-360, dev-clean, dev-other, test-clean, test-other) and the LM corpus from [OpenSLR 11](https://www.openslr.org/11/). Integrity is verified via `md5sum.txt`.

```bash
# Run the full pipeline: data download, tokenizer training, model training, evaluation, and report generation
make all
```

Or run individual stages:

```bash
make data      # Download LibriSpeech and build manifests + tokenizer
make train     # Train all experiments
make eval      # Evaluate checkpoints on dev/test splits
make report    # Generate evaluation report
```

### Outputs

- `artifacts/tokenizer.model` / `artifacts/tokenizer.vocab` -- SentencePiece BPE tokenizer
- `artifacts/checkpoints/` -- Model checkpoints per experiment
- `artifacts/results.json` -- Per-split WER, CER, RTF, throughput, and bootstrap CIs
- `artifacts/report.md` -- Human-readable evaluation report

## Configuration

All experiment settings are defined in `configs/full.yaml`, including:

- Data sources and splits
- Tokenizer vocabulary size and type
- Feature extraction (80-dim log-mel, 25 ms window, 10 ms hop)
- Training hyperparameters (epochs, batch size, learning rate, grad clipping, AMP)
- Curriculum warmup schedule and entropy EMA coefficient
- Experiment definitions (model type, SpecAugment, uncertainty curriculum toggle)
- Evaluation splits and bootstrap confidence interval settings

## Project Structure

```
configs/
  full.yaml              # Full LibriSpeech experiment configuration
src/
  librispeech_uncertainty_conformer/
    config.py             # YAML config loader
    data_prep.py          # LibriSpeech download, extraction, manifest generation
    datasets.py           # PyTorch dataset and feature extraction
    evaluate.py           # Greedy CTC decoding, WER/CER, RTF, bootstrap CIs
    metrics.py            # Metric computation utilities
    models.py             # DeepSpeech2, Conformer, Transformer model definitions
    report.py             # Markdown report generation
    text.py               # Text normalization (uppercase + punctuation stripping)
    tokenizer.py          # SentencePiece BPE training wrapper
    trainer.py            # Training loop with uncertainty curriculum
    utils.py              # Reproducibility, I/O utilities
scripts/
  setup_env.sh            # Virtual environment bootstrap script
Makefile                  # Top-level build orchestration
```

## License

This project is provided for research purposes.
