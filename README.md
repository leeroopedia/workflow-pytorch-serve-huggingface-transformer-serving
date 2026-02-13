# HuggingFace Transformer Serving with TorchServe

> Deploy pre-trained or fine-tuned HuggingFace Transformer models as scalable inference endpoints using TorchServe.

## Overview

### What is this?

This workflow packages HuggingFace Transformer models (BERT, RoBERTa, DistilBERT, GPT-2, and others) into TorchServe model archives and serves them over HTTP for real-time NLP inference. It provides a single generalized handler that supports multiple NLP tasks through configuration rather than code changes.

### Why use this?

Deploying Transformer models in production requires model packaging, server management, batching, scaling, and monitoring. Without this workflow you would need to build your own serving infrastructure from scratch -- writing custom REST endpoints, handling batching logic, managing GPU resources, and implementing model loading. This workflow handles all of that through TorchServe's battle-tested serving framework, with additional support for `torch.compile` acceleration, BetterTransformer (Flash Attention) optimizations, and Captum-based model explanations.

### When to use this?

Use this workflow when you have a HuggingFace Transformer model that needs to be served as a production inference endpoint. It covers four NLP task types:

**Example use cases:**
- Sentiment analysis or text classification with BERT/RoBERTa
- Named Entity Recognition (NER) with token classification models
- Extractive question answering with DistilBERT or similar
- Text generation with GPT-2 (including multi-GPU model parallelism)

---

## Quick Start

### Prerequisites

- Python 3.10+
- Java 17+ (required by TorchServe)
- CUDA-capable GPU (recommended; CPU works but is slower)
- `torchserve` and `torch-model-archiver` installed

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-pytorch-serve-huggingface-transformer-serving.git
cd workflow-pytorch-serve-huggingface-transformer-serving
pip install -r requirements.txt
```

### Basic Usage

```bash
# Step 1: Download a pre-trained BERT model for sequence classification
python scripts/download_model.py --config config/default.yaml

# Step 2: Create a model archive (.mar)
python scripts/create_archive.py \
    --model-name BERTSeqClassification \
    --serialized-file Transformer_model/model.safetensors \
    --config config/default.yaml \
    --extra-files "Transformer_model/config.json,extras/index_to_name.json"

# Step 3: Start TorchServe and register the model
python scripts/serve.py --model-name BERTSeqClassification

# Step 4: Test inference
curl -X POST http://127.0.0.1:8080/predictions/BERTSeqClassification \
    -T extras/sample_text.txt
```

---

## Project Structure

```
workflow-pytorch-serve-huggingface-transformer-serving/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                      # Default config (BERT sequence classification)
│   └── examples/
│       ├── sequence_classification.yaml   # BERT sentiment analysis
│       ├── token_classification.yaml      # BERT NER
│       ├── question_answering.yaml        # DistilBERT QA
│       └── text_generation.yaml           # GPT-2 text generation
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── download.py                   # Model download from HuggingFace Hub
│   │   └── archiver.py                   # MAR archive creation wrapper
│   ├── inference/
│   │   ├── __init__.py
│   │   └── transformer_handler.py        # Generalized TorchServe handler
│   └── utils/
│       ├── __init__.py
│       └── config.py                     # YAML config loading and validation
├── scripts/
│   ├── download_model.py                 # Entry point: download model
│   ├── create_archive.py                 # Entry point: create .mar archive
│   ├── serve.py                          # Entry point: start server and register model
│   └── test_inference.py                 # Entry point: test predictions and explanations
├── extras/
│   ├── index_to_name.json                # Label mapping for classification
│   ├── sample_text.txt                   # Sample input for classification
│   ├── sample_text_captum.txt            # Sample input for Captum explanations
│   └── sample_qa.txt                     # Sample input for question answering
└── tests/
    ├── __init__.py
    └── test_config.py                    # Unit tests for config utilities
```

**Why this structure?** This is an inference/serving workflow, so the repository separates model preparation (`src/models/`), inference logic (`src/inference/`), and serving orchestration (`scripts/`). Configuration lives in `config/` with per-task examples so users can switch between NLP tasks by pointing to a different YAML file. The `extras/` directory holds supporting files (label maps, sample inputs) that are packaged into model archives.

---

## Configuration

All behavior is controlled through YAML configuration files in `config/`. The default configuration uses BERT for sequence classification.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `handler.model_name` | HuggingFace model identifier | `bert-base-uncased` |
| `handler.mode` | NLP task type | `sequence_classification` |
| `handler.save_mode` | Model format: `pretrained` or `torchscript` | `pretrained` |
| `handler.max_length` | Maximum input sequence length | `150` |
| `handler.num_labels` | Number of classification labels | `2` |
| `handler.do_lower_case` | Lowercase tokenizer input | `true` |
| `handler.captum_explanation` | Enable Captum explanations endpoint | `true` |
| `handler.embedding_name` | Embedding layer name for Captum | `bert` |
| `handler.BetterTransformer` | Enable Flash Attention / Xformer kernels | `false` |
| `handler.model_parallel` | Enable GPT-2 multi-GPU parallelism | `false` |
| `pt2.compile.enable` | Enable `torch.compile` acceleration | `true` |
| `pt2.compile.backend` | Compilation backend | `inductor` |
| `pt2.compile.mode` | Compilation mode | `reduce-overhead` |
| `minWorkers` | Minimum TorchServe workers | `1` |
| `maxWorkers` | Maximum TorchServe workers | `1` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare the Transformer Model

Download a pre-trained model, or use your own fine-tuned model saved with `save_pretrained()`.

```bash
# Using the download script (reads config from YAML)
python scripts/download_model.py --config config/default.yaml

# Or for a different task
python scripts/download_model.py --config config/examples/question_answering.yaml
```

If you have a fine-tuned model, place `model.safetensors`, `config.json`, and vocabulary files in a `Transformer_model/` directory.

#### 2. Configure the Handler

Edit `config/default.yaml` or use one of the example configs in `config/examples/`.

The `mode` field determines the NLP task:
- `sequence_classification` -- Sentiment analysis, text categorization
- `token_classification` -- Named entity recognition
- `question_answering` -- Extractive QA
- `text_generation` -- Causal text generation

#### 3. Prepare Extra Files

For classification tasks, create an `index_to_name.json` mapping prediction indices to labels:

```json
{
  "0": "Negative",
  "1": "Positive"
}
```

For token classification (NER), the format is:

```json
{
  "label_list": "O, B-MISC, I-MISC, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC"
}
```

#### 4. Create Model Archive

```bash
python scripts/create_archive.py \
    --model-name BERTSeqClassification \
    --serialized-file Transformer_model/model.safetensors \
    --config config/default.yaml \
    --extra-files "Transformer_model/config.json,extras/index_to_name.json" \
    --force
```

Or use `torch-model-archiver` directly:

```bash
torch-model-archiver \
    --model-name BERTSeqClassification \
    --version 1.0 \
    --serialized-file Transformer_model/model.safetensors \
    --handler src/inference/transformer_handler.py \
    --config-file config/default.yaml \
    --extra-files "Transformer_model/config.json,extras/index_to_name.json"
```

#### 5. Start Server and Register Model

```bash
python scripts/serve.py --model-name BERTSeqClassification
```

Or manually:

```bash
mkdir -p model_store
mv BERTSeqClassification.mar model_store/
torchserve --start --model-store model_store --ncs --disable-token-auth --enable-model-api
curl -X POST "localhost:8081/models?model_name=BERTSeqClassification&url=BERTSeqClassification.mar&initial_workers=1&synchronous=true"
```

#### 6. Run Inference

```bash
# Sequence classification
curl -X POST http://127.0.0.1:8080/predictions/BERTSeqClassification \
    -T extras/sample_text.txt

# Question answering
curl -X POST http://127.0.0.1:8080/predictions/BERTQA \
    -T extras/sample_qa.txt

# Captum explanations
curl -X POST http://127.0.0.1:8080/explanations/BERTSeqClassification \
    -T extras/sample_text_captum.txt
```

Or use the test script:

```bash
python scripts/test_inference.py --model-name BERTSeqClassification --explain
```

### Advanced Options

**Batch inference:** Register with `batch_size` > 1 to enable automatic request batching:

```bash
python scripts/serve.py --model-name BERTSeqClassification --batch-size 4 --max-batch-delay 5000
```

**BetterTransformer:** Set `handler.BetterTransformer: true` in config for Flash Attention speedups (up to 4.5x with batched padded inputs).

**torch.compile:** Enabled by default with `inductor` backend and `reduce-overhead` mode for CUDA graph optimization. Remove the `pt2` section to use eager mode.

**Model parallelism:** For GPT-2 on multi-GPU, set `handler.model_parallel: true` and register with a single worker.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Stopping TorchServe

```bash
torchserve --stop
```

---

## References

- [TorchServe Repository](https://github.com/pytorch/serve)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [TorchServe Custom Handlers](https://github.com/pytorch/serve/blob/master/docs/custom_service.md)
- [Captum Model Interpretability](https://captum.ai/)
- [HuggingFace Optimum BetterTransformer](https://huggingface.co/docs/optimum/bettertransformer/overview)

---

## License

This project is provided under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0), consistent with the TorchServe project.
