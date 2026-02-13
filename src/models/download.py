"""Download and prepare HuggingFace Transformer models for TorchServe.

This module handles downloading pre-trained models from the HuggingFace Hub
and saving them in either pretrained (safetensors) or TorchScript format
for packaging into TorchServe model archives.

Usage:
    python -m src.models.download --config config/default.yaml
    python -m src.models.download --config config/examples/question_answering.yaml
"""

import logging
import os
from pathlib import Path
from typing import Optional

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    set_seed,
)

logger = logging.getLogger(__name__)

# Model class mapping by task mode
MODEL_CLASSES = {
    "sequence_classification": AutoModelForSequenceClassification,
    "question_answering": AutoModelForQuestionAnswering,
    "token_classification": AutoModelForTokenClassification,
    "text_generation": AutoModelForCausalLM,
}


def download_model(
    mode: str,
    model_name: str,
    num_labels: int = 2,
    do_lower_case: bool = True,
    max_length: int = 150,
    save_mode: str = "pretrained",
    output_dir: str = "./Transformer_model",
    seed: int = 1,
    hardware: Optional[str] = None,
    batch_size: int = 1,
) -> Path:
    """Download a HuggingFace Transformer model and save it for TorchServe.

    Args:
        mode: Task type - one of 'sequence_classification',
            'question_answering', 'token_classification', 'text_generation'.
        model_name: HuggingFace model identifier (e.g., 'bert-base-uncased').
        num_labels: Number of classification labels (ignored for QA/generation).
        do_lower_case: Whether to lowercase input in the tokenizer.
        max_length: Maximum sequence length for tokenization and tracing.
        save_mode: 'pretrained' for safetensors or 'torchscript' for JIT.
        output_dir: Directory to save the model artifacts.
        seed: Random seed for reproducibility.
        hardware: Target hardware ('neuron', 'neuronx', or None for standard).
        batch_size: Batch size for tracing (relevant for neuron/neuronx).

    Returns:
        Path to the output directory containing model artifacts.

    Raises:
        ValueError: If mode or save_mode is not supported.
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if mode not in MODEL_CLASSES:
        raise ValueError(
            f"Unsupported mode '{mode}'. Must be one of: {list(MODEL_CLASSES.keys())}"
        )

    logger.info("Downloading model '%s' for task '%s'...", model_name, mode)

    # Load config and model
    torchscript = save_mode == "torchscript"
    config = AutoConfig.from_pretrained(
        model_name, num_labels=num_labels, torchscript=torchscript
    )
    model_cls = MODEL_CLASSES[mode]
    model = model_cls.from_pretrained(model_name, config=config)
    tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=do_lower_case)

    # Create output directory
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if save_mode == "pretrained":
        logger.info("Saving model in pretrained format to %s", out_path)
        model.save_pretrained(out_path)
        tokenizer.save_pretrained(out_path)

    elif save_mode == "torchscript":
        logger.info("Tracing and saving model in TorchScript format to %s", out_path)
        dummy_input = "This is a dummy input for torch jit trace"
        inputs = tokenizer.encode_plus(
            dummy_input,
            max_length=int(max_length),
            pad_to_max_length=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        model.to(device).eval()

        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        if hardware == "neuron":
            import torch_neuron

            input_ids = torch.cat([input_ids] * batch_size, 0)
            attention_mask = torch.cat([attention_mask] * batch_size, 0)
            traced_model = torch_neuron.trace(model, (input_ids, attention_mask))
            save_name = f"traced_{model_name}_model_neuron_batch_{batch_size}.pt"
        elif hardware == "neuronx":
            import torch_neuronx

            input_ids = torch.cat([input_ids] * batch_size, 0)
            attention_mask = torch.cat([attention_mask] * batch_size, 0)
            traced_model = torch_neuronx.trace(model, (input_ids, attention_mask))
            save_name = f"traced_{model_name}_model_neuronx_batch_{batch_size}.pt"
        else:
            traced_model = torch.jit.trace(model, (input_ids, attention_mask))
            save_name = "traced_model.pt"

        torch.jit.save(traced_model, os.path.join(out_path, save_name))
    else:
        raise ValueError(f"Unsupported save_mode: {save_mode}")

    logger.info("Model saved successfully to %s", out_path)
    return out_path
