"""Generalized TorchServe handler for HuggingFace Transformer models.

Supports four NLP task modes:
- sequence_classification: Sentiment analysis, text categorization
- token_classification: Named Entity Recognition (NER)
- question_answering: Extractive QA
- text_generation: Causal language model text generation

Also supports Captum-based explanations via LayerIntegratedGradients.

This file is designed to be used as the --handler argument when creating
a TorchServe model archive (.mar).
"""

import ast
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    GPT2TokenizerFast,
)

from ts.torch_handler.base_handler import BaseHandler

logger = logging.getLogger(__name__)
logger.info("Transformers version %s", transformers.__version__)


class TransformersSeqClassifierHandler(BaseHandler):
    """TorchServe handler for HuggingFace Transformer sequence, token
    classification, question answering, and text generation tasks.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setup_config: Optional[Dict[str, Any]] = None
        self.initialized: bool = False

    def initialize(self, ctx: Any) -> None:
        """Load the Transformer model and tokenizer, and optionally initialize
        Captum's LayerIntegratedGradients for explanations.

        Args:
            ctx: TorchServe context containing model artifacts, system
                properties, and configuration.
        """
        self.manifest = ctx.manifest
        self.model_yaml_config = (
            ctx.model_yaml_config
            if ctx is not None and hasattr(ctx, "model_yaml_config")
            else {}
        )
        properties = ctx.system_properties
        model_dir = properties.get("model_dir")
        serialized_file = self.manifest["model"]["serializedFile"]
        model_pt_path = os.path.join(model_dir, serialized_file)

        self.device = torch.device(
            "cuda:" + str(properties.get("gpu_id"))
            if torch.cuda.is_available() and properties.get("gpu_id") is not None
            else "cpu"
        )

        self.setup_config = self.model_yaml_config.get("handler", {})
        if not self.setup_config:
            logger.warning("Missing the handler config")

        # Load model based on save_mode and task mode
        if self.setup_config["save_mode"] == "torchscript":
            self.model = torch.jit.load(model_pt_path, map_location=self.device)
        elif self.setup_config["save_mode"] == "pretrained":
            model_loaders = {
                "sequence_classification": AutoModelForSequenceClassification,
                "question_answering": AutoModelForQuestionAnswering,
                "token_classification": AutoModelForTokenClassification,
                "text_generation": AutoModelForCausalLM,
            }
            loader = model_loaders.get(self.setup_config["mode"])
            if loader:
                self.model = loader.from_pretrained(model_dir)
            else:
                logger.warning("Missing the operation mode.")

            # BetterTransformer for Flash Attention / Xformer kernel optimization
            if self.setup_config.get("BetterTransformer"):
                from optimum.bettertransformer import BetterTransformer

                try:
                    self.model = BetterTransformer.transform(self.model)
                except RuntimeError:
                    logger.warning(
                        "HuggingFace Optimum does not support this model. "
                        "See https://huggingface.co/docs/optimum/bettertransformer/overview"
                    )

            # GPT-2 model parallelism across multiple GPUs
            if (
                self.setup_config.get("model_parallel")
                and "gpt2" in self.setup_config["model_name"]
            ):
                self.model.parallelize()
            else:
                self.model.to(self.device)
        else:
            logger.warning("Missing the checkpoint or state_dict.")

        # Load tokenizer
        if "gpt2" in self.setup_config["model_name"]:
            self.tokenizer = GPT2TokenizerFast.from_pretrained(
                "gpt2", pad_token="<|endoftext|>"
            )
        elif any(
            fname
            for fname in os.listdir(model_dir)
            if fname.startswith("vocab.") and os.path.isfile(fname)
        ):
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_dir, do_lower_case=self.setup_config["do_lower_case"]
            )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.setup_config["model_name"],
                do_lower_case=self.setup_config["do_lower_case"],
            )

        self.model.eval()

        # Apply torch.compile if configured
        pt2_value = self.model_yaml_config.get("pt2", {})
        if "compile" in pt2_value:
            compile_options = pt2_value["compile"]
            if compile_options.get("enable"):
                opts = {k: v for k, v in compile_options.items() if k != "enable"}
                self.model = torch.compile(self.model, **opts)
                logger.info("Compiled model with %s", opts)

        logger.info("Transformer model from path %s loaded successfully", model_dir)

        # Load label mapping for classification tasks
        mapping_file_path = os.path.join(model_dir, "index_to_name.json")
        if self.setup_config["mode"] not in ("question_answering", "text_generation"):
            if os.path.isfile(mapping_file_path):
                with open(mapping_file_path) as f:
                    self.mapping = json.load(f)
            else:
                logger.warning("Missing the index_to_name.json file.")

        self.initialized = True

    def preprocess(
        self, requests: List[Dict[str, Any]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenize input text based on the configured task mode.

        Args:
            requests: List of request dictionaries containing 'data' or 'body'
                keys with input text.

        Returns:
            Tuple of (input_ids_batch, attention_mask_batch) tensors.
        """
        input_ids_batch = None
        attention_mask_batch = None

        for idx, data in enumerate(requests):
            input_text = data.get("data") or data.get("body")
            if isinstance(input_text, (bytes, bytearray)):
                input_text = input_text.decode("utf-8")

            if (
                self.setup_config["captum_explanation"]
                and self.setup_config["mode"] != "question_answering"
            ):
                input_text_target = ast.literal_eval(input_text)
                input_text = input_text_target["text"]

            max_length = self.setup_config["max_length"]
            logger.info("Received text: '%s'", input_text)

            if self.setup_config["mode"] in {
                "sequence_classification",
                "token_classification",
                "text_generation",
            }:
                inputs = self.tokenizer.encode_plus(
                    input_text,
                    max_length=int(max_length),
                    pad_to_max_length=True,
                    add_special_tokens=True,
                    return_tensors="pt",
                )
            elif self.setup_config["mode"] == "question_answering":
                question_context = ast.literal_eval(input_text)
                question = question_context["question"]
                context = question_context["context"]
                inputs = self.tokenizer.encode_plus(
                    question,
                    context,
                    max_length=int(max_length),
                    pad_to_max_length=True,
                    add_special_tokens=True,
                    return_tensors="pt",
                )

            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)

            if input_ids_batch is None:
                input_ids_batch = input_ids
                attention_mask_batch = attention_mask
            else:
                input_ids_batch = torch.cat((input_ids_batch, input_ids), 0)
                attention_mask_batch = torch.cat(
                    (attention_mask_batch, attention_mask), 0
                )

        return (input_ids_batch, attention_mask_batch)

    @torch.inference_mode()
    def inference(
        self, input_batch: Tuple[torch.Tensor, torch.Tensor]
    ) -> List[Any]:
        """Run model inference on the preprocessed input batch.

        Args:
            input_batch: Tuple of (input_ids, attention_mask) tensors.

        Returns:
            List of predictions, one per input in the batch.
        """
        input_ids_batch, attention_mask_batch = input_batch
        inferences = []

        if self.setup_config["mode"] == "sequence_classification":
            predictions = self.model(input_ids_batch, attention_mask_batch)
            num_rows, num_cols = predictions[0].shape
            for i in range(num_rows):
                out = predictions[0][i].unsqueeze(0)
                y_hat = out.argmax(1).item()
                predicted_idx = str(y_hat)
                inferences.append(self.mapping[predicted_idx])

        elif self.setup_config["mode"] == "question_answering":
            if self.setup_config["save_mode"] == "pretrained":
                outputs = self.model(input_ids_batch, attention_mask_batch)
                answer_start_scores = outputs.start_logits
                answer_end_scores = outputs.end_logits
            else:
                answer_start_scores, answer_end_scores = self.model(
                    input_ids_batch, attention_mask_batch
                )

            num_rows, num_cols = answer_start_scores.shape
            for i in range(num_rows):
                answer_start = torch.argmax(answer_start_scores[i].unsqueeze(0))
                answer_end = torch.argmax(answer_end_scores[i].unsqueeze(0)) + 1
                prediction = self.tokenizer.convert_tokens_to_string(
                    self.tokenizer.convert_ids_to_tokens(
                        input_ids_batch[i].tolist()[answer_start:answer_end]
                    )
                )
                inferences.append(prediction)
            logger.info("Model predicted: '%s'", inferences[-1])

        elif self.setup_config["mode"] == "token_classification":
            outputs = self.model(input_ids_batch, attention_mask_batch)[0]
            num_rows = outputs.shape[0]
            for i in range(num_rows):
                output = outputs[i].unsqueeze(0)
                predictions = torch.argmax(output, dim=2)
                tokens = self.tokenizer.tokenize(
                    self.tokenizer.decode(input_ids_batch[i])
                )
                if self.mapping:
                    label_list = self.mapping["label_list"]
                label_list = label_list.strip("][").split(", ")
                prediction = [
                    (token, label_list[pred])
                    for token, pred in zip(tokens, predictions[0].tolist())
                ]
                inferences.append(prediction)
            logger.info("Model predicted: '%s'", inferences[-1])

        if self.setup_config["mode"] == "text_generation":
            if self.setup_config.get("model_parallel"):
                input_ids_batch = input_ids_batch.to("cuda:0")
            outputs = self.model.generate(
                input_ids_batch,
                max_new_tokens=self.setup_config["max_length"],
                do_sample=True,
                top_p=0.95,
                top_k=60,
            )
            for i, x in enumerate(outputs):
                inferences.append(
                    self.tokenizer.decode(outputs[i], skip_special_tokens=True)
                )
            logger.info("Generated text: '%s'", inferences)

        return inferences

    def postprocess(self, inference_output: List[Any]) -> List[Any]:
        """Convert inference output to TorchServe response format.

        Args:
            inference_output: Raw predictions from the inference step.

        Returns:
            List of predictions ready for the response.
        """
        return inference_output

    def get_insights(
        self,
        input_batch: Tuple[torch.Tensor, torch.Tensor],
        text: str,
        target: int,
    ) -> List[Dict[str, Any]]:
        """Generate Captum explanations using LayerIntegratedGradients.

        Args:
            input_batch: Preprocessed input tensors.
            text: Raw input text from the request.
            target: Target class index for attribution.

        Returns:
            List containing a dictionary with word tokens, importance scores,
            and convergence delta values.
        """
        from captum.attr import LayerIntegratedGradients

        if self.setup_config.get("captum_explanation"):
            embedding_layer = getattr(
                self.model, self.setup_config["embedding_name"]
            )
            embeddings = embedding_layer.embeddings
            self.lig = LayerIntegratedGradients(
                _captum_sequence_forward, embeddings
            )
        else:
            logger.warning(
                "Captum explanation is not enabled in the configuration."
            )

        if isinstance(text, (bytes, bytearray)):
            text = text.decode("utf-8")
        text_target = ast.literal_eval(text)

        if self.setup_config["mode"] != "question_answering":
            text = text_target["text"]
        self.target = text_target["target"]

        input_ids, ref_input_ids, attention_mask = _construct_input_ref(
            text, self.tokenizer, self.device, self.setup_config["mode"]
        )
        all_tokens = _get_word_token(input_ids, self.tokenizer)

        response: Dict[str, Any] = {"words": all_tokens}

        if self.setup_config["mode"] in (
            "sequence_classification",
            "token_classification",
        ):
            attributions, delta = self.lig.attribute(
                inputs=input_ids,
                baselines=ref_input_ids,
                target=self.target,
                additional_forward_args=(attention_mask, 0, self.model),
                return_convergence_delta=True,
            )
            attributions_sum = _summarize_attributions(attributions)
            response["importances"] = attributions_sum.tolist()
            response["delta"] = delta[0].tolist()

        elif self.setup_config["mode"] == "question_answering":
            attributions_start, delta_start = self.lig.attribute(
                inputs=input_ids,
                baselines=ref_input_ids,
                target=self.target,
                additional_forward_args=(attention_mask, 0, self.model),
                return_convergence_delta=True,
            )
            attributions_end, delta_end = self.lig.attribute(
                inputs=input_ids,
                baselines=ref_input_ids,
                target=self.target,
                additional_forward_args=(attention_mask, 1, self.model),
                return_convergence_delta=True,
            )
            response["importances_answer_start"] = _summarize_attributions(
                attributions_start
            ).tolist()
            response["importances_answer_end"] = _summarize_attributions(
                attributions_end
            ).tolist()
            response["delta_start"] = delta_start[0].tolist()
            response["delta_end"] = delta_end[0].tolist()

        return [response]


# ---------------------------------------------------------------------------
# Helper functions for Captum explanations
# ---------------------------------------------------------------------------


def _construct_input_ref(
    text: str,
    tokenizer: Any,
    device: torch.device,
    mode: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create token IDs, reference IDs, and attention mask for Captum.

    Args:
        text: Input text string.
        tokenizer: HuggingFace tokenizer instance.
        device: Target torch device.
        mode: Task mode string.

    Returns:
        Tuple of (input_ids, ref_input_ids, attention_mask) tensors.
    """
    if mode == "question_answering":
        question_context = ast.literal_eval(text)
        question = question_context["question"]
        context = question_context["context"]
        text_ids = tokenizer.encode(question, context, add_special_tokens=False)
    else:
        text_ids = tokenizer.encode(text, add_special_tokens=False)

    input_ids = [tokenizer.cls_token_id] + text_ids + [tokenizer.sep_token_id]
    input_ids = torch.tensor([input_ids], device=device)

    ref_input_ids = (
        [tokenizer.cls_token_id]
        + [tokenizer.pad_token_id] * len(text_ids)
        + [tokenizer.sep_token_id]
    )
    ref_input_ids = torch.tensor([ref_input_ids], device=device)

    attention_mask = torch.ones_like(input_ids)
    return input_ids, ref_input_ids, attention_mask


def _captum_sequence_forward(
    inputs: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position: int = 0,
    model: Optional[Any] = None,
) -> torch.Tensor:
    """Forward function for Captum attribution, works across BERT task types.

    Args:
        inputs: Input token IDs tensor.
        attention_mask: Attention mask tensor.
        position: Output position index (0 for logits, 1 for end logits in QA).
        model: The Transformer model instance.

    Returns:
        Model prediction tensor at the specified position.
    """
    model.eval()
    model.zero_grad()
    pred = model(inputs, attention_mask=attention_mask)
    return pred[position]


def _summarize_attributions(attributions: torch.Tensor) -> torch.Tensor:
    """Normalize and summarize token-level attributions.

    Args:
        attributions: Raw attribution tensor from LayerIntegratedGradients.

    Returns:
        Normalized attribution scores per token.
    """
    attributions = attributions.sum(dim=-1).squeeze(0)
    attributions = attributions / torch.norm(attributions)
    return attributions


def _get_word_token(input_ids: torch.Tensor, tokenizer: Any) -> List[str]:
    """Convert token IDs back to word tokens.

    Args:
        input_ids: Token ID tensor.
        tokenizer: HuggingFace tokenizer instance.

    Returns:
        List of word token strings.
    """
    indices = input_ids[0].detach().tolist()
    tokens = tokenizer.convert_ids_to_tokens(indices)
    tokens = [token.replace("\u0120", "") for token in tokens]
    return tokens
