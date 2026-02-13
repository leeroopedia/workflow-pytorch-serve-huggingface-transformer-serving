"""Configuration loading and validation for the serving workflow."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

SUPPORTED_MODES = {
    "sequence_classification",
    "token_classification",
    "question_answering",
    "text_generation",
}

SUPPORTED_SAVE_MODES = {"pretrained", "torchscript"}

DEFAULT_CONFIG = {
    "handler": {
        "model_name": "bert-base-uncased",
        "mode": "sequence_classification",
        "do_lower_case": True,
        "num_labels": 2,
        "save_mode": "pretrained",
        "max_length": 150,
        "captum_explanation": False,
        "embedding_name": "bert",
        "BetterTransformer": False,
        "model_parallel": False,
    },
    "minWorkers": 1,
    "maxWorkers": 1,
}


def load_config(config_path: str) -> Dict[str, Any]:
    """Load and validate a model-config.yaml file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If required fields are missing or invalid.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    _validate_config(config)
    return config


def _validate_config(config: Dict[str, Any]) -> None:
    """Validate the configuration dictionary.

    Args:
        config: Parsed YAML configuration.

    Raises:
        ValueError: If required fields are missing or have invalid values.
    """
    if "handler" not in config:
        raise ValueError("Configuration must contain a 'handler' section.")

    handler = config["handler"]

    required_fields = ["model_name", "mode", "save_mode", "max_length"]
    for field in required_fields:
        if field not in handler:
            raise ValueError(f"Handler config missing required field: '{field}'")

    if handler["mode"] not in SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported mode '{handler['mode']}'. "
            f"Must be one of: {SUPPORTED_MODES}"
        )

    if handler["save_mode"] not in SUPPORTED_SAVE_MODES:
        raise ValueError(
            f"Unsupported save_mode '{handler['save_mode']}'. "
            f"Must be one of: {SUPPORTED_SAVE_MODES}"
        )

    logger.info(
        "Configuration validated: model=%s, mode=%s, save_mode=%s",
        handler["model_name"],
        handler["mode"],
        handler["save_mode"],
    )


def get_handler_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the handler section from the full config with defaults applied.

    Args:
        config: Full parsed configuration dictionary.

    Returns:
        Handler configuration with defaults merged in.
    """
    defaults = DEFAULT_CONFIG["handler"].copy()
    defaults.update(config.get("handler", {}))
    return defaults
