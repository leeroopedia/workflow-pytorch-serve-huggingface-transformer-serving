#!/usr/bin/env python3
"""Download a HuggingFace Transformer model for TorchServe deployment.

Reads configuration from a YAML file and downloads the specified model
and tokenizer to a local directory, ready for model archiving.

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --config config/default.yaml
    python scripts/download_model.py --config config/examples/question_answering.yaml
    python scripts/download_model.py --config config/examples/text_generation.yaml --output-dir ./my_model
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path so src can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.download import download_model
from src.utils.config import load_config, get_handler_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to model-config.yaml (default: config/default.yaml)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./Transformer_model",
        help="Directory to save model artifacts (default: ./Transformer_model)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    handler_config = get_handler_config(config)

    logger.info(
        "Downloading model '%s' for task '%s'...",
        handler_config["model_name"],
        handler_config["mode"],
    )

    output_path = download_model(
        mode=handler_config["mode"],
        model_name=handler_config["model_name"],
        num_labels=int(handler_config.get("num_labels", 2)),
        do_lower_case=handler_config.get("do_lower_case", True),
        max_length=int(handler_config.get("max_length", 150)),
        save_mode=handler_config["save_mode"],
        output_dir=args.output_dir,
        hardware=handler_config.get("hardware"),
        batch_size=int(handler_config.get("batch_size", 1)),
    )

    logger.info("Model artifacts saved to: %s", output_path)


if __name__ == "__main__":
    main()
