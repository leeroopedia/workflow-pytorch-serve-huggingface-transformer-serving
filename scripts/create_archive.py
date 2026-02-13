#!/usr/bin/env python3
"""Create a TorchServe Model Archive (.mar) for a HuggingFace Transformer.

Packages the model artifacts, handler, configuration, and extra files
into a .mar file ready for TorchServe deployment.

Usage:
    python scripts/create_archive.py --model-name BERTSeqClassification
    python scripts/create_archive.py --model-name BERTSeqClassification \\
        --config config/default.yaml \\
        --serialized-file Transformer_model/model.safetensors \\
        --extra-files "Transformer_model/config.json,extras/index_to_name.json"
    python scripts/create_archive.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.archiver import create_model_archive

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
        "--model-name",
        type=str,
        required=True,
        help="Name for the model archive (e.g., BERTSeqClassification)",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="1.0",
        help="Model version (default: 1.0)",
    )
    parser.add_argument(
        "--serialized-file",
        type=str,
        default=None,
        help="Path to model weights (.safetensors, .pt, .bin)",
    )
    parser.add_argument(
        "--handler",
        type=str,
        default="src/inference/transformer_handler.py",
        help="Path to inference handler (default: src/inference/transformer_handler.py)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to model-config.yaml (default: config/default.yaml)",
    )
    parser.add_argument(
        "--extra-files",
        type=str,
        default=None,
        help="Comma-separated list of extra files to include",
    )
    parser.add_argument(
        "--export-path",
        type=str,
        default="./model_store",
        help="Directory for the output .mar file (default: ./model_store)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing .mar file",
    )
    args = parser.parse_args()

    extra_files = args.extra_files.split(",") if args.extra_files else None

    mar_path = create_model_archive(
        model_name=args.model_name,
        version=args.version,
        serialized_file=args.serialized_file,
        handler=args.handler,
        config_file=args.config,
        extra_files=extra_files,
        export_path=args.export_path,
        force=args.force,
    )

    logger.info("Model archive created at: %s", mar_path)


if __name__ == "__main__":
    main()
