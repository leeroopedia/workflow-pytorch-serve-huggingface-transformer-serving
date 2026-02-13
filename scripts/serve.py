#!/usr/bin/env python3
"""Start TorchServe and register a HuggingFace Transformer model.

Handles the full lifecycle: start TorchServe, register the model archive,
and optionally configure batch inference settings.

Usage:
    python scripts/serve.py --model-name BERTSeqClassification
    python scripts/serve.py --model-name BERTSeqClassification --batch-size 4 --max-batch-delay 5000
    python scripts/serve.py --help
"""

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

INFERENCE_PORT = 8080
MANAGEMENT_PORT = 8081
METRICS_PORT = 8082


def start_torchserve(
    model_store: str = "./model_store",
    disable_token_auth: bool = True,
    enable_model_api: bool = True,
) -> subprocess.Popen:
    """Start a TorchServe instance.

    Args:
        model_store: Path to the model store directory.
        disable_token_auth: Disable token-based authentication.
        enable_model_api: Enable the Management API.

    Returns:
        The TorchServe subprocess handle.
    """
    cmd = [
        "torchserve",
        "--start",
        "--model-store", model_store,
        "--ncs",
    ]
    if disable_token_auth:
        cmd.append("--disable-token-auth")
    if enable_model_api:
        cmd.append("--enable-model-api")

    logger.info("Starting TorchServe: %s", " ".join(cmd))
    proc = subprocess.Popen(cmd)

    # Wait for TorchServe to become ready
    logger.info("Waiting for TorchServe to start...")
    for attempt in range(30):
        try:
            resp = requests.get(f"http://localhost:{MANAGEMENT_PORT}/models", timeout=2)
            if resp.status_code == 200:
                logger.info("TorchServe is ready.")
                return proc
        except requests.ConnectionError:
            pass
        time.sleep(2)

    logger.error("TorchServe did not start within the expected time.")
    proc.terminate()
    sys.exit(1)


def register_model(
    model_name: str,
    mar_file: str,
    initial_workers: int = 1,
    batch_size: int = 1,
    max_batch_delay: int = 200,
    synchronous: bool = True,
) -> None:
    """Register a model on a running TorchServe instance via Management API.

    Args:
        model_name: Name to register the model under.
        mar_file: Filename of the .mar archive in the model store.
        initial_workers: Number of workers to start.
        batch_size: Maximum batch size for inference.
        max_batch_delay: Maximum delay (ms) for batch assembly.
        synchronous: Wait for model loading to complete.
    """
    params = {
        "model_name": model_name,
        "url": mar_file,
        "initial_workers": initial_workers,
        "batch_size": batch_size,
        "max_batch_delay": max_batch_delay,
        "synchronous": str(synchronous).lower(),
    }

    url = f"http://localhost:{MANAGEMENT_PORT}/models"
    logger.info("Registering model '%s' with params: %s", model_name, params)

    resp = requests.post(url, params=params, timeout=120)
    if resp.status_code == 200:
        logger.info("Model '%s' registered successfully.", model_name)
    else:
        logger.error(
            "Failed to register model '%s': %s %s",
            model_name,
            resp.status_code,
            resp.text,
        )
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Name to register the model under",
    )
    parser.add_argument(
        "--mar-file",
        type=str,
        default=None,
        help="MAR filename (defaults to {model-name}.mar)",
    )
    parser.add_argument(
        "--model-store",
        type=str,
        default="./model_store",
        help="Path to model store (default: ./model_store)",
    )
    parser.add_argument(
        "--initial-workers",
        type=int,
        default=1,
        help="Number of workers (default: 1)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Max batch size for inference (default: 1)",
    )
    parser.add_argument(
        "--max-batch-delay",
        type=int,
        default=200,
        help="Max batch assembly delay in ms (default: 200)",
    )
    args = parser.parse_args()

    mar_file = args.mar_file or f"{args.model_name}.mar"

    mar_path = Path(args.model_store) / mar_file
    if not mar_path.exists():
        logger.error("Model archive not found: %s", mar_path)
        sys.exit(1)

    proc = start_torchserve(model_store=args.model_store)

    register_model(
        model_name=args.model_name,
        mar_file=mar_file,
        initial_workers=args.initial_workers,
        batch_size=args.batch_size,
        max_batch_delay=args.max_batch_delay,
    )

    logger.info(
        "Model '%s' is now serving at http://localhost:%d/predictions/%s",
        args.model_name,
        INFERENCE_PORT,
        args.model_name,
    )
    logger.info("Press Ctrl+C to stop.")

    try:
        proc.wait()
    except KeyboardInterrupt:
        logger.info("Shutting down TorchServe...")
        subprocess.run(["torchserve", "--stop"], check=False)
        logger.info("TorchServe stopped.")


if __name__ == "__main__":
    main()
