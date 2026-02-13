#!/usr/bin/env python3
"""Test inference against a running TorchServe instance.

Sends sample requests to the prediction and explanation endpoints
to verify that the model is serving correctly.

Usage:
    python scripts/test_inference.py --model-name BERTSeqClassification
    python scripts/test_inference.py --model-name BERTSeqClassification --mode question_answering
    python scripts/test_inference.py --help
"""

import argparse
import json
import logging
import sys

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

INFERENCE_PORT = 8080

SAMPLE_INPUTS = {
    "sequence_classification": "Bloomberg has decided to publish a new report on the global economy",
    "token_classification": "Bloomberg has decided to publish a new report on the global economy",
    "question_answering": '{"question": "Who was Jim Henson?", "context": "Jim Henson was a nice puppet"}',
    "text_generation": "The future of artificial intelligence is",
}


def test_prediction(
    model_name: str,
    mode: str,
    host: str = "localhost",
    port: int = INFERENCE_PORT,
) -> None:
    """Send a prediction request and display the result.

    Args:
        model_name: Registered model name on TorchServe.
        mode: Task mode to select the appropriate sample input.
        host: TorchServe host.
        port: TorchServe inference port.
    """
    url = f"http://{host}:{port}/predictions/{model_name}"
    input_text = SAMPLE_INPUTS.get(mode, SAMPLE_INPUTS["sequence_classification"])

    logger.info("Sending prediction request to %s", url)
    logger.info("Input: %s", input_text)

    resp = requests.post(url, data=input_text, timeout=60)

    if resp.status_code == 200:
        logger.info("Prediction response (HTTP %d):", resp.status_code)
        try:
            result = resp.json()
            print(json.dumps(result, indent=2))
        except (json.JSONDecodeError, requests.exceptions.JSONDecodeError):
            print(resp.text)
    else:
        logger.error("Prediction failed (HTTP %d): %s", resp.status_code, resp.text)


def test_explanation(
    model_name: str,
    host: str = "localhost",
    port: int = INFERENCE_PORT,
) -> None:
    """Send an explanation request and display the result.

    Args:
        model_name: Registered model name on TorchServe.
        host: TorchServe host.
        port: TorchServe inference port.
    """
    url = f"http://{host}:{port}/explanations/{model_name}"
    input_text = '{"text": "Bloomberg has decided to publish a new report on the global economy", "target": 1}'

    logger.info("Sending explanation request to %s", url)
    resp = requests.post(url, data=input_text, timeout=120)

    if resp.status_code == 200:
        logger.info("Explanation response (HTTP %d):", resp.status_code)
        try:
            result = resp.json()
            print(json.dumps(result, indent=2))
        except (json.JSONDecodeError, requests.exceptions.JSONDecodeError):
            print(resp.text)
    else:
        logger.error("Explanation failed (HTTP %d): %s", resp.status_code, resp.text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Registered model name on TorchServe",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="sequence_classification",
        choices=["sequence_classification", "token_classification",
                 "question_answering", "text_generation"],
        help="Task mode for selecting sample input (default: sequence_classification)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="TorchServe host (default: localhost)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=INFERENCE_PORT,
        help="TorchServe inference port (default: 8080)",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Also run an explanation request",
    )
    args = parser.parse_args()

    test_prediction(
        model_name=args.model_name,
        mode=args.mode,
        host=args.host,
        port=args.port,
    )

    if args.explain:
        test_explanation(
            model_name=args.model_name,
            host=args.host,
            port=args.port,
        )


if __name__ == "__main__":
    main()
