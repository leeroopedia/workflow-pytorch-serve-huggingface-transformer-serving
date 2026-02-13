"""Model archive (MAR) creation utilities for TorchServe.

Wraps the torch-model-archiver CLI to package model artifacts, handler,
configuration, and extra files into a .mar archive.
"""

import logging
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


def create_model_archive(
    model_name: str,
    version: str = "1.0",
    serialized_file: Optional[str] = None,
    handler: str = "src/inference/transformer_handler.py",
    config_file: Optional[str] = None,
    extra_files: Optional[List[str]] = None,
    export_path: str = "./model_store",
    requirements_file: Optional[str] = None,
    force: bool = False,
) -> Path:
    """Create a TorchServe Model Archive (.mar) file.

    Args:
        model_name: Name for the model archive (used as the MAR filename).
        version: Model version string.
        serialized_file: Path to model weights (.safetensors, .pt, .bin).
        handler: Path to the inference handler script.
        config_file: Path to model-config.yaml.
        extra_files: List of additional file paths to include (e.g., config.json,
            index_to_name.json).
        export_path: Directory where the .mar file will be created.
        requirements_file: Path to a requirements.txt for the handler.
        force: Overwrite existing archive if True.

    Returns:
        Path to the created .mar file.

    Raises:
        FileNotFoundError: If required files do not exist.
        RuntimeError: If torch-model-archiver fails.
    """
    export_dir = Path(export_path)
    export_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "torch-model-archiver",
        "--model-name", model_name,
        "--version", version,
        "--handler", handler,
        "--export-path", str(export_dir),
    ]

    if serialized_file:
        if not Path(serialized_file).exists():
            raise FileNotFoundError(f"Serialized file not found: {serialized_file}")
        cmd.extend(["--serialized-file", serialized_file])

    if config_file:
        if not Path(config_file).exists():
            raise FileNotFoundError(f"Config file not found: {config_file}")
        cmd.extend(["--config-file", config_file])

    if extra_files:
        for f in extra_files:
            if not Path(f).exists():
                raise FileNotFoundError(f"Extra file not found: {f}")
        cmd.extend(["--extra-files", ",".join(extra_files)])

    if requirements_file:
        cmd.extend(["-r", requirements_file])

    if force:
        cmd.append("--force")

    logger.info("Creating model archive: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"torch-model-archiver failed (exit code {result.returncode}):\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}"
        )

    mar_path = export_dir / f"{model_name}.mar"
    logger.info("Model archive created: %s", mar_path)
    return mar_path
