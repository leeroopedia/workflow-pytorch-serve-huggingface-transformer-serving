"""Tests for configuration loading and validation."""

import os
import tempfile

import pytest
import yaml

from src.utils.config import load_config, get_handler_config, _validate_config


def _write_config(config_dict: dict) -> str:
    """Write a config dict to a temporary YAML file and return its path."""
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        yaml.dump(config_dict, f)
    return path


class TestLoadConfig:
    def test_load_valid_config(self):
        config = {
            "handler": {
                "model_name": "bert-base-uncased",
                "mode": "sequence_classification",
                "save_mode": "pretrained",
                "max_length": 150,
            }
        }
        path = _write_config(config)
        try:
            result = load_config(path)
            assert result["handler"]["model_name"] == "bert-base-uncased"
            assert result["handler"]["mode"] == "sequence_classification"
        finally:
            os.unlink(path)

    def test_load_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")

    def test_load_missing_handler_section_raises(self):
        path = _write_config({"minWorkers": 1})
        try:
            with pytest.raises(ValueError, match="handler"):
                load_config(path)
        finally:
            os.unlink(path)

    def test_load_invalid_mode_raises(self):
        config = {
            "handler": {
                "model_name": "bert",
                "mode": "invalid_mode",
                "save_mode": "pretrained",
                "max_length": 128,
            }
        }
        path = _write_config(config)
        try:
            with pytest.raises(ValueError, match="Unsupported mode"):
                load_config(path)
        finally:
            os.unlink(path)


class TestGetHandlerConfig:
    def test_defaults_applied(self):
        config = {
            "handler": {
                "model_name": "custom-model",
                "mode": "token_classification",
                "save_mode": "pretrained",
                "max_length": 256,
            }
        }
        handler = get_handler_config(config)
        assert handler["model_name"] == "custom-model"
        assert handler["mode"] == "token_classification"
        # Defaults should be applied for missing fields
        assert handler["do_lower_case"] is True
        assert handler["BetterTransformer"] is False
        assert handler["model_parallel"] is False

    def test_overrides_defaults(self):
        config = {
            "handler": {
                "model_name": "roberta-base",
                "mode": "sequence_classification",
                "save_mode": "pretrained",
                "max_length": 512,
                "do_lower_case": False,
                "BetterTransformer": True,
            }
        }
        handler = get_handler_config(config)
        assert handler["do_lower_case"] is False
        assert handler["BetterTransformer"] is True
