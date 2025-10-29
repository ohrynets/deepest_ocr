"""Tests for configuration module."""

import os
from pathlib import Path

import pytest

from deepseek_ocr.config import Config


def test_default_config():
    """Test default configuration values."""
    config = Config()
    assert config.model_name == "deepseek-ai/DeepSeek-OCR"
    assert config.device in ["cuda", "cpu", "mps"]
    assert config.max_new_tokens == 512
    assert config.temperature == 0.7
    assert config.top_p == 0.95


def test_custom_config():
    """Test custom configuration values."""
    config = Config(
        model_name="custom-model",
        device="cpu",
        max_new_tokens=1024,
        temperature=0.5,
        top_p=0.9,
    )
    assert config.model_name == "custom-model"
    assert config.device == "cpu"
    assert config.max_new_tokens == 1024
    assert config.temperature == 0.5
    assert config.top_p == 0.9


def test_invalid_device():
    """Test that invalid device raises error."""
    with pytest.raises(ValueError):
        Config(device="invalid")


def test_from_dict():
    """Test creating config from dictionary."""
    config_dict = {
        "model_name": "test-model",
        "device": "cpu",
        "max_new_tokens": 256,
    }
    config = Config.from_dict(config_dict)
    assert config.model_name == "test-model"
    assert config.device == "cpu"
    assert config.max_new_tokens == 256


def test_cache_dir_creation(tmp_path):
    """Test that cache directory is created."""
    cache_dir = tmp_path / "test_cache"
    config = Config(model_cache_dir=str(cache_dir))
    assert Path(cache_dir).exists()
