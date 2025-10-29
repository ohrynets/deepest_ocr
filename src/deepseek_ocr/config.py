"""Configuration management for DeepSeek OCR."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class Config:
    """Configuration for DeepSeek OCR."""

    # Model settings
    model_name: str = os.getenv("MODEL_NAME", "deepseek-ai/DeepSeek-OCR")
    model_cache_dir: str = os.getenv("MODEL_CACHE_DIR", "./models")

    # Device settings
    device: Literal["cuda", "cpu", "mps"] = os.getenv("DEVICE", "cuda")

    # Generation parameters
    max_new_tokens: int = int(os.getenv("MAX_NEW_TOKENS", "512"))
    temperature: float = float(os.getenv("TEMPERATURE", "0.7"))
    top_p: float = float(os.getenv("TOP_P", "0.95"))

    # Application settings
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    def __post_init__(self):
        """Validate and setup configuration."""
        # Create cache directory if it doesn't exist
        Path(self.model_cache_dir).mkdir(parents=True, exist_ok=True)

        # Validate device
        if self.device not in ["cuda", "cpu", "mps"]:
            raise ValueError(f"Invalid device: {self.device}")

    @classmethod
    def from_dict(cls, config_dict: dict) -> "Config":
        """Create Config from dictionary."""
        return cls(**config_dict)
