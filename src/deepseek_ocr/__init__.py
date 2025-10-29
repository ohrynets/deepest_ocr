"""DeepSeek OCR - Local OCR using DeepSeek LLM model."""

from .ocr_service import DeepSeekOCR
from .config import Config

__version__ = "0.1.0"
__all__ = ["DeepSeekOCR", "Config"]
