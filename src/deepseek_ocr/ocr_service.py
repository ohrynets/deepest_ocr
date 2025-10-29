"""DeepSeek OCR Service for text extraction from images."""

import logging
from pathlib import Path
from typing import Optional, Union

import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

from .config import Config

logger = logging.getLogger(__name__)


class DeepSeekOCR:
    """DeepSeek OCR model wrapper for local inference."""

    def __init__(self, config: Optional[Config] = None):
        """
        Initialize DeepSeek OCR.

        Args:
            config: Configuration object. If None, uses default Config.
        """
        self.config = config or Config()
        self._setup_logging()
        self.model = None
        self.tokenizer = None
        self._device = self._get_device()

    def _setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=getattr(logging, self.config.log_level),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )

    def _get_device(self) -> torch.device:
        """Get the appropriate device for inference."""
        if self.config.device == "cuda" and torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
        elif self.config.device == "mps" and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Using Apple Silicon MPS device")
        else:
            device = torch.device("cpu")
            logger.info("Using CPU device")
        return device

    def load_model(self):
        """Load the DeepSeek OCR model and tokenizer."""
        if self.model is not None:
            logger.info("Model already loaded")
            return

        logger.info(f"Loading model: {self.config.model_name}")
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_name,
                cache_dir=self.config.model_cache_dir,
                trust_remote_code=True,
            )

            # Load model (DeepSeek-OCR is a VLM, use AutoModel)
            self.model = AutoModel.from_pretrained(
                self.config.model_name,
                cache_dir=self.config.model_cache_dir,
                _attn_implementation="flash_attention_2",
                trust_remote_code=True,
                use_safetensors=True,
            )
            self.model = self.model.eval()
            if self._device.type == "cuda":
                self.model = self.model.cuda().to(torch.bfloat16)
            else:
                self.model = self.model.to(self._device)

            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def process_image(
        self,
        image_path: Union[str, Path],
        prompt: str = "<image>\n<|grounding|>Convert the document to markdown. ",
        output_path: Optional[Union[str, Path]] = None,
        base_size: int = 1024,
        image_size: int = 640,
        crop_mode: bool = True,
        save_results: bool = False,
        test_compress: bool = True,
    ) -> str:
        """
        Process an image and extract text using OCR.

        Args:
            image_path: Path to the image file
            prompt: Instruction prompt for the model. Default uses grounding mode for markdown conversion.
            output_path: Optional output directory for saving results
            base_size: Base size for image processing (default 1024)
            image_size: Image size parameter (default 640)
            crop_mode: Enable crop mode for better handling of large images
            save_results: Save results to output_path
            test_compress: Enable compression testing

        Returns:
            Extracted text/markdown from the image
        """
        if self.model is None or self.tokenizer is None:
            self.load_model()

        logger.info(f"Processing image: {image_path}")

        try:
            # Use the model's infer method
            result = self.model.infer(
                self.tokenizer,
                prompt=prompt,
                image_file=str(image_path),
                output_path=str(output_path) if output_path else None,
                base_size=base_size,
                image_size=image_size,
                crop_mode=crop_mode,
                save_results=save_results,
                test_compress=test_compress,
            )

            logger.info("Text extraction completed")
            return result

        except Exception as e:
            logger.error(f"Error during inference: {e}")
            raise

    def process_batch(
        self,
        image_paths: list[Union[str, Path]],
        prompt: str = "Extract all text from this image.",
        **kwargs,
    ) -> list[str]:
        """
        Process multiple images in batch.

        Args:
            image_paths: List of paths to image files
            prompt: Instruction prompt for the model
            **kwargs: Additional generation parameters

        Returns:
            List of extracted texts
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.process_image(image_path, prompt, **kwargs)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing {image_path}: {e}")
                results.append(f"ERROR: {str(e)}")
        return results

    def unload_model(self):
        """Unload the model from memory."""
        if self.model is not None:
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            logger.info("Model unloaded")
