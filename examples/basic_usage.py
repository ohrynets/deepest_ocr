"""Basic usage example for DeepSeek OCR."""

from pathlib import Path

from deepseek_ocr import Config, DeepSeekOCR


def main():
    """Demonstrate basic OCR usage."""
    # Create configuration
    config = Config(
        model_name="deepseek-ai/DeepSeek-OCR",
        device="cuda",  # or "cpu" or "mps"
        max_new_tokens=512,
    )

    # Initialize OCR service
    ocr = DeepSeekOCR(config)

    # Load the model
    print("Loading model...")
    ocr.load_model()

    # Process a single image
    image_path = "path/to/your/image.jpg"
    if Path(image_path).exists():
        print(f"\nProcessing image: {image_path}")
        result = ocr.process_image(
            image_path, prompt="Extract all text from this image and format it clearly."
        )
        print("\nExtracted text:")
        print("-" * 50)
        print(result)
        print("-" * 50)
    else:
        print(f"Image not found: {image_path}")
        print("Please update the image_path variable with a valid image path.")

    # Unload model
    ocr.unload_model()
    print("\nModel unloaded.")


if __name__ == "__main__":
    main()
