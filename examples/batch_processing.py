"""Batch processing example for DeepSeek OCR."""

from pathlib import Path

from deepseek_ocr import Config, DeepSeekOCR


def main():
    """Demonstrate batch OCR processing."""
    # Create configuration
    config = Config(
        model_name="deepseek-ai/DeepSeek-OCR",
        device="cuda",
        max_new_tokens=512,
    )

    # Initialize OCR service
    ocr = DeepSeekOCR(config)

    # Load the model
    print("Loading model...")
    ocr.load_model()

    # Define directory with images
    image_dir = Path("path/to/image/directory")

    if image_dir.exists():
        # Get all image files
        image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
        image_paths = [
            p for p in image_dir.iterdir() if p.suffix.lower() in image_extensions
        ]

        if image_paths:
            print(f"\nFound {len(image_paths)} images")
            print("Processing batch...")

            # Process all images
            results = ocr.process_batch(
                image_paths, prompt="Extract all text from this image."
            )

            # Display results
            for image_path, result in zip(image_paths, results):
                print(f"\n{'=' * 60}")
                print(f"Image: {image_path.name}")
                print("=" * 60)
                print(result)
        else:
            print(f"No images found in {image_dir}")
    else:
        print(f"Directory not found: {image_dir}")
        print("Please update the image_dir variable with a valid directory path.")

    # Unload model
    ocr.unload_model()
    print("\n\nBatch processing completed. Model unloaded.")


if __name__ == "__main__":
    main()
