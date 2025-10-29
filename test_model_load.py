"""Test script to verify model loading works correctly."""

from deepseek_ocr import Config, DeepSeekOCR

def main():
    """Test model loading."""
    print("=" * 60)
    print("DeepSeek OCR Model Loading Test")
    print("=" * 60)

    # Create configuration
    config = Config(
        model_name="deepseek-ai/DeepSeek-OCR",
        device="cuda",
        max_new_tokens=512,
    )

    print(f"\nConfiguration:")
    print(f"  Model: {config.model_name}")
    print(f"  Device: {config.device}")
    print(f"  Max tokens: {config.max_new_tokens}")
    print(f"  Cache dir: {config.model_cache_dir}")

    # Initialize OCR service
    print("\nInitializing OCR service...")
    ocr = DeepSeekOCR(config)

    # Load the model
    print("\nLoading model (this may take a while on first run)...")
    print("The model will be downloaded and cached locally.")

    try:
        ocr.load_model()
        print("\n✓ Model loaded successfully!")
        print(f"  Model type: {type(ocr.model).__name__}")
        print(f"  Device: {next(ocr.model.parameters()).device}")

        # Unload model
        print("\nUnloading model...")
        ocr.unload_model()
        print("✓ Model unloaded successfully!")

        print("\n" + "=" * 60)
        print("Test completed successfully!")
        print("=" * 60)
        print("\nYou can now use the examples:")
        print("  python examples/basic_usage.py")
        print("  python examples/batch_processing.py")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("\nPlease check:")
        print("  1. flash-attn is installed: uv pip list | grep flash-attn")
        print("  2. CUDA is available: nvidia-smi")
        print("  3. Check TROUBLESHOOTING.md for more help")
        raise

if __name__ == "__main__":
    main()
