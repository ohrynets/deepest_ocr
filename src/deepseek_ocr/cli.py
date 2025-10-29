"""Command-line interface for DeepSeek OCR."""

import argparse
import json
import sys
from pathlib import Path

from .config import Config
from .ocr_service import DeepSeekOCR


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="DeepSeek OCR - Extract text from images")
    parser.add_argument("image_path", type=str, help="Path to the image file")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Extract all text from this image.",
        help="Custom prompt for the model",
    )
    parser.add_argument("--output", type=str, help="Output file path (optional)")
    parser.add_argument("--model-name", type=str, help="Override model name")
    parser.add_argument("--device", type=str, choices=["cuda", "cpu", "mps"], help="Device to use")
    parser.add_argument("--max-tokens", type=int, help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, help="Nucleus sampling parameter")
    parser.add_argument("--json", action="store_true", help="Output as JSON")

    args = parser.parse_args()

    # Validate image path
    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"Error: Image file not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    # Build config
    config_dict = {}
    if args.model_name:
        config_dict["model_name"] = args.model_name
    if args.device:
        config_dict["device"] = args.device
    if args.max_tokens:
        config_dict["max_new_tokens"] = args.max_tokens
    if args.temperature:
        config_dict["temperature"] = args.temperature
    if args.top_p:
        config_dict["top_p"] = args.top_p

    config = Config(**config_dict) if config_dict else Config()

    # Initialize OCR
    ocr = DeepSeekOCR(config)

    try:
        # Process image
        result = ocr.process_image(image_path, prompt=args.prompt)

        # Format output
        if args.json:
            output = json.dumps(
                {"image": str(image_path), "prompt": args.prompt, "result": result}, indent=2
            )
        else:
            output = result

        # Write output
        if args.output:
            output_path = Path(args.output)
            output_path.write_text(output)
            print(f"Result saved to: {output_path}")
        else:
            print(output)

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    finally:
        ocr.unload_model()


if __name__ == "__main__":
    main()
