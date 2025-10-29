# DeepSeek OCR

A Python package for running the DeepSeek OCR LLM model locally using the `uv` package manager.

## Features

- Local inference using DeepSeek-OCR model from Hugging Face
- Support for CUDA, CPU, and Apple Silicon (MPS) devices
- Batch processing capabilities
- Command-line interface
- Configuration via environment variables or code
- Type hints and modern Python practices

## Requirements

- Python >= 3.10 (tested on Python 3.12.9)
- CUDA 11.8+ (for GPU support)
- NVIDIA GPU with >= 16GB VRAM (recommended: L4 or A100)
- uv package manager

## Installation

### 1. Install uv (if not already installed)

```bash
# On macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# On Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone or navigate to the project directory

```bash
cd deepseek_ocr
```

### 3. Create a virtual environment and install dependencies

```bash
# Create virtual environment
uv venv

# Activate virtual environment
# On Linux/macOS:
source .venv/bin/activate
# On Windows:
.venv\Scripts\activate

# Install core dependencies (torch 2.6.0, transformers 4.46.3, etc.)
uv pip install -e .

# Install flash-attention (REQUIRED for DeepSeek-OCR)
# This step takes several minutes as it builds from source
./install_flash_attn.sh

# Or manually:
uv pip install flash-attn==2.7.3 --no-build-isolation
```

### 4. Configure environment variables

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env with your preferred settings
```

## Important Notes

**Flash Attention:** The DeepSeek-OCR model REQUIRES `flash-attn==2.7.3` to work properly. Without it, you'll get import errors like `cannot import name 'LlamaFlashAttention2'`. The installation takes time because it builds from source and requires CUDA to be properly configured.

**Dependencies:** This project uses specific versions:
- `torch==2.6.0`
- `transformers==4.46.3`
- `tokenizers==0.20.3`
- `flash-attn==2.7.3`

These versions have been tested and verified to work with DeepSeek-OCR.

## Configuration

Edit the `.env` file to customize settings:

```bash
# Model Configuration
MODEL_NAME=deepseek-ai/DeepSeek-OCR
MODEL_CACHE_DIR=./models

# Device Configuration
DEVICE=cuda  # Options: cuda, cpu, mps

# Generation Parameters
MAX_NEW_TOKENS=512
TEMPERATURE=0.7
TOP_P=0.95

# Application Settings
LOG_LEVEL=INFO
```

## Usage

### Python API

#### Basic Usage

```python
from deepseek_ocr import DeepSeekOCR, Config

# Create configuration
config = Config(
    model_name="deepseek-ai/DeepSeek-OCR",
    device="cuda",
    max_new_tokens=512,
)

# Initialize OCR service
ocr = DeepSeekOCR(config)

# Load model
ocr.load_model()

# Process image
result = ocr.process_image(
    "path/to/image.jpg",
    prompt="Extract all text from this image."
)

print(result)

# Unload model
ocr.unload_model()
```

#### Batch Processing

```python
from pathlib import Path
from deepseek_ocr import DeepSeekOCR

# Initialize OCR
ocr = DeepSeekOCR()
ocr.load_model()

# Get list of images
image_paths = list(Path("images/").glob("*.jpg"))

# Process batch
results = ocr.process_batch(
    image_paths,
    prompt="Extract all text from this image."
)

for image_path, result in zip(image_paths, results):
    print(f"{image_path}: {result}")

ocr.unload_model()
```

### Command Line Interface

```bash
# Basic usage
python -m deepseek_ocr.cli path/to/image.jpg

# Custom prompt
python -m deepseek_ocr.cli path/to/image.jpg --prompt "Extract text and preserve formatting"

# Save output to file
python -m deepseek_ocr.cli path/to/image.jpg --output result.txt

# JSON output
python -m deepseek_ocr.cli path/to/image.jpg --json

# Specify device
python -m deepseek_ocr.cli path/to/image.jpg --device cpu

# Custom generation parameters
python -m deepseek_ocr.cli path/to/image.jpg --max-tokens 1024 --temperature 0.5
```

## Examples

The `examples/` directory contains sample scripts:

- `basic_usage.py` - Simple single image processing
- `batch_processing.py` - Processing multiple images

Run examples:

```bash
python examples/basic_usage.py
python examples/batch_processing.py
```

## Development

### Install development dependencies

```bash
uv pip install -e ".[dev]"
```

### Run tests

```bash
pytest tests/
```

### Code formatting

```bash
# Format code
black src/

# Lint code
ruff check src/
```

### Type checking

```bash
mypy src/
```

## Project Structure

```
deepseek_ocr/
├── src/
│   └── deepseek_ocr/
│       ├── __init__.py          # Package initialization
│       ├── config.py            # Configuration management
│       ├── ocr_service.py       # Main OCR service
│       └── cli.py               # Command-line interface
├── examples/
│   ├── basic_usage.py           # Basic usage example
│   └── batch_processing.py      # Batch processing example
├── tests/
│   ├── __init__.py
│   └── test_config.py           # Configuration tests
├── pyproject.toml               # Project configuration
├── .env.example                 # Example environment variables
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Model Information

This project uses the [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR) model from Hugging Face. The model will be automatically downloaded on first use and cached locally in the directory specified by `MODEL_CACHE_DIR`.

## Troubleshooting

### CUDA out of memory

If you encounter CUDA out of memory errors:
- Reduce `max_new_tokens`
- Use CPU instead: `device="cpu"` in config or `--device cpu` in CLI
- Process images one at a time instead of batch processing

### Model download issues

If model download fails:
- Check your internet connection
- Verify you have sufficient disk space
- Try manually downloading the model to the cache directory

### Import errors

Make sure you've activated the virtual environment:
```bash
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate     # Windows
```

## License

This project is provided as-is for local use. Please refer to the DeepSeek model license for terms regarding model usage.

## Contributing

Contributions are welcome! Please ensure:
- Code is formatted with Black
- Tests pass with pytest
- Type hints are included
- Documentation is updated

## References

- [DeepSeek-OCR Model](https://huggingface.co/deepseek-ai/DeepSeek-OCR)
- [uv Package Manager](https://github.com/astral-sh/uv)
- [Transformers Library](https://huggingface.co/docs/transformers/)
