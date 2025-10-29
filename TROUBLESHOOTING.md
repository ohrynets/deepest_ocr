# Troubleshooting Guide

## Common Issues and Solutions

### 1. ImportError: cannot import name 'LlamaFlashAttention2'

**Error:**
```
ImportError: cannot import name 'LlamaFlashAttention2' from 'transformers.models.llama.modeling_llama'
```

**Solution:**
This error occurs when `flash-attn` is not installed. DeepSeek-OCR requires flash-attention 2.7.3.

```bash
uv pip install flash-attn==2.7.3 --no-build-isolation
```

**Note:** This installation takes 5-10 minutes as it compiles from source.

---

### 2. CUDA Out of Memory

**Error:**
```
torch.cuda.OutOfMemoryError: CUDA out of memory
```

**Solutions:**

1. **Reduce batch size:** Process images one at a time instead of batches
2. **Reduce max_new_tokens:** Set a lower value (e.g., 256 instead of 512)
3. **Use CPU inference:** Set `device="cpu"` in your config (will be slower)
4. **Free GPU memory:** Make sure no other processes are using the GPU

```python
config = Config(
    device="cpu",  # or keep "cuda" if you have enough memory
    max_new_tokens=256,  # reduce from 512
)
```

---

### 3. flash-attn Installation Fails

**Error:**
```
error: failed to build `flash-attn`
```

**Common causes:**

1. **No CUDA/GPU:** flash-attn requires CUDA to compile
2. **Insufficient CUDA version:** Requires CUDA 11.8 or higher
3. **Missing build tools:** Need gcc/g++ compiler

**Solutions:**

Check CUDA version:
```bash
nvcc --version
# Should show CUDA 11.8 or higher
```

Install build tools (Ubuntu/Debian):
```bash
sudo apt-get update
sudo apt-get install build-essential
```

If flash-attn continues to fail and you don't have a GPU, you'll need to modify the model loading code to use a different attention implementation or run on a machine with proper CUDA support.

---

### 4. Wrong transformers/torch Version

**Error:**
```
AttributeError: module 'transformers' has no attribute 'X'
```

**Solution:**
Ensure you have the exact versions specified:

```bash
uv pip install torch==2.6.0 transformers==4.46.3 tokenizers==0.20.3
```

---

### 5. Model Download Fails

**Error:**
```
Connection error or timeout downloading model
```

**Solutions:**

1. **Check internet connection**
2. **Use a different mirror/proxy** if Hugging Face is blocked
3. **Manually download the model:**
   - Go to https://huggingface.co/deepseek-ai/DeepSeek-OCR
   - Download model files manually
   - Place in `./models/` directory

---

### 6. Warning about VIRTUAL_ENV mismatch

**Warning:**
```
warning: `VIRTUAL_ENV=/workspace/.venv` does not match the project environment path `.venv`
```

**Solution:**

This occurs when you have a parent virtual environment active. Either:

1. Deactivate the parent venv first:
```bash
deactivate
source deepseek_ocr/.venv/bin/activate
```

2. Use the `--active` flag with uv commands:
```bash
uv run --active examples/basic_usage.py
```

3. Or simply ignore it - it's just a warning

---

### 7. Permission Errors

**Error:**
```
Permission denied: './models/'
```

**Solution:**

Ensure the cache directory is writable:
```bash
mkdir -p models
chmod 755 models
```

Or change the cache location in `.env`:
```bash
MODEL_CACHE_DIR=/path/to/writable/directory
```

---

### 8. Import Errors After Installation

**Error:**
```
ModuleNotFoundError: No module named 'deepseek_ocr'
```

**Solution:**

Make sure you installed the package in editable mode:
```bash
uv pip install -e .
```

And ensure your virtual environment is activated:
```bash
source .venv/bin/activate
```

---

## Getting Help

If you encounter issues not listed here:

1. Check the model's official page: https://huggingface.co/deepseek-ai/DeepSeek-OCR
2. Check the GitHub issues: https://github.com/deepseek-ai/DeepSeek-OCR
3. Verify your Python version: `python --version` (should be 3.10+)
4. Verify your CUDA version: `nvcc --version` (should be 11.8+)
5. Check GPU memory: `nvidia-smi`

---

## System Requirements Check

Run this to verify your system meets the requirements:

```bash
# Check Python version
python --version

# Check CUDA
nvcc --version

# Check GPU
nvidia-smi

# Check installed packages
uv pip list | grep -E "torch|transformers|flash-attn"
```

Expected output:
- Python: 3.10 or higher
- CUDA: 11.8 or higher
- GPU: NVIDIA with >= 16GB VRAM
- torch: 2.6.0
- transformers: 4.46.3
- flash-attn: 2.7.3
