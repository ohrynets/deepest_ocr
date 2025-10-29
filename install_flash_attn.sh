#!/bin/bash
# Script to install flash-attn with required flags using uv

echo "Installing flash-attn==2.7.3 using uv..."
echo "This may take several minutes as it builds from source."
echo ""

uv pip install flash-attn==2.7.3 --no-build-isolation

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ flash-attn installed successfully!"
else
    echo ""
    echo "✗ flash-attn installation failed."
    echo "This is optional but recommended for better performance."
    echo "You can try running without it, but the model may use a slower attention implementation."
    exit 1
fi
