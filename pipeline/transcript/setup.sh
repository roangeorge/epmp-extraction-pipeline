#!/bin/bash
# EPMP Pipeline — GPU Instance Setup
# Run this on a fresh GPU instance before launching the pipeline.

set -e

MODEL_ID="${EPMP_MODEL_ID:-Qwen/Qwen3-32B}"

echo "=== EPMP Pipeline Setup ==="
echo "Target model: $MODEL_ID"

# Check GPU
echo "Checking GPU..."
nvidia-smi || { echo "ERROR: No GPU detected."; exit 1; }

GPU_COUNT=$(nvidia-smi -L | wc -l)
echo "Found $GPU_COUNT GPU(s)"

# Install Python dependencies
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Download model tokenizer
echo "Pre-downloading model tokenizer..."
python3 -c "
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('$MODEL_ID', trust_remote_code=True)
print('Tokenizer downloaded successfully')
print(f'Vocab size: {tok.vocab_size}')
"

# Verify prompt files exist
echo "Checking prompt files..."
for f in prompts/system_prompt.txt prompts/execution_prompt.txt; do
    if [ ! -f "$f" ]; then
        echo "WARNING: Missing $f"
    else
        echo "  OK: $f"
    fi
done

# Verify baseline transcripts
echo "Checking baseline transcripts..."
for f in baseline_data/run4_transcript.md baseline_data/run5_transcript.md baseline_data/run6_transcript.md; do
    if [ ! -f "$f" ]; then
        echo "WARNING: Missing $f"
    else
        echo "  OK: $f"
    fi
done

echo ""
echo "=== Setup complete ==="
echo "To start the pipeline: bash run.sh"
echo ""
echo "First launch will download the full model weights (~64 GB for Qwen3-32B BF16)."
echo "This takes 10-20 minutes depending on bandwidth. Cached for subsequent runs."
