#!/bin/bash
# EPMP Pipeline — Launch Script
#
# Environment variables (optional):
#   EPMP_MODEL_ID  — HuggingFace model ID (default: Qwen/Qwen3-32B)
#   EPMP_PORT      — Web server port (default: 5000)
#   EPMP_OUTPUT_DIR — Output directory (default: outputs)

set -e

cd "$(dirname "$0")"

echo "=== EPMP Internal State Extraction Pipeline ==="
echo "Model:  ${EPMP_MODEL_ID:-Qwen/Qwen3-32B}"
echo "Port:   ${EPMP_PORT:-5000}"
echo "Output: ${EPMP_OUTPUT_DIR:-outputs}"
echo ""

# Set HuggingFace cache to a local directory if not set
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"

python3 app.py
