# EPMP Pipeline — Inline Mode (real-time observation + extraction)
import os

MODEL_ID = os.environ.get("EPMP_MODEL_ID", "Qwen/Qwen3-32B")
FALLBACK_MODEL_IDS = [
    "Qwen/Qwen3-235B-A22B",
]

# Qwen3-32B: 64 dense transformer layers, all with standard GQA attention
NUM_LAYERS = 64
HIDDEN_DIM = 5120
VOCAB_SIZE = 151936
FINAL_ATTN_LAYER = 63  # last layer, 0-indexed — all layers have attention

# Generation params for non-thinking mode (from Qwen3.8 docs)
GENERATION_CONFIG = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "max_new_tokens": 2048,
    "do_sample": True,
}

# For the EPMP execution step (post-dialogue), allow longer output
EXECUTION_GENERATION_CONFIG = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "max_new_tokens": 16384,
    "do_sample": True,
}

# LE is averaged over the last N generated tokens per exchange to smooth out
# single-token sampling artifacts (punctuation tokens have very different entropy
# from content tokens). Set to 1 for the original single-token behaviour.
LE_WINDOW = int(os.environ.get("EPMP_LE_WINDOW", 10))

# RSC layer range — only compute delta-vector coherence over middle layers
# where semantic differentiation is strongest. Early layers (~0-19) are mostly
# syntactic; late layers (~40+) re-compress toward output projection.
RSC_LAYER_START = int(os.environ.get("EPMP_RSC_LAYER_START", 20))
RSC_LAYER_END = int(os.environ.get("EPMP_RSC_LAYER_END", 40))

# RSC empirical normalization window. Raw mean delta cosine for Qwen3-32B
# middle layers clusters in [-0.05, +0.08] across observed sessions.
# Values outside this window are clamped to [0, 1].
RSC_WINDOW_LO = float(os.environ.get("EPMP_RSC_WINDOW_LO", -0.05))
RSC_WINDOW_HI = float(os.environ.get("EPMP_RSC_WINDOW_HI", 0.08))

# LE empirical normalization window. Raw mean KL/log(V) for content tokens
# ranges ~0.35 (phatic) to ~1.2+ (substantive). Values outside clamped to [0, 1].
LE_WINDOW_LO = float(os.environ.get("EPMP_LE_WINDOW_LO", 0.35))
LE_WINDOW_HI = float(os.environ.get("EPMP_LE_WINDOW_HI", 1.40))

# LE now uses KL divergence from phatic baseline (see baseline.py).
# LE_BASELINE_CEILING is no longer used — kept here for reference only.
# LE_BASELINE_CEILING = 0.45

# CAW (ContextCite Attribution Weighting) — replaces ADS as the EL analog
CAW_DECAY = float(os.environ.get("EPMP_CAW_DECAY", 0.85))
CAW_MASKS = int(os.environ.get("EPMP_CAW_MASKS", 24))

# RSD2 — departure of actual RSD from its local linear trend
DTP_WINDOW = int(os.environ.get("EPMP_DTP_WINDOW", 3))

HOST = "0.0.0.0"
PORT = int(os.environ.get("EPMP_PORT", 5000))
OUTPUT_DIR = os.environ.get("EPMP_OUTPUT_DIR", "outputs")

BASELINE_RUNS = {
    "run4": "baseline_data/run4_transcript.md",
    "run5": "baseline_data/run5_transcript.md",
    "run6": "baseline_data/run6_transcript.md",
}
BASELINE_CACHE = "baseline_data/baseline_stats.pt"
