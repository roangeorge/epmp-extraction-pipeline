# EPMP Internal State Extraction Pipeline — Inline Mode

Captures internal states from Qwen3-32B during a live human-AI dialogue, reduces them to scalar values, and outputs correspondence tables comparing internal states against EPMP surface outputs.

This version uses inline execution. The model observes the dialogue arc in real time via the seed prompt. After the dialogue ends, the execution step formats the accumulated observation data into structured JSON. The transcript serves as temporal ground truth (timestamps), not the source of observation data. If inline execution fails (e.g. insufficient VRAM), the pipeline falls back to transcript-based execution automatically.

## Requirements

- 1x NVIDIA GPU with 96GB+ VRAM (RTX PRO 6000, H100 SXM, etc.)
- Python 3.10+
- CUDA-capable GPU drivers

The inline mode requires the full dialogue context plus execution instructions to fit in VRAM simultaneously. For Qwen3-32B, this needs ~90GB VRAM for a 20-exchange dialogue.

## Quick Start

```bash
# 1. Set up the environment
bash setup.sh

# 2. Launch the pipeline
bash run.sh

# 3. Open the chat interface
# Navigate to http://<instance-ip>:5000 in your browser
```

First launch downloads the model (~64 GB for BF16), which takes 10-20 minutes depending on bandwidth. The model is cached for subsequent runs.

## How to Use

1. Open the chat interface in your browser
2. Type your messages naturally — the model will respond
3. Internal states are captured transparently on every exchange
4. The status bar shows exchange count, token usage, and context percentage
5. Scalar values (KLD, RSD, CAW, RSD2) appear below each model response
6. When the dialogue is complete, click "End Session"
7. The pipeline runs the EPMP execution step and generates all output files
8. Output files appear in the `outputs/` directory

## Output Files

Each session generates a timestamped directory in `outputs/` containing:

| File | Description |
|------|-------------|
| `raw_scalars.csv` | Per-exchange scalar values: KLD, RSD, CAW, RSD2 |
| `correspondence_table_1.csv` | DTP/CDM crossing track |
| `correspondence_table_2.csv` | EL/SNR track |
| `observation.json` | EPMP observation JSON from the execution step |
| `transcript.md` | Full dialogue transcript with exchange numbers and timestamps |
| `internal_state_trajectories.png` | Scalar trajectory graph over time |
| `T1_bridging_table_p1-pN.png` | Bridging table (multi-page) |
| `T2_competency_table.png` | UGF competency ratings |
| `T3_snr_dtp_cdm.png` | SNR/DTP/CDM trajectory graph |
| `T4_leadership.png` | Epistemic leadership curve |
| `T5_phase_space.png` | Phase space plot (SNR vs DTP) |

## Configuration

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `EPMP_MODEL_ID` | `Qwen/Qwen3-32B` | HuggingFace model ID |
| `EPMP_PORT` | `5000` | Web server port |
| `EPMP_OUTPUT_DIR` | `outputs` | Output directory |
| `HF_HOME` | `/workspace/.cache/huggingface` | HuggingFace cache directory |

## Baseline Calibration

The pipeline automatically calibrates RSD baselines from Runs 4, 5, and 6 transcripts on first launch. Calibration results are cached in `baseline_data/baseline_stats.pt`. Delete this file to force re-calibration.

## Technical Notes

- Qwen3-32B runs in non-thinking mode natively via `enable_thinking=False`
- All 64 layers are dense transformer layers with standard GQA attention (64 Q heads, 8 KV heads)
- Internal states are captured at the final generated token per exchange
- Generation uses standard HuggingFace transformers (not vLLM) to enable PyTorch hook access
- `attn_implementation="eager"` is used for post-softmax attention weight extraction
- The 131K token context window supports dialogues of 20-30+ exchanges
