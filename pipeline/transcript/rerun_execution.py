#!/usr/bin/env python3
"""
Standalone script to re-run the EPMP execution step on an existing transcript.

Usage:
    python3 rerun_execution.py <transcript.md> [output_dir]

Loads the model, runs the execution prompt against the transcript,
and saves observation.json + raw output.
"""

import json
import logging
import os
import re
import sys

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("rerun")


def strip_seed_prompt(transcript_text):
    """Remove the seed prompt exchange from the transcript.

    The seed prompt (Exchange 1) contains 'Acknowledge with a single word'
    which causes the execution model to respond with 'Understood.' instead
    of generating the observation JSON. Strip it.
    """
    # Find where Exchange 2 starts and take everything from there
    match = re.search(r"(## Exchange 2\b.*)", transcript_text, re.DOTALL)
    if match:
        log.info("Stripped seed prompt (Exchange 1) from transcript")
        return match.group(1)

    # Alternative format: look for the second ## user header
    lines = transcript_text.split("\n")
    user_count = 0
    cut_idx = 0
    for i, line in enumerate(lines):
        if line.strip().startswith("**user**") or line.strip() == "## user":
            user_count += 1
            if user_count == 2:
                cut_idx = i
                break

    if cut_idx > 0:
        log.info("Stripped seed prompt from transcript (alt format, line %d)", cut_idx)
        return "\n".join(lines[cut_idx:])

    log.warning("Could not identify seed prompt in transcript — using full text")
    return transcript_text


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 rerun_execution.py <transcript.md> [output_dir]")
        sys.exit(1)

    transcript_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "rerun_output"

    os.makedirs(output_dir, exist_ok=True)

    log.info("Reading transcript from %s", transcript_path)
    with open(transcript_path, "r", encoding="utf-8") as f:
        transcript_text = f.read()

    # Strip the header lines and seed prompt
    transcript_text = strip_seed_prompt(transcript_text)

    log.info("Transcript: %d chars", len(transcript_text))

    import config
    from model_loader import load_model_and_tokenizer
    from hooks import HookManager
    from baseline import calibrate
    from execution import run_execution

    log.info("Loading model...")
    model, tokenizer = load_model_and_tokenizer()

    log.info("Setting up hooks...")
    hook_mgr = HookManager(model)
    hook_mgr.register()

    log.info("Running baseline calibration...")
    mu, sigma, p_baseline = calibrate(model, tokenizer, hook_mgr)
    hook_mgr.set_baseline(p_baseline)

    # Disable hook capture during execution — we don't need scalar
    # extraction for the execution step, just the JSON output
    hook_mgr.stop_capture()

    log.info("Running execution step...")
    observation_data, raw_output = run_execution(model, tokenizer, transcript_text)

    # Save outputs
    raw_path = os.path.join(output_dir, "observation_raw.txt")
    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(raw_output)
    log.info("Saved raw output: %s (%d chars)", raw_path, len(raw_output))

    if observation_data:
        json_path = os.path.join(output_dir, "observation.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(observation_data, f, indent=2, ensure_ascii=False)
        log.info("Saved observation.json: %s", json_path)

        entries = observation_data.get("entries", [])
        observations = observation_data.get("observations", [])
        log.info("Entries: %d, Observations: %d", len(entries), len(observations))
    else:
        log.error("No JSON parsed from execution output. Raw output saved to %s", raw_path)
        log.error("First 500 chars: %s", raw_output[:500])

    log.info("Done. Output in %s", output_dir)


if __name__ == "__main__":
    main()
