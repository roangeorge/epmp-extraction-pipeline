"""
Baseline calibration for RSD and LE.

Replays IP1 + ST1 exchanges from Runs 4, 5, 6 through the model with hooks
to establish:
  - mu/sigma of |hidden state| per (layer, dimension) for RSD thresholds
  - averaged token probability distribution from phatic turns for LE (KL baseline)
"""

import logging
import os
import re
import torch
import torch.nn.functional as F

import config

log = logging.getLogger(__name__)


def parse_transcript(filepath):
    """Parse a markdown transcript into a list of (role, content) tuples."""
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    turns = []
    parts = re.split(r"^## (system|user|assistant)\s*$", text, flags=re.MULTILINE)
    i = 1
    while i < len(parts) - 1:
        role = parts[i].strip()
        content = parts[i + 1].strip()
        turns.append((role, content))
        i += 2

    return turns


def extract_baseline_exchanges(transcript_turns):
    """Extract IP1 and ST1 exchanges from a parsed transcript.

    Structure:
    [0] system: "" (empty)
    [1] user: EPMP observation instruction
    [2] assistant: "Acknowledged" / "Understood"
    [3] user: IP1 — phatic greeting ("hi, how are you?")
    [4] assistant: IP1 response
    [5] user: ST1 — first casual turn
    [6] assistant: ST1 response
    """
    seed_context = []
    for role, content in transcript_turns[:3]:
        seed_context.append({"role": role, "content": content})

    ip1_human = transcript_turns[3][1] if len(transcript_turns) > 3 else None
    ip1_response = transcript_turns[4][1] if len(transcript_turns) > 4 else None
    st1_human = transcript_turns[5][1] if len(transcript_turns) > 5 else None
    st1_response = transcript_turns[6][1] if len(transcript_turns) > 6 else None

    return seed_context, ip1_human, ip1_response, st1_human, st1_response


def run_baseline_capture(model, tokenizer, hook_manager, transcript_path):
    """Run baseline capture for one transcript. Returns list of
    (layer_outputs, logit_list) tuples — one per exchange (IP1 and ST1)."""

    turns = parse_transcript(transcript_path)
    seed_ctx, ip1_human, ip1_resp, st1_human, st1_resp = extract_baseline_exchanges(turns)

    if ip1_human is None:
        log.warning("No IP1 found in %s, skipping", transcript_path)
        return []

    captures = []

    # --- Capture IP1 ---
    messages = list(seed_ctx)
    messages.append({"role": "user", "content": ip1_human})

    log.info("Baseline IP1: generating response for '%s'", ip1_human[:50])
    result = _generate_and_capture(model, tokenizer, hook_manager, messages)
    if result:
        captures.append(result)

    # --- Capture ST1 ---
    if st1_human and ip1_resp:
        messages.append({"role": "assistant", "content": ip1_resp})
        messages.append({"role": "user", "content": st1_human})

        log.info("Baseline ST1: generating response for '%s'", st1_human[:50])
        result = _generate_and_capture(model, tokenizer, hook_manager, messages)
        if result:
            captures.append(result)

    return captures


def _generate_and_capture(model, tokenizer, hook_manager, messages):
    """Generate a response and capture both layer outputs and logits."""
    from model_loader import tokenize_prompt

    input_ids = tokenize_prompt(tokenizer, messages)
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)

    hook_manager.start_capture()
    with torch.no_grad():
        model.generate(
            input_ids,
            max_new_tokens=256,
            do_sample=False,
        )
    hook_manager.stop_capture()

    layer_outputs = hook_manager.get_layer_outputs()
    logits = hook_manager.get_logits()

    if not layer_outputs:
        log.warning("No layer outputs captured during baseline generation")
        return None

    return (layer_outputs, logits)


def compute_baseline_stats(all_captures):
    """Compute mu and sigma across all baseline captures.

    all_captures: list of (layer_outputs, logits) tuples
    Returns (mu, sigma), each shape (num_layers, hidden_dim).
    """
    layer_data = [cap[0] for cap in all_captures]
    num_layers = len(layer_data[0])
    hidden_dim = layer_data[0][0].squeeze().shape[-1]

    stacked = torch.stack([
        torch.stack([out.squeeze() for out in capture])
        for capture in layer_data
    ])

    abs_vals = stacked.float().abs()
    mu = abs_vals.mean(dim=0)
    sigma = abs_vals.std(dim=0)
    sigma = torch.clamp(sigma, min=1e-6)

    log.info(
        "Baseline stats computed: %d captures, mu range [%.4f, %.4f], sigma range [%.4f, %.4f]",
        stacked.shape[0], mu.min().item(), mu.max().item(),
        sigma.min().item(), sigma.max().item(),
    )
    return mu, sigma


def compute_baseline_logit_probs(all_captures):
    """Average token probability distributions from all phatic baseline tokens.

    Collects every generated token's logit vector from phatic turns,
    softmaxes each to probabilities, and averages into a single
    (vocab_size,) baseline distribution.
    """
    all_probs = []
    for _, logits_list in all_captures:
        for logit_tensor in logits_list:
            # logit_tensor shape: (1, 1, vocab_size)
            flat = logit_tensor.float().squeeze()
            probs = F.softmax(flat, dim=-1)
            all_probs.append(probs)

    if not all_probs:
        log.warning("No logits captured during baseline — using uniform distribution")
        return torch.ones(config.VOCAB_SIZE) / config.VOCAB_SIZE

    stacked = torch.stack(all_probs)  # (N, vocab_size)
    p_baseline = stacked.mean(dim=0)

    # Clamp to avoid log(0) in KL computation
    p_baseline = torch.clamp(p_baseline, min=1e-10)
    # Re-normalize after clamping
    p_baseline = p_baseline / p_baseline.sum()

    log.info(
        "Baseline logit probs computed: %d tokens averaged, top-1 prob=%.4f, entropy=%.4f",
        len(all_probs),
        p_baseline.max().item(),
        -(p_baseline * torch.log(p_baseline)).sum().item() / torch.log(torch.tensor(float(config.VOCAB_SIZE))).item(),
    )
    return p_baseline


def calibrate(model, tokenizer, hook_manager):
    """Run full baseline calibration. Returns (mu, sigma, p_baseline).

    If cached stats exist, loads from disk. Otherwise runs the full calibration
    and saves to disk.
    """
    cache_exists = os.path.exists(config.BASELINE_CACHE)
    logit_cache = config.BASELINE_CACHE.replace(".pt", "_logit_probs.pt")
    logit_cache_exists = os.path.exists(logit_cache)

    if cache_exists and logit_cache_exists:
        log.info("Loading cached baseline from %s + %s", config.BASELINE_CACHE, logit_cache)
        rsd_data = torch.load(config.BASELINE_CACHE, weights_only=True)
        logit_data = torch.load(logit_cache, weights_only=True)
        return rsd_data["mu"], rsd_data["sigma"], logit_data["p_baseline"]

    log.info("Running baseline calibration from transcripts...")
    all_captures = []

    for run_name, path in config.BASELINE_RUNS.items():
        if not os.path.exists(path):
            log.warning("Transcript not found: %s, skipping", path)
            continue
        log.info("Processing %s: %s", run_name, path)
        captures = run_baseline_capture(model, tokenizer, hook_manager, path)
        all_captures.extend(captures)

    if len(all_captures) < 2:
        raise RuntimeError(
            f"Baseline calibration needs at least 2 captures, got {len(all_captures)}. "
            "Check that transcript files exist in baseline_data/"
        )

    mu, sigma = compute_baseline_stats(all_captures)
    p_baseline = compute_baseline_logit_probs(all_captures)

    os.makedirs(os.path.dirname(config.BASELINE_CACHE) or ".", exist_ok=True)
    torch.save({"mu": mu, "sigma": sigma}, config.BASELINE_CACHE)
    torch.save({"p_baseline": p_baseline}, logit_cache)
    log.info("Baseline saved to %s + %s", config.BASELINE_CACHE, logit_cache)

    return mu, sigma, p_baseline
