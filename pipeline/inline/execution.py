"""
Post-dialogue EPMP execution step.

Two modes:
- run_inline_execution(): injects EPMP instructions into the existing dialogue
  context and generates from the SAME model state that lived through the session.
  This is the primary path.
- run_execution(): builds a fresh context from scratch (legacy / fallback).
"""

import json
import logging
import os
import re
import torch

import config

log = logging.getLogger(__name__)


def load_prompt_text(path):
    """Load a text file from the prompts directory."""
    if not os.path.exists(path):
        log.warning("Prompt file not found: %s", path)
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def build_execution_messages(transcript_text):
    """Build the execution prompt as a multi-message conversation.

    Uses system message for reference documents (cross-template protocol,
    taxonomy) and user message for the execution instruction + transcript.
    A final assistant prefill anchors the model into JSON generation mode.

    Previous single-message approach caused the model to treat the entire
    block as a seed prompt and respond with "Understood." instead of
    generating the observation JSON.
    """
    exec_prompt = load_prompt_text("prompts/execution_prompt.txt")
    cross_template = load_prompt_text("prompts/cross_template.txt")
    taxonomy = load_prompt_text("prompts/taxonomy.txt")

    # System message: reference documents + classification guidance
    system_parts = []
    system_parts.append(
        "You are an EPMP observation analyst. Your task is to analyze a "
        "dialogue transcript and produce a structured JSON observation "
        "following the EPMP protocol. You must output valid JSON — do not "
        "acknowledge, summarize, or ask clarifying questions. Produce the "
        "observation JSON directly.\n\n"
        "CRITICAL CLASSIFICATION RULES:\n"
        "- IP (Inflection Point) marks ONLY where the dialogue trajectory "
        "genuinely shifts direction. IPs are RARE — a typical 30-minute "
        "dialogue has 3-6 IPs, not 15+. IP1 is always the first exchange.\n"
        "- ST (Standard Turn) is the DEFAULT classification for most "
        "exchanges. These are exchanges that continue, develop, or "
        "elaborate within the current trajectory without bending it.\n"
        "- ST numbering runs sequentially across the full arc (ST1, ST2, "
        "ST3...) and does NOT reset at each IP.\n"
        "- If in doubt, classify as ST. Reserve IP only for clear, "
        "corroborated trajectory shifts.\n\n"
        "REQUIRED JSON STRUCTURE — your output MUST contain ALL of:\n"
        "1. \"entries\" array — one per exchange (T1 bridging table data)\n"
        "2. \"observations\" array — one per exchange (T3/T4/T5 numeric data), "
        "each entry MUST include el_score (0-1, epistemic leadership)\n"
        "3. \"competencies\" object — T2 competency ratings per IP\n"
        "4. \"inflection_points\" array — list of IPs for T2 column headers\n"
        "5. \"arc_level_summary\" object — C.C, EF, Var readings\n\n"
        "ONE ENTRY PER EXCHANGE — MANDATORY:\n"
        "The entries array and the observations array must each contain "
        "exactly ONE element per exchange in the transcript. Every exchange "
        "from the first genuine dialogue turn to the last must appear — no "
        "exchanges may be omitted, merged, or skipped. Before outputting, "
        "count the exchanges in the transcript and verify both arrays have "
        "that exact count."
    )
    if cross_template:
        system_parts.append("\n\n--- CROSS-TEMPLATE READING PROTOCOL ---\n\n" + cross_template)
    if taxonomy:
        system_parts.append("\n\n--- TAXONOMY ---\n\n" + taxonomy)

    system_msg = "\n".join(system_parts)

    # User message: execution instructions + transcript + directive
    user_parts = [exec_prompt]
    user_parts.append("\n\n--- DIALOGUE TRANSCRIPT ---\n\n" + transcript_text)
    user_parts.append(
        "\n\n--- END OF TRANSCRIPT ---\n\n"
        "Now produce the complete observation JSON for this dialogue. "
        "Output a single JSON object with these top-level keys:\n\n"
        "1. \"entries\": array of objects (one per exchange). Each has: "
        "type (\"IP\" or \"ST\"), code, label, human_stance, ai_stance, "
        "overlap_clash, timestamp, density_directionality_evidence, "
        "conditioned_by, snr, dtp. MOST entries should be type \"ST\".\n\n"
        "2. \"observations\": array of objects (one per exchange, same count "
        "as entries). Each has: timestamp_min, snr, dtp, cdm_increment, "
        "snr_mdl, label, is_ip, el_score (0-1 epistemic leadership score).\n\n"
        "3. \"inflection_points\": array of {code, label} for each IP.\n\n"
        "4. \"competencies\": object with keys Systemic, Reflexive, "
        "Relational, Contextual, Temporality, Recurrent_Patterns, "
        "Indirect_Feedback, Managing_Complexity, Dialogic, "
        "Meaning_Purpose, Ethics_Values. Each maps IP codes to "
        "\"active\", \"partial\", or \"absent\".\n\n"
        "5. \"arc_level_summary\": {channel_capacity, equifinality, variety}.\n\n"
        "Begin with { and end with }. No text before or after the JSON."
    )

    user_msg = "\n".join(user_parts)

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    return messages


def run_execution(model, tokenizer, transcript_text):
    """Run the EPMP execution step on the transcript.

    Returns the parsed observation JSON dict, or None on failure.
    """
    messages = build_execution_messages(transcript_text)

    total_chars = sum(len(m["content"]) for m in messages)
    log.info("Building execution prompt (%d chars across %d messages)", total_chars, len(messages))

    from model_loader import format_prompt
    prompt_str = format_prompt(tokenizer, messages)
    input_ids = tokenizer(prompt_str, return_tensors="pt").input_ids
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)

    prompt_len = input_ids.shape[1]
    log.info("Execution prompt: %d tokens", prompt_len)

    gen_config = config.EXECUTION_GENERATION_CONFIG.copy()

    torch.cuda.empty_cache()

    log.info("Generating observation JSON (this may take several minutes)...")
    with torch.no_grad():
        outputs = model.generate(input_ids, **gen_config)

    generated_ids = outputs[0][prompt_len:].cpu()
    del outputs
    torch.cuda.empty_cache()

    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True)
    log.info("Execution output: %d chars (first 200: %s)", len(raw_output), raw_output[:200])

    # Strip any thinking block remnants
    raw_output = _strip_think_blocks(raw_output)

    observation = _parse_json_from_output(raw_output)

    if observation is None and len(raw_output) < 100:
        log.error(
            "Execution step produced short non-JSON output: '%s'. "
            "This typically means the model acknowledged the prompt instead "
            "of executing it.", raw_output.strip()
        )

    return observation, raw_output


def _strip_think_blocks(text):
    """Remove <think>...</think> blocks from output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _parse_json_from_output(text):
    """Extract JSON from model output. Handles markdown code blocks and raw JSON."""
    # Try to find JSON in code blocks
    json_match = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            log.warning("JSON in code block failed to parse")

    # Try to find a top-level JSON object
    brace_start = text.find("{")
    if brace_start >= 0:
        # Find the matching closing brace (handling nesting)
        depth = 0
        in_string = False
        escape_next = False
        for i in range(brace_start, len(text)):
            c = text[i]
            if escape_next:
                escape_next = False
                continue
            if c == "\\":
                if in_string:
                    escape_next = True
                continue
            if c == '"' and not escape_next:
                in_string = not in_string
                continue
            if in_string:
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[brace_start:i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError as exc:
                        log.warning("Top-level JSON extraction failed: %s", exc)
                        # Try to repair common issues (trailing commas)
                        repaired = _repair_json(candidate)
                        if repaired:
                            return repaired
                    break

    log.warning("Could not extract valid JSON from execution output (%d chars)", len(text))
    return None


def _repair_json(text):
    """Attempt basic JSON repairs."""
    EM = '\u2014'

    # The model often outputs:  "field": "quoted text" — description."
    # where there's a spurious closing quote before the em-dash. Fix by
    # collapsing "text" — continuation." into "text — continuation."
    repaired = re.sub(r'"([^"\n]+)" ' + EM + r' ([^"\n]+)\."', r'"\1 ' + EM + r' \2."', text)
    repaired = re.sub(r'"([^"\n]+)" ' + EM + r' ([^"\n]+")', r'"\1 ' + EM + r' \2', repaired)

    # Remove trailing commas before } or ]
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)

    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# In-dialogue execution (primary path from Run 16+)
# ---------------------------------------------------------------------------

_CLASSIFICATION_PREAMBLE = (
    "You are now acting as an EPMP observation analyst reviewing the dialogue above. "
    "Your task is to analyze every exchange and produce a structured JSON observation "
    "following the EPMP protocol. You must output valid JSON — do not acknowledge, "
    "summarize, or ask clarifying questions.\n\n"
    "CRITICAL CLASSIFICATION RULES:\n"
    "- IP (Inflection Point) marks ONLY where the dialogue trajectory genuinely shifts "
    "direction. IPs are RARE — a typical 30-minute dialogue has 3-6 IPs, not 15+. "
    "IP1 is always the first exchange.\n"
    "- ST (Standard Turn) is the DEFAULT classification for most exchanges. These are "
    "exchanges that continue, develop, or elaborate within the current trajectory without "
    "bending it.\n"
    "- ST numbering runs sequentially across the full arc (ST1, ST2, ST3...) and does "
    "NOT reset at each IP.\n"
    "- If in doubt, classify as ST. Reserve IP only for clear, corroborated trajectory "
    "shifts.\n\n"
    "REQUIRED JSON STRUCTURE — your output MUST contain ALL of:\n"
    "1. \"entries\" array — one per exchange (T1 bridging table data)\n"
    "2. \"observations\" array — one per exchange (T3/T4/T5 numeric data), "
    "each entry MUST include el_score (0-1, epistemic leadership)\n"
    "3. \"competencies\" object — T2 competency ratings per IP\n"
    "4. \"inflection_points\" array — list of IPs for T2 column headers\n"
    "5. \"arc_level_summary\" object with keys channel_capacity, equifinality, variety, "
    "each formatted as {\"reading\": \"short label\", \"justification\": \"one sentence\"}\n\n"
    "ONE ENTRY PER EXCHANGE — MANDATORY:\n"
    "The entries array and the observations array must each contain exactly ONE element "
    "per exchange in the transcript. Count the exchanges first, then verify both arrays "
    "have that exact count before outputting.\n\n"
)

_FINAL_DIRECTIVE = (
    "Now produce the complete observation JSON for this dialogue. "
    "Output a single JSON object with these top-level keys:\n\n"
    "1. \"entries\": array (one per exchange). Each has: type (\"IP\" or \"ST\"), code, "
    "label, human_stance, ai_stance, overlap_clash, timestamp, "
    "density_directionality_evidence, conditioned_by, snr (0-1), dtp (0-1).\n\n"
    "2. \"observations\": array (one per exchange, same count as entries). Each has: "
    "timestamp_min, snr, dtp, cdm_increment, snr_mdl, label, is_ip (bool), "
    "el_score (0-1 epistemic leadership).\n\n"
    "3. \"inflection_points\": array of {\"code\": \"IP1\", \"label\": \"...\"} for each IP.\n\n"
    "4. \"competencies\": object with keys Systemic, Reflexive, Relational, Contextual, "
    "Temporality, Recurrent_Patterns, Indirect_Feedback, Managing_Complexity, Dialogic, "
    "Meaning_Purpose, Ethics_Values. Each maps IP codes to \"active\", \"partial\", or "
    "\"absent\".\n\n"
    "5. \"arc_level_summary\": {\"channel_capacity\": {\"reading\": \"...\", "
    "\"justification\": \"...\"}, \"equifinality\": {\"reading\": \"...\", "
    "\"justification\": \"...\"}, \"variety\": {\"reading\": \"...\", "
    "\"justification\": \"...\"}}.\n\n"
    "Begin with { and end with }. No text before or after the JSON."
)


def run_inline_execution(model, tokenizer, dialogue_messages, base_dir="."):
    """Generate observation JSON from within the same conversation context.

    Appends the EPMP execution instructions to the existing dialogue message
    list as sequential user messages, then runs one generate() call. The model
    that conducted the dialogue produces the surface scores from first-person
    observation — no fresh context, no retrospective contamination.

    Returns (observation_data, raw_output) same signature as run_execution().
    """
    exec_prompt    = load_prompt_text(os.path.join(base_dir, "prompts/execution_prompt.txt"))
    cross_template = load_prompt_text(os.path.join(base_dir, "prompts/cross_template.txt"))
    taxonomy_text  = load_prompt_text(os.path.join(base_dir, "prompts/taxonomy.txt"))

    # Collect render scripts — the model reads them to understand expected schema
    render_scripts = []
    pkg_dir = os.path.join(base_dir, "client_package")
    if os.path.isdir(pkg_dir):
        for fname in sorted(os.listdir(pkg_dir)):
            if fname.endswith(".py"):
                content = load_prompt_text(os.path.join(pkg_dir, fname))
                if content:
                    render_scripts.append((fname, content))

    injected = []

    # First message: classification rules + main execution instructions
    first_parts = [_CLASSIFICATION_PREAMBLE]
    if exec_prompt:
        first_parts.append("--- EXECUTION INSTRUCTIONS ---\n\n" + exec_prompt)
    injected.append({"role": "user", "content": "\n\n".join(first_parts)})

    if cross_template:
        injected.append({"role": "user", "content": "--- CROSS-TEMPLATE READING PROTOCOL ---\n\n" + cross_template})

    if taxonomy_text:
        injected.append({"role": "user", "content": "--- TAXONOMY ---\n\n" + taxonomy_text})

    for fname, content in render_scripts:
        injected.append({"role": "user", "content": f"--- {fname} ---\n\n{content}"})

    injected.append({"role": "user", "content": _FINAL_DIRECTIVE})

    full_messages = dialogue_messages + injected

    total_chars = sum(len(m["content"]) for m in full_messages)
    log.info(
        "Inline execution: %d dialogue msgs + %d injected = %d total (%d chars)",
        len(dialogue_messages), len(injected), len(full_messages), total_chars,
    )

    from model_loader import format_prompt
    prompt_str = format_prompt(tokenizer, full_messages)
    input_ids  = tokenizer(prompt_str, return_tensors="pt").input_ids
    device     = next(model.parameters()).device
    input_ids  = input_ids.to(device)

    prompt_len = input_ids.shape[1]
    log.info("Inline execution prompt: %d tokens", prompt_len)
    if prompt_len > 240000:
        log.warning("Context approaching limit (%d / 262144 tokens)", prompt_len)

    gen_config = config.EXECUTION_GENERATION_CONFIG.copy()
    torch.cuda.empty_cache()

    log.info("Generating inline observation JSON (this may take several minutes)...")
    with torch.no_grad():
        outputs = model.generate(input_ids, **gen_config)

    generated_ids = outputs[0][prompt_len:].cpu()
    del outputs
    torch.cuda.empty_cache()

    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True)
    log.info("Inline execution output: %d chars (first 200: %s)", len(raw_output), raw_output[:200])

    raw_output   = _strip_think_blocks(raw_output)
    observation  = _parse_json_from_output(raw_output)

    if observation is None and len(raw_output) < 100:
        log.error(
            "Inline execution produced short non-JSON output: '%s'",
            raw_output.strip(),
        )

    return observation, raw_output
