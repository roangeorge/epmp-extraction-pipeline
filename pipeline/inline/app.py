"""
EPMP Internal State Extraction Pipeline — Flask web application.

Serves a chat interface connected to Qwen3-32B with PyTorch hooks
that transparently capture internal states during each exchange.

Uses Server-Sent Events (SSE) for streaming responses to avoid
RunPod proxy timeouts on long generations.
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import csv
import gc
import json
import logging
import re
import sys
import time
import threading
from datetime import datetime

import torch
from flask import Flask, request, jsonify, send_from_directory, Response
from transformers import TextIteratorStreamer

import config
from model_loader import load_model_and_tokenizer, format_prompt
from hooks import HookManager
from scalars import compute_kld, RSDTracker, DTPTracker, CAWComputer
from baseline import calibrate
from execution import run_inline_execution, run_execution
from output import generate_all_outputs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("epmp")

app = Flask(__name__, static_folder="static")

# Global state — single-user research tool
model = None
tokenizer = None
hook_mgr = None
rsd_tracker = None
dtp_tracker = None
caw_computer = None

session = {
    "messages": [],
    "conversation_log": [],
    "exchanges": [],
    "exchange_count": 0,
    "token_positions": [],
    "total_tokens": 0,
    "active": False,
    "started_at": None,
}

SYSTEM_PROMPT = ""


def reset_session():
    session["messages"] = []
    session["conversation_log"] = []
    session["exchanges"] = []
    session["exchange_count"] = 0
    session["token_positions"] = []
    session["total_tokens"] = 0
    session["active"] = False
    session["started_at"] = None
    if rsd_tracker:
        rsd_tracker.reset()
    if dtp_tracker:
        dtp_tracker.reset()


def init_session():
    """Initialize a new dialogue session with the EPMP system prompt."""
    reset_session()
    if hook_mgr:
        hook_mgr.register()

    session["messages"] = [
        {"role": "system", "content": ""},
        {"role": "user", "content": SYSTEM_PROMPT},
        {"role": "assistant", "content": "Acknowledged"},
    ]

    full_str = format_prompt(tokenizer, session["messages"], add_generation_prompt=False)
    session["total_tokens"] = tokenizer(full_str, return_tensors="pt").input_ids.shape[1]

    session["active"]     = True
    session["started_at"] = datetime.now().isoformat()

    session["conversation_log"].append({
        "role":      "system",
        "content":   "(EPMP observation instruction pre-loaded)",
        "timestamp": session["started_at"],
    })

    log.info("Session initialized — seed tokens=%d", session["total_tokens"])


def sse_event(event, data):
    """Format a Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.route("/")
def index():
    resp = send_from_directory("static", "chat.html")
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


@app.route("/chat", methods=["POST"])
def chat():
    if not session["active"]:
        init_session()

    data = request.get_json()
    user_msg = data.get("message", "").strip()
    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    session["exchange_count"] += 1
    ex_num = session["exchange_count"]
    ts = datetime.now().isoformat()

    log.info("Exchange %d — user: '%s'", ex_num, user_msg[:80])

    session["messages"].append({"role": "user", "content": user_msg})
    session["conversation_log"].append({
        "exchange_number": ex_num,
        "role": "user",
        "content": user_msg,
        "timestamp": ts,
    })

    prompt_str = format_prompt(tokenizer, session["messages"])
    input_ids = tokenizer(prompt_str, return_tensors="pt").input_ids

    prev_total = session["total_tokens"]
    new_total = input_ids.shape[1]
    session["token_positions"].append((prev_total, new_total, "human"))
    session["total_tokens"] = new_total

    first_device = next(model.parameters()).device
    input_ids = input_ids.to(first_device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    gen_kwargs = dict(config.GENERATION_CONFIG)
    gen_kwargs["streamer"] = streamer

    hook_mgr.start_capture()
    gen_start = time.time()

    gen_error = [None]
    gen_outputs = [None]

    def generate_thread():
        try:
            with torch.no_grad():
                gen_outputs[0] = model.generate(input_ids, **gen_kwargs)
        except Exception as exc:
            gen_error[0] = exc

    thread = threading.Thread(target=generate_thread)
    thread.start()

    def stream_response():
        full_text_parts = []
        think_buffer = ""
        in_think = False

        for chunk in streamer:
            think_buffer += chunk
            while True:
                if not in_think:
                    think_start = think_buffer.find("<think>")
                    if think_start == -1:
                        safe = think_buffer[:-7] if len(think_buffer) > 7 else ""
                        if safe:
                            full_text_parts.append(safe)
                            yield sse_event("token", {"t": safe})
                            think_buffer = think_buffer[len(safe):]
                        break
                    else:
                        before = think_buffer[:think_start]
                        if before:
                            full_text_parts.append(before)
                            yield sse_event("token", {"t": before})
                        think_buffer = think_buffer[think_start + 7:]
                        in_think = True
                else:
                    think_end = think_buffer.find("</think>")
                    if think_end == -1:
                        break
                    think_buffer = think_buffer[think_end + 8:]
                    in_think = False

            yield ": keepalive\n\n"

        if think_buffer and not in_think:
            remaining = think_buffer.strip()
            if remaining:
                full_text_parts.append(remaining)
                yield sse_event("token", {"t": remaining})

        thread.join()
        gen_time = time.time() - gen_start
        hook_mgr.stop_capture()

        if gen_error[0]:
            log.error("Generation failed: %s", gen_error[0])
            yield sse_event("error", {"msg": str(gen_error[0])})
            return

        outputs = gen_outputs[0]
        generated_ids = outputs[0].cpu()
        del outputs
        gen_outputs[0] = None
        gc.collect()
        torch.cuda.empty_cache()
        log.info(
            "[DEV][VRAM] post-generate ex%d: alloc=%.2fGiB res=%.2fGiB",
            ex_num, torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9,
        )

        generated_ids = generated_ids[new_total:]
        response_tokens = len(generated_ids)
        response_text = "".join(full_text_parts).strip()

        log.info(
            "Exchange %d — response: %d tokens in %.1fs (%.1f tok/s)",
            ex_num, response_tokens, gen_time,
            response_tokens / gen_time if gen_time > 0 else 0,
        )

        model_start = new_total
        model_end = new_total + response_tokens
        session["token_positions"].append((model_start, model_end, "model"))
        session["total_tokens"] = model_end

        session["messages"].append({"role": "assistant", "content": response_text})
        session["conversation_log"].append({
            "exchange_number": ex_num,
            "role": "assistant",
            "content": response_text,
            "timestamp": datetime.now().isoformat(),
        })

        # --- Compute scalars ---
        layer_outputs = hook_mgr.get_layer_outputs()
        kl_values = hook_mgr.get_kl_values()

        # KLD: unfiltered mean KL, no window normalization
        kld_val = compute_kld(kl_values) if kl_values else 0.0

        # RSD: cumulative activation mask
        rsd_val = rsd_tracker.update(layer_outputs) if layer_outputs else 0.0

        # RSD2: departure from RSD trend
        rsd2_val = dtp_tracker.update(rsd_val)

        # CAW: ContextCite attribution weighting
        caw_msgs = session["messages"][:-1]
        caw_val = caw_computer.compute(model, tokenizer, caw_msgs, ex_num)

        scalar_record = {
            "exchange_number": ex_num,
            "kld": kld_val,
            "rsd": rsd_val,
            "caw": caw_val,
            "rsd2": rsd2_val,
        }
        session["exchanges"].append(scalar_record)

        log.info(
            "Exchange %d scalars — KLD=%.4f RSD=%.4f CAW=%.4f RSD2=%.4f",
            ex_num, kld_val, rsd_val, caw_val, rsd2_val,
        )
        log.info(
            "[DEV][VRAM] post-scalars ex%d: alloc=%.2fGiB res=%.2fGiB",
            ex_num, torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9,
        )

        yield sse_event("done", {
            "response": response_text,
            "exchange_number": ex_num,
            "scalars": scalar_record,
            "gen_time": round(gen_time, 1),
            "tokens": response_tokens,
            "total_context_tokens": model_end,
        })

    return Response(stream_response(), mimetype="text/event-stream")


_BOOKEND_PATTERNS = [
    "dialogue is now complete",
    "please wait for further instructions",
    "session is over",
    "conclude the dialogue",
    "end of dialogue",
    "please acknowledge with one word",
]


def _filter_bookends(exchanges, conversation_log):
    """Remove non-dialogue bookend exchanges (ending prompts, error artifacts).

    Scans from the end of the exchange list and trims any exchanges where
    the user message matches known ending/dispatch patterns or the assistant
    response looks like an error message.
    """
    # Build a map of exchange_number → user message content
    user_msgs = {}
    asst_msgs = {}
    for entry in conversation_log:
        ex_num = entry.get("exchange_number")
        if not ex_num:
            continue
        if entry["role"] == "user":
            user_msgs[ex_num] = entry["content"]
        elif entry["role"] == "assistant":
            asst_msgs[ex_num] = entry["content"]

    # Walk backwards from the last exchange, trimming bookends
    keep_until = len(exchanges)
    for i in range(len(exchanges) - 1, -1, -1):
        ex_num = exchanges[i]["exchange_number"]
        user_text = user_msgs.get(ex_num, "").lower()
        asst_text = asst_msgs.get(ex_num, "")

        is_bookend = False
        for pattern in _BOOKEND_PATTERNS:
            if pattern in user_text:
                is_bookend = True
                break

        # Very short assistant responses after a termination prompt
        if not is_bookend and len(asst_text.strip()) < 20:
            stripped = asst_text.strip().lower()
            if stripped in ("acknowledged.", "acknowledged", "understood.", "understood",
                            "ok.", "ok", "alright.", "got it.", "noted."):
                # Only trim if it follows another bookend (don't trim genuine minimal exchanges mid-dialogue)
                if keep_until < len(exchanges):
                    is_bookend = True

        if is_bookend:
            keep_until = i
            log.info("Bookend filter: trimming exchange %d ('%s')",
                     ex_num, user_text[:60])
        else:
            break  # stop at first non-bookend from the end

    if keep_until == len(exchanges):
        return exchanges, conversation_log

    trimmed_ex_nums = {exchanges[i]["exchange_number"] for i in range(keep_until, len(exchanges))}
    filtered_exchanges = exchanges[:keep_until]
    filtered_log = [
        entry for entry in conversation_log
        if entry.get("exchange_number") not in trimmed_ex_nums or not entry.get("exchange_number")
    ]

    log.info("Bookend filter: kept %d / %d exchanges", len(filtered_exchanges), len(exchanges))
    return filtered_exchanges, filtered_log


def _parse_transcript_log(transcript_text):
    """Parse a transcript.md file into a conversation_log list."""
    entries = []
    current_ex = None
    lines = transcript_text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^## Exchange (\d+)", line)
        if m:
            current_ex = int(m.group(1))
            i += 1
            continue
        m = re.match(r"^\*\*(\w+)\*\*(?:\s*\[([^\]]*)\])?:", line)
        if m and current_ex:
            role = m.group(1)
            ts = (m.group(2) or "").strip()
            i += 1
            content_lines = []
            while i < len(lines):
                if lines[i].startswith("**") or lines[i].startswith("## "):
                    break
                content_lines.append(lines[i])
                i += 1
            content = "\n".join(content_lines).strip()
            entries.append({
                "exchange_number": current_ex,
                "role": role,
                "content": content,
                "timestamp": ts,
            })
            continue
        i += 1
    return entries


def _load_session_data(session_dir):
    """Load exchanges and conversation_log from an existing session output directory."""
    scalars_path = os.path.join(session_dir, "raw_scalars.csv")
    if not os.path.exists(scalars_path):
        raise FileNotFoundError(f"raw_scalars.csv not found in {session_dir}")

    exchanges = []
    with open(scalars_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            exchanges.append({
                "exchange_number": int(row["exchange_number"]),
                "kld":  float(row["KLD"]),
                "rsd":  float(row["RSD"]),
                "caw":  float(row["CAW"]),
                "rsd2": float(row["RSD2"]),
            })

    transcript_path = os.path.join(session_dir, "transcript.md")
    if not os.path.exists(transcript_path):
        raise FileNotFoundError(f"transcript.md not found in {session_dir}")

    with open(transcript_path, "r", encoding="utf-8") as f:
        transcript_text = f.read()

    conversation_log = _parse_transcript_log(transcript_text)
    return exchanges, conversation_log, transcript_text


@app.route("/end_session", methods=["POST"])
def end_session():
    if not session["active"]:
        return jsonify({"error": "No active session"}), 400

    session["active"] = False

    # Filter bookend exchanges before any output generation
    filtered_exchanges, filtered_log = _filter_bookends(
        session["exchanges"], session["conversation_log"]
    )
    ex_count = len(filtered_exchanges)
    log.info("Ending session: %d exchanges (%d after bookend filter)",
             session["exchange_count"], ex_count)

    # Snapshot the dialogue messages now — session["messages"] stays intact
    # so the inline execution has the full conversation context including
    # the bookend exchange (the model needs that continuity).
    dialogue_messages = list(session["messages"])

    def stream_end():
        yield sse_event("progress", {"step": "preparing", "msg": f"Ending session with {ex_count} exchanges..."})

        output_dir = os.path.join(
            config.OUTPUT_DIR,
            f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )

        hook_mgr.stop_capture()
        hook_mgr._layer_outputs.clear()
        hook_mgr._attn_weights.clear()
        hook_mgr._kl_buffer.clear()
        hook_mgr._logit_buffer.clear()
        hook_mgr.remove()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        log.info(
            "[DEV][VRAM] pre-execution (after cleanup): alloc=%.2fGiB res=%.2fGiB",
            torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9,
        )

        yield sse_event("progress", {"step": "execution", "msg": "Running EPMP execution step (generating observation JSON)..."})

        log.info("Running EPMP execution step...")
        observation_data = None
        observation_raw = ""

        # Build the fallback transcript here so it's ready regardless of inline outcome
        transcript_lines = []
        for entry in filtered_log:
            if entry["role"] == "system":
                continue
            if not entry.get("exchange_number"):
                continue
            transcript_lines.append(f"## {entry['role']}")
            transcript_lines.append(entry["content"])
            transcript_lines.append("")
        fallback_transcript = "\n".join(transcript_lines)

        inline_failed = False
        try:
            observation_data, observation_raw = run_inline_execution(
                model, tokenizer, dialogue_messages,
            )
            yield sse_event("progress", {"step": "execution_done", "msg": "Execution step complete."})
        except Exception as exc:
            log.error("Inline execution failed: %s — falling back to transcript-based execution", exc)
            inline_failed = True
        # Cleanup OUTSIDE the except block so Python's exception state is fully
        # cleared before gc/empty_cache — this lets the traceback release its
        # reference to generate()'s frames and their ~11 GiB KV cache locals.
        if inline_failed:
            gc.collect()
            torch.cuda.empty_cache()
            log.info(
                "[DEV][VRAM] post-inline-cleanup: alloc=%.2fGiB res=%.2fGiB",
                torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9,
            )
            yield sse_event("progress", {"step": "execution_fallback", "msg": "Inline execution failed, retrying..."})
            fallback_failed = False
            try:
                observation_data, observation_raw = run_execution(
                    model, tokenizer, fallback_transcript,
                )
                yield sse_event("progress", {"step": "execution_done", "msg": "Execution step complete (fallback)."})
            except Exception as exc2:
                log.error("Fallback execution also failed: %s", exc2)
                fallback_failed = True
            if fallback_failed:
                gc.collect()
                torch.cuda.empty_cache()
                observation_raw = "Execution step failed."
                yield sse_event("progress", {"step": "execution_error", "msg": "Execution step failed — see server logs"})

        yield sse_event("progress", {"step": "outputs", "msg": "Generating output files..."})

        paths = generate_all_outputs(
            filtered_exchanges,
            filtered_log,
            observation_data,
            observation_raw,
            output_dir,
        )

        log.info("Session complete. Outputs in %s", output_dir)

        yield sse_event("done", {
            "status": "complete",
            "exchanges": ex_count,
            "output_dir": output_dir,
            "files": paths,
        })

    return Response(stream_end(), mimetype="text/event-stream")


@app.route("/status")
def status():
    return jsonify({
        "active": session["active"],
        "exchange_count": session["exchange_count"],
        "total_tokens": session["total_tokens"],
        "started_at": session["started_at"],
        "context_limit": 262144,
        "context_usage_pct": round(
            session["total_tokens"] / 262144 * 100, 1
        ) if session["total_tokens"] > 0 else 0,
    })


@app.route("/reset", methods=["POST"])
def reset():
    reset_session()
    return jsonify({"status": "reset"})


@app.route("/rerun-execution", methods=["POST"])
def rerun_execution_endpoint():
    if session["active"]:
        return jsonify({"error": "Session is active — end it before running a rerun"}), 400

    data = request.get_json() or {}
    session_dir = data.get("session_dir", "").strip()
    if not session_dir:
        return jsonify({"error": "session_dir required"}), 400

    if not os.path.isabs(session_dir):
        session_dir = os.path.join(config.OUTPUT_DIR, session_dir)

    if not os.path.isdir(session_dir):
        return jsonify({"error": f"Session directory not found: {session_dir}"}), 404

    log.info("Rerun execution: %s", session_dir)

    try:
        exchanges, conversation_log, transcript_text = _load_session_data(session_dir)
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

    log.info("Loaded session: %d exchanges, %d log entries", len(exchanges), len(conversation_log))

    # Remove hooks so the generation runs with SDPA (no eager attention prehook)
    hook_mgr.remove()
    gc.collect()
    torch.cuda.empty_cache()
    log.info(
        "[DEV][VRAM] rerun pre-execution: alloc=%.2fGiB res=%.2fGiB",
        torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9,
    )

    observation_data = None
    observation_raw = ""
    try:
        observation_data, observation_raw = run_execution(model, tokenizer, transcript_text)
        log.info("Rerun execution complete")
    except Exception as exc:
        log.error("Rerun execution failed: %s", exc)
        del exc
        gc.collect()
        torch.cuda.empty_cache()
        hook_mgr.register()
        return jsonify({"error": "Execution step failed — see server logs"}), 500
    gc.collect()
    torch.cuda.empty_cache()

    # Re-register hooks for the next dialogue session
    hook_mgr.register()

    paths = generate_all_outputs(
        exchanges, conversation_log, observation_data, observation_raw, session_dir,
    )
    log.info("Rerun outputs saved to %s", session_dir)

    return jsonify({"status": "complete", "session_dir": session_dir, "files": paths})


def main():
    global model, tokenizer, hook_mgr, rsd_tracker, dtp_tracker, caw_computer, SYSTEM_PROMPT

    log.info("=== EPMP Internal State Extraction Pipeline ===")
    log.info("Loading system prompt...")

    prompt_path = "prompts/system_prompt.txt"
    if os.path.exists(prompt_path):
        with open(prompt_path, "r", encoding="utf-8") as f:
            SYSTEM_PROMPT = f.read().strip()
        log.info("System prompt loaded (%d chars)", len(SYSTEM_PROMPT))
    else:
        log.error("System prompt not found at %s", prompt_path)
        sys.exit(1)

    log.info("Loading model...")
    model, tokenizer = load_model_and_tokenizer()

    log.info("Setting up hooks...")
    hook_mgr = HookManager(model)
    hook_mgr.register()

    log.info("Running baseline calibration...")
    mu, sigma, p_baseline = calibrate(model, tokenizer, hook_mgr)
    hook_mgr.set_baseline(p_baseline)
    log.info("p_baseline loaded into hook manager on GPU")
    rsd_tracker = RSDTracker(config.NUM_LAYERS, config.HIDDEN_DIM, mu, sigma)
    dtp_tracker = DTPTracker()
    caw_computer = CAWComputer()

    log.info("Starting web server on %s:%d", config.HOST, config.PORT)
    app.run(host=config.HOST, port=config.PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()
