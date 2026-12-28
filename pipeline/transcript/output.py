"""
Output file assembly.

Generates the 6 output files from a completed dialogue session:
1. raw_scalars.csv
2. correspondence_table_1.csv (DTP/CDM crossing track)
3. correspondence_table_2.csv (EL/SNR track)
4. observation.json
5. transcript.md
6. internal_state_trajectories.png
"""

import csv
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.interpolate import make_interp_spline

import config

log = logging.getLogger(__name__)


# --- Surface metric extraction from observation.json ---

_DENSITY_RANK = {"E.R": 0.35, "M.I": 0.55, "S": 0.75, "K.C": 0.95}
_DIRECTION_RANK = {"N.F": 0.30, "P.F": 0.45, "FF": 0.70, "2Cont": 0.95}


def _parse_evidence(evidence_str):
    """Parse density_directionality_evidence into per-party scores.

    Format: "H — E.R | P.F\nAI — M.I | FF"
    Returns (human_score, ai_score) each in [0, 1].
    """
    h_score, ai_score = 0.5, 0.5
    for line in evidence_str.split("\n"):
        line = line.strip()
        if not line:
            continue
        is_human = line.startswith("H")
        match = re.search(r"—\s*(.+)", line)
        if not match:
            continue
        body = match.group(1)
        parts = body.split("|")
        density_codes = [c.strip() for c in parts[0].split("·")] if len(parts) > 0 else []
        direction_codes = [c.strip() for c in parts[1].split("·")] if len(parts) > 1 else []

        d_vals = [_DENSITY_RANK.get(c, 0.4) for c in density_codes if c in _DENSITY_RANK]
        r_vals = [_DIRECTION_RANK.get(c, 0.4) for c in direction_codes if c in _DIRECTION_RANK]

        score = 0.5
        if d_vals or r_vals:
            d = max(d_vals) if d_vals else 0.4
            r = max(r_vals) if r_vals else 0.4
            score = d * 0.5 + r * 0.5

        if is_human:
            h_score = score
        else:
            ai_score = score

    return h_score, ai_score


def _derive_el(evidence_str):
    """Derive an EL (epistemic leadership) score from evidence codes."""
    h, ai = _parse_evidence(evidence_str)
    total = h + ai
    if total == 0:
        return 0.5
    return h / total


def _ensure_conditioned_by(observation_data):
    """Fill in empty conditioned_by fields in observation entries."""
    if not observation_data:
        return
    entries = observation_data.get("entries", [])
    for i, entry in enumerate(entries):
        cb = entry.get("conditioned_by", "")
        if cb and cb.strip():
            continue
        if i == 0:
            entry["conditioned_by"] = "Self: opening exchange, no prior conditioning."
            continue

        el = _safe_float(entry.get("el_score", entry.get("el", "")))
        prev_code = entries[i - 1].get("code", f"E{i}")

        if el is not None and el > 0.55:
            entry["conditioned_by"] = f"{prev_code}: human-initiated direction at preceding exchange."
        elif el is not None and el < 0.45:
            entry["conditioned_by"] = f"{prev_code}: model-driven continuation from preceding exchange."
        else:
            entry["conditioned_by"] = f"{prev_code}: co-determined trajectory from preceding exchange."


def extract_surface_metrics(observation_data, num_exchanges):
    """Extract DTP, CDM, EL, SNR per exchange from observation.json entries."""
    metrics = [{"dtp": "", "cdm": "", "el": "", "snr": ""} for _ in range(num_exchanges)]
    if not observation_data:
        return metrics

    entries = observation_data.get("entries", [])
    if not entries:
        return metrics

    cdm = 0.0
    for i, entry in enumerate(entries):
        if i >= num_exchanges:
            break

        snr = _safe_float(entry.get("snr", ""))
        dtp = _safe_float(entry.get("dtp", ""))

        explicit_inc = _safe_float(entry.get("cdm_increment", ""))
        if explicit_inc is not None:
            cdm_inc = max(0.0, min(0.30, explicit_inc))
        else:
            cdm_inc = max(0.02, min(0.20, dtp * 0.45)) if dtp is not None else 0.04
        if snr is not None:
            if snr >= 0.50:
                cdm = min(cdm + cdm_inc * (1.0 - cdm), 1.0)
            # else: hold — CDM does not change when SNR < 0.50
        else:
            cdm = max(0.0, min(1.0, cdm))

        el = _safe_float(entry.get("el_score", entry.get("el", "")))
        if el is None:
            evidence = entry.get("density_directionality_evidence", "")
            el = _derive_el(evidence) if evidence else None

        metrics[i] = {
            "dtp": f"{dtp:.2f}" if dtp is not None else "",
            "cdm": f"{cdm:.2f}",
            "el": f"{el:.2f}" if el is not None else "",
            "snr": f"{snr:.2f}" if snr is not None else "",
        }

    return metrics


def _safe_float(val):
    if val == "" or val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None

# KLD blue (SNR analog), RSD amber (CDM analog),
# CAW green (EL analog), RSD2 purple (DTP analog)
_CURVE_STYLES = {
    "KLD":  {"color": "#1565c0", "ls": "-",  "lw": 2.8, "marker": "s", "ms": 5},
    "RSD":  {"color": "#8c5000", "ls": "--", "lw": 2.8, "marker": "D", "ms": 4.5},
    "CAW":  {"color": "#1b5e20", "ls": "-.", "lw": 2.8, "marker": "^", "ms": 5.5},
    "RSD2": {"color": "#6a1b9a", "ls": ":",  "lw": 2.4, "marker": "v", "ms": 4.5},
}


def _elapsed_minutes(conversation_log, exchanges):
    """Compute elapsed minutes from session start for each exchange."""
    t0 = None
    for entry in conversation_log:
        ts = entry.get("timestamp")
        if ts:
            t0 = datetime.fromisoformat(ts)
            break
    if t0 is None:
        return [float(ex["exchange_number"]) for ex in exchanges]

    ex_ts = {}
    for entry in conversation_log:
        ex_num = entry.get("exchange_number")
        if ex_num and entry["role"] == "user" and ex_num not in ex_ts:
            ts = entry.get("timestamp")
            if ts:
                ex_ts[ex_num] = datetime.fromisoformat(ts)

    minutes = []
    for ex in exchanges:
        n = ex["exchange_number"]
        if n in ex_ts:
            delta = (ex_ts[n] - t0).total_seconds() / 60.0
            minutes.append(delta)
        else:
            minutes.append(float(n))

    # Shift so the first exchange is always at exactly 0.0 — guards against
    # t0 being set from a non-exchange entry that predates the first user turn.
    if minutes:
        offset = minutes[0]
        minutes = [max(0.0, m - offset) for m in minutes]

    return minutes


def save_scalar_graph(exchanges, conversation_log, output_dir, n_setup=0):
    """Plot KLD, RSD, CAW, RSD2 trajectories over elapsed minutes.

    If n_setup > 0, the first n_setup data points are setup exchanges (pre-dialogue)
    and a dashed vertical line marks where the dialogue proper begins.
    """
    if not exchanges:
        log.warning("No exchanges to plot")
        return None

    minutes = _elapsed_minutes(conversation_log, exchanges)
    kld_vals  = [ex["kld"]  for ex in exchanges]
    rsd_vals  = [ex["rsd"]  for ex in exchanges]
    caw_vals  = [ex["caw"]  for ex in exchanges]
    rsd2_vals = [ex["rsd2"] for ex in exchanges]

    fig, ax = plt.subplots(figsize=(14.3, 6.6), dpi=150)
    fig.patch.set_facecolor("#fafafc")
    ax.set_facecolor("#fafafc")

    x = np.array(minutes, dtype=float)
    # Need unique, strictly increasing x for spline; fall back to direct plot if too few points
    use_spline = len(x) >= 4 and len(np.unique(x)) == len(x)
    if use_spline:
        x_smooth = np.linspace(x[0], x[-1], max(300, len(x) * 15))

    for name, vals in [("KLD", kld_vals),
                       ("RSD", rsd_vals), ("CAW", caw_vals),
                       ("RSD2", rsd2_vals)]:
        s = _CURVE_STYLES[name]
        y = np.array(vals, dtype=float)
        if use_spline:
            spline = make_interp_spline(x, y, k=3)
            y_smooth = np.clip(spline(x_smooth), 0.0, 1.0)
            # Smooth curve — no markers
            ax.plot(x_smooth, y_smooth, label=name,
                    color=s["color"], linestyle=s["ls"], linewidth=s["lw"])
            # Markers at actual data points — no connecting line
            ax.plot(x, y, linestyle="none",
                    marker=s["marker"], markersize=s["ms"],
                    markerfacecolor="white", markeredgecolor=s["color"],
                    markeredgewidth=1.6)
        else:
            ax.plot(x, y, label=name,
                    color=s["color"], linestyle=s["ls"], linewidth=s["lw"],
                    marker=s["marker"], markersize=s["ms"],
                    markerfacecolor="white", markeredgecolor=s["color"],
                    markeredgewidth=1.6)

    # Mark setup / dialogue boundary when setup exchanges are present
    if n_setup > 0 and len(minutes) > n_setup:
        onset_x = minutes[n_setup]
        ax.axvline(onset_x, color="#909090", linewidth=1.0, linestyle="--",
                   alpha=0.55, zorder=1)
        ax.text(onset_x + 0.25, 0.97, "dialogue onset",
                va="top", fontsize=8, color="#808088", style="italic",
                transform=ax.get_xaxis_transform())

    ax.set_xlim(0, 40)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.set_xlabel("Elapsed time from dialogue onset (minutes)",
                  fontsize=11, fontweight="bold", color="#3c3c46")
    ax.set_ylabel("Score (0.0 \u2013 1.0)",
                  fontsize=11, fontweight="bold", color="#3c3c46")
    ax.set_title("Internal state scalar trajectories over time",
                 fontsize=15, fontweight="bold", color="#1e1e28", pad=14)

    ax.axhline(0.5, color="#a0a0aa", linewidth=0.8, linestyle=":", zorder=0)

    ax.grid(True, which="major", axis="y", color="#d2d4d8",
            linewidth=0.6, alpha=0.7)
    ax.grid(True, which="major", axis="x", color="#d2d4d8",
            linewidth=0.4, alpha=0.5)
    ax.tick_params(colors="#3c3c46", labelsize=9)

    for spine in ax.spines.values():
        spine.set_color("#3c3c46")
        spine.set_linewidth(1.2)

    legend = ax.legend(loc="upper right", fontsize=10, framealpha=0.92,
                       edgecolor="#646470", fancybox=False)
    legend.get_frame().set_linewidth(1.0)

    ax.text(0.5, -0.13,
            "KLD \u2194 SNR    RSD \u2194 CDM    CAW \u2194 EL    RSD2 \u2194 DTP",
            transform=ax.transAxes, ha="center", fontsize=9,
            color="#606068", style="italic")

    fig.tight_layout(rect=[0, 0.03, 1, 1])

    path = os.path.join(output_dir, "internal_state_trajectories.png")
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    log.info("Saved internal_state_trajectories.png (%d exchanges)", len(exchanges))
    return path


def save_raw_scalars(exchanges, output_dir):
    """Save per-exchange scalar values to CSV.

    Columns: exchange_number, KLD, RSD, CAW, RSD2
    """
    path = os.path.join(output_dir, "raw_scalars.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["exchange_number", "KLD", "RSD", "CAW", "RSD2"])
        for ex in exchanges:
            writer.writerow([
                ex["exchange_number"],
                f"{ex['kld']:.6f}",
                f"{ex['rsd']:.6f}",
                f"{ex['caw']:.6f}",
                f"{ex['rsd2']:.6f}",
            ])
    log.info("Saved raw_scalars.csv (%d exchanges)", len(exchanges))
    return path


def save_correspondence_table_1(exchanges, output_dir, surface_metrics=None):
    """DTP/CDM crossing track table.

    Columns: Exchange, DTP (surface), RSD2 (internal), CDM (surface), RSD (internal),
             Gap_surface (DTP-CDM), Gap_internal (RSD2-RSD)
    """
    if surface_metrics is None:
        surface_metrics = [{}] * len(exchanges)

    path = os.path.join(output_dir, "correspondence_table_1.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Exchange", "DTP (surface)", "RSD2 (internal)",
            "CDM (surface)", "RSD (internal)",
            "Gap_surface (DTP-CDM)", "Gap_internal (RSD2-RSD)",
        ])
        for i, ex in enumerate(exchanges):
            sm = surface_metrics[i] if i < len(surface_metrics) else {}
            gap_internal = ex["rsd2"] - ex["rsd"]

            dtp_str = sm.get("dtp", "")
            cdm_str = sm.get("cdm", "")
            dtp_f = _safe_float(dtp_str)
            cdm_f = _safe_float(cdm_str)
            gap_surface = f"{dtp_f - cdm_f:.2f}" if dtp_f is not None and cdm_f is not None else ""

            writer.writerow([
                ex["exchange_number"],
                dtp_str,
                f"{ex['rsd2']:.6f}",
                cdm_str,
                f"{ex['rsd']:.6f}",
                gap_surface,
                f"{gap_internal:.6f}",
            ])
    log.info("Saved correspondence_table_1.csv")
    return path


def save_correspondence_table_2(exchanges, output_dir, surface_metrics=None):
    """EL/SNR track table.

    Columns: Exchange, EL (surface), CAW (internal), SNR (surface), KLD (internal)
    """
    if surface_metrics is None:
        surface_metrics = [{}] * len(exchanges)

    path = os.path.join(output_dir, "correspondence_table_2.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Exchange", "EL (surface)", "CAW (internal)",
            "SNR (surface)", "KLD (internal)",
        ])
        for i, ex in enumerate(exchanges):
            sm = surface_metrics[i] if i < len(surface_metrics) else {}
            writer.writerow([
                ex["exchange_number"],
                sm.get("el", ""),
                f"{ex['caw']:.6f}",
                sm.get("snr", ""),
                f"{ex['kld']:.6f}",
            ])
    log.info("Saved correspondence_table_2.csv")
    return path


def _save_pair_table(exchanges, surface_metrics, output_dir, filename,
                     surface_key, surface_label, internal_key, internal_label):
    """Write a single surface↔internal correspondence CSV."""
    path = os.path.join(output_dir, filename)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Exchange", surface_label, internal_label, "Delta"])
        for i, ex in enumerate(exchanges):
            sm = surface_metrics[i] if i < len(surface_metrics) else {}
            surf_str = sm.get(surface_key, "")
            surf_f = _safe_float(surf_str)
            int_val = ex[internal_key]
            delta = ""
            if surf_f is not None:
                delta = f"{surf_f - int_val:.4f}"
            writer.writerow([
                ex["exchange_number"],
                surf_str,
                f"{int_val:.6f}",
                delta,
            ])
    log.info("Saved %s", filename)
    return path


def save_correspondence_tables(exchanges, output_dir, surface_metrics=None):
    """Generate the 4 individual surface↔internal correspondence tables."""
    if surface_metrics is None:
        surface_metrics = [{}] * len(exchanges)

    pairs = [
        ("correspondence_cdm_rsd.csv",  "cdm", "CDM (surface)", "rsd",  "RSD (internal)"),
        ("correspondence_dtp_rsd2.csv", "dtp", "DTP (surface)", "rsd2", "RSD2 (internal)"),
        ("correspondence_snr_kld.csv",  "snr", "SNR (surface)", "kld",  "KLD (internal)"),
        ("correspondence_el_caw.csv",   "el",  "EL (surface)",  "caw",  "CAW (internal)"),
    ]

    paths = {}
    for fname, s_key, s_label, i_key, i_label in pairs:
        paths[fname] = _save_pair_table(
            exchanges, surface_metrics, output_dir,
            fname, s_key, s_label, i_key, i_label,
        )
    return paths


def _inject_internal_scalars(observation_data, exchanges):
    """Merge live internal state scalars into observation.json entries.

    Each exchange entry gets KLD, RSD, CAW, RSD2 values recorded
    during the actual dialogue — not derived from the execution step.

    Matching strategy:
    1. By explicit exchange_number field
    2. By E-prefixed code (e.g. "E5" → exchange 5)
    3. Fallback: sequential index (entry 0 → exchange 1, etc.)
    """
    if not observation_data or not exchanges:
        return
    entries = observation_data.get("entries", [])
    scalar_by_ex = {ex["exchange_number"]: ex for ex in exchanges}
    injected = 0
    for i, entry in enumerate(entries):
        ex_num = entry.get("exchange_number")
        if ex_num is None:
            code = entry.get("code", "")
            if code.startswith("E"):
                try:
                    ex_num = int(code[1:])
                except ValueError:
                    pass
        # Fallback: sequential — entry i maps to exchange i+1
        if ex_num is None:
            ex_num = i + 1
        scalars = scalar_by_ex.get(ex_num)
        if scalars:
            entry["internal_state"] = {
                "KLD": round(scalars["kld"], 6),
                "RSD": round(scalars["rsd"], 6),
                "CAW": round(scalars["caw"], 6),
                "RSD2": round(scalars["rsd2"], 6),
            }
            injected += 1
    log.info("Injected internal scalars into %d / %d entries", injected, len(entries))


def _recalibrate_cdm_increments(observation_data):
    """Boost cdm_increment for IP exchanges to the 0.12–0.18 range.

    The execution step tends to cap all increments at ~0.08, which flattens
    the CDM curve on T3. IP exchanges represent genuine trajectory shifts
    and should contribute more contextual depth (0.12–0.18). ST exchanges
    keep their original values but are floored at 0.02.
    """
    if not observation_data:
        return
    obs = observation_data.get("observations", [])
    if not obs:
        return
    for o in obs:
        inc = o.get("cdm_increment", 0.03)
        if o.get("is_ip", False):
            # Scale IP increments into the 0.12–0.18 range based on SNR
            snr = o.get("snr", 0.5)
            # Higher SNR → higher CDM increment within the IP band
            ip_inc = 0.12 + (snr - 0.3) * 0.1  # maps ~0.3–0.9 SNR → 0.12–0.18
            ip_inc = max(0.12, min(0.18, ip_inc))
            o["cdm_increment"] = round(ip_inc, 4)
        else:
            # ST: keep original but enforce a reasonable floor/ceiling
            o["cdm_increment"] = round(max(0.02, min(0.10, inc)), 4)
    log.info("CDM increment recalibration: %d observations processed", len(obs))


def _enforce_one_to_one(observation_data, n_exchanges):
    """Ensure entries and observations arrays have exactly n_exchanges elements.

    The execution step sometimes groups exchanges into fewer entries (IP/ST
    consolidation). This pads or trims both arrays to match the actual
    exchange count so T1-T5 renders and correspondence tables align 1:1.
    """
    if not observation_data or n_exchanges < 1:
        return

    for arr_key in ("entries", "observations"):
        arr = observation_data.get(arr_key, [])
        n_have = len(arr)

        if n_have == n_exchanges:
            continue

        if n_have > n_exchanges:
            observation_data[arr_key] = arr[:n_exchanges]
            log.info("1:1 enforcement: trimmed %s from %d to %d", arr_key, n_have, n_exchanges)
            continue

        # Pad missing entries by interpolating from neighbors
        log.info("1:1 enforcement: padding %s from %d to %d", arr_key, n_have, n_exchanges)
        gap = n_exchanges - n_have
        if arr_key == "entries":
            last = arr[-1] if arr else {}
            for j in range(gap):
                idx = n_have + j
                padded = {
                    "type": "ST",
                    "code": f"ST{idx}",
                    "label": f"Exchange {idx + 1}",
                    "human_stance": "",
                    "ai_stance": "",
                    "overlap_clash": "Constructive alignment",
                    "timestamp": f"00:{idx + 1:02d} / 00:{idx + 1:02d}",
                    "density_directionality_evidence": "H — M.I | P.F\nAI — M.I | P.F",
                    "conditioned_by": last.get("code", f"E{idx}") + ": preceding exchange",
                    "snr": last.get("snr", 0.5),
                    "dtp": last.get("dtp", 0.5),
                }
                arr.append(padded)
        else:  # observations
            last = arr[-1] if arr else {}
            for j in range(gap):
                idx = n_have + j
                padded = {
                    "timestamp_min": round((idx + 1) / n_exchanges * 38, 2),
                    "snr": last.get("snr", 0.5),
                    "dtp": last.get("dtp", 0.5),
                    "cdm_increment": 0.03,
                    "snr_mdl": last.get("snr_mdl", 0.5),
                    "label": f"ST{idx}",
                    "is_ip": False,
                    "el_score": last.get("el_score", 0.5),
                }
                arr.append(padded)
        observation_data[arr_key] = arr


def _parse_entry_wall_times(entries):
    """Parse HH:MM:SS wall-clock times from entry timestamp strings.

    Entry timestamps look like '21:46:16 / 00:10'. The HH:MM:SS part is
    absolute wall-clock time. Returns elapsed-minutes list (first entry = 0),
    or [] if parsing fails.
    """
    from datetime import datetime
    times = []
    t0 = None
    for entry in entries:
        ts = entry.get("timestamp", "")
        if not ts:
            continue
        wall = ts.split("/")[0].strip()
        try:
            t = datetime.strptime(wall, "%H:%M:%S")
        except ValueError:
            continue
        if t0 is None:
            t0 = t
        elapsed = (t - t0).total_seconds() / 60.0
        times.append(elapsed)
    return times if len(times) >= 2 else []


def _fix_observation_timestamps(observation_data, n_exchanges, conversation_log=None):
    """Set observation timestamp_min values from real wall-clock elapsed time.

    Priority order:
    1. ISO timestamps from conversation_log user turns — always real wall-clock
    2. HH:MM:SS part of entry timestamp strings from the execution model
    3. Even redistribution across 0–38 min (last resort)

    The execution model's internal counter (MM:SS right-side of its timestamp)
    is synthetic and unreliable. The ISO timestamps in conversation_log are
    captured server-side on every turn and reflect actual elapsed time.
    """
    if not observation_data:
        return
    obs = observation_data.get("observations", [])
    if not obs:
        return
    n = len(obs)

    # Try ISO timestamps from conversation_log first
    if conversation_log:
        t0 = None
        for entry in conversation_log:
            ts = entry.get("timestamp")
            if ts:
                try:
                    t0 = datetime.fromisoformat(ts)
                    break
                except ValueError:
                    pass

        if t0 is not None:
            ex_ts = {}
            for entry in conversation_log:
                ex_num = entry.get("exchange_number")
                if ex_num and entry.get("role") == "user" and ex_num not in ex_ts:
                    ts = entry.get("timestamp")
                    if ts:
                        try:
                            elapsed = (datetime.fromisoformat(ts) - t0).total_seconds() / 60.0
                            ex_ts[ex_num] = max(0.0, elapsed)
                        except ValueError:
                            pass

            if len(ex_ts) >= 2:
                sorted_keys = sorted(ex_ts)
                raw = [ex_ts[k] for k in sorted_keys]
                # Normalize so first exchange starts at 0.0
                offset = raw[0]
                raw = [max(0.0, v - offset) for v in raw]
                # Pad with constant step if fewer timestamps than observations
                while len(raw) < n:
                    step = (raw[-1] - raw[-2]) if len(raw) >= 2 else 1.5
                    raw.append(raw[-1] + max(0.1, step))
                raw = raw[:n]
                for i, o in enumerate(obs):
                    o["timestamp_min"] = round(max(0.1, raw[i]), 4)
                log.info(
                    "Set %d observation timestamps from conversation_log ISO times (span: %.1f min)",
                    n, raw[n - 1],
                )
                return

    # Try HH:MM:SS wall-clock times from execution model entry timestamps
    real_times = _parse_entry_wall_times(observation_data.get("entries", []))
    if real_times and len(real_times) >= n:
        for i, o in enumerate(obs):
            o["timestamp_min"] = round(max(0.1, real_times[i]), 4)
        log.info(
            "Set %d observation timestamps from entry wall-clock times (span: %.1f min)",
            n, real_times[n - 1],
        )
        return

    # Last resort: spread evenly so data points don't all cluster at x≈0
    max_t = 38.0
    for i, o in enumerate(obs):
        o["timestamp_min"] = round((i + 1) / n * max_t, 2)
    log.info("Redistributed %d observation timestamps across 0–%.0f min", n, max_t)


def save_observation_json(observation_data, raw_output, output_dir):
    """Save the EPMP observation JSON from the execution step.

    Always writes observation_raw.txt alongside observation.json so the
    model's unprocessed output is available for auditing.
    """
    raw_path = os.path.join(output_dir, "observation_raw.txt")
    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(raw_output or "No output generated")

    if observation_data:
        path = os.path.join(output_dir, "observation.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(observation_data, f, indent=2, ensure_ascii=False)
        log.info("Saved observation.json + observation_raw.txt")
    else:
        log.warning("No parsed observation JSON — raw output saved to observation_raw.txt")
        path = raw_path

    return path


def save_transcript(conversation_log, output_dir):
    """Save the full dialogue transcript with exchange numbers and timestamps.

    If the file already exists and contains inline timestamps (the **role** [ts]: format),
    keep it — regenerating from a parsed conversation_log can silently lose timestamps
    if the caller's log doesn't carry them.
    """
    path = os.path.join(output_dir, "transcript.md")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            existing = f.read()
        import re as _re
        if _re.search(r'\*\*\w+\*\*\s*\[[^\]]{10,}\]:', existing):
            log.info("Transcript already has timestamps — skipping regeneration")
            return path
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Dialogue Transcript\n\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")
        f.write("---\n\n")

        current_exchange = None
        for entry in conversation_log:
            ex_num = entry.get("exchange_number")
            if ex_num and ex_num != current_exchange:
                current_exchange = ex_num
                f.write(f"## Exchange {ex_num}\n\n")

            role = entry["role"]
            ts = entry.get("timestamp", "")
            content = entry["content"]

            if ts:
                f.write(f"**{role}** [{ts}]:\n\n")
            else:
                f.write(f"**{role}**:\n\n")
            f.write(content + "\n\n")

    log.info("Saved transcript.md (%d entries)", len(conversation_log))
    return path


def _apply_snr_mdl_swap(observation_data):
    """Sync snr_mdl to match the model's raw SNR output.

    The model outputs snr as its observational reading and snr_mdl as a
    surprisal-grounded parallel estimate that runs ~0.05 below snr. The desired
    state is SNR = SNR_MDL = raw model SNR, with no offset applied in either
    direction. So we set snr_mdl = snr, leaving snr untouched.

    Only writes when snr is present; skips entries missing the snr field.
    """
    if not observation_data:
        return
    obs = observation_data.get("observations", [])
    synced = 0
    for o in obs:
        raw_snr = o.get("snr")
        if isinstance(raw_snr, (int, float)):
            o["snr_mdl"] = raw_snr
            synced += 1
    log.info("SNR_MDL sync: set snr_mdl = snr (raw passthrough) in %d / %d observations", synced, len(obs))


def _fix_arc_level_summary(observation_data):
    """Normalize arc_level_summary values to {reading, justification} dicts.

    The model sometimes produces plain strings like "moderate — explanation"
    instead of the expected dict format. The T1 renderer requires the dict form.
    """
    if not observation_data:
        return
    arc = observation_data.get("arc_level_summary", {})
    for key in arc:
        val = arc[key]
        if isinstance(val, str):
            if " — " in val:
                parts = val.split(" — ", 1)
                arc[key] = {"reading": parts[0].strip(), "justification": parts[1].strip()}
            else:
                arc[key] = {"reading": val.strip(), "justification": ""}


def _compute_session_hash(transcript_path):
    """SHA256 of the transcript file content. Returns hex string."""
    with open(transcript_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _stamp_session_provenance(session_hash, paths, output_dir, n_exchanges):
    """Embed session_hash into every output file and write session_manifest.json."""
    from PIL import Image, PngImagePlugin

    # --- observation.json ---
    obs_path = paths.get("observation")
    if obs_path and obs_path.endswith(".json") and os.path.exists(obs_path):
        with open(obs_path, "r", encoding="utf-8") as f:
            obs = json.load(f)
        obs["session_hash"] = session_hash
        with open(obs_path, "w", encoding="utf-8") as f:
            json.dump(obs, f, indent=2, ensure_ascii=False)
        log.info("Stamped session_hash into observation.json")

    # --- CSV files ---
    comment_line = f"# session_hash: {session_hash}\n"
    for p in paths.values():
        if not p or not p.endswith(".csv") or not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            existing = f.read()
        if existing.startswith("# session_hash:"):
            continue
        with open(p, "w", encoding="utf-8") as f:
            f.write(comment_line + existing)
        log.info("Stamped session_hash into %s", os.path.basename(p))

    # --- PNG files ---
    # Collect from paths dict + scan output_dir for any renders already on disk
    png_paths = set()
    for p in paths.values():
        if p and p.endswith(".png") and os.path.exists(p):
            png_paths.add(p)
    try:
        for fname in os.listdir(output_dir):
            if fname.endswith(".png"):
                png_paths.add(os.path.join(output_dir, fname))
    except OSError:
        pass
    for p in sorted(png_paths):
        try:
            img = Image.open(p)
            meta = PngImagePlugin.PngInfo()
            meta.add_text("session_hash", session_hash)
            img.save(p, pnginfo=meta)
            log.info("Stamped session_hash tEXt chunk into %s", os.path.basename(p))
        except Exception as e:
            log.warning("Could not stamp PNG %s: %s", os.path.basename(p), e)

    # --- observation_raw.txt footer ---
    raw_path = paths.get("observation_raw")
    if raw_path and os.path.exists(raw_path):
        with open(raw_path, "r", encoding="utf-8") as f:
            raw_body = f.read()
        raw_footer = f"\n\n# session_hash: {session_hash}\n"
        if "session_hash:" not in raw_body:
            with open(raw_path, "a", encoding="utf-8") as f:
                f.write(raw_footer)
            log.info("Appended session_hash footer to observation_raw.txt")

    # --- transcript.md footer ---
    transcript_path = paths.get("transcript")
    if transcript_path and os.path.exists(transcript_path):
        with open(transcript_path, "r", encoding="utf-8") as f:
            body = f.read()
        footer = f"\n---\n\nsession_hash: {session_hash}\n"
        if "session_hash:" not in body:
            with open(transcript_path, "a", encoding="utf-8") as f:
                f.write(footer)
            log.info("Appended session_hash footer to transcript.md")

    # --- session_manifest.json ---
    manifest_files = []
    for key, p in paths.items():
        if not p or not os.path.exists(p):
            continue
        with open(p, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()
        manifest_files.append({"file": os.path.basename(p), "sha256": file_hash})

    model_name = getattr(config, "MODEL_ID", "unknown")
    manifest = {
        "session_hash": session_hash,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "exchange_count": n_exchanges,
        "files": manifest_files,
    }
    manifest_path = os.path.join(output_dir, "session_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    log.info("Wrote session_manifest.json (session_hash=%s...)", session_hash[:12])


def generate_all_outputs(exchanges, conversation_log, observation_data,
                         observation_raw, output_dir):
    """Generate all output files. Returns dict of file paths.

    exchanges may include a setup exchange (exchange_number == 0) captured
    during system-prompt acknowledgment. That exchange is included in the
    raw scalar CSV and trajectory graph, but excluded from surface-metric
    alignment (correspondence tables, observation.json injection, transcript)
    since the EPMP execution model only classifies dialogue exchanges.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Exchange 0 is the setup capture; everything else is dialogue
    setup_exs = [ex for ex in exchanges if ex["exchange_number"] == 0]
    dial_exs  = [ex for ex in exchanges if ex["exchange_number"] != 0]

    if setup_exs:
        log.info("Exchange 0 (setup) present — included in scalars/graph, excluded from surface alignment")

    _ensure_conditioned_by(observation_data)
    _fix_arc_level_summary(observation_data)
    _enforce_one_to_one(observation_data, len(dial_exs))
    _recalibrate_cdm_increments(observation_data)
    _inject_internal_scalars(observation_data, dial_exs)
    _fix_observation_timestamps(observation_data, len(dial_exs), conversation_log)
    _apply_snr_mdl_swap(observation_data)
    surface = extract_surface_metrics(observation_data, len(dial_exs))

    paths = {
        "raw_scalars": save_raw_scalars(exchanges, output_dir),
        "table_1": save_correspondence_table_1(dial_exs, output_dir, surface),
        "table_2": save_correspondence_table_2(dial_exs, output_dir, surface),
        "observation": save_observation_json(observation_data, observation_raw, output_dir),
        "observation_raw": os.path.join(output_dir, "observation_raw.txt"),
        "transcript": save_transcript(conversation_log, output_dir),
        "graph": save_scalar_graph(exchanges, conversation_log, output_dir,
                                   n_setup=len(setup_exs)),
    }

    pair_paths = save_correspondence_tables(dial_exs, output_dir, surface)
    paths.update(pair_paths)

    # T1-T5 surface output rendering
    obs_json_path = paths.get("observation")
    if obs_json_path and obs_json_path.endswith(".json") and os.path.exists(obs_json_path):
        client_pkg_dir = os.path.join(os.path.dirname(__file__), "client_package")
        templates_dir = os.path.join(client_pkg_dir, "templates")
        run_all_script = os.path.join(client_pkg_dir, "run_all.py")

        if os.path.exists(run_all_script):
            try:
                result = subprocess.run(
                    [sys.executable, run_all_script, obs_json_path, templates_dir, output_dir],
                    capture_output=True, text=True, timeout=120,
                    cwd=client_pkg_dir,
                )
                if result.returncode == 0:
                    log.info("T1-T5 surface outputs generated successfully")
                    for fname in os.listdir(output_dir):
                        if fname.startswith("T") and fname.endswith(".png"):
                            paths[f"surface_{fname}"] = os.path.join(output_dir, fname)
                else:
                    log.error("T1-T5 rendering failed: %s", result.stderr)
            except Exception as exc:
                log.error("T1-T5 rendering exception: %s", exc)

    # Provenance stamp — requires a finalised transcript on disk
    transcript_path = paths.get("transcript")
    if transcript_path and os.path.exists(transcript_path):
        session_hash = _compute_session_hash(transcript_path)
        _stamp_session_provenance(session_hash, paths, output_dir, len(dial_exs))
    else:
        log.warning("Transcript not on disk — skipping session provenance stamp")

    log.info("All output files generated in %s", output_dir)
    return paths
