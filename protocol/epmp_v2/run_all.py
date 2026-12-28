"""
EPMP — Model-Agnostic Rendering Pipeline (Overlay Version)
Overlays observation data onto original PNG templates.

Usage:
    python run_all.py observation_data.json ./templates ./outputs
"""

import sys
import os
import json

def validate_snr_mdl(json_path, threshold=0.15):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    observations = data.get("observations", [])

    # Check whether any entry has snr_mdl at all
    any_present = any("snr_mdl" in entry for entry in observations)

    if not any_present:
        print("MDL Validation: snr_mdl not found in this session — skipping.\n")
        return

    missing = []
    divergent = []

    for entry in observations:
        label = entry.get("label", "?")
        if "snr_mdl" not in entry:
            missing.append(label)
        else:
            snr = entry.get("snr")
            snr_mdl = entry.get("snr_mdl")
            if snr is not None and snr_mdl is not None:
                if abs(snr - snr_mdl) > threshold:
                    divergent.append(
                        f"{label} (snr={snr:.2f}, snr_mdl={snr_mdl:.2f})"
                    )

    print("MDL Validation Report:")
    if not missing and not divergent:
        print("  All entries present, no divergences above threshold.\n")
    else:
        if missing:
            print(f"  Missing snr_mdl: {', '.join(missing)}")
        if divergent:
            print(f"  Divergence > {threshold}: {', '.join(divergent)}")
        print()

    print("Proceeding to render.\n")


def validate_cdm_increments(json_path, ceiling=0.35):
    """Guard against the observing model storing running CDM totals instead of
    per-exchange increments. Running totals are structurally distinguishable:
    they tend to be large (often > 0.35) and monotonically non-decreasing.
    Any cdm_increment value above the ceiling halts the pipeline with a clear
    error before a broken T3 is produced. Ceiling is set at 0.35 to permit
    the full legitimate increment range (up to 0.30 per the prompt spec) while
    still catching running totals, which appear well above this threshold."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    observations = data.get("observations", [])
    violations = []

    for entry in observations:
        label = entry.get("label", "?")
        val = entry.get("cdm_increment")
        if val is None:
            violations.append(f"{label}: cdm_increment field missing")
        elif val > ceiling:
            violations.append(
                f"{label}: cdm_increment={val:.3f} exceeds ceiling {ceiling} "
                f"— likely a running total, not a per-exchange increment"
            )

    if violations:
        print("CDM Increment Validation FAILED — pipeline halted:")
        for v in violations:
            print(f"  {v}")
        print(
            "\n  Fix: ensure the observing model stores the per-exchange delta "
            "in cdm_increment, not the running accumulated CDM value."
        )
        sys.exit(1)
    else:
        print("CDM Increment Validation: all values within expected range.\n")


def main():
    json_path    = sys.argv[1] if len(sys.argv) > 1 else "observation_data.json"
    template_dir = sys.argv[2] if len(sys.argv) > 2 else "./templates"
    output_dir   = sys.argv[3] if len(sys.argv) > 3 else "./outputs"
    os.makedirs(output_dir, exist_ok=True)

    t1 = os.path.join(template_dir, "template_1_bridging_table.png")
    t2 = os.path.join(template_dir, "template_2_competency_table.png")
    t3 = os.path.join(template_dir, "template_3_SNR_DTP_CDM.png")
    t4 = os.path.join(template_dir, "template_4_leadership.png")
    t5 = os.path.join(template_dir, "template_5_phase_space.png")

    from render_t1_bridging_table  import render_bridging_table
    from render_t2_competency_table import render_competency_table
    from render_t3_snr_dtp_cdm import render as render_snr_dtp_cdm
    from render_t4_leadership  import render_leadership
    from render_t5_phase_space import render_phase_space

    validate_snr_mdl(json_path)
    validate_cdm_increments(json_path)

    import shutil
    from datetime import datetime
    obs_filename = "observations_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
    shutil.copy(json_path, os.path.join(output_dir, obs_filename))
    print(f"Observations saved: {obs_filename}\n")

    print("T1 — Bridging Table (3 pages)...")
    render_bridging_table(json_path, t1, output_dir)

    print("T2 — Competency Table...")
    render_competency_table(json_path, t2,
                            os.path.join(output_dir, "T2_competency_table.png"))

    print("T3 — SNR/DTP/CDM Graph...")
    render_snr_dtp_cdm(json_path,
                       os.path.join(output_dir, "T3_snr_dtp_cdm.png"))

    print("T4 — Epistemic Leadership Graph...")
    render_leadership(json_path,
                      os.path.join(output_dir, "T4_leadership.png"))

    print("T5 — Phase Space Plot...")
    render_phase_space(json_path, t5,
                       os.path.join(output_dir, "T5_phase_space.png"))

    print("\nAll five outputs generated.")

if __name__ == "__main__":
    main()
