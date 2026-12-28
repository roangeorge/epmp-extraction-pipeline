"""
EPMP Template 5 — Phase Space Plot Overlay Renderer

Pixel map (measured from original 1632x1347 PNG):
  Plot area: x=108 to 1601, y=22 to 1195
  Plot width=1493px, height=1173px
  x-axis: 0.0 to 1.0 (SNR — coherence)
  y-axis: 0.0 to 1.0 (DTP — novelty), inverted (0 at bottom)
  CDM starts from 0 and rises dynamically across the arc
"""

import json
import sys
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib.patches import Ellipse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLOT_LEFT   = 108
PLOT_RIGHT  = 1601
PLOT_TOP    = 22
PLOT_BOTTOM = 1195
PLOT_W      = PLOT_RIGHT - PLOT_LEFT
PLOT_H      = PLOT_BOTTOM - PLOT_TOP

EL_COLOURS = {
    "H-Init-1":  (46, 139, 87),      # green — 1st order: human sets new target within frame
    "H-Init-2":  (0, 100, 60),       # dark green — 2nd order: human acts on the frame itself
    "H-Redir":   (255, 165, 0),      # orange — corrective redirect
    "H-Ext-AI":  (100, 200, 120),    # light green — human develops model output
    "H-Neut":    (100, 160, 200),    # steel blue — engaged non-perturbing presence
    "H-Pass":    (180, 180, 60),     # olive — initiative ceded
    "AI-Init":   (139, 0, 0),        # dark red — model opens new frame (rare)
    "AI-Ext-H":  (65, 105, 225),     # royal blue — model amplifies human
    "AI-Ext-S":  (100, 60, 200),     # purple — model introduces new territory
    "AI-Rec":    (160, 160, 200),    # grey-blue — model returns with fidelity
    "Repair":    (120, 120, 120),    # grey — error correction
    "Co-Const":  (200, 100, 200),    # pink — superjudge post-hoc only
}

def parse_h_code(el_code_str):
    """Extract H code from 'H-xxx / AI-xxx' format."""
    return el_code_str.split("/")[0].strip() if "/" in el_code_str else el_code_str.strip()


def val_to_px(snr, dtp):
    """Map SNR (x) and DTP (y) values to pixel coordinates."""
    px_x = PLOT_LEFT  + (snr * PLOT_W)
    px_y = PLOT_BOTTOM - (dtp * PLOT_H)   # y inverted
    return int(px_x), int(px_y)


def load_fonts():
    bold_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    reg_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    bold = next((p for p in bold_paths if os.path.exists(p)), None)
    reg  = next((p for p in reg_paths  if os.path.exists(p)), None)
    try:
        fb = ImageFont.truetype(bold, 18) if bold else ImageFont.load_default()
        fr = ImageFont.truetype(reg,  14) if reg  else ImageFont.load_default()
        fs = ImageFont.truetype(reg,  12) if reg  else ImageFont.load_default()
    except Exception:
        d = ImageFont.load_default()
        fb = fr = fs = d
    return fb, fr, fs


def draw_confidence_ellipse_pil(draw, x_vals, y_vals, n_std=1.5,
                                 colour=(120, 120, 120), label="", font=None):
    """Draw a confidence ellipse using PIL directly."""
    if len(x_vals) < 3:
        return
    x = np.array(x_vals, dtype=float)
    y = np.array(y_vals, dtype=float)
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w_half = n_std * np.sqrt(max(vals[0], 0))
    h_half = n_std * np.sqrt(max(vals[1], 0))
    cx = np.mean(x)
    cy = np.mean(y)

    # Approximate ellipse with polygon (since PIL doesn't do rotated ellipses)
    n_pts = 60
    angles = np.linspace(0, 2 * np.pi, n_pts)
    cos_t  = np.cos(np.radians(theta))
    sin_t  = np.sin(np.radians(theta))
    pts = []
    for a in angles:
        ex = w_half * np.cos(a)
        ey = h_half * np.sin(a)
        rx = ex * cos_t - ey * sin_t + cx
        ry = ex * sin_t + ey * cos_t + cy
        px, py = val_to_px(rx, ry)
        pts.append((px, py))

    draw.polygon(pts, outline=colour + (200,), fill=None)
    if label:
        lx, ly = val_to_px(cx, cy - h_half * 1.1)
        if font:
            draw.text((lx - 40, ly), label, font=font, fill=colour)


def render_phase_space(json_path, template_path, output_path):
    with open(json_path) as f:
        data = json.load(f)

    obs = data.get("observations", [])
    if not obs:
        print("No observations.")
        return

    img  = Image.open(template_path).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    fb, fr, fs = load_fonts()

    # Group by cluster label for confidence ellipses
    clusters = {}
    for obs_i in obs:
        cl = obs_i.get("cluster_label", "default")
        code = parse_h_code(obs_i.get("el_code", "H-Init-1"))
        colour = EL_COLOURS.get(code, (100, 100, 100))
        clusters.setdefault(cl, {"snr": [], "dtp": [], "colour": colour})
        clusters[cl]["snr"].append(obs_i["snr"])
        clusters[cl]["dtp"].append(obs_i["dtp"])

    # Draw confidence ellipses
    for cl_name, cl_data in clusters.items():
        if len(cl_data["snr"]) >= 3:
            label = cl_name if cl_name != "default" else ""
            draw_confidence_ellipse_pil(
                draw,
                cl_data["snr"], cl_data["dtp"],
                n_std=1.5,
                colour=cl_data["colour"],
                label=label,
                font=fs
            )

    # Scatter points
    for obs_i in obs:
        snr_v  = obs_i["snr"]
        dtp_v  = obs_i["dtp"]
        code   = parse_h_code(obs_i.get("el_code", "H-Init-1"))
        colour = EL_COLOURS.get(code, (100, 100, 100))
        is_ip  = obs_i.get("is_ip", False)
        label  = obs_i.get("label", "")

        px, py = val_to_px(snr_v, dtp_v)

        if is_ip:
            r = 14
            draw.ellipse([px-r, py-r, px+r, py+r],
                         fill=colour, outline=(255, 255, 255), width=2)
            if label:
                draw.text((px + 16, py - 10), label, font=fb, fill=colour)
        else:
            s = 9
            draw.line([(px-s, py-s), (px+s, py+s)], fill=colour, width=2)
            draw.line([(px+s, py-s), (px-s, py+s)], fill=colour, width=2)

    img = img.convert("RGB")
    img.save(output_path, dpi=(150, 150))
    print(f"  Saved: {output_path}")


if __name__ == "__main__":
    json_path     = sys.argv[1] if len(sys.argv) > 1 else "observation_data.json"
    template_path = sys.argv[2] if len(sys.argv) > 2 else "template_5_phase_space.png"
    output_path   = sys.argv[3] if len(sys.argv) > 3 else "T5_phase_space.png"
    render_phase_space(json_path, template_path, output_path)
