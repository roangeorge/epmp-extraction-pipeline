"""
EPMP Template 5 — Phase Space Plot Overlay Renderer

Pixel map (measured from original 1632x1347 PNG):
  Plot area: x=108 to 1601, y=22 to 1195
  Plot width=1493px, height=1173px
  x-axis: 0.0 to 1.0 (SNR — coherence)
  y-axis: 0.0 to 1.0 (DTP — novelty), inverted (0 at bottom)
  CDM starts from 0 and rises dynamically across the arc

Rendering conventions:
  - All scatter points rendered in a single neutral colour (no EL attribution)
  - Inflection points (is_ip=true): filled circle, labelled
  - Standard turns (is_ip=false): cross marker, unlabelled
  - Confidence ellipses drawn per cluster_label group (requires >= 3 points)
  - Ellipses labelled by cluster_label where assigned
"""

import json
import sys
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PLOT_LEFT   = 108
PLOT_RIGHT  = 1601
PLOT_TOP    = 22
PLOT_BOTTOM = 1195
PLOT_W      = PLOT_RIGHT - PLOT_LEFT
PLOT_H      = PLOT_BOTTOM - PLOT_TOP

# Single neutral colour for all points and ellipses
POINT_COLOUR   = (60, 60, 60)      # dark charcoal — clean on white background
ELLIPSE_COLOUR = (100, 100, 100)   # mid-grey — subordinate to points
IP_OUTLINE     = (255, 255, 255)   # white outline on filled IP circles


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
                                 colour=ELLIPSE_COLOUR, label="", font=None):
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

    # Approximate ellipse with polygon (PIL does not support rotated ellipses)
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

    # Group by cluster_label for confidence ellipses
    clusters = {}
    for obs_i in obs:
        cl = obs_i.get("cluster_label", "default")
        clusters.setdefault(cl, {"snr": [], "dtp": []})
        clusters[cl]["snr"].append(obs_i["snr"])
        clusters[cl]["dtp"].append(obs_i["dtp"])

    # Draw confidence ellipses (neutral grey, labelled by cluster_label)
    for cl_name, cl_data in clusters.items():
        if len(cl_data["snr"]) >= 3:
            label = cl_name if cl_name != "default" else ""
            draw_confidence_ellipse_pil(
                draw,
                cl_data["snr"], cl_data["dtp"],
                n_std=1.5,
                colour=ELLIPSE_COLOUR,
                label=label,
                font=fs
            )

    # Scatter points
    for obs_i in obs:
        snr_v = obs_i["snr"]
        dtp_v = obs_i["dtp"]
        is_ip = obs_i.get("is_ip", False)
        label = obs_i.get("label", "")

        px, py = val_to_px(snr_v, dtp_v)

        if is_ip:
            # Inflection point: filled circle with white outline, labelled
            r = 14
            draw.ellipse([px-r, py-r, px+r, py+r],
                         fill=POINT_COLOUR, outline=IP_OUTLINE, width=2)
            if label:
                draw.text((px + 16, py - 10), label, font=fb, fill=POINT_COLOUR)
        else:
            # Standard turn: cross marker
            s = 9
            draw.line([(px-s, py-s), (px+s, py+s)], fill=POINT_COLOUR, width=2)
            draw.line([(px+s, py-s), (px-s, py+s)], fill=POINT_COLOUR, width=2)

    img = img.convert("RGB")
    img.save(output_path, dpi=(150, 150))
    print(f"  Saved: {output_path}")


if __name__ == "__main__":
    json_path     = sys.argv[1] if len(sys.argv) > 1 else "observation_data.json"
    template_path = sys.argv[2] if len(sys.argv) > 2 else "template_5_phase_space.png"
    output_path   = sys.argv[3] if len(sys.argv) > 3 else "T5_phase_space.png"
    render_phase_space(json_path, template_path, output_path)
