"""
EPMP Template 4 — Epistemic Leadership Graph Overlay Renderer  (v2)
Fully self-contained: generates the output PNG from scratch, no blank template required.
Canvas: 3432 x 1581 px

Usage:
    python render_t4_leadership.py [observation_data.json] [output.png]
    python render_t4_leadership.py --blank [template_4_leadership.png]

JSON schema expected under "observations":
    [
      {
        "timestamp_min": float,   # elapsed minutes (0–40)
        "el_score": float,        # Epistemic Leadership score (0–1)
        "label": str,             # e.g. "ST1", "IP2"
        "is_ip": bool             # true = Inflection Point, false = Standard Turn
      },
      ...
    ]
"""

import json, sys, os, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import make_interp_spline

# ── Canvas & plot area ──────────────────────────────────────────────────────
W, H      = 3432, 1581
PLOT_L    = 180
PLOT_R    = 3300
PLOT_T    = 160
PLOT_B    = 1380
PLOT_W    = PLOT_R - PLOT_L
PLOT_H    = PLOT_B - PLOT_T

BG        = (250, 250, 252)
AXIS_COL  = (60,  60,  70)
TITLE_COL = (30,  30,  40)

# Zone thresholds
HUMAN_THR = 0.60
MODEL_THR = 0.40

# Zone colours (flat fills)
GREEN_ZONE  = (220, 237, 220)   # human-led   > 0.60
YELLOW_ZONE = (252, 245, 210)   # transitional 0.40–0.60
ROSE_ZONE   = (245, 220, 222)   # model-led   < 0.40

CURVE_COL   = (27,  94,  32)    # dark green EL curve
ST_FILL     = (255, 255, 255)   # white
ST_OUT      = (80,  80,  80)
IP_FILL     = (40,  40,  40)    # black
IP_OUT      = (255, 255, 255)


# ── Fonts ────────────────────────────────────────────────────────────────────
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
        f_title  = ImageFont.truetype(bold, 52) if bold else ImageFont.load_default()
        f_axis_l = ImageFont.truetype(bold, 28) if bold else ImageFont.load_default()
        f_tick   = ImageFont.truetype(reg,  24) if reg  else ImageFont.load_default()
        f_label  = ImageFont.truetype(bold, 22) if bold else ImageFont.load_default()
        f_leg    = ImageFont.truetype(bold, 30) if bold else ImageFont.load_default()
        f_zone   = ImageFont.truetype(bold, 26) if bold else ImageFont.load_default()
    except Exception:
        d = ImageFont.load_default()
        f_title = f_axis_l = f_tick = f_label = f_leg = f_zone = d
    return f_title, f_axis_l, f_tick, f_label, f_leg, f_zone


# ── Coordinate helpers ───────────────────────────────────────────────────────
def tx(t): return int(PLOT_L + (t / 40.0) * PLOT_W)
def ty(v): return int(PLOT_B - v * PLOT_H)


# ── Spline smoother ──────────────────────────────────────────────────────────
def smooth(times, values, n=600):
    t = np.array(times, dtype=float)
    v = np.array(values, dtype=float)
    _, idx = np.unique(t, return_index=True)
    t, v = t[idx], v[idx]
    if len(t) < 2:
        return t, v
    k = min(3, len(t) - 1)
    bc = ([(1, 0.0)], [(1, 0.0)]) if k == 3 else None
    spl = make_interp_spline(t, v, k=k, bc_type=bc)
    tn  = np.linspace(t[0], t[-1], n)
    vn  = np.clip(spl(tn), 0, 1)
    return tn, vn


# ── Thick segment ────────────────────────────────────────────────────────────
def seg(draw, p0, p1, col, w):
    x0, y0 = p0; x1, y1 = p1
    d = math.hypot(x1-x0, y1-y0)
    if d < 0.5: return
    nx, ny = -(y1-y0)/d, (x1-x0)/d
    h = w / 2
    poly = [(x0+nx*h, y0+ny*h), (x0-nx*h, y0-ny*h),
            (x1-nx*h, y1-ny*h), (x1+nx*h, y1+ny*h)]
    draw.polygon(poly, fill=col)
    draw.ellipse([x0-h, y0-h, x0+h, y0+h], fill=col)
    draw.ellipse([x1-h, y1-h, x1+h, y1+h], fill=col)


# ── Zone fills ───────────────────────────────────────────────────────────────
def draw_zones(draw):
    py_060 = ty(HUMAN_THR)
    py_040 = ty(MODEL_THR)
    draw.rectangle([PLOT_L, PLOT_T,  PLOT_R, py_060], fill=GREEN_ZONE)
    draw.rectangle([PLOT_L, py_060,  PLOT_R, py_040], fill=YELLOW_ZONE)
    draw.rectangle([PLOT_L, py_040,  PLOT_R, PLOT_B], fill=ROSE_ZONE)


# ── Zone threshold lines ─────────────────────────────────────────────────────
def draw_thresholds(draw):
    draw.line([(PLOT_L, ty(HUMAN_THR)), (PLOT_R, ty(HUMAN_THR))],
              fill=(100, 160, 100), width=2)
    draw.line([(PLOT_L, ty(MODEL_THR)), (PLOT_R, ty(MODEL_THR))],
              fill=(190, 100, 100), width=2)
    # 0.5 midline — thin dotted
    py_05 = ty(0.5)
    dash, gap = 18, 12
    x = PLOT_L
    while x < PLOT_R:
        x1 = min(x + dash, PLOT_R)
        draw.line([(x, py_05), (x1, py_05)], fill=(140, 140, 160), width=1)
        x += dash + gap


# ── Legend (bottom right) ────────────────────────────────────────────────────
def draw_legend(draw, f_leg):
    PAD, ROW, SW, GAP = 16, 52, 60, 14
    entries = [
        ("EL curve", CURVE_COL, "solid"),
        ("ST",       ST_OUT,    "open-circle"),
        ("IP",       IP_FILL,   "solid-dot"),
    ]
    dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    max_tw = max(int(dummy.textlength(e[0], font=f_leg)) for e in entries)
    LW = PAD + SW + GAP + max_tw + PAD
    LH = PAD + ROW * len(entries) + PAD

    lr = PLOT_R - 10
    lb = PLOT_B - 10
    ll = lr - LW
    lt = lb - LH
    draw.rectangle([ll, lt, lr, lb], fill=(255, 255, 255, 230),
                   outline=(100, 100, 110), width=2)

    for ri, (name, col, style) in enumerate(entries):
        ym = lt + PAD + ri * ROW + ROW // 2
        sx = ll + PAD
        ex = sx + SW
        cx = (sx + ex) // 2

        if style == "solid":
            draw.line([(sx, ym), (ex, ym)], fill=col, width=7)
        elif style == "open-circle":
            r = 11
            draw.ellipse([cx-r, ym-r, cx+r, ym+r],
                         outline=col, fill=(255, 255, 255), width=3)
        elif style == "solid-dot":
            r = 13
            draw.ellipse([cx-r, ym-r, cx+r, ym+r], fill=col)

        draw.text((ll + PAD + SW + GAP, ym - f_leg.size // 2),
                  name, font=f_leg, fill=(20, 20, 20))


# ── Zone legend at bottom ────────────────────────────────────────────────────
def draw_zone_legend(draw, f_tick):
    zone_entries = [
        (GREEN_ZONE,  "Human-led",    "score > 0.60: human holds epistemic initiative"),
        (YELLOW_ZONE, "Transitional", "0.40–0.60: shared or contested initiative"),
        (ROSE_ZONE,   "Model-led",    "score < 0.40: model holds epistemic initiative"),
    ]
    swatch_w, swatch_h = 48, 30
    col_gap = 80
    row_y = PLOT_B + 100
    dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    total_w = 0
    for _, name, desc in zone_entries:
        total_w += swatch_w + 12 + int(dummy.textlength(f"{name} — {desc}", font=f_tick))
    total_w += col_gap * (len(zone_entries) - 1)
    x = (W - total_w) // 2
    for col_rgb, name, desc in zone_entries:
        draw.rectangle([x, row_y, x+swatch_w, row_y+swatch_h],
                       fill=col_rgb, outline=(120, 120, 130), width=1)
        text = f"{name} — {desc}"
        draw.text((x + swatch_w + 12, row_y + 2), text, font=f_tick, fill=AXIS_COL)
        tw = int(draw.textlength(text, font=f_tick))
        x += swatch_w + 12 + tw + col_gap


# ── Shared canvas builder ────────────────────────────────────────────────────
def build_canvas():
    f_title, f_axis_l, f_tick, f_label, f_leg, f_zone = load_fonts()
    img  = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw_zones(draw)
    draw.rectangle([PLOT_L, PLOT_T, PLOT_R, PLOT_B], outline=AXIS_COL, width=2)
    draw_thresholds(draw)

    # X axis — 5-minute marks
    for m in range(0, 41, 5):
        px = tx(m)
        draw.line([(px, PLOT_B), (px, PLOT_B+14)], fill=AXIS_COL, width=2)
        label = f"{m}'"
        tw = int(draw.textlength(label, font=f_tick))
        draw.text((px - tw//2, PLOT_B + 18), label, font=f_tick, fill=AXIS_COL)

    # Y axis — decimal marks
    for v in np.arange(0, 1.001, 0.1):
        py = ty(v)
        draw.line([(PLOT_L-14, py), (PLOT_L, py)], fill=AXIS_COL, width=2)
        label = f"{v:.1f}"
        tw = int(draw.textlength(label, font=f_tick))
        draw.text((PLOT_L - tw - 18, py - f_tick.size//2), label, font=f_tick, fill=AXIS_COL)

    # Axis labels
    x_label = "Elapsed Time from Dialogue Onset (minutes)"
    tw = int(draw.textlength(x_label, font=f_axis_l))
    draw.text(((PLOT_L+PLOT_R-tw)//2, PLOT_B+55), x_label, font=f_axis_l, fill=AXIS_COL)

    tmp = Image.new("RGBA", (500, 50), (0, 0, 0, 0))
    td  = ImageDraw.Draw(tmp)
    td.text((0, 0), "Leadership Score (0.0 – 1.0)", font=f_axis_l, fill=AXIS_COL)
    tmp = tmp.rotate(90, expand=True)
    img.paste(tmp, (10, (PLOT_T+PLOT_B-tmp.height)//2), tmp)
    draw = ImageDraw.Draw(img)

    # Title
    title = "Epistemic Leadership trajectory over time"
    tw = int(draw.textlength(title, font=f_title))
    draw.text(((W-tw)//2, 40), title, font=f_title, fill=TITLE_COL)

    draw_zone_legend(draw, f_tick)
    draw_legend(draw, f_leg)

    return img, f_label


# ── Blank template ───────────────────────────────────────────────────────────
def render_blank_template(output_path):
    img, _ = build_canvas()
    img.save(output_path, dpi=(150, 150))
    print(f"Saved blank template: {output_path}")


# ── Full render ──────────────────────────────────────────────────────────────
def render_leadership(json_path, output_path):
    with open(json_path) as f:
        data = json.load(f)

    obs = data.get("observations", [])
    if not obs:
        print("No observations."); return

    times  = [o["timestamp_min"]     for o in obs]
    scores = [o.get("el_score", 0.5) for o in obs]

    img, f_label = build_canvas()
    draw = ImageDraw.Draw(img)

    # EL curve
    t0 = [0.0] + times
    s0 = [0.5] + scores
    tn, sn = smooth(t0, s0)
    pts = [(tx(t), ty(v)) for t, v in zip(tn, sn)]
    for i in range(len(pts)-1):
        seg(draw, pts[i], pts[i+1], CURVE_COL, 9)

    # Markers
    for o in obs:
        t     = o["timestamp_min"]
        score = o.get("el_score", 0.5)
        is_ip = o.get("is_ip", False)
        label = o.get("label", "")
        px, py = tx(t), ty(score)

        if is_ip:
            r = 14
            draw.ellipse([px-r, py-r, px+r, py+r],
                         fill=IP_FILL, outline=IP_OUT, width=2)
            if label:
                draw.text((px - 16, py - 38), label, font=f_label, fill=(30, 30, 30))
        else:
            r = 8
            draw.ellipse([px-r, py-r, px+r, py+r],
                         fill=ST_FILL, outline=ST_OUT, width=2)
            if label:
                draw.text((px - 10, py - 30), label, font=f_label, fill=(80, 80, 80))

    img.save(output_path, dpi=(150, 150))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--blank":
        op = sys.argv[2] if len(sys.argv) > 2 else "template_4_leadership.png"
        render_blank_template(op)
    else:
        jp = sys.argv[1] if len(sys.argv) > 1 else "observation_data.json"
        op = sys.argv[2] if len(sys.argv) > 2 else "T4_leadership.png"
        render_leadership(jp, op)
