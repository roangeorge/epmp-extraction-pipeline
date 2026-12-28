"""
EPMP Template 3 — SNR / DTP / CDM Trajectory Renderer
Fully self-contained: generates the output PNG from scratch, no blank template required.
Canvas: 3432 x 1581 px

Usage:
    python render_t3_snr_dtp_cdm.py [observation_data.json] [output.png]

JSON schema expected under "observations":
    [
      {
        "timestamp_min": float,   # elapsed minutes (0–40)
        "snr": float,             # Signal-to-Noise Ratio (0–1)
        "dtp": float,             # Distributional Traversal Potential (0–1)
        "cdm_increment": float,   # CDM increment for this exchange (0–1) — per-exchange delta only, NOT the running total
        "label": str,             # e.g. "ST1", "IP2"
        "is_ip": bool             # true = Inflection Point, false = Standard Turn
      },
      ...
    ]
"""

import json, sys, os, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import make_interp_spline, PchipInterpolator

# ── Canvas & plot area ──────────────────────────────────────────────────────
W, H        = 3432, 1581
PLOT_L      = 180
PLOT_R      = 3300
PLOT_T      = 160
PLOT_B      = 1380
PLOT_W      = PLOT_R - PLOT_L
PLOT_H      = PLOT_B - PLOT_T

BG          = (250, 250, 252)
GRID_COL    = (210, 212, 216)
AXIS_COL    = (60,  60,  70)
TITLE_COL   = (30,  30,  40)

# ── Curve colours ───────────────────────────────────────────────────────────
SNR_COL = (21,  101, 192)   # blue
DTP_COL = (198,  40,  40)   # red
CDM_COL = (140,  80,   0)   # deep amber — readable against rose and yellow zones
CDM_OUTLINE = (255, 255, 255)  # white halo drawn behind CDM line for contrast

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
def tx(t):   return int(PLOT_L + (t / 40.0) * PLOT_W)
def ty(v):   return int(PLOT_B - v * PLOT_H)

# ── Spline smoother ──────────────────────────────────────────────────────────
def smooth(times, values, n=600, clamp_max=None):
    t = np.array(times, dtype=float)
    v = np.array(values, dtype=float)
    _, idx = np.unique(t, return_index=True)
    t, v = t[idx], v[idx]
    if len(t) < 2:
        return t, v
    # PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) is monotone
    # between data points — it never overshoots, so curves cannot spike above
    # 1.0 or dip below 0.0 regardless of how steep the data swings are.
    spl = PchipInterpolator(t, v)
    tn  = np.linspace(t[0], t[-1], n)
    vn  = np.clip(spl(tn), 0, 1)
    if clamp_max is not None:
        vn = np.clip(vn, 0, clamp_max)
    return tn, vn

# ── Thick segment ────────────────────────────────────────────────────────────
def seg(draw, p0, p1, col, w):
    x0,y0 = p0; x1,y1 = p1
    d = math.hypot(x1-x0, y1-y0)
    if d < 0.5: return
    nx,ny = -(y1-y0)/d, (x1-x0)/d
    h = w/2
    poly = [(x0+nx*h,y0+ny*h),(x0-nx*h,y0-ny*h),
            (x1-nx*h,y1-ny*h),(x1+nx*h,y1+ny*h)]
    draw.polygon(poly, fill=col)
    draw.ellipse([x0-h,y0-h,x0+h,y0+h], fill=col)
    draw.ellipse([x1-h,y1-h,x1+h,y1+h], fill=col)

# ── Zone gradient fill ───────────────────────────────────────────────────────
def draw_zones(img_arr, times_cdm, vals_cdm, cdm_spline_vals=None):
    """
    Three zones shaded with gradients that deepen toward the CDM membrane:

    GREEN  (PLOT_T → CDM):   pale at top, deepens toward CDM.
    YELLOW (CDM → 0.5 line): deepens toward both edges (CDM above, 0.5 below).
                              Only drawn when CDM > 0.5.
    ROSE   (0.5 line → PLOT_B): deepens toward 0.5 line at top, fades at bottom.
                              When CDM < 0.5, rose fills from CDM down to PLOT_B
                              with CDM sub-boundary lightly marked.

    cdm_spline_vals: if provided, use this pre-computed spline array (same one
                     used to draw the CDM line) so fill boundary aligns exactly
                     with the visible CDM curve. Falls back to np.interp if None.
    """
    if cdm_spline_vals is not None:
        # cdm_spline_vals is a 600-point spline over [t_min, t_max].
        # Resample to PLOT_W points covering the full 0–40 range.
        t_min = times_cdm[0]; t_max = times_cdm[-1]
        src_x = np.linspace(t_min, t_max, len(cdm_spline_vals))
        dst_x = np.linspace(0, 40, PLOT_W)
        cdm_interp = np.interp(dst_x, src_x, cdm_spline_vals)
    else:
        cdm_interp = np.interp(np.linspace(0, 40, PLOT_W), times_cdm, vals_cdm)
    py_050     = ty(0.50)

    for xi in range(PLOT_W):
        px_x   = PLOT_L + xi
        cdm_v  = float(cdm_interp[xi])
        py_cdm = max(PLOT_T, min(PLOT_B, ty(cdm_v)))

        # ── GREEN: PLOT_T → py_cdm ──────────────────────────────────────────
        gh = py_cdm - PLOT_T
        if gh > 0:
            for dy in range(gh):
                t = dy / max(gh-1, 1)          # 0=top(pale) → 1=CDM(rich)
                r = int(195 + (1-t)*40)        # 235→195
                g = int(220 + (1-t)*20)        # 240→220
                b = int(195 + (1-t)*40)        # 235→195
                img_arr[PLOT_T + dy, px_x] = [r, g, b]

        if cdm_v >= 0.50:
            # ── YELLOW: py_cdm → py_050 ─────────────────────────────────────
            yh = py_050 - py_cdm
            if yh > 0:
                for dy in range(yh):
                    t = dy / max(yh-1, 1)      # 0=CDM edge → 1=0.5 edge
                    # deepens toward both edges (CDM boundary above, 0.5 line below),
                    # lightest at midpoint — edge proximity = higher saturation
                    edge = abs(t - 0.5) * 2    # 1 at edges, 0 at midpoint
                    r = 255
                    g = int(220 - edge*55)     # 165–220: richer amber at edges
                    b = int(140 - edge*60)     # 80–140: deeper at edges
                    img_arr[py_cdm + dy, px_x] = [r, g, b]

            # ── ROSE: py_050 → PLOT_B ───────────────────────────────────────
            rh = PLOT_B - py_050
            if rh > 0:
                for dy in range(rh):
                    t = dy / max(rh-1, 1)      # 0=0.5 line(rich) → 1=bottom(pale)
                    r = int(220 - (1-t)*25)    # 195→220
                    g = int(160 - (1-t)*30)    # 130→160
                    b = int(170 - (1-t)*30)    # 140→170
                    img_arr[py_050 + dy, px_x] = [r, g, b]

        else:
            # CDM below 0.5: rose fills from py_cdm to PLOT_B
            # upper sub-band (py_cdm → py_050): lighter rose
            uh = py_050 - py_cdm
            if uh > 0:
                for dy in range(uh):
                    t = dy / max(uh-1, 1)
                    r = int(235 - t*15)
                    g = int(190 - t*30)
                    b = int(200 - t*30)
                    img_arr[py_cdm + dy, px_x] = [r, g, b]
            # lower sub-band (py_050 → PLOT_B): standard rose
            rh = PLOT_B - py_050
            if rh > 0:
                for dy in range(rh):
                    t = dy / max(rh-1, 1)
                    r = int(220 - (1-t)*25)
                    g = int(160 - (1-t)*30)
                    b = int(170 - (1-t)*30)
                    img_arr[py_050 + dy, px_x] = [r, g, b]

# ── Rolling mean trend line ──────────────────────────────────────────────────
def draw_rolling_mean(draw, times, values, col, window=3, width=4, alpha=90):
    """Draw a faint rolling-mean trend line behind SNR/DTP to aid readability.
    window: number of turns to average (3-turn default).
    Drawn as a thin solid line in the same colour at reduced opacity.
    Clamped to the raw data maximum to prevent spline overshoot above actual peaks."""
    if len(values) < window:
        return
    rm_times, rm_vals = [], []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        rm_times.append(times[i])
        rm_vals.append(sum(values[lo:i+1]) / (i - lo + 1))
    raw_max = max(values)
    tn, vn = smooth(rm_times, rm_vals, clamp_max=raw_max)
    pts = [(tx(t), ty(v)) for t, v in zip(tn, vn)]
    # Blend colour toward white to make it visually recessive
    r = int(col[0] * 0.45 + 255 * 0.55)
    g = int(col[1] * 0.45 + 255 * 0.55)
    b = int(col[2] * 0.45 + 255 * 0.55)
    faint = (r, g, b)
    for i in range(len(pts) - 1):
        seg(draw, pts[i], pts[i+1], faint, width)

# ── Draw SNR solid curve ─────────────────────────────────────────────────────
def draw_solid(draw, times, values, col, width=9):
    tn, vn = smooth(times, values)
    pts = [(tx(t), ty(v)) for t,v in zip(tn,vn)]
    for i in range(len(pts)-1):
        seg(draw, pts[i], pts[i+1], col, width)

# ── Draw DTP dotted curve ────────────────────────────────────────────────────
def draw_dotted(draw, times, values, col, width=9):
    """DTP curve: uniform short dashes along the curve path."""
    tn, vn = smooth(times, values)
    pts = [(tx(t), ty(v)) for t,v in zip(tn,vn)]
    dash_len = 18   # px of dash
    gap_len  = 18   # px of gap — equal to dash for equidistant spacing
    cycle    = dash_len + gap_len
    acc = 0.0
    in_dash = True
    dash_acc = 0.0
    for i in range(len(pts)-1):
        x0,y0 = pts[i]; x1,y1 = pts[i+1]
        seg_len = math.hypot(x1-x0, y1-y0)
        if seg_len < 0.5:
            continue
        pos = 0.0
        while pos < seg_len:
            phase = acc % cycle
            if phase < dash_len:
                # inside a dash — draw up to end of dash or end of segment
                remaining_dash = dash_len - phase
                draw_len = min(remaining_dash, seg_len - pos)
                t0 = pos / seg_len
                t1 = (pos + draw_len) / seg_len
                px0 = int(x0 + (x1-x0)*t0); py0 = int(y0 + (y1-y0)*t0)
                px1 = int(x0 + (x1-x0)*t1); py1 = int(y0 + (y1-y0)*t1)
                seg(draw, (px0,py0), (px1,py1), col, width)
                pos += draw_len
                acc += draw_len
            else:
                # inside a gap
                remaining_gap = cycle - phase
                skip = min(remaining_gap, seg_len - pos)
                pos += skip
                acc += skip

# ── Draw CDM curve — smooth solid with white halo for contrast ───────────────
def draw_cdm(draw, times, values, col, width=9):
    tn, vn = smooth(times, values)
    pts = [(tx(t), ty(v)) for t,v in zip(tn,vn)]
    # White outline pass first — wider than the line itself — so CDM reads
    # clearly against both the rose zone and the yellow/green zones
    for i in range(len(pts)-1):
        seg(draw, pts[i], pts[i+1], CDM_OUTLINE, width + 6)
    # CDM line pass
    for i in range(len(pts)-1):
        seg(draw, pts[i], pts[i+1], col, width)
    # Return the spline values so the zone fill can use the same interpolation
    return vn

# ── Legend ───────────────────────────────────────────────────────────────────
def draw_legend(draw, f_leg):
    PAD, ROW, SW, GAP = 16, 52, 60, 14
    entries = [
        ("SNR", SNR_COL, "solid"),
        ("DTP", DTP_COL, "dotted"),
        ("CDM", CDM_COL, "dot-dash"),
        ("ST",  (80,80,80), "open-circle"),
        ("IP",  (40,40,40), "solid-dot"),
    ]
    dummy = ImageDraw.Draw(Image.new("RGB",(1,1)))
    max_tw = max(int(dummy.textlength(e[0], font=f_leg)) for e in entries)
    LW = PAD + SW + GAP + max_tw + PAD
    LH = PAD + ROW * len(entries) + PAD

    lr = PLOT_R - 10
    lb = PLOT_B - 10
    ll = lr - LW
    lt = lb - LH
    draw.rectangle([ll,lt,lr,lb], fill=(255,255,255,230), outline=(100,100,110), width=2)

    for ri,(name,col,style) in enumerate(entries):
        ym = lt + PAD + ri*ROW + ROW//2
        sx = ll + PAD
        ex = sx + SW
        cx = (sx+ex)//2

        if style == "solid":
            draw.line([(sx,ym),(ex,ym)], fill=col, width=7)
        elif style == "dotted":
            x=sx; on=True
            while x < ex:
                xe = min(x+(10 if on else 5), ex)
                if on: draw.line([(x,ym),(xe,ym)], fill=col, width=7)
                x=xe; on=not on
        elif style == "dot-dash":
            for pt,pl in [("d",14),("g",4),("o",0),("g",4),("d",14)]:
                if sx >= ex: break
                if pt=="d":
                    xe=min(sx+pl,ex); draw.line([(sx,ym),(xe,ym)],fill=col,width=7); sx=xe
                elif pt=="g": sx=min(sx+pl,ex)
                elif pt=="o": draw.ellipse([sx-4,ym-4,sx+4,ym+4],fill=col)
        elif style == "open-circle":
            r=11; draw.ellipse([cx-r,ym-r,cx+r,ym+r],outline=col,fill=(255,255,255),width=3)
        elif style == "solid-dot":
            r=13; draw.ellipse([cx-r,ym-r,cx+r,ym+r],fill=col)

        draw.text((ll+PAD+SW+GAP, ym - f_leg.size//2), name, font=f_leg, fill=(20,20,20))

# ── Zone labels (right margin) ───────────────────────────────────────────────
def draw_zone_labels(draw, f_zone):
    # Fixed labels on right side
    labels = [
        (0.75, "Above CDM\n(genuine)",   (60,120,60)),
        (0.50, "Amber zone\n(CDM≥0.50)", (160,110,0)),
        (0.25, "Below 0.50\n(scaffolded)",(160,50,60)),
    ]
    for v, text, col in labels:
        py = ty(v)
        for i, line in enumerate(text.split("\n")):
            draw.text((PLOT_R + 16, py - 20 + i*30), line, font=f_zone, fill=col)

# ── Main renderer ────────────────────────────────────────────────────────────
def render(json_path, output_path):
    with open(json_path) as f:
        data = json.load(f)

    obs = data.get("observations", [])
    if not obs:
        print("No observations."); return

    # Compute CDM accumulation with SNR-gated decay.
    # Spec (prompt line 67):
    #   SNR >= 0.50: CDM(t) = CDM(t-1) + increment(t) × (1 − CDM(t-1))
    #   SNR <  0.50: CDM(t) = CDM(t-1) − 3 × increment(t) × CDM(t-1)
    #   SNR <  0.30: floor — drop is at least 0.15 regardless of increment size.
    SNR_DECAY_THRESHOLD  = 0.50
    SNR_FLOOR_THRESHOLD  = 0.30
    CDM_FLOOR_DROP       = 0.15
    cdm_acc, cdm = [], 0.0
    for o in obs:
        increment = o.get("cdm_increment", 0.0)
        snr_val   = o.get("snr", 0.5)
        if snr_val >= SNR_DECAY_THRESHOLD:
            cdm = min(cdm + increment * (1.0 - cdm), 1.0)
        else:
            drop = 3.0 * increment * cdm
            if snr_val < SNR_FLOOR_THRESHOLD:
                drop = max(drop, CDM_FLOOR_DROP)
            cdm = max(cdm - drop, 0.0)
        cdm_acc.append(round(cdm, 4))

    times   = [0.0] + [o["timestamp_min"] for o in obs]
    snr_raw = [0.0] + [o["snr"]           for o in obs]
    dtp_raw = [0.0] + [o["dtp"]           for o in obs]
    cdm_raw = [0.0] + cdm_acc

    f_title, f_axis_l, f_tick, f_label, f_leg, f_zone = load_fonts()

    # ── Base canvas ──────────────────────────────────────────────────────────
    img = Image.new("RGB", (W, H), BG)
    arr = np.array(img)

    # ── Pre-compute CDM spline so zone fill uses identical interpolation ────
    # smooth() returns (tn, vn); we only need vn (600-point spline values)
    _, cdm_spline_vals = smooth(times, cdm_raw)

    # ── Zone fill (numpy pixel ops) ──────────────────────────────────────────
    draw_zones(arr, times, cdm_raw, cdm_spline_vals=cdm_spline_vals)
    img = Image.fromarray(arr.astype(np.uint8))
    draw = ImageDraw.Draw(img)

    # ── Plot area border ─────────────────────────────────────────────────────
    draw.rectangle([PLOT_L, PLOT_T, PLOT_R, PLOT_B], outline=AXIS_COL, width=2)

    # 0.50 reference line only (subtle, marks zone boundary)
    draw.line([(PLOT_L, ty(0.5)),(PLOT_R, ty(0.5))], fill=(160,160,170), width=2)

    # ── Curves ───────────────────────────────────────────────────────────────
    # Rolling mean trend lines drawn first (behind main curves)
    draw_rolling_mean(draw, times, snr_raw, SNR_COL, window=3, width=4)
    draw_rolling_mean(draw, times, dtp_raw, DTP_COL, window=3, width=4)
    draw_cdm(draw, times, cdm_raw, CDM_COL, width=9)
    draw_solid(draw, times, snr_raw, SNR_COL, width=9)
    draw_dotted(draw, times, dtp_raw, DTP_COL, width=9)

    # ── Markers ──────────────────────────────────────────────────────────────
    for o in obs:
        t     = o["timestamp_min"]
        sv    = o["snr"];  dv = o["dtp"]
        is_ip = o.get("is_ip", False)
        label = o.get("label","")
        sx,sy = tx(t), ty(sv)
        dx,dy = tx(t), ty(dv)

        if is_ip:
            r = 14
            for px,py in [(sx,sy),(dx,dy)]:
                draw.ellipse([px-r,py-r,px+r,py+r], fill=(40,40,40), outline=(255,255,255), width=2)
            if label:
                label_y = max(PLOT_T + 5, min(sy, dy) - 38)
                draw.text((sx-16, label_y), label, font=f_label, fill=(30,30,30))
        else:
            r = 8
            for px,py in [(sx,sy),(dx,dy)]:
                draw.ellipse([px-r,py-r,px+r,py+r], fill=(255,255,255), outline=(80,80,80), width=2)
            if label:
                draw.text((sx-10, sy-30), label, font=f_label, fill=(80,80,80))

    # ── Clip overdraw above/below plot boundary ──────────────────────────────
    # Any curve halo (white outline, ellipse caps) that extends above PLOT_T or
    # below PLOT_B is painted over with the background colour, then the border
    # rectangle is redrawn on top so the boundary line stays crisp.
    draw.rectangle([0,       0,      W,      PLOT_T - 1], fill=BG)
    draw.rectangle([0,       PLOT_B + 1, W,  H         ], fill=BG)
    draw.rectangle([0,       PLOT_T,     PLOT_L - 1, PLOT_B], fill=BG)
    draw.rectangle([PLOT_R + 1, PLOT_T,  W,          PLOT_B], fill=BG)
    draw.rectangle([PLOT_L, PLOT_T, PLOT_R, PLOT_B], outline=AXIS_COL, width=2)
    # Also repaint the 0.50 reference line (was inside plot area, stays intact,
    # but redraw for consistency after border refresh)
    draw.line([(PLOT_L, ty(0.5)), (PLOT_R, ty(0.5))], fill=(160, 160, 170), width=2)

    # ── X axis — 5-minute marks only, no grid lines ─────────────────────────
    # Drawn after the clip pass so tick marks and labels are not erased
    # by the margin-overdraw rectangles above.
    for m in range(0, 41, 5):
        px = tx(m)
        draw.line([(px, PLOT_B), (px, PLOT_B + 14)], fill=AXIS_COL, width=2)
        label = f"{m}'"
        tw = int(draw.textlength(label, font=f_tick))
        draw.text((px - tw//2, PLOT_B + 18), label, font=f_tick, fill=AXIS_COL)

    # ── Y axis — decimal marks only (0.0–1.0), no grid lines ────────────────
    # Drawn after the clip pass for the same reason.
    for v in np.arange(0, 1.001, 0.1):
        py = ty(v)
        draw.line([(PLOT_L - 14, py), (PLOT_L, py)], fill=AXIS_COL, width=2)
        label = f"{v:.1f}"
        tw = int(draw.textlength(label, font=f_tick))
        draw.text((PLOT_L - tw - 18, py - f_tick.size//2), label, font=f_tick, fill=AXIS_COL)

    # ── Axis labels ──────────────────────────────────────────────────────────
    # X axis label
    x_label = "Elapsed Time from Dialogue Onset (minutes)"
    tw = int(draw.textlength(x_label, font=f_axis_l))
    draw.text(((PLOT_L+PLOT_R-tw)//2, PLOT_B + 55), x_label, font=f_axis_l, fill=AXIS_COL)

    # Y axis label (rotated) — paste refreshes the draw context
    y_label = "Score (0.0 – 1.0)"
    tmp = Image.new("RGBA", (400, 50), (0,0,0,0))
    td  = ImageDraw.Draw(tmp)
    td.text((0,0), y_label, font=f_axis_l, fill=AXIS_COL)
    tmp = tmp.rotate(90, expand=True)
    img.paste(tmp, (10, (PLOT_T+PLOT_B-tmp.height)//2), tmp)
    draw = ImageDraw.Draw(img)

    # ── Title ────────────────────────────────────────────────────────────────
    title = "SNR / DTP / CDM trajectory over time"
    tw = int(draw.textlength(title, font=f_title))
    draw.text(((W-tw)//2, 40), title, font=f_title, fill=TITLE_COL)

    # ── Legend ───────────────────────────────────────────────────────────────
    draw_legend(draw, f_leg)

    # ── Zone legend at bottom ────────────────────────────────────────────────
    zone_entries = [
        ((160, 210, 160), "Generative space",  "above CDM: low constraint, high surprisal potential"),
        ((240, 200, 100), "Transitional band",  "CDM to 0.5: narrowing distribution, diminishing entropy"),
        ((210, 150, 160), "Scaffolded space",   "below 0.5: high constraint, low surprisal"),
    ]
    swatch_w, swatch_h = 48, 30
    col_gap = 80
    row_y = PLOT_B + 100
    # measure total width to centre
    dummy2 = ImageDraw.Draw(Image.new("RGB",(1,1)))
    total_w = 0
    for _, name, desc in zone_entries:
        total_w += swatch_w + 12 + int(dummy2.textlength(name + " — " + desc, font=f_tick))
    total_w += col_gap * (len(zone_entries)-1)
    x = (W - total_w) // 2
    for col_rgb, name, desc in zone_entries:
        # colour swatch
        draw.rectangle([x, row_y, x+swatch_w, row_y+swatch_h], fill=col_rgb, outline=(120,120,130), width=1)
        # text
        text = f"{name} — {desc}"
        draw.text((x + swatch_w + 12, row_y + 2), text, font=f_tick, fill=AXIS_COL)
        tw = int(draw.textlength(text, font=f_tick))
        x += swatch_w + 12 + tw + col_gap

    img.save(output_path, dpi=(150,150))
    print(f"Saved: {output_path}")


def render_blank_template(output_path):
    """Generate the blank T3 template PNG — axes, zones, labels, no data."""
    f_title, f_axis_l, f_tick, f_label, f_leg, f_zone = load_fonts()

    img = Image.new("RGB", (W, H), BG)
    arr = np.array(img)

    # Blank template: green above 0.5, rose below 0.5 — no yellow zone.
    # Achieved by fixing CDM flat at 0.5 exactly: no CDM > 0.5 means no amber band.
    blank_times = [0.0, 40.0]
    blank_cdm   = [0.5, 0.5]
    draw_zones(arr, blank_times, blank_cdm)
    img = Image.fromarray(arr.astype(np.uint8))
    draw = ImageDraw.Draw(img)

    draw.rectangle([PLOT_L, PLOT_T, PLOT_R, PLOT_B], outline=AXIS_COL, width=2)

    # X axis
    for m in range(0, 41, 5):
        px = tx(m)
        draw.line([(px, PLOT_B),(px, PLOT_B+14)], fill=AXIS_COL, width=2)
        label = f"{m}'"
        tw = int(draw.textlength(label, font=f_tick))
        draw.text((px-tw//2, PLOT_B+18), label, font=f_tick, fill=AXIS_COL)

    # Y axis
    for v in np.arange(0, 1.001, 0.1):
        py = ty(v)
        draw.line([(PLOT_L-14, py),(PLOT_L, py)], fill=AXIS_COL, width=2)
        label = f"{v:.1f}"
        tw = int(draw.textlength(label, font=f_tick))
        draw.text((PLOT_L-tw-18, py-f_tick.size//2), label, font=f_tick, fill=AXIS_COL)

    draw.line([(PLOT_L, ty(0.5)),(PLOT_R, ty(0.5))], fill=(160,160,170), width=2)

    # Axis labels
    x_label = "Elapsed Time from Dialogue Onset (minutes)"
    tw = int(draw.textlength(x_label, font=f_axis_l))
    draw.text(((PLOT_L+PLOT_R-tw)//2, PLOT_B+55), x_label, font=f_axis_l, fill=AXIS_COL)

    tmp = Image.new("RGBA",(400,50),(0,0,0,0))
    td  = ImageDraw.Draw(tmp)
    td.text((0,0), "Score (0.0 – 1.0)", font=f_axis_l, fill=AXIS_COL)
    tmp = tmp.rotate(90, expand=True)
    img.paste(tmp, (10,(PLOT_T+PLOT_B-tmp.height)//2), tmp)
    draw = ImageDraw.Draw(img)

    # Title
    title = "SNR / DTP / CDM trajectory over time"
    tw = int(draw.textlength(title, font=f_title))
    draw.text(((W-tw)//2, 40), title, font=f_title, fill=TITLE_COL)

    # Zone legend
    zone_entries = [
        ((160,210,160), "Generative space",  "above CDM: low constraint, high surprisal potential"),
        ((240,200,100), "Transitional band",  "CDM to 0.5: narrowing distribution, diminishing entropy"),
        ((210,150,160), "Scaffolded space",   "below 0.5: high constraint, low surprisal"),
    ]
    swatch_w, swatch_h = 48, 30
    col_gap = 80
    row_y = PLOT_B + 100
    dummy2 = ImageDraw.Draw(Image.new("RGB",(1,1)))
    total_w = 0
    for _, name, desc in zone_entries:
        total_w += swatch_w + 12 + int(dummy2.textlength(name+" — "+desc, font=f_tick))
    total_w += col_gap*(len(zone_entries)-1)
    x = (W-total_w)//2
    for col_rgb, name, desc in zone_entries:
        draw.rectangle([x, row_y, x+swatch_w, row_y+swatch_h], fill=col_rgb, outline=(120,120,130), width=1)
        text = f"{name} — {desc}"
        draw.text((x+swatch_w+12, row_y+2), text, font=f_tick, fill=AXIS_COL)
        tw = int(draw.textlength(text, font=f_tick))
        x += swatch_w+12+tw+col_gap

    # Curve legend (no data lines drawn)
    draw_legend(draw, f_leg)

    img.save(output_path, dpi=(150,150))
    print(f"Saved blank template: {output_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--blank":
        op = sys.argv[2] if len(sys.argv) > 2 else "template_3_snr_dtp_cdm.png"
        render_blank_template(op)
    else:
        jp = sys.argv[1] if len(sys.argv) > 1 else "observation_data.json"
        op = sys.argv[2] if len(sys.argv) > 2 else "T3_snr_dtp_cdm.png"
        render(jp, op)

