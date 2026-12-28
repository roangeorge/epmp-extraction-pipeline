"""
EPMP Template 2 — Competency Table Overlay Renderer  (v2)

Pixel-measured from the actual 1400×900 template PNG.

Layout:
  Header band:   y=141–219  (navy)
  Data rows:     y=219 onward, 11 rows of ~50px each
  Columns:
    Competency:  x=41  – 401  (w=360)
    Role:        x=401 – 799  (w=398)
    IP cols:     x=799, pitch=80px per IP (5 IPs → x=799,879,959,1039,1119)
    Notes:       x=1199 – 1359 (w=160)

JSON shape expected:
  inflection_points: [{code, label}, ...]
  competencies: {name: {IP1: rating, IP2: rating, ...}, ...}

UGF role descriptions and cluster info are hardcoded here (authoritative source).
"""

import json, sys, os
from PIL import Image, ImageDraw, ImageFont

# ── Layout constants ──────────────────────────────────────────────────────────
PAGE_W, PAGE_H = 1400, 900

HEADER_Y  = 141
DATA_Y    = 219
ROW_H     = 50          # (766-219)/11 ≈ 49.7 → 50
CELL_PAD  = 6

# Revised layout: Competency halved; Role widened to fit full text (3 lines @ 9pt);
# freed space split 2/3 to IPs, 1/3 to Notes
COL_COMP  = {'x':  41, 'w': 180}   # was 360, halved
COL_ROLE  = {'x': 221, 'w': 240}   # widened to fit longest role text in 3 lines
IP_X0     = 461         # x of first IP column
IP_W      = 123         # width of each IP column
NOTES_W   = 279         # Diagnostic Notes column width

DIVIDER_COL = (160, 165, 172)  # thin grey column dividers

# ── Colours ───────────────────────────────────────────────────────────────────
ACTIVE_BG  = (52, 168, 83)
PARTIAL_BG = (251, 188, 4)
ABSENT_BG  = (210, 215, 220)
ACT_FG     = (255, 255, 255)
ABS_FG     = (80,  80,  80)
ROW_FG     = (30,  30,  30)
BG_WHITE   = (255, 255, 255)
BG_LIGHT   = (240, 240, 238)

CLUSTER_COLOURS = {
    'generative':  (52, 138, 52),
    'bridging':    (180, 110, 0),
    'orientation': (27,  45,  62),
}

# ── UGF competency definitions (authoritative — from UGF reference table) ─────
# Each entry: (json_key, display_name, symbol, cluster, role_description, diagnostic_notes_template)
# diagnostic_notes_template is left blank here — filled from JSON or left empty
UGF_COMPETENCIES = [
    (
        'systemic',
        'Systemic',
        '●',
        'generative',
        'Frames AI as part of a broader system; manages transversal RSG dependencies vital to renewal.',
    ),
    (
        'reflexive',
        'Reflexive',
        '●',
        'generative',
        'Enables self-revision and questioning of postulates — generative condition of sustained epistemic leadership.',
    ),
    (
        'relational',
        'Relational',
        '●',
        'generative',
        'Maps mutual influences and dependencies — generates the relational texture driving DTP beyond the boundary.',
    ),
    (
        'contextual',
        'Contextual',
        '●',
        'generative',
        'Adapts framing to specific context — orientation competency; can be mobilised independently of boundary crossing.',
    ),
    (
        'temporality',
        'Temporality',
        '●',
        'generative',
        'Structures dialogue on temporal horizons — past, present, emerging — generates SK as sustained coherence.',
    ),
    (
        'recurrent_patterns',
        'Recurring patterns',
        '●',
        'generative',
        'Detects and returns to recurring patterns — manages the recursive coherence structure of genuine epistemic action.',
    ),
    (
        'indirect_feedback_effects',
        'Indirect / feedback',
        '●',
        'generative',
        'Maps non-linear causality and feedback loops — generates the model tension that protects and elevates DTP.',
    ),
    (
        'complexity_management',
        'Complexity Management',
        '●',
        'generative',
        'Maintains uncertainty without premature closure — sustaining genuine coherence under complexity without simplification.',
    ),
    (
        'synthesis_integration',
        'Dialogic synthesis & integration',
        '●',
        'generative',
        'Triangulates between domains and perspectives — generates the transversal integration producing highest DTP readings.',
    ),
    (
        'meaning_purpose',
        'Meaning / purpose',
        '◆',
        'bridging',
        'Anchors exchanges to an explicit intention — prevents drift toward constitutive directionality of epistemic leadership.',
    ),
    (
        'ethics_values',
        'Ethics / Values',
        '■',
        'orientation',
        'Normative orientation — establishes the normative dimension of interaction. Non-condition of membrane boundary crossing.',
    ),
]

# ── Fonts ─────────────────────────────────────────────────────────────────────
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
        fb  = ImageFont.truetype(bold, 11) if bold else ImageFont.load_default()
        fr  = ImageFont.truetype(reg,   9) if reg  else ImageFont.load_default()
        fa  = ImageFont.truetype(bold, 10) if bold else ImageFont.load_default()
        fhd = ImageFont.truetype(bold, 10) if bold else ImageFont.load_default()
    except Exception:
        d = ImageFont.load_default()
        fb = fr = fa = fhd = d
    return {'bold': fb, 'reg': fr, 'act': fa, 'hdr': fhd}


# ── Text utilities ────────────────────────────────────────────────────────────
def wrap_text(draw, text, font, max_width):
    words = str(text).split()
    lines, cur = [], ""
    for word in words:
        test = (cur + " " + word).strip()
        if draw.textlength(test, font=font) <= max_width:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def draw_cell_text(draw, text, x, y, w, h, font, fg, max_lines=2, centre_h=True):
    lines  = wrap_text(draw, text, font, w - 2 * CELL_PAD)
    line_h = font.size + 3
    clipped = lines[:max_lines]
    total_h = len(clipped) * line_h
    if centre_h:
        start_y = y + max(CELL_PAD, (h - total_h) // 2)
    else:
        start_y = y + CELL_PAD
    for i, line in enumerate(clipped):
        ty = start_y + i * line_h
        if ty + line_h > y + h - 2:
            break
        draw.text((x + CELL_PAD, ty), line, font=font, fill=fg)


def activation_colour(rating):
    r = str(rating).strip().lower()
    if r == 'active':
        return ACTIVE_BG, ACT_FG, 'Active'
    elif r == 'partial':
        return PARTIAL_BG, ACT_FG, 'Partial'
    else:
        return ABSENT_BG, ABS_FG, 'Absent'


# ── Main renderer ─────────────────────────────────────────────────────────────
def render_competency_table(json_path, template_path, output_path):
    with open(json_path) as f:
        data = json.load(f)

    ips        = data.get('inflection_points', [])   # [{code, label}, ...]
    comp_data  = data.get('competencies', {})          # {key: {IP1: rating, ...}}
    n_ips      = len(ips)

    notes_x    = IP_X0 + n_ips * IP_W                 # dynamic Notes column x
    row_x_end  = notes_x + NOTES_W

    img  = Image.open(template_path).convert('RGBA')
    draw = ImageDraw.Draw(img)
    fonts = load_fonts()
    fb, fr, fa, fhd = fonts['bold'], fonts['reg'], fonts['act'], fonts['hdr']

    NAVY = (27, 45, 62)

    # ── Helper: draw vertical divider line (header + data zone) ──────────────
    def draw_divider(x, y_top, y_bot):
        draw.line([(x, y_top), (x, y_bot)], fill=DIVIDER_COL, width=1)

    # ── Repaint entire header band from Role right-edge onward ───────────────
    # Covers all baked-in placeholder text (incl. old Role text and ghost)
    draw.rectangle([COL_ROLE['x'], HEADER_Y + 1, row_x_end - 1, DATA_Y - 1],
                   fill=NAVY)
    # Also repaint Competency header area (left of Role)
    draw.rectangle([COL_COMP['x'], HEADER_Y + 1,
                    COL_COMP['x'] + COL_COMP['w'] - 1, DATA_Y - 1],
                   fill=NAVY)

    # Write Competency header
    draw_cell_text(draw, 'Competency',
                   COL_COMP['x'], HEADER_Y, COL_COMP['w'], DATA_Y - HEADER_Y,
                   fhd, (255, 255, 255), max_lines=2)

    # Write Role header
    draw.rectangle([COL_ROLE['x'], HEADER_Y + 1,
                    COL_ROLE['x'] + COL_ROLE['w'] - 1, DATA_Y - 1],
                   fill=NAVY)
    draw_cell_text(draw, 'Role in Membrane Boundary Crossing',
                   COL_ROLE['x'], HEADER_Y, COL_ROLE['w'], DATA_Y - HEADER_Y,
                   fhd, (255, 255, 255), max_lines=2)

    # Write IP column headers
    for i, ip in enumerate(ips):
        cx = IP_X0 + i * IP_W
        line_h = fhd.size + 3
        lines_to_draw = [ip['code']]
        # Wrap the label into the IP column width
        wrapped_label = wrap_text(draw, ip['label'], fhd, IP_W - 2 * CELL_PAD)
        lines_to_draw += wrapped_label[:2]
        total_h = len(lines_to_draw) * line_h
        start_y = HEADER_Y + max(4, (DATA_Y - HEADER_Y - total_h) // 2)
        for li, line in enumerate(lines_to_draw):
            ty = start_y + li * line_h
            if ty + line_h > DATA_Y - 2:
                break
            draw.text((cx + CELL_PAD, ty), line, font=fhd, fill=(255, 255, 255))

    # Write Notes header
    draw_cell_text(draw, 'Diagnostic Notes',
                   notes_x, HEADER_Y, NOTES_W, DATA_Y - HEADER_Y,
                   fhd, (255, 255, 255), max_lines=2)

    # ── Draw competency rows ──────────────────────────────────────────────────
    for idx, (key, name, symbol, cluster, role_desc) in enumerate(UGF_COMPETENCIES):
        y  = DATA_Y + idx * ROW_H
        bg = BG_WHITE if idx % 2 == 0 else BG_LIGHT
        cc = CLUSTER_COLOURS.get(cluster, (30, 30, 30))

        # Full-width row background (comp + role + IP cols + notes)
        draw.rectangle([COL_COMP['x'], y, row_x_end, y + ROW_H], fill=bg)

        # Competency name — clipped to COL_COMP width
        draw_cell_text(draw, f"{symbol} {name}",
                       COL_COMP['x'], y, COL_COMP['w'], ROW_H,
                       fb, cc, max_lines=2)

        # Role description — clipped to COL_ROLE width
        draw_cell_text(draw, role_desc,
                       COL_ROLE['x'], y, COL_ROLE['w'], ROW_H,
                       fr, ROW_FG, max_lines=3)

        # Activation cells — look up by IP code
        ratings = comp_data.get(key, {})
        for ri, ip in enumerate(ips):
            ip_code = ip['code']
            rating  = ratings.get(ip_code, 'Absent')
            abg, afg, label = activation_colour(rating)
            col_x = IP_X0 + ri * IP_W
            pad   = 6
            ax, ay = col_x + pad, y + pad
            aw, ah = IP_W - 2 * pad, ROW_H - 2 * pad
            draw.rectangle([ax, ay, ax + aw, ay + ah], fill=abg)
            tw = draw.textlength(label, font=fa)
            draw.text(
                (ax + (aw - tw) // 2, ay + (ah - fa.size) // 2),
                label, font=fa, fill=afg
            )

        # Diagnostic notes (from JSON if present, else blank)
        notes_key = key + '_notes'
        notes = data.get(notes_key, comp_data.get(key, {}).get('notes', ''))
        if notes:
            draw_cell_text(draw, notes,
                           notes_x, y, NOTES_W, ROW_H,
                           fr, ROW_FG, max_lines=3)

        # Row bottom border
        draw.line([(COL_COMP['x'], y + ROW_H), (row_x_end, y + ROW_H)],
                  fill=(190, 195, 200), width=1)

    # ── Column dividers (full height: header top to last data row bottom) ─────
    data_bot = DATA_Y + len(UGF_COMPETENCIES) * ROW_H
    y_top    = HEADER_Y + 1
    # Between Competency and Role
    draw_divider(COL_ROLE['x'], y_top, data_bot)
    # Between Role and IP1
    draw_divider(IP_X0, y_top, data_bot)
    # Between each IP column
    for i in range(1, n_ips):
        draw_divider(IP_X0 + i * IP_W, y_top, data_bot)
    # Between last IP and Notes
    draw_divider(notes_x, y_top, data_bot)
    # Right edge of Notes
    draw_divider(row_x_end, y_top, data_bot)

    img = img.convert('RGB')
    img.save(output_path, dpi=(150, 150))
    print(f"  Saved: {output_path}")


if __name__ == '__main__':
    json_path     = sys.argv[1] if len(sys.argv) > 1 else 'observation_data.json'
    template_path = sys.argv[2] if len(sys.argv) > 2 else 'template_t2.png'
    output_path   = sys.argv[3] if len(sys.argv) > 3 else 'T2_competency_table.png'
    render_competency_table(json_path, template_path, output_path)
