"""
EPMP Template 1 — Bridging Table Overlay Renderer  (v8)

Pixel-measured from the 3320×1176 template PNG.

Column layout (x_start, x_end):
  ip_st:          10  –  569   (w=559)
  human:         569  – 1124   (w=555)
  ai:           1124  – 1679   (w=555)
  overlap:      1679  – 1974   (w=295)
  timestamp:    1974  – 2196   (w=222)
  evidence:     2196  – 2675   (w=479)
  conditioned:  2675  – 3100   (w=425)
  snr:          3100  – 3198   (w= 98)
  dtp:          3199  – 3319   (w=121)

Row layout:
  Header band:  y=253–327
  Data rows:    y=327, row_h=88, 7 rows max, data_end=943
  Arc bordeaux: y=942–990
  Arc headers:  y=991–1058
  Arc content:  y=1059–1175  (expanded: navy line at 1136 painted over)

Usage:
    python render_t1_v8.py observation_data.json \
        template.png ./outputs
"""

import json, sys, os
from PIL import Image, ImageDraw, ImageFont

# ── Layout constants ──────────────────────────────────────────────────────────
PAGE_W, PAGE_H   = 3320, 1176

DATA_START_Y     = 327
ROW_H            = 88         # (942-327)/7 = 87.9 → 88
ROWS_PER_PAGE    = 7
DATA_END_Y       = DATA_START_Y + ROWS_PER_PAGE * ROW_H   # 943

# Arc zone (baked into template — paint white on non-final pages)
ARC_BORDEAUX_Y   = 942
ARC_HDR_Y        = 991
ARC_CONTENT_Y    = 1059
ARC_END_Y        = PAGE_H     # 1176

# Arc column x positions (pixel-measured from template header band)
ARC_COL_X        = [10, 1106, 2212, 3310]

# Column divider x positions (between columns — drawn as visible lines over data rows)
# These mark the LEFT edge of the NEXT column, i.e. the divider sits between columns
COL_DIVIDERS     = [569, 1124, 1679, 1974, 2196, 2675, 3100, 3199]
DIVIDER_COLOUR   = (110, 118, 138)   # dark steel-grey — clearly visible on both navy and white bg
DIVIDER_WIDTH    = 2

CELL_PAD         = 10

# ── Column definitions ────────────────────────────────────────────────────────
# SNR/DTP corrected from pixel scan: divider is the white pixel at x=3198
# SNR: x=3100–3197 (w=98), DTP: x=3199–3319 (w=121)
COLS = {
    'ip_st':          {'x':   10, 'w': 559},
    'human':          {'x':  569, 'w': 555},
    'ai':             {'x': 1124, 'w': 555},
    'overlap':        {'x': 1679, 'w': 295},
    'timestamp':      {'x': 1974, 'w': 222},
    'evidence':       {'x': 2196, 'w': 479},
    'conditioned_by': {'x': 2675, 'w': 425},
    'snr':            {'x': 3100, 'w':  98},
    'dtp':            {'x': 3199, 'w': 120},
}

# ── Colours ───────────────────────────────────────────────────────────────────
IP_BG    = (13,  27,  54)
IP_FG    = (255, 255, 255)
ST_FG    = (30,  30,  30)
BG_WHITE = (255, 255, 255)
BG_LIGHT = (234, 236, 240)


# ── Fonts ─────────────────────────────────────────────────────────────────────
def load_fonts():
    bold_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    ]
    reg_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ]
    obl_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Oblique.ttf",
    ]
    bold    = next((p for p in bold_paths if os.path.exists(p)), None)
    reg     = next((p for p in reg_paths  if os.path.exists(p)), None)
    obl     = next((p for p in obl_paths  if os.path.exists(p)), None)
    try:
        f_bold = ImageFont.truetype(bold, 16) if bold else ImageFont.load_default()
        f_reg  = ImageFont.truetype(reg,  15) if reg  else ImageFont.load_default()
        f_obl  = ImageFont.truetype(obl,  15) if obl  else ImageFont.load_default()
        f_tiny = ImageFont.truetype(reg,  13) if reg  else ImageFont.load_default()
    except Exception:
        d = ImageFont.load_default()
        f_bold = f_reg = f_obl = f_tiny = d
    return {'bold': f_bold, 'reg': f_reg, 'obl': f_obl, 'tiny': f_tiny}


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


def max_lines_for(row_h, font_size, pad=CELL_PAD):
    line_h = font_size + 4
    return max(1, (row_h - 2 * pad) // line_h)


def draw_cell(draw, text, col_key, y, row_h, font, fg):
    """Draw wrapped + clipped text centred vertically in a cell."""
    if not text:
        return
    col = COLS[col_key]
    cx, cw = col['x'], col['w']
    usable_w = cw - 2 * CELL_PAD
    ml = max_lines_for(row_h, font.size)
    lines = wrap_text(draw, text, font, usable_w)
    line_h = font.size + 4
    clipped = lines[:ml]
    total_h = len(clipped) * line_h
    start_y = y + max(CELL_PAD, (row_h - total_h) // 2)
    for i, line in enumerate(clipped):
        ty = start_y + i * line_h
        if ty + line_h > y + row_h - 2:
            break
        draw.text((cx + CELL_PAD, ty), line, font=font, fill=fg)


def draw_stance_cell(draw, text, col_key, y, row_h, f_obl, f_reg, fg):
    """Italic verbatim quote + em-dash + prose, clipped to cell."""
    if not text:
        return
    col = COLS[col_key]
    cx, cw = col['x'], col['w']
    cell_w = cw - 2 * CELL_PAD
    ml = max_lines_for(row_h, f_reg.size)
    line_h = f_reg.size + 4
    x0 = cx + CELL_PAD

    sep = None
    for candidate in [' — ', '—', ' -- ', '--']:
        if candidate in text:
            sep = candidate
            break

    if sep is None:
        lines = wrap_text(draw, text, f_reg, cell_w)
        clipped = lines[:ml]
        total_h = len(clipped) * line_h
        start_y = y + max(CELL_PAD, (row_h - total_h) // 2)
        for i, line in enumerate(clipped):
            ty = start_y + i * line_h
            if ty + line_h > y + row_h - 2:
                break
            draw.text((x0, ty), line, font=f_reg, fill=fg)
        return

    parts    = text.split(sep, 1)
    verbatim = parts[0].strip()
    prose    = parts[1].strip() if len(parts) > 1 else ""

    vlines = wrap_text(draw, verbatim, f_obl, cell_w)
    plines = wrap_text(draw, prose,    f_reg, cell_w)

    all_lines = [(ln, f_obl) for ln in vlines]
    if plines:
        all_lines.append(('— ' + plines[0], f_reg))
        for ln in plines[1:]:
            all_lines.append((ln, f_reg))

    clipped = all_lines[:ml]
    total_h = len(clipped) * line_h
    start_y = y + max(CELL_PAD, (row_h - total_h) // 2)
    for i, (line, font) in enumerate(clipped):
        ty = start_y + i * line_h
        if ty + line_h > y + row_h - 2:
            break
        draw.text((x0, ty), line, font=font, fill=fg)


# ── Arc content ───────────────────────────────────────────────────────────────
def fill_arc_content(draw, img, arc_data, fonts):
    """
    Expand arc content cells to fill the full arc zone height (down to page bottom),
    overpainting the thin navy border at y=1136-1137.
    Then write the text using the standard f_reg font (15pt) — same as data rows.
    """
    f = fonts['reg']   # 15pt — same as body text; cells are expanded to fit
    fg = (30, 30, 30)

    # Expand each arc cell downward: paint white from ARC_CONTENT_Y to PAGE_H-1
    for i in range(3):
        x0 = ARC_COL_X[i] + 1
        x1 = ARC_COL_X[i + 1] - 1
        # Paint white over the content area including the navy line at y=1136-1137
        draw.rectangle([x0, ARC_CONTENT_Y, x1, PAGE_H - 1], fill=BG_WHITE)

    # Now write text into the expanded cells
    # JSON keys: channel_capacity, equifinality, variety — each a dict with reading + justification
    for i, key in enumerate(['channel_capacity', 'equifinality', 'variety']):
        cell = arc_data.get(key, {})
        if not cell:
            continue
        reading     = cell.get('reading', '')
        justification = cell.get('justification', '')
        text = f"{reading} — {justification}" if justification else reading
        if not text:
            continue
        x0 = ARC_COL_X[i] + CELL_PAD
        x1 = ARC_COL_X[i + 1] - CELL_PAD
        cell_w = x1 - x0
        cell_h = PAGE_H - ARC_CONTENT_Y
        lines = wrap_text(draw, text, f, cell_w)
        line_h = f.size + 4
        # Start with a small top pad
        cy = ARC_CONTENT_Y + CELL_PAD
        for line in lines:
            if cy + line_h > PAGE_H - 4:
                break
            draw.text((x0, cy), line, font=f, fill=fg)
            cy += line_h


# ── Page renderer ─────────────────────────────────────────────────────────────
def render_page(entries, page_num, total_pages, template_path, output_path,
                fonts, arc_data=None):
    img  = Image.open(template_path).convert("RGBA")
    draw = ImageDraw.Draw(img)

    f_bold = fonts['bold']
    f_reg  = fonts['reg']
    f_obl  = fonts['obl']
    f_tiny = fonts['tiny']

    st_idx = 0
    y = DATA_START_Y

    for entry in entries:
        if y + ROW_H > DATA_END_Y:
            print(f"  WARNING: {entry.get('code','?')} overflows page {page_num} — skipped.")
            continue

        is_ip = entry.get("type") == "IP"
        fg    = IP_FG if is_ip else ST_FG
        f_txt = f_bold if is_ip else f_reg
        f_ob  = f_obl

        # Background (IP rows get navy, ST rows get alternating white/light)
        if is_ip:
            for col in COLS.values():
                draw.rectangle(
                    [col['x'], y, col['x'] + col['w'], y + ROW_H],
                    fill=IP_BG
                )
        else:
            bg = BG_WHITE if st_idx % 2 == 0 else BG_LIGHT
            for col in COLS.values():
                draw.rectangle(
                    [col['x'], y, col['x'] + col['w'], y + ROW_H],
                    fill=bg
                )
            st_idx += 1

        # Column divider lines — draw AFTER painting bg, BEFORE writing text
        # Draw from top to bottom of this row so dividers are visible
        for dx in COL_DIVIDERS:
            draw.line([(dx, y), (dx, y + ROW_H - 1)],
                      fill=DIVIDER_COLOUR, width=DIVIDER_WIDTH)

        # ip_st cell: "CODE — Label"
        code  = entry.get("code", "")
        label = entry.get("label", "")
        cell_text = f"{code} — {label}" if label else code
        draw_cell(draw, cell_text, 'ip_st', y, ROW_H, f_txt, fg)

        # Stance cells
        draw_stance_cell(draw, entry.get("human_stance", ""),
                         'human', y, ROW_H, f_ob, f_txt, fg)
        draw_stance_cell(draw, entry.get("ai_stance", ""),
                         'ai',    y, ROW_H, f_ob, f_txt, fg)

        # Simple cells
        draw_cell(draw, entry.get("overlap_clash", ""),  'overlap',        y, ROW_H, f_txt, fg)
        draw_cell(draw, entry.get("timestamp",     ""),  'timestamp',      y, ROW_H, f_txt, fg)
        draw_cell(draw, entry.get("density_directionality_evidence", ""),  'evidence',       y, ROW_H, f_txt, fg)
        draw_cell(draw, entry.get("conditioned_by",""),  'conditioned_by', y, ROW_H, f_txt, fg)
        draw_cell(draw, str(entry.get("snr", "")),       'snr',            y, ROW_H, f_tiny, fg)
        draw_cell(draw, str(entry.get("dtp", "")),       'dtp',            y, ROW_H, f_tiny, fg)

        y += ROW_H

    # Arc zone: white-out on non-final pages; fill content on final page
    if page_num != total_pages:
        draw.rectangle([0, ARC_BORDEAUX_Y, PAGE_W, PAGE_H], fill=(245, 246, 248))
    elif arc_data:
        fill_arc_content(draw, img, arc_data, fonts)

    img = img.convert("RGB")
    img.save(output_path, dpi=(150, 150))
    print(f"  Saved: {output_path}")


# ── Paginator ─────────────────────────────────────────────────────────────────
def paginate(ip_groups):
    pages, current, count = [], [], 0
    for group in ip_groups:
        remaining = list(group)
        while remaining:
            space = ROWS_PER_PAGE - count
            if space <= 0:
                pages.append(current)
                current, count = [], 0
                space = ROWS_PER_PAGE
            chunk     = remaining[:space]
            remaining = remaining[space:]
            current.extend(chunk)
            count += len(chunk)
            if remaining:
                pages.append(current)
                current, count = [], 0
    if current:
        pages.append(current)
    return pages


# ── Main ──────────────────────────────────────────────────────────────────────
def render_bridging_table(json_path, template_path, output_dir="."):
    with open(json_path) as f:
        data = json.load(f)

    entries  = [e for e in data.get("entries", []) if e.get("type") in ("IP", "ST")]
    arc_data = data.get("arc_level_summary", {})
    fonts    = load_fonts()

    # Group by IP
    ip_groups, current_group = [], []
    for e in entries:
        if e.get("type") == "IP" and current_group:
            ip_groups.append(current_group)
            current_group = [e]
        else:
            current_group.append(e)
    if current_group:
        ip_groups.append(current_group)

    pages = paginate(ip_groups)
    total = len(pages)
    print(f"  {len(ip_groups)} IP groups → {total} pages")

    for pi, page_entries in enumerate(pages):
        out = os.path.join(output_dir, f"T1_bridging_table_p{pi+1}.png")
        render_page(
            page_entries, pi + 1, total,
            template_path, out, fonts,
            arc_data=arc_data if pi + 1 == total else None,
        )


if __name__ == "__main__":
    json_path     = sys.argv[1] if len(sys.argv) > 1 else "observation_data.json"
    template_path = sys.argv[2] if len(sys.argv) > 2 else "template.png"
    output_dir    = sys.argv[3] if len(sys.argv) > 3 else "."
    os.makedirs(output_dir, exist_ok=True)
    render_bridging_table(json_path, template_path, output_dir)
