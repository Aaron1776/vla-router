"""Build the CSCI 5942 poster (one slide, 36 x 24 in) as an editable PPTX.

Run after make_figures.py:  python3 poster/build_poster.py
Numbers in the text are copied from README.md section 5 and
docs/results-2026-11-29.md (branch review-nov29).
"""
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "poster.pptx"

FONT = "Arial"
BLACK = RGBColor(0x00, 0x00, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GOLD = RGBColor(0xCF, 0xB8, 0x7C)
DARKGOLD = RGBColor(0x8A, 0x6E, 0x2F)  # gold dark enough for text on white
INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x55, 0x55, 0x55)
LIGHT = RGBColor(0xF3, 0xF3, 0xF3)
GREY = RGBColor(0x7F, 0x7F, 0x7F)
GREEN = RGBColor(0x00, 0x9E, 0x73)

BODY = 28
HEAD = 44

prs = Presentation()
prs.slide_width = Inches(36)
prs.slide_height = Inches(24)
slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank


# ---- helpers ----------------------------------------------------------------
def runs(par, parts, size, color=INK, bold=False):
    """parts: str or list of (text, dict) with optional bold/color/italic/size."""
    if isinstance(parts, str):
        parts = [(parts, {})]
    for text, o in parts:
        if o.get("br"):
            par.add_line_break()
            continue
        r = par.add_run()
        r.text = text
        f = r.font
        f.name = o.get("font", FONT)
        f.size = Pt(o.get("size", size))
        f.bold = o.get("bold", bold)
        f.italic = o.get("italic", False)
        f.color.rgb = o.get("color", color)


def textbox(x, y, w, h, paras, size=BODY, color=INK, bold=False, align=PP_ALIGN.LEFT,
            anchor=MSO_ANCHOR.TOP, bullets=False, space_after=10, name=None,
            line_spacing=1.05):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0)
    tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, p in enumerate(paras):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = align
        par.space_after = Pt(space_after)
        par.line_spacing = line_spacing
        if bullets:
            set_bullet(par, size)
        runs(par, p, size, color, bold)
    return tb


def set_bullet(par, size):
    pPr = par._p.get_or_add_pPr()
    indent = int(Inches(0.42))
    pPr.set("marL", str(indent))
    pPr.set("indent", str(-indent))
    for tag in ("a:buClr", "a:buSzPct", "a:buFont", "a:buChar", "a:buNone"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    buClr = etree.SubElement(pPr, qn("a:buClr"))
    clr = etree.SubElement(buClr, qn("a:srgbClr"))
    clr.set("val", "CFB87C")
    buSz = etree.SubElement(pPr, qn("a:buSzPct"))
    buSz.set("val", "110000")
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", "Arial")
    buChar = etree.SubElement(pPr, qn("a:buChar"))
    buChar.set("char", "■")


def box(x, y, w, h, fill=None, line=None, line_w=0, shape=MSO_SHAPE.RECTANGLE, name=None,
        radius=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(line_w)
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def shape_text(s, paras, size, color=INK, bold=False, align=PP_ALIGN.CENTER,
               anchor=MSO_ANCHOR.MIDDLE, margin=0.12):
    tf = s.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.05)
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, p in enumerate(paras):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = align
        par.line_spacing = 1.0
        runs(par, p, size, color, bold)


def arrow(x1, y1, x2, y2, color=INK, width=4.5, head=True):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                   Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if head:
        ln = c.line._get_or_add_ln()
        tail = etree.SubElement(ln, qn("a:tailEnd"))
        tail.set("type", "triangle")
        tail.set("w", "med")
        tail.set("h", "med")
    return c


TAGS = {
    "REGISTERED": dict(fill=BLACK, line=BLACK, color=GOLD),
    "EXPLORATORY": dict(fill=WHITE, line=DARKGOLD, color=BLACK),
    "VERIFIED": dict(fill=GREY, line=GREY, color=WHITE),
}


def tag(x, y, label, w=None):
    st = TAGS[label]
    w = w or (0.33 * len(label) * 0.62 + 0.5)
    s = box(x, y, w, 0.52, fill=st["fill"], line=st["line"], line_w=3,
            shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5, name=f"Tag {label}")
    shape_text(s, [[(label, {"bold": True})]], 20, color=st["color"], margin=0.05)
    return w


def heading(x, y, w, num, text, tags=(), size=HEAD):
    """Gold numbered disc + heading text; tags sit on the line below if given."""
    d = box(x, y + 0.02, 0.78, 0.78, fill=GOLD, shape=MSO_SHAPE.OVAL, name=f"Number {num}")
    shape_text(d, [[(str(num), {"bold": True})]], 32, color=BLACK, margin=0)
    textbox(x + 1.0, y - 0.04, w - 1.0, 0.9, [[(text, {"bold": True})]], size=size,
            color=BLACK, anchor=MSO_ANCHOR.TOP, name=f"Heading {num}")
    return y


def picture(path, x, y, w, name):
    p = slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
    p.name = name
    return p


# ---- geometry ---------------------------------------------------------------
M = 0.6
GAP = 0.6
LX, LW = M, 10.2
CX, CW = LX + LW + GAP, 13.2
RX, RW = CX + CW + GAP, 36 - M - (CX + CW + GAP)
TOP = 4.25

# ---- geometry ---------------------------------------------------------------
M = 0.6
GAP = 0.6
LX, LW = M, 10.2
CX, CW = LX + LW + GAP, 13.2
RX, RW = CX + CW + GAP, 36 - M - (CX + CW + GAP)
TOP = 4.2
BOTTOM = 22.75  # columns end here; footer below


def tag_custom(x, y, w, text, style):
    st = TAGS[style]
    s = box(x, y, w, 0.44, fill=st["fill"], line=st["line"], line_w=3,
            shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5, name=f"Tag {text}")
    shape_text(s, [[(text, {"bold": True})]], 17, color=st["color"], margin=0.05)


def tag_w(label):
    return 0.33 * len(label) * 0.62 + 0.5


def tag_right(xend, y, label):
    return tag(xend - tag_w(label), y + 0.14, label)


def fig_h(name, w):
    from PIL import Image
    im = Image.open(FIG / name)
    return w * im.height / im.width


# ---- title band ---------------------------------------------------------------
box(0, 0, 36, 3.6, fill=BLACK, name="Title band")
textbox(M, 0.3, 34.8, 1.4, [[("When should a small robot policy call a big one?", {"bold": True})]],
        size=92, color=WHITE, name="Title")
textbox(M, 1.78, 34.8, 0.8,
        [[("Under a time limit, learned routing did not beat the small model alone; "
           "a few random calls spread thinly did. ", {}),
          ("(exploratory)", {"size": 28})]],
        size=40, color=GOLD, name="Subtitle")
textbox(M, 2.75, 34.8, 0.6,
        [[("Oscar Rodriguez and Miguel Ramirez-Aleman", {"bold": True}),
          ("     CSCI 5942 AI Engineering, CU Boulder     December 3, 2026", {})]],
        size=32, color=WHITE, name="Authors")

# ---- LEFT column --------------------------------------------------------------
y = TOP
heading(LX, y, LW, 1, "The setup")
y += 1.0

# System diagram, native shapes
bw, bh = 2.75, 1.2
sx = LX
xx = sx + bw + 0.975
dx = xx + bw + 0.975  # ends at LX + LW
arc_y = y + 0.2
dy = y + 0.75
for seg in ((dx + bw / 2, dy, dx + bw / 2, arc_y), (dx + bw / 2, arc_y, sx + bw / 2, arc_y)):
    arrow(*seg, color=GREY, width=4.5, head=False)
arrow(sx + bw / 2, arc_y, sx + bw / 2, dy, color=GREY, width=4.5)
lbl = textbox(LX + 2.6, arc_y - 0.2, 5.0, 0.4,
              [[("continue: run X-VLA's next 10 actions", {"bold": True})]], size=20,
              color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
              name="Continue label")
lbl.fill.solid()
lbl.fill.fore_color.rgb = WHITE

b1 = box(sx, dy, bw, bh, fill=LIGHT, line=INK, line_w=2.5, name="Simulator box")
shape_text(b1, [[("LIBERO", {"bold": True})], [("simulated arm", {"size": 20})]], 24)
b2 = box(xx, dy, bw, bh, fill=WHITE, line=GREY, line_w=5, name="X-VLA box")
shape_text(b2, [[("X-VLA 0.9B", {"bold": True})], [("onboard, drives", {"size": 20})]], 24)
b3 = box(dx, dy, bw, bh, fill=GOLD, line=BLACK, line_w=2.5, name="Decider box")
shape_text(b3, [[("Decider", {"bold": True})], [("every 10 steps", {"size": 20})]], 24)
arrow(sx + bw, dy + bh / 2, xx, dy + bh / 2)
arrow(xx + bw, dy + bh / 2, dx, dy + bh / 2)

ry = dy + bh + 0.85
b5 = box(dx, ry, bw, bh, fill=WHITE, line=INK, line_w=2.5, name="Network box")
shape_text(b5, [[("Network", {"bold": True})], [("60 ms median,", {"size": 18})],
                [("5% failures, retried", {"size": 18})]], 22)
b6 = box(xx, ry, bw, bh, fill=BLACK, line=BLACK, line_w=2.5, name="pi05 box")
shape_text(b6, [[("π0.5 4.1B", {"bold": True})], [("as loaded, remote", {"size": 20})]], 24,
           color=WHITE)
arrow(dx + bw / 2, dy + bh, dx + bw / 2, ry)
textbox(dx + bw / 2 + 0.12, dy + bh + 0.2, 1.6, 0.45, [[("escalate", {"bold": True})]], size=22,
        color=INK, name="Escalate label")
arrow(dx, ry + bh / 2, xx + bw, ry + bh / 2)
arrow(xx, ry + bh / 2, sx + bw / 2, ry + bh / 2, head=False)
arrow(sx + bw / 2, ry + bh / 2, sx + bw / 2, dy + bh)
textbox(sx + bw / 2 + 0.15, ry + bh / 2 - 0.5, 2.0, 0.45, [[("10 actions", {"bold": True})]],
        size=22, color=INK, name="pi05 actions label")

cy = ry + bh + 0.3
c1 = box(LX, cy, 5.0, 1.0, fill=GOLD, name="Time limit callout")
shape_text(c1, [[("Time limit ", {"bold": True}), ("30 to 62 s per task, simulated clock", {})]],
           24, align=PP_ALIGN.LEFT, margin=0.18)
c2 = box(LX + 5.2, cy, 5.0, 1.0, fill=WHITE, line=BLACK, line_w=2.5, name="Budget callout")
shape_text(c2, [[("Budget ", {"bold": True}), ("260 π0.5 steps per episode (up to 26 calls)", {})]],
           24, align=PP_ALIGN.LEFT, margin=0.18)
y = cy + 1.0 + 0.3

textbox(LX, y, LW, 1.7, [
    [("LIBERO-Long: 10 tasks x 50 starts (500 runs).", {})],
    [("Router", {"bold": True}), (": observation only. ", {}), ("Cascader", {"bold": True}),
     (": also X-VLA's next 10 actions. Same overhead.", {})],
], bullets=True, space_after=6, name="Setup bullets")
y += 1.9

heading(LX, y, LW, 2, "Registered answer")
tag_right(LX + LW, y, "REGISTERED")
y += 1.0
textbox(LX, y, LW, 2.0, [
    [("Offline: no decider beats random calls at the same rate.", {})],
    [("Live, within the limit: router ", {}), ("378", {"bold": True}), (", router_hist ", {}),
     ("392", {"bold": True}), (", cascader_nospread ", {}), ("398", {"bold": True}),
     (", cascader_hist ", {}), ("379", {"bold": True}),
     (" vs X-VLA alone 408 (π0.5 451).", {})],
], size=26, bullets=True, space_after=6, name="Registered bullets")
y += 2.05
picture(FIG / "fig_a_offline.png", LX, y, LW, "Figure A offline")
y += fig_h("fig_a_offline.png", LW) + 0.05
q = box(LX, y, LW, BOTTOM - y, fill=LIGHT, line=BLACK, line_w=2, name="Primary quote")
MONO = {"font": "Courier New", "size": 20}
shape_text(q, [
    [("Amendment 78 output, verbatim (benefit.txt)", {"bold": True, "size": 22, "color": MUTED})],
    # Line break placed at the space after "gain_at_10:" so no number is split.
    [("PRIMARY: xvla_given_memory, gain_at_10: ", MONO), ("", {"br": True}),
     ("-0.0069 [-0.0159, -0.0003]", MONO)],
    [("VERDICT: reversed (supported: the 95% interval lies above zero; reversed: below zero; "
      "not shown: zero inside the interval, or no interval)", MONO)],
    [("xvla_given_memory = cascader_hist minus router_hist", {"size": 22, "bold": True})],
    [("64 intervals reported, only the primary confirmatory. Exploratory: 10 training-seed "
      "sets give mean +0.0009, SD 0.0035; the registered value is the lowest.", {"size": 19})],
], 22, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, margin=0.2)
q.text_frame.margin_top = Inches(0.1)

# ---- CENTRE column ------------------------------------------------------------
y = TOP
k = box(CX, y, CW, 1.75, fill=BLACK, name="K1 callout")
shape_text(k, [
    [("The learned cascader lost to random calls at its own usage",
      {"bold": True, "color": GOLD, "size": 30})],
    [("cascader_hist minus random at matched usage: ", {}),
     ("-0.074 [-0.112, -0.034], Holm p 0.0009", {"bold": True}),
     (", task sign-flip p 0.055", {}), ("  (K1, registered)", {"color": GOLD})],
], 26, color=WHITE, align=PP_ALIGN.LEFT, margin=0.3)
y += 1.75 + 0.35

heading(CX, y, CW, 3, "Bunched calls run out of time")
tag_right(CX + CW, y, "EXPLORATORY")
y += 0.95
picture(FIG / "fig_c_usage.png", CX, y, CW, "Figure C usage")
y += fig_h("fig_c_usage.png", CW)
textbox(CX, y, CW, 0.5, [
    [("Random at 12.5% reaches 442; round 1 learned deciders sit below X-VLA alone.",
      {"bold": True})],
    [("Random runs use per-task rates from different sources; not a fitted dose-response.",
      {"color": MUTED})],
], size=22, color=INK, space_after=2, name="Figure C caption")
y += 1.05

heading(CX, y, CW, 4, "Same calls, different timing")
tag_custom(CX + CW - 3.3, y - 0.05, 3.3, "K3 REGISTERED", "REGISTERED")
tag_custom(CX + CW - 3.3, y + 0.47, 3.3, "READING EXPLORATORY", "EXPLORATORY")
y += 0.95
picture(FIG / "fig_d_limit.png", CX, y, CW, "Figure D limit")
y += fig_h("fig_d_limit.png", CW) + 0.05
textbox(CX, y, CW, BOTTOM - y, [
    [("R1 calls early in scenes known to fail; R2 spreads the same calls at random. "
      "R1 loses ", {}), ("36", {"bold": True}), (" to the limit, R2 only ", {}),
     ("4", {"bold": True}), (". K3, R1 minus R2: -0.044 [-0.076, -0.012], Holm p 0.021, "
                             "sign-flip p 0.19.", {})],
], size=26, name="K3 text")

# ---- RIGHT column -------------------------------------------------------------
y = TOP
heading(RX, y, RW, 5, "The lesson")
tag_right(RX + RW, y, "EXPLORATORY")
y += 1.0
les = box(RX, y, RW, 1.75, fill=GOLD, name="Lesson box")
shape_text(les, [[("Single-call labels don't price the time cost of repeated calls.",
                   {"bold": True})]], 36, color=BLACK, align=PP_ALIGN.LEFT, margin=0.3)
y += 1.95
textbox(RX, y, RW, 2.2, [
    [("Selection: ", {"bold": True}), ("no usable signal found in the inputs.", {})],
    [("Budgeting: ", {"bold": True}),
     ("too many calls, too close together; the limit cut those episodes.", {})],
], bullets=True, space_after=6, name="Lesson bullets")
y += 2.05

heading(RX, y, RW, 6, "DAgger")
tag_right(RX + RW, y, "EXPLORATORY")
y += 1.0
textbox(RX, y, RW, 1.5, [
    [("Retrained cascader_hist: ", {}), ("379 to 428", {"bold": True}),
     (" on two seeds. ", {}),
     ("Fewer time-limit cuts, not better targeting: ", {"bold": True}),
     ("decider minus random at its rates +0.018 [-0.012, +0.048], p 0.32 (seed 0).", {})],
], size=26, name="DAgger text")
y += 1.6
picture(FIG / "fig_e_dagger.png", RX, y, RW, "Figure E DAgger")
y += fig_h("fig_e_dagger.png", RW) + 0.1

heading(RX, y, RW, 7, "Engineering")
tag_right(RX + RW, y, "VERIFIED")
y += 0.95
textbox(RX, y, RW, 2.3, [
    [("Spark reproduces L4 Phase 0: 403 vs 398 (p 0.625).", {})],
    [("MSAA rendering not bit-repeatable: 11 of 120 repeat pairs diverged, 4 changed outcome.", {})],
    [("π0.5 depends on batch position: one request at a time.", {})],
    [("Client keep-alive race fixed; 4 episodes rerun.", {})],
], size=26, bullets=True, space_after=2, name="Engineering bullets")
y += 2.65

heading(RX, y, RW, 8, "Future work")
y += 0.95
textbox(RX, y, RW, BOTTOM - y, [
    [("Episode-level, time-aware policy, learned off-policy from the random runs. "
      "Bar to beat: ", {}), ("random at 12.5% usage, 442/500", {"bold": True}),
     (" (panel 3).", {})],
    [("Miguel's headroom result ", {}), ("(exploratory)", {"bold": True, "color": DARKGOLD}),
     (": π0.5, not X-VLA resampling, is where rescues are.", {})],
], size=26, bullets=True, space_after=4, name="Future bullets")

# ---- footer -------------------------------------------------------------------
FY = 23.05
textbox(M, FY, 36 - 2 * M, 0.6, [
    [("Code: ", {"bold": True}), ("github.com/Aaron1776/vla-router", {}),
     ("     Data: ", {"bold": True}), ("course-restricted Drive link", {}),
     ("     Registered: ", {"bold": True}), ("analysis fixed before the run.   ", {}),
     ("Exploratory: ", {"bold": True}), ("decided after results were seen, uncorrected.", {})],
], size=24, color=INK, name="Footer")

prs.save(OUT)
print("wrote", OUT)
