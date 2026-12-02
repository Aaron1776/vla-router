"""Build the simplified poster v2 (one slide, 36 x 24 in) as an editable PPTX.

Run after make_figures_v2.py:  python3 poster/build_poster_v2.py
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
OUT = HERE / "poster-v2.pptx"
QR = HERE / "figures" / "qr-repo.png"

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
LX, LW = M, 8.4
CX, CW = LX + LW + GAP, 15.1
RX = CX + CW + GAP
RW = 36 - M - RX
TOP = 4.15
H1 = 54      # panel headings
B = 34       # body


def fig_h(name, w):
    from PIL import Image
    im = Image.open(FIG / name)
    return w * im.height / im.width


# ---- title band ---------------------------------------------------------------
box(0, 0, 36, 3.6, fill=BLACK, name="Title band")
textbox(M, 0.3, 34.8, 1.4, [[("When should a small robot policy call a big one?", {"bold": True})]],
        size=92, color=WHITE, name="Title")
textbox(M, 1.72, 34.8, 0.9, [[("Learned routing didn't help. Thin random calls did.", {})]],
        size=56, color=GOLD, name="Subtitle")
textbox(M, 2.78, 34.8, 0.6,
        [[("Oscar Rodriguez and Miguel Ramirez-Aleman", {"bold": True}),
          ("     CSCI 5942 AI Engineering, CU Boulder     December 3, 2026", {})]],
        size=32, color=WHITE, name="Authors")

# ---- LEFT: setup and answer ---------------------------------------------------
y = TOP
heading(LX, y, LW, 1, "The setup", size=H1)
y += 1.25

bw, bh = 2.5, 1.2
g = (LW - 3 * bw) / 2
sx, xx, dx = LX, LX + bw + g, LX + 2 * (bw + g)
arc_y = y + 0.2
dy = y + 0.75
for seg in ((dx + bw / 2, dy, dx + bw / 2, arc_y), (dx + bw / 2, arc_y, sx + bw / 2, arc_y)):
    arrow(*seg, color=GREY, width=4.5, head=False)
arrow(sx + bw / 2, arc_y, sx + bw / 2, dy, color=GREY, width=4.5)
lbl = textbox(LX + (LW - 4.7) / 2, arc_y - 0.2, 4.7, 0.4,
              [[("continue: X-VLA's next 10 actions", {"bold": True})]], size=20,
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
shape_text(b5, [[("Network", {"bold": True})], [("60 ms median,", {"size": 17})],
                [("5% failures, retried", {"size": 17})]], 22, margin=0.06)
b6 = box(xx, ry, bw, bh, fill=BLACK, line=BLACK, line_w=2.5, name="pi05 box")
shape_text(b6, [[("π0.5 4.1B", {"bold": True})], [("as loaded, remote", {"size": 20})]], 24,
           color=WHITE)
arrow(dx + bw / 2, dy + bh, dx + bw / 2, ry)
textbox(dx + bw / 2 - 1.75, dy + bh + 0.2, 1.6, 0.45, [[("escalate", {"bold": True})]], size=22,
        color=INK, align=PP_ALIGN.RIGHT, name="Escalate label")
arrow(dx, ry + bh / 2, xx + bw, ry + bh / 2)
arrow(xx, ry + bh / 2, sx + bw / 2, ry + bh / 2, head=False)
arrow(sx + bw / 2, ry + bh / 2, sx + bw / 2, dy + bh)
textbox(sx + bw / 2 + 0.15, ry + bh / 2 - 0.5, 1.8, 0.45, [[("10 actions", {"bold": True})]],
        size=22, color=INK, name="pi05 actions label")
y = ry + bh + 0.45

textbox(LX, y, LW, 3.4, [
    [("Router", {"bold": True}), (" sees the observation; ", {}), ("cascader", {"bold": True}),
     (" also sees X-VLA's next 10 actions.", {})],
    [("Time limit 30 to 62 s per task; budget up to 26 calls.", {})],
], size=30, bullets=True, space_after=8, name="Setup lines")
y += 3.35

heading(LX, y, LW, 2, "The answer", size=H1)
y += 1.25
textbox(LX, y, LW, 21.8 - y, [
    [("Neither decider learned where a call helps.", {"bold": True})],
    [("Live, none beat X-VLA alone (378 to 398 vs 408).", {})],
    [("Pre-planned main comparison: \u22120.007, the lowest of 10 training seeds.", {})],
], size=B, bullets=True, space_after=14, name="Answer lines")

# ---- CENTRE: one focal figure -------------------------------------------------
y = TOP
heading(CX, y, CW, 3, "Success against π0.5 use", size=H1)
y += 1.3
picture(FIG / "v2_focal.png", CX, y, CW, "Focal figure")
y += fig_h("v2_focal.png", CW) + 0.2
textbox(CX, y, CW, 1.4, [
    [("A few random calls (12.5%) beat every learned decider; more calls run out of time.",
      {"bold": True})],
], size=B, name="Focal caption")

# ---- RIGHT: three takeaways ---------------------------------------------------
y = TOP
heading(RX, y, RW, 4, "What we learned", size=H1)
y += 1.4


def statement(y, text):
    textbox(RX, y, RW, 1.4, [[(text, {"bold": True})]], size=40, color=BLACK,
            name="Takeaway " + text[:20])


def big(y, text, color=BLACK):
    textbox(RX, y, RW, 1.2, [[(text, {"bold": True})]], size=74, color=color,
            name="Number " + text)


def small(y, text, h=1.0):
    textbox(RX, y, RW, h, [[(text, {})]], size=30, color=MUTED, name="Note " + text[:20])


# 1
statement(y, "The learned cascader lost to random calls at the same usage")
y += 1.5
big(y, "379 vs 416")
y += 1.3
small(y, "successful episodes of 500: cascader vs random calls at its usage (\u22127.4 points)")
y += 1.95

# 2
statement(y, "Bunched calls run out of time")
y += 0.9
small(y, "Same number of calls. Episodes lost to the time limit:", h=0.55)
y += 0.75
scale = 5.6 / 36
for lab, val, col in (("bunched", 36, RGBColor(0x6A, 0x3D, 0x9A)),
                      ("spread at random", 4, RGBColor(0x00, 0x9E, 0x73))):
    textbox(RX, y + 0.05, 3.0, 0.6, [[(lab, {"bold": True})]], size=28, color=INK,
            anchor=MSO_ANCHOR.MIDDLE, name="Bar label " + lab)
    box(RX + 3.1, y + 0.05, val * scale, 0.6, fill=col, name="Bar " + lab)
    textbox(RX + 3.25 + val * scale, y - 0.05, 1.5, 0.8, [[(str(val), {"bold": True})]],
            size=44, color=col, anchor=MSO_ANCHOR.MIDDLE, name="Bar value " + lab)
    y += 0.95
y += 0.75

# 3
statement(y, "More data made it call less, not measurably better")
y += 1.5
big(y, "379 → 428", color=RGBColor(0xB3, 0x59, 0x00))
y += 1.3
small(y, "after retraining on its own runs; random calls at the same rate: 419")

nx = box(RX, 21.8 - 1.9, RW, 1.9, fill=GOLD, name="Next box")
shape_text(nx, [[("Next: ", {"bold": True}),
                 ("learn a time-aware policy over whole episodes, not one call at a time.", {})]],
           34, color=BLACK, align=PP_ALIGN.LEFT, margin=0.3)

# ---- footer -------------------------------------------------------------------
FY = 22.15
QS = 1.6
if QR.exists():
    picture(QR, 36 - M - QS, FY, QS, "QR code to repository")
else:
    ph = box(36 - M - QS, FY, QS, QS, fill=WHITE, line=RGBColor(0xC0, 0, 0), line_w=3,
             name="QR placeholder")
    shape_text(ph, [[("QR placeholder", {"bold": True})]], 18, color=RGBColor(0xC0, 0, 0))
textbox(M, FY + 0.15, 30, 0.6, [
    [("github.com/Aaron1776/vla-router", {"bold": True}),
     ("        Data: course-restricted Drive link", {})],
], size=30, color=INK, name="Footer repo")
textbox(M, FY + 0.85, 30, 0.5, [
    [("Full statistics, and which analyses were pre-registered: see the README (QR).", {})],
], size=24, color=MUTED, name="Footer README")

prs.save(OUT)
print("wrote", OUT)
