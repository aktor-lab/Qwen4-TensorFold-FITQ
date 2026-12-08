#!/usr/bin/env python3
"""Deterministic 1280x640 preview banner for Qwen4-35B-A3B FITQ on TensorFold.

Equal collaborators:
  - Lasse (@lasse_ai)
  - Niklas Lenz (@niklaslenz_ai)

Dark "Ultraviolet" card in the style of the Basalt NVFP4 banner, drawn from
scratch with native libcairo + libpangocairo via ctypes (no third-party Python
packages, no network). Text is set in the vendored OFL Space Grotesk
(`assets/fonts/`), registered with fontconfig at render time.

Every number on the card is copied from a verified lossless greedy (T=0) receipt in `receipts/`:
  - 544.2 tok/s : 4.00 bpw, RTX PRO 6000 (stock 600 W / 3,090 MHz), FITQ-6 DFlash2 c=1 code (544.159 tok/s, KL=0), TensorFold 34263ee0
                  (receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md)
  - 1,101 tok/s / 0.025 KL : 6.00 bpw, RTX PRO 6000 (stock 600 W / 3,090 MHz), plain c=16 code (1,100.77 tok/s; prose 1,111.50), TensorFold 376c1fd8
                  (receipts/rtxpro6000-fitq-b11-376c1fd8d-qualify-20261207/README.md);
                  KL 0.02479 vs BF16 (receipts/qwen4-35b-a3b-fitq-6p0-96gb-kl-gb10-n4.md)
  - 1,536 tok/s / 0.037 KL : 4.00 bpw, RTX PRO 6000 (stock 600 W / 3,090 MHz), FITQ-6 DFlash2 c=8 code (1,535.78 tok/s, KL=0), TensorFold 34263ee0
                  (receipts/rtxpro6000-fitq-rc-34263ee0d-qualify-20261208/README.md);
                  KL 0.03695 vs BF16 (receipts/qwen4-35b-a3b-fitq-4p0-gb10-n2-d8eedb.md)
  - 121.2 tok/s : 4.00 bpw, DGX Spark GB10 (2,200 MHz GPU clock limit disclosed), FITQ-6 DFlash2 c=1 code (121.178 tok/s, +9.10% vs 0eb16f75 on matched suite, KL=0), TensorFold 34263ee0
                  (receipts/gb10-fitq-rc-34263ee0d-qualify-20261208/README.md)

Usage:
  python3 scripts/render_preview_banner.py            # writes assets/preview-banner.png
  python3 scripts/render_preview_banner.py --check    # exit 1 if the PNG is stale
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import hashlib
import math
import sys
from pathlib import Path

W, H = 1280, 640
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "assets" / "preview-banner.png"
FONT_DIR = REPO / "assets" / "fonts"
FAMILY = "Space Grotesk"

TOP_LEFT_PILL = "TENSORFOLD FITQ · BLACKWELL"
TOP_RIGHT_PILL = "Lasse (@lasse_ai) · Niklas Lenz (@niklaslenz_ai)"
TITLE = "Qwen4-35B-A3B"
HERO = "544.2 tok/s"
HERO_PILL = "PRO 6000 · 4.00 code greedy"
CARDS = (
    ("6.00 bpw · 1,101 tok/s", "PRO 6000 c=16 · 0.025 KL"),
    ("4.00 bpw · 1,536 tok/s", "PRO 6000 c=8 code · 0.037 KL"),
    ("DGX Spark · 121.2 tok/s", "4.00 bpw DF2 code · greedy"),
)
TIER_PILLS = ("6.00 bpw", "5.00 bpw", "4.00 bpw", "3.50 bpw", "3.00 bpw", "DFLASH2 FITQ-6")

FORBIDDEN = ("Maxrio9", "/home/", "/mnt/")


class Rect(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int), ("y", ctypes.c_int), ("width", ctypes.c_int), ("height", ctypes.c_int)]


class G:
    """Thin ctypes binding over cairo / pango / pangocairo / fontconfig."""

    def __init__(self) -> None:
        libs = {k: ctypes.util.find_library(k) for k in ("cairo", "pango-1.0", "pangocairo-1.0", "gobject-2.0", "fontconfig")}
        missing = [k for k, v in libs.items() if not v]
        if missing:
            raise RuntimeError(f"missing native libraries: {missing}")
        self.c = ctypes.CDLL(libs["cairo"])
        self.p = ctypes.CDLL(libs["pango-1.0"])
        self.pc = ctypes.CDLL(libs["pangocairo-1.0"])
        self.g = ctypes.CDLL(libs["gobject-2.0"])
        self.fc = ctypes.CDLL(libs["fontconfig"])
        vp, d, i, s = ctypes.c_void_p, ctypes.c_double, ctypes.c_int, ctypes.c_char_p
        sig = {
            self.c: {
                "cairo_image_surface_create": ([i, i, i], vp),
                "cairo_surface_write_to_png": ([vp, s], i),
                "cairo_surface_destroy": ([vp], None),
                "cairo_create": ([vp], vp),
                "cairo_destroy": ([vp], None),
                "cairo_save": ([vp], None),
                "cairo_restore": ([vp], None),
                "cairo_set_source_rgba": ([vp, d, d, d, d], None),
                "cairo_set_source": ([vp, vp], None),
                "cairo_paint": ([vp], None),
                "cairo_paint_with_alpha": ([vp, d], None),
                "cairo_rectangle": ([vp, d, d, d, d], None),
                "cairo_arc": ([vp, d, d, d, d, d], None),
                "cairo_move_to": ([vp, d, d], None),
                "cairo_line_to": ([vp, d, d], None),
                "cairo_close_path": ([vp], None),
                "cairo_new_path": ([vp], None),
                "cairo_new_sub_path": ([vp], None),
                "cairo_fill": ([vp], None),
                "cairo_fill_preserve": ([vp], None),
                "cairo_stroke": ([vp], None),
                "cairo_stroke_preserve": ([vp], None),
                "cairo_clip": ([vp], None),
                "cairo_set_line_width": ([vp, d], None),
                "cairo_set_line_join": ([vp, i], None),
                "cairo_set_line_cap": ([vp, i], None),
                "cairo_set_operator": ([vp, i], None),
                "cairo_translate": ([vp, d, d], None),
                "cairo_scale": ([vp, d, d], None),
                "cairo_pattern_create_linear": ([d, d, d, d], vp),
                "cairo_pattern_create_radial": ([d, d, d, d, d, d], vp),
                "cairo_pattern_add_color_stop_rgba": ([vp, d, d, d, d, d], None),
                "cairo_pattern_destroy": ([vp], None),
                "cairo_font_options_create": ([], vp),
                "cairo_font_options_set_antialias": ([vp, i], None),
                "cairo_font_options_set_hint_style": ([vp, i], None),
                "cairo_font_options_set_hint_metrics": ([vp, i], None),
            },
            self.p: {
                "pango_layout_get_context": ([vp], vp),
                "pango_layout_context_changed": ([vp], None),
                "pango_font_description_from_string": ([s], vp),
                "pango_font_description_free": ([vp], None),
                "pango_layout_set_font_description": ([vp, vp], None),
                "pango_layout_set_text": ([vp, s, i], None),
                "pango_layout_get_extents": ([vp, ctypes.POINTER(Rect), ctypes.POINTER(Rect)], None),
                "pango_layout_get_baseline": ([vp], i),
                "pango_attr_list_new": ([], vp),
                "pango_attr_list_insert": ([vp, vp], None),
                "pango_attr_list_unref": ([vp], None),
                "pango_attr_letter_spacing_new": ([i], vp),
                "pango_layout_set_attributes": ([vp, vp], None),
                "pango_layout_get_unknown_glyphs_count": ([vp], i),
            },
            self.pc: {
                "pango_cairo_create_layout": ([vp], vp),
                "pango_cairo_show_layout": ([vp, vp], None),
                "pango_cairo_layout_path": ([vp, vp], None),
                "pango_cairo_context_set_font_options": ([vp, vp], None),
            },
            self.g: {"g_object_unref": ([vp], None)},
            self.fc: {"FcConfigGetCurrent": ([], vp), "FcConfigAppFontAddFile": ([vp, s], i)},
        }
        for lib, fns in sig.items():
            for name, (args, res) in fns.items():
                fn = getattr(lib, name)
                fn.argtypes = args
                fn.restype = res
                setattr(self, name.replace("pango_cairo_", "cairo_").replace("FcConfig", "fc_") if name.startswith(("pango_cairo_", "FcConfig")) else name.split("_", 1)[1], fn)
        cfg = self.fc_GetCurrent()
        for name in ("SpaceGrotesk-Regular.ttf", "SpaceGrotesk-Medium.ttf", "SpaceGrotesk-Bold.ttf"):
            if not self.fc_AppFontAddFile(cfg, str(FONT_DIR / name).encode()):
                raise RuntimeError(f"fontconfig refused {name}")
        self.fopts = self.font_options_create()
        self.font_options_set_antialias(self.fopts, 2)
        self.font_options_set_hint_style(self.fopts, 1)
        self.font_options_set_hint_metrics(self.fopts, 1)


def rgba(hexstr: str, a: float = 1.0) -> tuple[float, float, float, float]:
    h = hexstr.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, a)


class Canvas:
    def __init__(self, g: G) -> None:
        self.g = g
        self.surf = g.image_surface_create(0, W, H)  # ARGB32
        self.cr = g.create(self.surf)

    # ---- paths -----------------------------------------------------------
    def rrect(self, x: float, y: float, w: float, h: float, r: float) -> None:
        g, cr = self.g, self.cr
        r = min(r, w / 2, h / 2)
        g.new_sub_path(cr)
        g.arc(cr, x + w - r, y + r, r, -math.pi / 2, 0)
        g.arc(cr, x + w - r, y + h - r, r, 0, math.pi / 2)
        g.arc(cr, x + r, y + h - r, r, math.pi / 2, math.pi)
        g.arc(cr, x + r, y + r, r, math.pi, 1.5 * math.pi)
        g.close_path(cr)

    def poly(self, pts: list[tuple[float, float]]) -> None:
        g, cr = self.g, self.cr
        g.new_path(cr)
        g.move_to(cr, *pts[0])
        for p in pts[1:]:
            g.line_to(cr, *p)
        g.close_path(cr)

    def color(self, c: tuple[float, float, float, float]) -> None:
        self.g.set_source_rgba(self.cr, *c)

    def linear(self, x0, y0, x1, y1, stops) -> int:
        pat = self.g.pattern_create_linear(x0, y0, x1, y1)
        for off, c in stops:
            self.g.pattern_add_color_stop_rgba(pat, off, *c)
        return pat

    def radial(self, cx, cy, r, stops) -> int:
        pat = self.g.pattern_create_radial(cx, cy, 0, cx, cy, r)
        for off, c in stops:
            self.g.pattern_add_color_stop_rgba(pat, off, *c)
        return pat

    def use(self, pat: int) -> None:
        self.g.set_source(self.cr, pat)
        self.g.pattern_destroy(pat)

    # ---- text ------------------------------------------------------------
    def layout(self, text: str, weight: str, px: float, tracking: float = 0.0) -> int:
        for bad in FORBIDDEN:
            if bad in text:
                raise ValueError(f"refusing to render {bad!r} into a public banner")
        g = self.g
        lay = g.cairo_create_layout(self.cr)
        g.cairo_context_set_font_options(g.layout_get_context(lay), g.fopts)
        g.layout_context_changed(lay)
        desc = g.font_description_from_string(f"{FAMILY} {weight} {px:.2f}px".encode())
        g.layout_set_font_description(lay, desc)
        g.font_description_free(desc)
        if tracking:
            attrs = g.attr_list_new()
            g.attr_list_insert(attrs, g.attr_letter_spacing_new(int(round(tracking * 1024))))
            g.layout_set_attributes(lay, attrs)
            g.attr_list_unref(attrs)
        raw = text.encode()
        g.layout_set_text(lay, raw, len(raw))
        if g.layout_get_unknown_glyphs_count(lay):
            raise RuntimeError(f"{FAMILY} lacks glyphs for {text!r}")
        return lay

    def measure(self, lay: int) -> tuple[float, float, float, float, float]:
        ink, log = Rect(), Rect()
        self.g.layout_get_extents(lay, ctypes.byref(ink), ctypes.byref(log))
        return ink.x / 1024, ink.width / 1024, log.width / 1024, self.g.layout_get_baseline(lay) / 1024, ink.y / 1024

    def text(self, s: str, x: float, baseline: float, weight: str, px: float, fill, tracking: float = 0.0,
             align: str = "left", max_w: float | None = None) -> float:
        """Draw text with its ink starting at x (or ending/centred). Returns ink width."""
        while True:
            lay = self.layout(s, weight, px, tracking)
            ix, iw, lw, base, _ = self.measure(lay)
            if max_w is None or iw <= max_w or px < 8:
                break
            self.g.object_unref(lay)
            px *= 0.97
        if align == "left":
            ox = x - ix
        elif align == "right":
            ox = x - ix - iw
        else:
            ox = x - ix - iw / 2
        g, cr = self.g, self.cr
        g.save(cr)
        g.move_to(cr, ox, baseline - base)
        if isinstance(fill, int):
            g.cairo_layout_path(cr, lay)
            # gradient patterns are positioned in absolute coordinates by caller
            self.use(fill)
            g.fill(cr)
        else:
            self.color(fill)
            g.cairo_show_layout(cr, lay)
        g.restore(cr)
        g.object_unref(lay)
        return iw

    def ink_width(self, s: str, weight: str, px: float, tracking: float = 0.0) -> float:
        lay = self.layout(s, weight, px, tracking)
        _, iw, _, _, _ = self.measure(lay)
        self.g.object_unref(lay)
        return iw

    def save(self, path: Path) -> None:
        if self.g.surface_write_to_png(self.surf, str(path).encode()) != 0:
            raise RuntimeError("cairo failed to write PNG")
        self.g.destroy(self.cr)
        self.g.surface_destroy(self.surf)


# Ultraviolet palette (sampled from the Basalt master card)
BG_DEEP = rgba("#0b0920")
BG_MID = rgba("#151138")
VIOLET = rgba("#7c5cff")
LAVENDER = rgba("#c5b4fe")
PILL_FILL = rgba("#1c1846", 0.92)
PILL_EDGE = rgba("#7d70c8", 0.75)
CARD_FILL = rgba("#17143c", 0.80)
CARD_EDGE = rgba("#6b5fc0", 0.55)
WHITE = rgba("#ffffff")
SUB = rgba("#e4ddff")


def draw_background(cv: Canvas) -> None:
    g, cr = cv.g, cv.cr
    cv.use(cv.linear(0, 0, W, H, [(0, BG_DEEP), (0.55, BG_MID), (1, rgba("#2a1a7a"))]))
    g.paint(cr)
    # violet bloom behind the motif
    cv.use(cv.radial(960, 300, 520, [(0, rgba("#6d4dff", 0.55)), (0.45, rgba("#4b2fd6", 0.22)), (1, rgba("#1a1240", 0))]))
    g.paint(cr)
    cv.use(cv.radial(1150, 610, 360, [(0, rgba("#a46bff", 0.35)), (1, rgba("#a46bff", 0))]))
    g.paint(cr)
    # subtle top-left vignette for text contrast
    cv.use(cv.radial(260, 260, 520, [(0, rgba("#05040f", 0.35)), (1, rgba("#05040f", 0))]))
    g.paint(cr)
    # 1px frame
    cv.rrect(0.5, 0.5, W - 1, H - 1, 0)
    cv.color(rgba("#3a3170", 0.9))
    g.set_line_width(cr, 1)
    g.stroke(cr)


def iso(cx: float, cy: float, x: float, y: float, z: float) -> tuple[float, float]:
    """Isometric projection: x to the right-down, y to the left-down, z up."""
    a = math.radians(28)
    return (cx + (x - y) * math.cos(a), cy + (x + y) * math.sin(a) - z)


def glow_stroke(cv: Canvas, pts, color, width: float) -> None:
    g, cr = cv.g, cv.cr
    for w_mul, alpha in ((7.0, 0.05), (4.0, 0.10), (2.2, 0.22), (1.0, 1.0)):
        cv.poly(pts)
        g.set_line_width(cr, width * w_mul)
        cv.color((color[0], color[1], color[2], color[3] * alpha))
        g.stroke(cr)


def draw_motif(cv: Canvas) -> None:
    """Four stacked, folded isometric slabs: one per FITQ tier (6.00 / 5.00 / 4.00 / 3.50 bpw)."""
    g, cr = cv.g, cv.cr
    g.set_line_join(cr, 1)
    cx, cy = 1018, 222
    size = 108.0
    slabs = [  # (z base, thickness, fold offset, brightness): 6.00 / 5.00 / 4.00 / 3.50 bpw
        (0, 30, 0.0, 1.00),
        (-80, 26, 26.0, 0.90),
        (-156, 22, 0.0, 0.80),
        (-228, 18, 26.0, 0.70),
    ]
    # floor reflection glow
    cv.use(cv.radial(cx, cy + 330, 300, [(0, rgba("#9b7bff", 0.30)), (1, rgba("#9b7bff", 0))]))
    g.save(cr)
    g.translate(cr, 0, 0)
    g.paint(cr)
    g.restore(cr)
    # draw bottom slab first so upper slabs overlap it
    for zb, th, dx, br in reversed(slabs):
        top = [iso(cx, cy, px, py, zb + 0) for px, py in ((-size + dx, -size), (size + dx, -size), (size + dx, size), (-size + dx, size))]
        bot = [(x, y + th) for x, y in top]
        right_face = [top[1], top[2], bot[2], bot[1]]
        front_face = [top[2], top[3], bot[3], bot[2]]
        # side faces
        cv.poly(right_face)
        cv.use(cv.linear(top[1][0], top[1][1], bot[2][0], bot[2][1],
                         [(0, rgba("#5a3fe0", 0.85 * br)), (1, rgba("#2a1a8a", 0.85 * br))]))
        g.fill(cr)
        cv.poly(front_face)
        cv.use(cv.linear(top[3][0], top[3][1], bot[2][0], bot[2][1],
                         [(0, rgba("#7b5cff", 0.9 * br)), (1, rgba("#3b25b0", 0.9 * br))]))
        g.fill(cr)
        # top face: translucent glass
        cv.poly(top)
        cv.use(cv.linear(top[0][0], top[0][1], top[2][0], top[2][1],
                         [(0, rgba("#d9ccff", 0.55 * br)), (0.5, rgba("#9d82ff", 0.45 * br)), (1, rgba("#6a4cf0", 0.55 * br))]))
        g.fill(cr)
        # inner "trellis" lattice on the top face
        for k in range(1, 6):
            t = k / 6
            a = (top[0][0] + (top[1][0] - top[0][0]) * t, top[0][1] + (top[1][1] - top[0][1]) * t)
            b = (top[3][0] + (top[2][0] - top[3][0]) * t, top[3][1] + (top[2][1] - top[3][1]) * t)
            g.new_path(cr)
            g.move_to(cr, *a)
            g.line_to(cr, *b)
            cv.color(rgba("#efe9ff", 0.16 * br))
            g.set_line_width(cr, 1.2)
            g.stroke(cr)
        # neon edges
        glow_stroke(cv, top, rgba("#efe8ff", 0.95 * br), 1.6)
        g.new_path(cr)
        for a, b in ((top[1], bot[1]), (top[2], bot[2]), (top[3], bot[3])):
            g.move_to(cr, *a)
            g.line_to(cr, *b)
        g.move_to(cr, *bot[1])
        g.line_to(cr, *bot[2])
        g.line_to(cr, *bot[3])
        cv.color(rgba("#c9b8ff", 0.75 * br))
        g.set_line_width(cr, 1.4)
        g.stroke(cr)


def pill(cv: Canvas, x: float, y: float, h: float, label: str, weight: str, px: float, tracking: float,
         align: str = "left", fill=PILL_FILL, edge=PILL_EDGE, pad: float = 22.0, icon: bool = False) -> float:
    iw = cv.ink_width(label, weight, px, tracking)
    icon_w = 34.0 if icon else 0.0
    w = iw + 2 * pad + icon_w
    if align == "right":
        x -= w
    g, cr = cv.g, cv.cr
    cv.rrect(x, y, w, h, h / 2)
    cv.color(fill)
    g.fill_preserve(cr)
    cv.color(edge)
    g.set_line_width(cr, 1.3)
    g.stroke(cr)
    if icon:
        # mini folded-slab glyph
        ix, iy = x + pad + 2, y + h / 2
        for k, a in enumerate((1.0, 0.75, 0.5)):
            pts = [(ix, iy - 9 + k * 6), (ix + 12, iy - 14 + k * 6), (ix + 24, iy - 9 + k * 6), (ix + 12, iy - 4 + k * 6)]
            cv.poly(pts)
            cv.color(rgba("#b9a6ff", a))
            g.fill(cr)
    cv.text(label, x + pad + icon_w, y + h / 2 + px * 0.36, weight, px, WHITE, tracking)
    return w


def render(path: Path) -> None:
    g = G()
    cv = Canvas(g)
    g_, cr = cv.g, cv.cr
    draw_background(cv)
    draw_motif(cv)

    # header pills
    pill(cv, 65, 40, 46, TOP_LEFT_PILL, "Bold", 15.5, 1.9, icon=True)
    pill(cv, 1214, 40, 44, TOP_RIGHT_PILL, "Medium", 18.0, 0.0, align="right", pad=17)

    # title
    cv.text(TITLE, 66, 183, "Bold", 78, WHITE, -1.0)

    # hero number with white -> lavender -> violet gradient
    hero_w = cv.ink_width(HERO, "Bold", 60.5, -0.7)
    grad = cv.linear(66, 0, 66 + hero_w, 0, [(0, rgba("#fdfcff")), (0.45, rgba("#e6e0ff")), (1, rgba("#ae95fd"))])
    cv.text(HERO, 66, 264.5, "Bold", 60.5, grad, -0.7)

    # glowing hero pill
    px0 = 66 + hero_w + 26
    label_w = cv.ink_width(HERO_PILL, "Bold", 16.25, 1.5)
    pw, ph, py = label_w + 2 * 30, 40, 224
    for spread, alpha in ((14, 0.06), (9, 0.10), (5, 0.16), (2, 0.25)):
        cv.rrect(px0 - spread, py - spread, pw + 2 * spread, ph + 2 * spread, ph / 2 + spread)
        cv.color(rgba("#7c5cff", alpha))
        g_.fill(cr)
    cv.rrect(px0, py, pw, ph, ph / 2)
    cv.use(cv.linear(px0, 0, px0 + pw, 0, [(0, rgba("#6a4cf5")), (1, rgba("#8b6dff"))]))
    g_.fill_preserve(cr)
    cv.color(rgba("#c9baff", 0.8))
    g_.set_line_width(cr, 1.2)
    g_.stroke(cr)
    cv.text(HERO_PILL, px0 + pw / 2, py + ph / 2 + 6, "Bold", 16.25, WHITE, 1.5, align="center")

    # three roomy two-line stat cards
    cx0, cy0, cw, ch, gap = 65, 334, 232, 132, 12
    for k, (head, sub) in enumerate(CARDS):
        x = cx0 + k * (cw + gap)
        cv.rrect(x, cy0, cw, ch, 16)
        cv.use(cv.linear(x, cy0, x, cy0 + ch, [(0, rgba("#1d1948", 0.88)), (1, rgba("#141136", 0.82))]))
        g_.fill_preserve(cr)
        cv.color(CARD_EDGE)
        g_.set_line_width(cr, 1.2)
        g_.stroke(cr)
        cv.text(head, x + 17, cy0 + 58, "Bold", 26.0, WHITE, -0.2, max_w=cw - 30)
        cv.text(sub, x + 17, cy0 + 95, "Medium", 16.5, SUB, 0.2, max_w=cw - 30)

    # tier pills
    x = 65.0
    for label in TIER_PILLS:
        w = pill(cv, x, 494, 44, label, "Bold", 16.0, 1.4, pad=13)
        x += w + 8
    cv.save(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true", help="re-render to a scratch file and compare with --out")
    args = ap.parse_args(argv)
    if args.check:
        scratch = args.out.with_suffix(".check.png")
        render(scratch)
        same = scratch.read_bytes() == args.out.read_bytes()
        scratch.unlink()
        print("preview banner up to date" if same else "preview banner is STALE, re-run without --check")
        return 0 if same else 1
    render(args.out)
    print(f"wrote {args.out} sha256={hashlib.sha256(args.out.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
