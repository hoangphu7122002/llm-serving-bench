"""Tiny UML-style sequence-diagram engine (matplotlib only) with a colour-blind / B-W safe visual language.

Declarative: add actors, then call msg / note / frame_* / span_* in time order; `render` lays the rows out
to fit the page (13.3 x 7.5 in, 1 data unit = 1 inch) and saves PNG (300 dpi) + PDF.

Encodings (never colour alone):
  messages     request  solid + filled triangle        | response/stream dashed + open head
               async    dotted + filled diamond        | control/alert   dash-dot, dot at start + open head
  participants client plain rectangle + CLIENT tag     | own code  rounded rectangle, plain
               engine  square rectangle, /// hatch     | std tool  rounded rectangle, dashed border
               store   cylinder, dotted hatch
  frames       dashed border + corner tab with text    | note: grey-filled plain box
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle

from style import FIG, plt

plt.rcParams['savefig.bbox'] = 'standard'

W, H = 13.3, 7.5
OUT = FIG / "system"

# Okabe-Ito
OI = {"blue": "#0072B2", "green": "#009E73", "pink": "#CC79A7", "verm": "#D55E00", "orange": "#E69F00", "sky": "#56B4E9"}
INK = "#1a1a1a"
GREY = "#8a8a8a"

KIND = {  # colour, linestyle (dash tuple), end marker
    "req": dict(color=OI["blue"], dashes=(None, None)),
    "res": dict(color=OI["green"], dashes=(5, 3)),
    "async": dict(color=OI["pink"], dashes=(1.0, 2.2)),
    "ctl": dict(color=OI["verm"], dashes=(7, 2.5, 1.2, 2.5)),
}
PART = {  # fill, tag text
    "client": ("#ffffff", "CLIENT"),
    "own": ("#e3eefa", "OWN CODE"),
    "engine": ("#fbe6cc", "GPU ENGINE"),
    "tool": ("#f2f2f2", "STANDARD TOOL"),
    "store": ("#e6f3ec", "STORE / QUEUE"),
}
MODE = "color"
_KIND_COLOR = {k: v["color"] for k, v in KIND.items()}
_PART_FILL = {k: v[0] for k, v in PART.items()}
_BW_FILL = {"client": "#ffffff", "own": "#e4e4e4", "engine": "#ffffff", "tool": "#ffffff", "store": "#ffffff"}


def set_mode(mode):
    """'color' = Okabe-Ito; 'bw' = pure black / white / grey (shape, border, hatch and text tags only)."""
    global MODE
    MODE = mode
    for k in KIND:
        KIND[k]["color"] = _KIND_COLOR[k] if mode == "color" else INK
    for k in PART:
        PART[k] = (_PART_FILL[k] if mode == "color" else _BW_FILL[k], PART[k][1])


FS_LABEL, FS_TAG, FS_NAME, FS_NOTE = 11.5, 9.5, 12.5, 11.0


@dataclass
class Actor:
    key: str
    name: str
    kind: str
    x: float = 0.0


@dataclass
class Op:
    t: str
    units: float = 1.0
    d: dict = field(default_factory=dict)


def _draw_head(ax, kind, x, y, sgn, color):
    """Arrow head at (x, y) pointing in direction sgn (+1 right, -1 left)."""
    L, Wd = 0.13, 0.065
    if kind == "req":  # filled triangle
        ax.add_patch(Polygon([[x, y], [x - sgn * L, y - Wd], [x - sgn * L, y + Wd]], closed=True, fc=color, ec=color, lw=0.8, zorder=6))
    elif kind in ("res", "ctl"):  # open head
        ax.plot([x - sgn * L, x, x - sgn * L], [y - Wd, y, y + Wd], color=color, lw=1.5, solid_joinstyle="miter", zorder=6)
    elif kind == "async":  # filled diamond
        d = 0.085
        ax.add_patch(Polygon([[x, y], [x - sgn * d, y - d * 0.8], [x - sgn * 2 * d, y], [x - sgn * d, y + d * 0.8]], closed=True, fc=color, ec=color, lw=0.8, zorder=6))


def draw_arrow(ax, kind, x0, x1, y, color=None, lw=1.5, dot=True):
    st = KIND[kind]
    color = color or st["color"]
    sgn = 1 if x1 > x0 else -1
    a, b = x0, x1
    if kind == "ctl" and dot:
        ax.add_patch(Ellipse((x0, y), 0.1, 0.1, fc=color, ec=color, zorder=6))
        a = x0 + sgn * 0.05
    end = x1 - sgn * (0.17 if kind == "async" else 0.0)
    d = st["dashes"]
    ls = (0, tuple(v * 1.0 for v in d)) if d[0] is not None else "-"
    ax.plot([a, end], [y, y], color=color, lw=lw * (1.35 if kind == "async" else 1), ls=ls, solid_capstyle="butt", zorder=5)
    _draw_head(ax, kind, x1, y, sgn, color)


def draw_participant(ax, kind, cx, ytop, w, h, name, fs_name=FS_NAME, fs_tag=FS_TAG):
    fill, tag = PART[kind]
    x0 = cx - w / 2
    kw = dict(fc=fill, ec=INK, lw=1.3, zorder=3)
    hatched = kind in ("engine", "store")
    if kind in ("client", "engine"):
        p = Rectangle((x0, ytop), w, h, **kw)
        if kind == "engine":
            p.set_hatch("///")
    elif kind in ("own", "tool"):
        p = FancyBboxPatch((x0, ytop), w, h, boxstyle="round,pad=0,rounding_size=0.14", **kw)
        if kind == "tool":
            p.set_linestyle((0, (4, 2.5)))
    if kind == "store":
        e = 0.11
        t = np.linspace(0, np.pi, 40)
        top = np.c_[cx + w / 2 * np.cos(t), ytop + e - e * np.sin(t)]  # upper half of top ellipse (y down)
        bot = np.c_[cx - w / 2 * np.cos(t), ytop + h - e + e * np.sin(t)]  # lower half of bottom ellipse
        p = Polygon(np.vstack([top, bot]), closed=True, **kw)
        p.set_hatch("..")
        ax.add_patch(p)
        ax.add_patch(Ellipse((cx, ytop + e), w, 2 * e, fc=fill, ec=INK, lw=1.3, zorder=3.2))
    else:
        ax.add_patch(p)
    ty = ytop + h / 2 + ((0.09 if h > 0.55 else 0.03) if kind == "store" else 0)
    bb = dict(boxstyle="round,pad=0.2", fc="white" if hatched else fill, ec="none") if hatched else None
    ax.text(cx, ty - 0.13, tag, ha="center", va="center", fontsize=fs_tag, color="#333", zorder=4, bbox=bb)
    ax.text(cx, ty + 0.13, name, ha="center", va="center", fontsize=fs_name, fontweight="bold", color=INK, zorder=4, bbox=bb)


class Seq:
    def __init__(self, fid: str, name: str, title: str, status: list[str], caption: str = "", x0=1.2, x1=12.1, dy_max=0.62):
        self.fid, self.fid_name, self.title, self.status = fid, name, title, status
        self.caption = caption
        self.span_x = x1 + 1.0
        self.x0, self.x1, self.dy_max = x0, x1, dy_max
        self.actors: dict[str, Actor] = {}
        self.ops: list[Op] = []

    # ---- model
    def actor(self, key, name, kind):
        self.actors[key] = Actor(key, name, kind)

    def msg(self, a, b, label, kind="req", units=1.0, bold=False):
        self.ops.append(Op("msg", units + (0.6 * label.count("\n")) + (0.4 if a == b else 0), dict(a=a, b=b, label=label, kind=kind, bold=bold)))

    def note(self, a, label, to=None, units=None):
        n = label.count("\n")
        self.ops.append(Op("note", (units or 1.0) + 0.6 * n + 0.2, dict(a=a, to=to or a, label=label)))

    def frame(self, label, a, b):
        self.ops.append(Op("fstart", 1.3, dict(label=label, a=a, b=b)))

    def els(self, label):
        self.ops.append(Op("felse", 1.1, dict(label=label)))

    def end(self):
        self.ops.append(Op("fend", 0.35))

    def gap(self, u=0.4):
        self.ops.append(Op("gap", u))

    def span_start(self, sid):
        self.ops.append(Op("sstart", 0.0, dict(sid=sid)))

    def span_end(self, sid, label, x=None):
        self.ops.append(Op("send", 0.0, dict(sid=sid, label=label, x=x)))

    # ---- render
    def render(self):
        for m in ("color", "bw"):
            set_mode(m)
            self._render(m)
        set_mode("color")

    def _render(self, mode):
        n = len(self.actors)
        for i, a in enumerate(self.actors.values()):
            a.x = self.x0 + (self.x1 - self.x0) * i / (n - 1)
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")

        top_part, box_h = 0.72, 0.68
        life0 = top_part + box_h
        legend_top = 6.98
        y_start, y_end = life0 + 0.25, legend_top - 0.75
        total = sum(o.units for o in self.ops)
        dy = min(self.dy_max, (y_end - y_start) / total)
        self.dy = dy
        if dy < 0.36:
            print(f"  WARN {self.fid}: dy={dy:.3f} in is tight (units={total:.1f})")
        # y of each op (centre of its row)
        ys, cur = [], y_start
        for o in self.ops:
            ys.append(cur + o.units * dy / 2)
            cur += o.units * dy
        self.y_bottom = cur + 0.05

        # title and status
        ax.text(0.3, 0.32, f"{self.fid}  {self.title}", fontsize=17, fontweight="bold", color=INK, va="center")
        bx = W - 0.3
        for s in reversed(self.status):
            design = "DESIGN" in s
            tw = 0.125 * len(s) + 0.3
            ax.add_patch(FancyBboxPatch((bx - tw, 0.14), tw, 0.34, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=INK, lw=1.3 if not design else 1.1, ls=(0, (4, 2.5)) if design else "-", zorder=3))
            ax.text(bx - tw / 2, 0.31, s, ha="center", va="center", fontsize=11, fontweight="bold", color=INK, zorder=4)
            bx -= tw + 0.12

        # participants + lifelines
        for a in self.actors.values():
            ax.plot([a.x, a.x], [life0, self.y_bottom], color=GREY, lw=0.9, zorder=1)
            draw_participant(ax, a.kind, a.x, top_part, min(2.1, (self.x1 - self.x0) / max(n - 1, 1) - 0.12), box_h, a.name)

        texts = []  # for overflow checks: (text, span_x0, span_x1)
        frames, spans = [], {}
        for o, y in zip(self.ops, ys):
            d = o.d
            if o.t == "msg":
                xa, xb = self.actors[d["a"]].x, self.actors[d["b"]].x
                ay = y + o.units * dy / 2 - 0.07  # arrow sits near the bottom of the row; label above
                if xa == xb:  # self message: small loop to the right
                    ax.plot([xa, xa + 0.5, xa + 0.5], [ay - 0.2, ay - 0.2, ay + 0.04], color=KIND[d["kind"]]["color"], lw=1.5, zorder=5)
                    draw_arrow(ax, d["kind"], xa + 0.5, xa, ay + 0.04, dot=False)
                    t = ax.text(xa + 0.65, ay - 0.08, d["label"], ha="left", va="center", fontsize=FS_LABEL, color=INK, zorder=7, bbox=dict(fc="white", ec="none", pad=1.0))
                    continue
                draw_arrow(ax, d["kind"], xa, xb, ay)
                xm = (xa + xb) / 2
                t = ax.text(xm, ay - 0.06, d["label"], ha="center", va="bottom", fontsize=FS_LABEL, fontweight="bold" if d["bold"] else "normal", color=INK, zorder=7, bbox=dict(fc="white", ec="none", pad=1.0))
                texts.append((t, min(xa, xb), max(xa, xb), d["label"]))
            elif o.t == "note":
                xa, xb = self.actors[d["a"]].x, self.actors[d["to"]].x
                lo, hi = min(xa, xb) - 0.8, max(xa, xb) + 0.8
                need = 0.083 * max(len(l) for l in d["label"].split("\n")) + 0.3
                if hi - lo < need:
                    m = (lo + hi) / 2
                    lo, hi = m - need / 2, m + need / 2
                if lo < 0.2:
                    lo, hi = 0.2, hi + 0.2 - lo
                h = o.units * dy - 0.12
                ax.add_patch(Rectangle((lo, y - h / 2), hi - lo, h, fc="#ececec", ec=INK, lw=0.9, zorder=6))
                t = ax.text((lo + hi) / 2, y, d["label"], ha="center", va="center", fontsize=FS_NOTE, color=INK, zorder=7, linespacing=1.15)
                texts.append((t, lo, hi, d["label"]))
            elif o.t == "fstart":
                frames.append(dict(label=d["label"], a=d["a"], b=d["b"], y0=y - o.units * dy / 2 + 0.03, elses=[], depth=len(frames)))
            elif o.t == "felse":
                frames[-1]["elses"].append((y - o.units * dy / 2 + 0.02, d["label"]))
            elif o.t == "fend":
                f = frames.pop()
                self._draw_frame(ax, f, y)
            elif o.t == "sstart":
                spans[d["sid"]] = y
            elif o.t == "send":
                y0 = spans.pop(d["sid"])
                _span_draw(ax, y0 + 0.04, y - 0.04, d["x"] or self.span_x, d["label"])

        if self.caption:
            self._cap = ax.text(0.3, legend_top - 0.3, self.caption, fontsize=11, color=INK, va="center", style="italic")
        self._legend(ax, legend_top)
        # overflow checks
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        inv = ax.transData.inverted()
        if self.caption:
            cb = self._cap.get_window_extent(r)
            if inv.transform([[cb.x1, 0]])[0][0] > W - 0.2:
                print(f"  WARN {self.fid}: caption too long")
        for t, lo, hi, label in texts:
            bb = t.get_window_extent(r)
            (x0, _), (x1, _) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
            if x1 - x0 > (hi - lo) + 0.05:
                print(f"  WARN {self.fid}: label wider than span ({x1 - x0:.2f} > {hi - lo:.2f}): {label!r}")
            if x1 > W - 0.05 or x0 < 0.05:
                print(f"  WARN {self.fid}: label off page: {label!r}")
        OUT.mkdir(parents=True, exist_ok=True)
        for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
            fig.savefig(OUT / f"{self.fid_name}-{mode}.{ext}", facecolor="white", bbox_inches=None, pad_inches=0, **kw)
        plt.close(fig)
        print("wrote", self.fid_name, mode)

    def _draw_frame(self, ax, f, yend):
        pad = 0.55 - 0.1 * f["depth"]
        xa, xb = sorted((self.actors[f["a"]].x, self.actors[f["b"]].x))
        x0, x1 = xa - pad, xb + pad
        y0, y1 = f["y0"], yend
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=INK, lw=1.1, ls=(0, (7, 4)), zorder=2))
        tw = 0.1 * len(f["label"]) + 0.25
        ax.add_patch(Polygon([[x0, y0], [x0 + tw, y0], [x0 + tw, y0 + 0.17], [x0 + tw - 0.1, y0 + 0.3], [x0, y0 + 0.3]], closed=True, fc="white", ec=INK, lw=1.1, ls=(0, (7, 4)), zorder=2.5))
        ax.text(x0 + 0.08, y0 + 0.15, f["label"], ha="left", va="center", fontsize=FS_LABEL, fontweight="bold", color=INK, zorder=7)
        for ye, lab in f["elses"]:
            ax.plot([x0, x1], [ye, ye], color=INK, lw=1.0, ls=(0, (7, 4)), zorder=2)
            ax.text(x0 + 0.08, ye + 0.06, lab, ha="left", va="top", fontsize=FS_LABEL, fontweight="bold", color=INK, zorder=7, bbox=dict(fc="white", ec="none", pad=0.8))

    def _legend(self, ax, top):
        used = []
        for o in self.ops:
            if o.t == "msg" and o.d["kind"] not in used:
                used.append(o.d["kind"])
        order = ["req", "res", "async", "ctl"]
        names = {"req": "request", "res": "response / stream", "async": "async event", "ctl": "control"}
        items = [(k, names[k]) for k in order if k in used]
        has_frame = any(o.t == "fstart" for o in self.ops)
        ax.add_patch(Rectangle((0.25, top), W - 0.5, 0.42, fc="white", ec=INK, lw=0.9, zorder=2))
        x, y = 0.45, top + 0.21
        for k, lab in items:
            draw_arrow(ax, k, x, x + 0.8, y)
            ax.text(x + 0.92, y, lab, fontsize=FS_LABEL, va="center", color=INK)
            x += 0.92 + 0.1 * len(lab) + 0.45
        if has_frame:
            ax.add_patch(Rectangle((x, y - 0.1), 0.55, 0.2, fc="none", ec=INK, lw=1.1, ls=(0, (7, 4)), zorder=3))
            ax.text(x + 0.67, y, "alt frame", fontsize=FS_LABEL, va="center", color=INK)
            x += 0.67 + 0.1 * 9 + 0.3


def _span_draw(ax, y0, y1, x, label):
    ax.plot([x - 0.1, x, x, x - 0.1], [y0, y0, y1, y1], color=INK, lw=1.3, zorder=5)
    ax.text(x + 0.12, (y0 + y1) / 2, label, ha="left", va="center", fontsize=FS_LABEL, fontweight="bold", color=INK, linespacing=1.15, zorder=7)
