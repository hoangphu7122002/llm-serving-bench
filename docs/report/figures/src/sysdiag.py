"""Shared style and helpers for the system-architecture figures (boxes, groups, numbered steps, coded arrows).

Import from another script (run from docs/report/figures/src):
    from sysdiag import Diagram, PALETTE, KIND, ARROW, HATCH, DASH, kind_style

Two variants from one layout: Diagram(mode="color") uses the Okabe-Ito palette; Diagram(mode="bw") is drawn natively
in black, white and greys for B/W print. Diagram.save(name) writes <name>-<mode>.png (300 dpi) and .pdf.

Accessibility: colour is a hint only. A box class has its own shape, border dash and (light) fill hatch; a box that is
not built has a dotted border, a cross hatch and the tag DESIGN ONLY. An arrow class has its own dash pattern and end
markers, all at one line width, and every arrow has a text label or a step number. The layout unit is the inch, so a
font size in points reads the same on a 13.33 in wide slide.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from style import FIG, plt

OUT = FIG / "system"
MODES = ("color", "bw")

# ---- Okabe-Ito palette (borders) and pale fills ---------------------------------------------------------------------
PALETTE = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "ink": "#1A1A1A",
    "grey": "#4D4D4D",
    "subtext": "#3A3A3A",
    "group": "#F5F5F5",
}
FILL = {"blue": "#E4EFF8", "vermillion": "#FCE9DD", "green": "#E2F3EC", "orange": "#FDF2DA", "white": "#FFFFFF"}

HATCH = {"gpu": "//", "store": "..", "design": "xx", "none": None}
DASH = {"solid": "-", "dashed": (0, (5, 3)), "dotted": (0, (1, 2.2)), "dashdot": (0, (7, 2.5, 1.5, 2.5))}

# ---- box classes: shape + border + hatch (+ colour as a hint) ---------------------------------------------------------
KIND = {
    "own": dict(shape="round", ls=DASH["solid"], lw=1.5, ec=PALETTE["blue"], fc=FILL["blue"], hatch=None, hc=None,
                tag="OWN CODE", meaning="own code"),
    "gpu": dict(shape="square", ls=DASH["solid"], lw=2.6, ec=PALETTE["vermillion"], fc=FILL["vermillion"],
                hatch=HATCH["gpu"], hc="#F3C9AE", tag="GPU ENGINE", meaning="GPU engine (L4)"),
    "tool": dict(shape="round", ls=DASH["dashed"], lw=1.5, ec=PALETTE["green"], fc=FILL["green"], hatch=None,
                 hc=None, tag="STANDARD TOOL", meaning="standard tool"),
    "store": dict(shape="cylinder", ls=DASH["solid"], lw=1.5, ec="#A87400", fc=FILL["orange"], hatch=HATCH["store"],
                  hc="#E8C987", tag="STORE / QUEUE", meaning="store or queue"),
    "client": dict(shape="round", ls=DASH["solid"], lw=1.1, ec=PALETTE["grey"], fc=FILL["white"], hatch=None,
                   hc=None, tag="CALLER", meaning="caller"),
}
# the same classes in black / white / grey: fill tone + hatch + border dash separate them
KIND_BW = {
    "own": dict(ec="#000000", fc="#EDEDED", hc=None),
    "gpu": dict(ec="#000000", fc="#FFFFFF", hc="#B4B4B4"),
    "tool": dict(ec="#000000", fc="#FFFFFF", hc=None),
    "store": dict(ec="#000000", fc="#FFFFFF", hc="#9A9A9A"),
    "client": dict(ec="#555555", fc="#FFFFFF", hc=None),
}
# a box that is not built keeps its shape (what it would be) and gets this border, fill and hatch
DESIGN = dict(ls=DASH["dotted"], lw=1.8, ec=PALETTE["grey"], fc=FILL["white"], hatch=HATCH["design"], hc="#DADADA")
DESIGN_BW = dict(ec="#222222", hc="#D2D2D2")

# ---- arrow classes: dash + end markers ------------------------------------------------------------------------------
ARROW = {
    "request": dict(ls=DASH["solid"], head="-|>", start=None, mid=None, both=False, meaning="request / answer"),
    "supply": dict(ls=DASH["dashed"], head="->", start=None, mid=None, both=False, meaning="supplies"),
    "twoway": dict(ls=DASH["solid"], head="-|>", start=None, mid=None, both=True, meaning="read / write"),
    "async": dict(ls=DASH["dotted"], head="->", start=None, mid="D", both=False, meaning="async, via a queue"),
    "control": dict(ls=DASH["dashdot"], head="->", start="o", mid=None, both=False, meaning="control loop"),
}
LW_ARROW = 1.5  # one width for every arrow class: thickness never carries meaning
INK = PALETTE["ink"]

FS_BOX, FS_LABEL, FS_GROUP, FS_TAG, FS_LEGEND, FS_STEP = 13.0, 11.5, 12.5, 11.0, 11.5, 11.0


def kind_style(kind: str, design: bool = False, mode: str = "color") -> dict:
    """Drawing style of a box class (shape, ls, lw, ec, fc, hatch, hc, tag)."""
    st = dict(KIND[kind])
    if mode == "bw":
        st.update(KIND_BW[kind])
    if design:
        st.update(DESIGN)
        if mode == "bw":
            st.update(DESIGN_BW)
    return st


@dataclass
class Node:
    key: str
    x: float
    y: float
    w: float
    h: float
    kind: str
    design: bool
    texts: list = field(default_factory=list)

    @property
    def rect(self):
        return self.x, self.y, self.x + self.w, self.y + self.h

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2


def _cyl_outline(x, y, w, h, ry):
    t = np.linspace(np.pi, 2 * np.pi, 40)
    t2 = np.linspace(0, np.pi, 40)
    top = y + h
    outline = np.vstack([[[x, top - ry]], np.c_[x + w / 2 + w / 2 * np.cos(t), y + ry + ry * np.sin(t)],
                         [[x + w, top - ry]], np.c_[x + w / 2 + w / 2 * np.cos(t2), top - ry + ry * np.sin(t2)]])
    lid = np.c_[x + w / 2 + w / 2 * np.cos(t), top - ry + ry * np.sin(t)]
    return outline, lid


class Diagram:
    def __init__(self, w: float = 13.33, h: float = 7.5, mode: str = "color"):
        assert mode in MODES, mode
        self.mode = mode
        self.W, self.H = w, h
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")
        self.ax.grid(False)
        self.nodes: dict[str, Node] = {}
        self.arrows: list[dict] = []
        self.badges: list = []

    # ---- groups -----------------------------------------------------------------------------------------------------
    def group(self, key, x, y, w, h, title, where="top", boundary=False):
        """A light frame around related boxes (not a box class), title at the top (or bottom) left.
        boundary=True: a cloud / region boundary, white inside, dashed dark outline."""
        style = dict(fc="white", ec=PALETTE["grey"], lw=1.6, ls=DASH["dashed"]) if boundary else dict(
            fc=PALETTE["group"], ec="#B5B5B5", lw=1.0)
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", zorder=0.5,
                                         **style))
        n = Node(key, x, y, w, h, "group", False)
        ty, va = (y + h - 0.12, "top") if where == "top" else (y + 0.1, "bottom")
        n.texts.append(self.ax.text(x + 0.15, ty, title, ha="left", va=va, fontsize=FS_GROUP,
                                    fontweight="bold", color=PALETTE["grey"], zorder=1))
        self.nodes[key] = n
        return n

    # ---- shapes -----------------------------------------------------------------------------------------------------
    def _shape(self, x, y, w, h, st, r=0.1):
        """Fill, hatch and border of one box; returns (bottom, top) of the text area."""
        ax = self.ax
        top, bottom = y + h, y
        hatch_lw = 0.5
        if st["shape"] == "cylinder":
            ry = min(0.09, h * 0.13)
            outline, lid = _cyl_outline(x, y, w, h, ry)
            mk = lambda **kw: Polygon(outline, closed=True, **kw)  # noqa: E731
            hatch_lw = 0.9
        elif st["shape"] == "round":
            mk = lambda **kw: FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", **kw)  # noqa: E731
        else:
            mk = lambda **kw: Rectangle((x, y), w, h, **kw)  # noqa: E731
        ax.add_patch(mk(fc=st["fc"], ec="none", lw=0, zorder=2))
        if st["hatch"]:
            ax.add_patch(mk(fc="none", ec="none", lw=0, hatch=st["hatch"], hatchcolor=st["hc"],
                            hatch_linewidth=hatch_lw, zorder=2.1))
        border = mk(fc="none", ec=st["ec"], lw=st["lw"], ls=st["ls"], zorder=2.2)
        if st["shape"] == "square":
            border.set_joinstyle("miter")
        ax.add_patch(border)
        if st["shape"] == "cylinder":
            ax.plot(lid[:, 0], lid[:, 1], color=st["ec"], lw=st["lw"] * 0.8, ls=st["ls"], zorder=2.2)
            top -= 2 * ry
            bottom += ry * 0.5
        return bottom, top

    def node(self, key, x, y, w, h, kind, label, design=False, fs=FS_BOX, sub=None, design_tag="DESIGN ONLY"):
        """A box: 1-4 words, centred; optional short sub-line. design=True: dotted border, cross hatch, DESIGN ONLY."""
        st = kind_style(kind, design, self.mode)
        n = Node(key, x, y, w, h, kind, design)
        bottom, top = self._shape(x, y, w, h, st)
        bg = dict(boxstyle="round,pad=0.06,rounding_size=0.08", fc=st["fc"], ec="none") if st["hatch"] else None
        extra = [s for s in (sub, design_tag if design else None) if s]
        nl = label.count("\n") + 1
        lh, eh = fs / 72 * 1.2, FS_TAG / 72 * 1.3
        total = nl * lh + len(extra) * eh
        ytop = (bottom + top) / 2 + total / 2
        n.texts.append(self.ax.text(x + w / 2, ytop, label, ha="center", va="top", fontsize=fs, fontweight="bold",
                                    color=INK, linespacing=1.1, zorder=4, bbox=bg))
        for i, s in enumerate(extra):
            is_tag = design and s == design_tag
            n.texts.append(self.ax.text(x + w / 2, ytop - nl * lh - i * eh - 0.03, s, ha="center", va="top",
                                        fontsize=FS_TAG, fontweight="bold" if is_tag else "normal",
                                        color=INK if is_tag else PALETTE["subtext"], zorder=4, bbox=bg))
        self.nodes[key] = n
        return n

    # ---- arrows -----------------------------------------------------------------------------------------------------
    def arrow(self, pts, kind, label=None, lxy=None, ha="center", va="center", src=None, dst=None, step=None,
              sxy=None, audit=True, fs=FS_LABEL):
        """A polyline arrow. label: short text at lxy. step: a number in a circle at sxy (default: longest segment)."""
        a = ARROW[kind]
        ax = self.ax
        pts = [tuple(map(float, p)) for p in pts]
        xs, ys = zip(*pts)
        hl = 0.17
        (xa, ya), (xb, yb) = pts[-2], pts[-1]
        d = np.hypot(xb - xa, yb - ya)
        ux, uy = (xb - xa) / d, (yb - ya) / d
        line = list(pts[:-1]) + [(xb - ux * hl * 0.9, yb - uy * hl * 0.9)]  # no dash shows through the head
        if a["both"]:
            (xc, yc), (xd, yd) = pts[0], pts[1]
            d2 = np.hypot(xd - xc, yd - yc)
            vx, vy = (xd - xc) / d2, (yd - yc) / d2
            line[0] = (xc + vx * hl * 0.9, yc + vy * hl * 0.9)
        lx, ly = zip(*line)
        ax.plot(lx, ly, color=INK, lw=LW_ARROW, ls=a["ls"], solid_capstyle="butt", dash_capstyle="butt",
                solid_joinstyle="miter", zorder=3)
        hs = "-|>,head_length=0.6,head_width=0.32" if a["head"] == "-|>" else "->,head_length=0.6,head_width=0.34"
        ax.add_patch(FancyArrowPatch((xb - ux * hl, yb - uy * hl), (xb, yb), arrowstyle=hs, mutation_scale=15,
                                     lw=LW_ARROW, color=INK, shrinkA=0, shrinkB=0, zorder=3.5))
        if a["both"]:
            ax.add_patch(FancyArrowPatch((xc + vx * hl, yc + vy * hl), (xc, yc), arrowstyle=hs, mutation_scale=15,
                                         lw=LW_ARROW, color=INK, shrinkA=0, shrinkB=0, zorder=3.5))
        if a["start"] == "o":
            ax.plot([xs[0]], [ys[0]], marker="o", ms=7, mfc=INK, mec=INK, zorder=3.6)
        if a["mid"] == "D":
            seg = max(range(len(pts) - 1), key=lambda i: np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]))
            mx, my = (xs[seg] + xs[seg + 1]) / 2, (ys[seg] + ys[seg + 1]) / 2
            ax.plot([mx], [my], marker="D", ms=7.5, mfc="white", mec=INK, mew=1.4, zorder=3.6)
        rec = dict(pts=pts, kind=kind, src=src, dst=dst, label=None)
        if label:
            lx0, ly0 = lxy if lxy else ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2)
            rec["label"] = ax.text(lx0, ly0, label, ha=ha, va=va, fontsize=fs, color=INK, linespacing=1.15,
                                   zorder=5, style="italic")
        if step is not None:
            if sxy is None:
                seg = max(range(len(pts) - 1), key=lambda i: np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]))
                sxy = ((xs[seg] + xs[seg + 1]) / 2, (ys[seg] + ys[seg + 1]) / 2)
            self.step(*sxy, step)
        if audit:
            self.arrows.append(rec)
        return rec

    def step(self, x, y, n, r=0.16, audit=True):
        """A step number in a white circle with a black ring (on its arrow, or on a box corner with audit=False)."""
        self.ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=1.4, zorder=6))
        t = self.ax.text(x, y - 0.005, str(n), ha="center", va="center", fontsize=FS_STEP, fontweight="bold",
                         color=INK, zorder=7)
        if audit:
            self.badges.append((x, y, r))
        return t

    # ---- legend (only what is on the figure) --------------------------------------------------------------------------
    def legend(self, x0, y0, boxes=(), arrows=(), design=False, steps=False, x1=None,
               design_text="design only (not built)"):
        """One row of samples: boxes, design only, arrows, step number. Keep it to what the figure shows."""
        ax = self.ax
        x1 = self.W - 0.2 if x1 is None else x1
        x, yc = x0, y0
        bw, bh = 0.55, 0.36
        items = [("box", k, False) for k in boxes] + ([("box", "own", True)] if design else [])
        items += [("arrow", k, None) for k in arrows] + ([("step", None, None)] if steps else [])
        inv = self.ax.transData.inverted()
        for typ, k, des in items:
            if typ == "box":
                self._shape(x, yc - bh / 2, bw, bh, kind_style(k, des, self.mode), r=0.07)
                text = design_text if des else KIND[k]["meaning"]
                x += bw + 0.1
            elif typ == "arrow":
                self.arrow([(x, yc), (x + 0.6, yc)], k, audit=False)
                text = ARROW[k]["meaning"]
                x += 0.7
            else:
                self.step(x + 0.16, yc, 1, audit=False)
                text = "step"
                x += 0.42
            t = ax.text(x, yc, text, ha="left", va="center", fontsize=FS_LEGEND, color=INK)
            self.fig.canvas.draw()
            e = t.get_window_extent()
            x = inv.transform((e.x1, 0))[0] + 0.32
        if x - 0.32 > x1:
            print(f"WARNING legend too wide: ends at {x - 0.32:.2f} in (limit {x1:.2f})")
        return x - 0.32

    # ---- audit: text inside boxes, arrows clear of unrelated boxes, labels clear of lines ---------------------------
    def audit(self, verbose=True):
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        inv = self.ax.transData.inverted()
        issues = []

        def bb(t):
            e = t.get_window_extent(renderer=r)
            (a, b), (c, d) = inv.transform([(e.x0, e.y0), (e.x1, e.y1)])
            return a, b, c, d

        boxes = [n for n in self.nodes.values() if n.kind != "group"]
        for n in self.nodes.values():
            x0, y0, x1, y1 = n.rect
            tbs = [bb(t) for t in n.texts]
            for t, (a, b, c, d) in zip(n.texts, tbs):
                if a < x0 + 0.04 or c > x1 - 0.04 or b < y0 + 0.03 or d > y1 - 0.03:
                    issues.append(f"overflow in {n.key}: {t.get_text()[:30]!r}")
            for i in range(len(tbs)):
                for j in range(i + 1, len(tbs)):
                    if _overlap(tbs[i], tbs[j]):
                        issues.append(f"text overlap in {n.key}")
            if n.kind == "group":
                for m in boxes:
                    if _overlap(tbs[0], m.rect):
                        issues.append(f"group title {n.key} overlaps box {m.key}")
        for i, n in enumerate(boxes):
            for m in boxes[i + 1:]:
                if _overlap(n.rect, m.rect):
                    issues.append(f"boxes overlap: {n.key} / {m.key}")
        for a in self.arrows:
            segs = list(zip(a["pts"][:-1], a["pts"][1:]))
            for n in boxes:
                if n.key in (a["src"], a["dst"]):
                    continue
                x0, y0, x1, y1 = n.rect
                shr = (x0 + 0.03, y0 + 0.03, x1 - 0.03, y1 - 0.03)
                if any(_seg_rect(p, q, shr) for p, q in segs):
                    issues.append(f"arrow {a['src']}->{a['dst']} crosses box {n.key}")
            for g in self.nodes.values():
                if g.kind == "group" and any(_seg_rect(p, q, bb(g.texts[0])) for p, q in segs):
                    issues.append(f"arrow {a['src']}->{a['dst']} crosses group title {g.key}")
        labels = [(a, bb(a["label"])) for a in self.arrows if a["label"] is not None]
        for a, lb in labels:
            name = a["label"].get_text()[:25]
            for o in self.arrows:
                if any(_seg_rect(p, q, lb) for p, q in zip(o["pts"][:-1], o["pts"][1:])):
                    issues.append(f"label {name!r} on arrow {o['src']}->{o['dst']}")
            for n in self.nodes.values():
                if n.kind == "group":
                    if _overlap(lb, bb(n.texts[0])):
                        issues.append(f"label {name!r} on group title {n.key}")
                elif _overlap(lb, n.rect):
                    issues.append(f"label {name!r} overlaps box {n.key}")
            for (bx, by, br) in self.badges:
                if _overlap(lb, (bx - br, by - br, bx + br, by + br)):
                    issues.append(f"label {name!r} overlaps a step badge")
        for i, (a, lb) in enumerate(labels):
            for b2, lb2 in labels[i + 1:]:
                if _overlap(lb, lb2):
                    issues.append(f"labels overlap: {a['label'].get_text()[:20]!r} / {b2['label'].get_text()[:20]!r}")
        for (bx, by, br) in self.badges:
            for n in boxes:
                if _overlap((bx - br, by - br, bx + br, by + br), n.rect):
                    issues.append(f"step badge at ({bx:.2f},{by:.2f}) overlaps box {n.key}")
        if verbose:
            print(f"audit ({self.mode}): {len(issues)} issue(s)")
            for s in issues:
                print("  -", s)
        return issues

    def save(self, name: str):
        OUT.mkdir(parents=True, exist_ok=True)
        stem = f"{name}-{self.mode}"
        for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
            self.fig.savefig(OUT / f"{stem}.{ext}", facecolor="white", bbox_inches=None, **kw)
        plt.close(self.fig)
        print("wrote", OUT / f"{stem}.png", "and .pdf")


def _overlap(a, b, m=0.0):
    return not (a[2] <= b[0] + m or b[2] <= a[0] + m or a[3] <= b[1] + m or b[3] <= a[1] + m)


def _seg_rect(p, q, r):
    """Does the segment p-q pass through the rectangle r = (x0, y0, x1, y1)? Liang-Barsky clip."""
    x0, y0, x1, y1 = r
    (px, py), (qx, qy) = p, q
    dx, dy = qx - px, qy - py
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, px - x0), (dx, x1 - px), (-dy, py - y0), (dy, y1 - py)):
        if pp == 0:
            if qq < 0:
                return False
        else:
            t = qq / pp
            if pp < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
    return True


def grayscale(stem: str, out_dir: Path) -> Path:
    """Write <out_dir>/<stem>-gray.png (the colour variant without colour: a check, not a deliverable)."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{stem}-gray.png"
    Image.open(OUT / f"{stem}.png").convert("L").save(dst)
    return dst
