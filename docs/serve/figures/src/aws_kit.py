"""Drawing kit for the serving-endpoint figures, in the AWS-architecture style of the ott-chat figures.

Copied and trimmed from the ott-chat report kit (`aws_arch_figs.py` + `aws_arch_slide_kit.py`), so this
repo does not depend on files outside it. Standard library only to draw; Google Chrome (headless) renders
the SVG to PNG and Pillow (root uv env) writes the final file.

  - Icons: the AWS Architecture Icons in `icons/` (as packaged by the `diagrams` project, the same files
    the ott-chat figures use) and a few simple local marks drawn here as SVG (Modal, GPU chip, Redis,
    Prometheus, Alertmanager, Docker, Terraform, key, app). Nothing is fetched at render time.
  - Two variants per figure: `color`, and `bw` (grey only). Every colour difference also has a second cue
    (dash pattern, a text tag such as "not built", or a label), so the `bw` PNG reads the same.

Arrow kinds: req (solid), async (dashed), ctrl (dotted: control loop or config write), fail (red; dash-dot
in bw).
"""

from __future__ import annotations

import base64
import math
import os
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ICONS = HERE / "icons"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

W = 1720
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
INK, GREY, SUB = "#232f3e", "#546e7a", "#455a64"
TEAL, AZBLUE, ORANGE, GREEN = "#00a4a6", "#147eba", "#ed7100", "#2e7d32"
PURPLE, RED, SLATE, TARGET = "#6a1b9a", "#c62828", "#78909c", "#d84315"

MODE = "color"  # or "bw": set by set_mode() before drawing


def set_mode(mode: str) -> None:
    global MODE
    assert mode in ("color", "bw")
    MODE = mode


def kinds() -> dict[str, tuple[str, str, str]]:
    """kind -> (colour, dash, legend label); `fail` changes its dash in bw (red is just grey there)."""
    return {
        "req": (INK, "", "request"),
        "async": (PURPLE, "9,5", "async: queue or event"),
        "ctrl": (TEAL, "2,4", "control loop or config write"),
        "fail": (RED, "" if MODE == "color" else "14,4,3,4", "refusal or failure"),
    }


def tw(s: str, size: float, bold: bool = False) -> float:
    """Rough text width in px (Helvetica)."""
    return len(s) * size * (0.56 if bold else 0.5)


# ---- local marks (64 x 64 viewBox): a coloured tile with a white glyph, like the AWS icons -------------
def _tile(fill: str) -> str:
    return f'<rect x="2" y="2" width="60" height="60" rx="8" fill="{fill}"/>'


def _glyph(name: str, label: str = "") -> str:
    w = "#ffffff"
    if name == "modal":  # two linked rhombi in Modal green on a dark tile
        g = "#7fee64"
        return (
            _tile("#16181d")
            + f'<path d="M10,32 L21,19 L32,32 L21,45 Z" fill="none" stroke="{g}" stroke-width="5" '
            f'stroke-linejoin="round"/><path d="M32,32 L43,19 L54,32 L43,45 Z" fill="{g}" stroke="{g}" '
            f'stroke-width="5" stroke-linejoin="round"/>'
        )
    if name == "gpu":  # a chip with pins and its name (L4)
        pins = "".join(
            f'<line x1="{x}" y1="9" x2="{x}" y2="15" stroke="{w}" stroke-width="3"/>'
            f'<line x1="{x}" y1="49" x2="{x}" y2="55" stroke="{w}" stroke-width="3"/>'
            f'<line x1="9" y1="{x}" x2="15" y2="{x}" stroke="{w}" stroke-width="3"/>'
            f'<line x1="49" y1="{x}" x2="55" y2="{x}" stroke="{w}" stroke-width="3"/>'
            for x in (22, 32, 42)
        )
        return (
            _tile("#4d7c0f")
            + pins
            + f'<rect x="15" y="15" width="34" height="34" rx="3" fill="{w}"/><text x="32" y="38.5" '
            f'font-size="16" font-weight="bold" text-anchor="middle" fill="#4d7c0f">'
            f"{escape(label or 'GPU')}</text>"
        )
    if name == "redis":  # three stacked layers
        layers = "".join(
            f'<path d="M14,{y} L32,{y - 7} L50,{y} L32,{y + 7} Z" fill="{w}" opacity="{o}"/>'
            for y, o in ((22, 1), (33, 0.85), (44, 0.7))
        )
        return _tile("#d82c20") + layers
    if name == "prometheus":  # a flame in a ring
        return (
            _tile("#e6522c")
            + f'<circle cx="32" cy="32" r="21" fill="{w}"/>'
            + '<path d="M32,15 C38,24 42,28 40,36 L24,36 C22,28 27,24 29,19 C30,24 33,25 32,15 Z" '
            'fill="#e6522c"/>'
            + '<rect x="23" y="39" width="18" height="3.5" fill="#e6522c"/>'
            + '<rect x="25" y="45" width="14" height="3.5" fill="#e6522c"/>'
        )
    if name == "alertmanager":  # a bell
        return (
            _tile("#b23c17")
            + f'<path d="M32,12 C22,12 19,21 19,30 L19,40 L14,46 L50,46 L45,40 L45,30 C45,21 42,12 32,12 Z" '
            f'fill="{w}"/><circle cx="32" cy="51" r="5" fill="{w}"/>'
        )
    if name == "docker":  # container blocks
        blocks = "".join(
            f'<rect x="{x}" y="{y}" width="9" height="8" fill="{w}"/>'
            for x, y in ((14, 30), (25, 30), (36, 30), (25, 19), (36, 19), (36, 8 + 0))
        )
        return (
            _tile("#1d63ed")
            + blocks
            + f'<path d="M9,41 L55,41 C53,50 44,55 31,55 C18,55 11,49 9,41 Z" fill="{w}"/>'
        )
    if name == "terraform":  # four slanted blocks
        return _tile("#7b42bc") + "".join(
            f'<path d="M{x},{y} l11,6 l0,13 l-11,-6 Z" fill="{w}"/>'
            for x, y in ((14, 12), (27, 19), (27, 36), (40, 26))
        )
    if name == "key":
        return (
            _tile("#a16207")
            + f'<circle cx="22" cy="32" r="9" fill="none" stroke="{w}" stroke-width="5"/>'
            + f'<path d="M30,32 L52,32 M45,32 L45,40 M51,32 L51,38" stroke="{w}" stroke-width="5" '
            'fill="none"/>'
        )
    if name == "app":  # own code (a Python process)
        return (
            _tile("#37474f")
            + f'<text x="32" y="40" font-size="21" font-weight="bold" text-anchor="middle" fill="{w}">'
            "&lt;/&gt;</text>"
        )
    raise KeyError(name)


GLYPHS = {"modal", "gpu", "redis", "prometheus", "alertmanager", "docker", "terraform", "key", "app"}
_uris: dict[str, str] = {}


def uri(name: str) -> str:
    if name not in _uris:
        _uris[name] = (
            "data:image/png;base64," + base64.b64encode((ICONS / f"{name}.png").read_bytes()).decode()
        )
    return _uris[name]


class Fig:
    def __init__(self, h: int = 760):
        self.w, self.h = W, h
        self.out: list[str] = []
        self.markers: dict[str, str] = {}
        self.nodes: dict[str, dict] = {}
        self.kind_names: dict[str, str] = {}

    # ---- primitives ----------------------------------------------------------------------------------------
    def text(self, x, y, s, size=15, weight="normal", anchor="start", color=INK, italic=False, halo=False):
        st = ' font-style="italic"' if italic else ""
        h = ' stroke="#fff" stroke-width="4" paint-order="stroke" stroke-linejoin="round"' if halo else ""
        self.out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
            f'fill="{color}"{st}{h}>{escape(s)}</text>'
        )

    def rect(self, x0, y0, x1, y1, stroke=INK, dash="", fill="none", sw=1.8, rx=0):
        self.out.append(
            f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" rx="{rx}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}" stroke-dasharray="{dash}"/>'
        )

    def marker(self, color):
        if color not in self.markers:
            self.markers[color] = f"m{len(self.markers)}"
        return self.markers[color]

    def arrow(self, pts, color=INK, sw=2.2, dash="", head=True, both=False):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        mid = self.marker(color)
        ms = f' marker-end="url(#{mid})"' if head else ""
        if both:
            ms += f' marker-start="url(#{mid}s)"'
        self.out.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-dasharray="{dash}" '
            f'stroke-linejoin="round"{ms}/>'
        )

    def step(self, x, y, n, r=14.5):
        self.out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{ORANGE}"/>')
        self.text(x, y + 5.5, str(n), 16, "bold", "middle", "#fff")

    def pill(self, x, y, label, color=TARGET, size=13.5, dash="4,3"):
        """A small tag such as 'not built', centred at (x, y)."""
        w = tw(label, size, True) + 16
        self.out.append(
            f'<rect x="{x - w / 2}" y="{y - size / 2 - 5}" width="{w}" height="{size + 10}" '
            f'rx="{(size + 10) / 2}" '
            f'fill="#fff" stroke="{color}" stroke-width="1.6" stroke-dasharray="{dash}"/>'
        )
        self.text(x, y + size / 2 - 1, label, size, "bold", "middle", color)

    def icon(self, x, y, name, size=56, label=""):
        if name in GLYPHS:
            s = size / 64
            self.out.append(
                f'<g transform="translate({x - size / 2},{y - size / 2}) scale({s})">'
                f"{_glyph(name, label)}</g>"
            )
        else:
            self.out.append(
                f'<image href="{uri(name)}" x="{x - size / 2}" y="{y - size / 2}" '
                f'width="{size}" height="{size}"/>'
            )

    def group(self, x0, y0, x1, y1, label, stroke=INK, dash="", icon=None, fill="none", size=16, color=None):
        self.rect(x0, y0, x1, y1, stroke, dash, fill, 1.8)
        lx = x0 + 10
        if icon == "aws":
            self.out.append(f'<image href="{uri("aws")}" x="{x0 + 2}" y="{y0 + 2}" width="44" height="30"/>')
            lx = x0 + 52
        elif icon:
            self.icon(x0 + 18, y0 + 18, icon, 28)
            lx = x0 + 40
        self.text(lx, y0 + 23, label, size, "bold", "start", color or stroke)

    def wrap(self, x, y, s, width, size=15.5, lh=21, weight="normal", color=INK, anchor="start"):
        """Word-wrap s into lines of at most `width` px; returns the y after the last line."""
        words, line, lines = s.split(), "", []
        for w in words:
            t = (line + " " + w).strip()
            if tw(t, size, weight == "bold") > width and line:
                lines.append(line)
                line = w
            else:
                line = t
        lines.append(line)
        for i, ln in enumerate(lines):
            self.text(x, y + i * lh, ln, size, weight, anchor, color)
        return y + len(lines) * lh

    # ---- nodes ---------------------------------------------------------------------------------------------
    def n(self, id, x, y, icon, title, subs=(), size=60, ts=19, ss=16.5, badge=None, dlq=False, label=""):
        """An icon centred at (x, y) with its title and sub-lines under it (the AWS diagram convention)."""
        self.icon(x, y, icon, size, label)
        if dlq:
            self.out.append(
                f'<rect x="{x - size / 2 - 4}" y="{y - size / 2 + 2}" width="40" height="18" rx="3" '
                f'fill="{RED}"/>'
            )
            self.text(x - size / 2 + 16, y - size / 2 + 15, "DLQ", 12.5, "bold", "middle", "#fff")
        ty = y + size / 2 + 18
        self.text(x, ty, title, ts, "bold", "middle", INK, halo=True)
        for i, s in enumerate(subs):
            self.text(x, ty + 18.5 * (i + 1), s, ss, "normal", "middle", SUB, halo=True)
        bottom = ty + 18.5 * len(subs) + 5
        self.nodes[id] = dict(x=x, y=y, h=size / 2 + 5, w=size / 2 + 5, bottom=bottom, top=y - size / 2 - 5)
        if badge:
            self.step(x + size / 2 + 6, y - size / 2 - 2, badge)

    def box(self, id, x, y, w, h, title, subs=(), color=TEAL, dash="", fill="#fff", ts=18, ss=16, badge=None):
        self.rect(x - w / 2, y - h / 2, x + w / 2, y + h / 2, stroke=color, dash=dash, fill=fill, sw=2, rx=8)
        n = 1 + len(subs)
        y0 = y - (n - 1) * 10.5 + 6
        self.text(x, y0, title, ts, "bold", "middle", INK)
        for i, s in enumerate(subs):
            self.text(x, y0 + 21 * (i + 1), s, ss, "normal", "middle", SUB)
        self.nodes[id] = dict(x=x, y=y, h=h / 2, w=w / 2, bottom=y + h / 2, top=y - h / 2)
        if badge:
            self.step(x - w / 2 + 2, y - h / 2 + 2, badge)

    def edge(self, id, d):
        nd = self.nodes[id]
        return {
            "r": (nd["x"] + nd["w"], nd["y"]),
            "l": (nd["x"] - nd["w"], nd["y"]),
            "u": (nd["x"], nd["top"]),
            "d": (nd["x"], nd["bottom"]),
        }[d]

    # ---- arrows --------------------------------------------------------------------------------------------
    def a(
        self,
        src,
        dst,
        kind="req",
        label=None,
        via=None,
        badge=None,
        both=False,
        lpos=None,
        ls=16.5,
        bpos=None,
    ):
        """Arrow between two nodes (straight or one elbow; `via` = corner points); label on the longest
        segment."""
        s, d = self.nodes[src], self.nodes[dst]
        if via:
            f = via[0]
            sd = (
                ("r" if f[0] > s["x"] else "l") if abs(f[1] - s["y"]) < 2 else ("d" if f[1] > s["y"] else "u")
            )
            last = via[-1]
            ed = (
                ("l" if last[0] < d["x"] else "r")
                if abs(last[1] - d["y"]) < 2
                else ("u" if last[1] < d["y"] else "d")
            )
            pts = [self.edge(src, sd), *via, self.edge(dst, ed)]
        else:
            dx, dy = d["x"] - s["x"], d["y"] - s["y"]
            if abs(dx) >= abs(dy):
                sd, ed = ("r", "l") if dx > 0 else ("l", "r")
                p, q = self.edge(src, sd), self.edge(dst, ed)
                m = (p[0] + q[0]) / 2
                pts = [p, q] if abs(p[1] - q[1]) < 2 else [p, (m, p[1]), (m, q[1]), q]
            else:
                sd, ed = ("d", "u") if dy > 0 else ("u", "d")
                p, q = self.edge(src, sd), self.edge(dst, ed)
                m = (p[1] + q[1]) / 2
                pts = [p, q] if abs(p[0] - q[0]) < 2 else [p, (p[0], m), (q[0], m), q]
        return self.path(pts, kind, label, badge, both, lpos, ls, bpos)

    def path(
        self, pts, kind="req", label=None, badge=None, both=False, lpos=None, ls=16.5, bpos=None, head=True
    ):
        """Arrow along explicit points, with the same label and badge rules as `a`."""
        col, dash, _ = kinds()[kind]
        self.arrow(pts, color=col, dash=dash, both=both, head=head)
        best = max(
            range(len(pts) - 1),
            key=lambda i: abs(pts[i + 1][0] - pts[i][0]) + abs(pts[i + 1][1] - pts[i][1]),
        )
        (x0, y0), (x1, y1) = pts[best], pts[best + 1]
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        horiz = abs(x1 - x0) >= abs(y1 - y0)
        if label:
            if lpos:
                anchor = lpos[2] if len(lpos) > 2 else "middle"
                self.text(lpos[0], lpos[1], label, ls, "normal", anchor, "#37474f", True, halo=True)
            elif horiz:
                self.text(mx, my - 9, label, ls, "normal", "middle", "#37474f", True, halo=True)
            else:
                self.text(mx + 10, my + 5, label, ls, "normal", "start", "#37474f", True, halo=True)
        if badge:
            if bpos:
                self.step(*bpos, badge)
            elif horiz:
                self.step(mx, my - 34 if label else my - 20, badge)
            else:
                self.step(mx - 24, my, badge)
        return pts

    # ---- frames --------------------------------------------------------------------------------------------
    def aws(self, x0, y0, x1, y1, region="Region ap-southeast-1 (Singapore)"):
        self.group(x0, y0, x1, y1, "AWS Cloud", stroke=INK, icon="aws")
        if region:
            self.group(x0 + 10, y0 + 38, x1 - 10, y1 - 10, region, stroke=TEAL, dash="7,5", size=16)

    def lane(self, x, y, label, color=GREY):
        self.text(x, y, label, 17, "bold", "start", color)

    def sep(self, y, x0, x1):
        self.out.append(
            f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="#cfd8dc" stroke-dasharray="3,5"/>'
        )

    def not_built(self, x0, y0, x1, y1, title, subs=(), ts=17, ss=15):
        """A planned or code-only piece: dashed orange-red frame and a 'not built' tag (reads in bw)."""
        self.rect(x0, y0, x1, y1, stroke=TARGET, dash="8,5", fill="#fff8f4", sw=2.2, rx=8)
        cx = (x0 + x1) / 2
        n = 1 + len(subs)
        ty = (y0 + y1) / 2 - (n - 1) * 10 + 6
        self.text(cx, ty, title, ts, "bold", "middle", TARGET)
        for i, s in enumerate(subs):
            self.text(cx, ty + 20 * (i + 1), s, ss, "normal", "middle", TARGET)
        self.pill(x1 - tw("not built", 13.5, True) / 2 - 16, y0, "not built")

    # ---- legend --------------------------------------------------------------------------------------------
    def legend(self, steps=(), kinds_shown=("req", "async", "fail"), cols=2, note=None, colw=None, extra=()):
        """Numbered steps and the arrow key at the bottom; returns the y where the diagram frames must stop.
        `extra` = (label, draw-function) pairs for symbol keys such as 'not built'."""
        rows = math.ceil(len(steps) / cols) if steps else 0
        keys = len(kinds_shown) + len(extra)
        nrows = max(rows, keys)
        rh = 29
        top = self.h - 14 - nrows * rh - (22 if note else 0) - 10
        self.out.append(f'<line x1="14" y1="{top}" x2="{W - 14}" y2="{top}" stroke="#cfd8dc"/>')
        kx = W - 350
        cw = colw or (kx - 40) / max(cols, 1)
        for i, s in enumerate(steps):
            col, row = divmod(i, rows)
            x, y = 20 + col * cw, top + 28 + row * rh
            self.out.append(f'<circle cx="{x + 11}" cy="{y - 5}" r="11" fill="{ORANGE}"/>')
            self.text(x + 11, y, str(i + 1), 14, "bold", "middle", "#fff")
            self.text(x + 30, y, s, 17, "normal", "start", INK)
        names = kinds()
        for i, k in enumerate(kinds_shown):
            col, dash, lab = names[k]
            lab = self.kind_names.get(k, lab)
            y = top + 28 + i * rh
            self.arrow([(kx, y - 5), (kx + 50, y - 5)], color=col, dash=dash)
            self.text(kx + 60, y, lab, 17, "normal", "start", INK)
        for j, (lab, draw) in enumerate(extra):
            y = top + 28 + (len(kinds_shown) + j) * rh
            draw(self, kx, y)
            self.text(kx + 60, y, lab, 17, "normal", "start", INK)
        if note:
            self.text(20, self.h - 12, note, 15, "normal", "start", GREY, italic=True)
        return top - 10

    # ---- output --------------------------------------------------------------------------------------------
    def svg(self) -> str:
        defs = []
        for color, mid in self.markers.items():
            for suffix, d in (("", "M0,0 L12,6 L0,12 z"), ("s", "M12,0 L0,6 L12,12 z")):
                ref = 11 if not suffix else 1
                defs.append(
                    f'<marker id="{mid}{suffix}" markerWidth="12" markerHeight="12" refX="{ref}" refY="6" '
                    f'orient="auto" markerUnits="userSpaceOnUse"><path d="{d}" fill="{color}"/></marker>'
                )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}"><defs>{"".join(defs)}</defs>'
            f'<rect width="{self.w}" height="{self.h}" fill="#fff"/>' + "".join(self.out) + "</svg>"
        )

    def save(self, png: Path) -> Path:
        """Render with headless Chrome at 2x, then write the PNG (grey only in bw mode) with Pillow."""
        from PIL import Image

        svg = self.svg()
        png.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            html = Path(tmp) / "p.html"
            raw = Path(tmp) / "raw.png"
            html.write_text(
                f'<html><head><meta charset="utf-8"></head><body style="margin:0">{svg}</body></html>',
                encoding="utf-8",
            )
            for attempt in range(3):
                try:
                    subprocess.run(
                        [
                            CHROME,
                            "--headless=new",
                            "--disable-gpu",
                            "--hide-scrollbars",
                            "--no-first-run",
                            f"--user-data-dir={tmp}/profile{attempt}",
                            "--force-device-scale-factor=2",
                            f"--window-size={self.w},{self.h}",
                            f"--screenshot={raw}",
                            html.as_uri(),
                        ],
                        stderr=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        timeout=90,
                        check=True,
                    )
                    break
                except (subprocess.SubprocessError, OSError):
                    continue
            else:
                raise RuntimeError(f"chrome failed for {png.name}")
            im = Image.open(raw)
            if MODE == "bw":
                im = im.convert("L")
            else:
                im = im.convert("RGB").quantize(256, method=Image.Quantize.FASTOCTREE)
            im.save(png, optimize=True)
        return png
