"""Shared ParaInk paper, lettering and deterministic SVG primitives."""
import base64
from functools import lru_cache
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from fontTools.ttLib import TTFont
from raster import preview

ROOT = Path(__file__).resolve().parent
FONT_FILES = {"latin": "ComicNeue", "body": "Lato"}


@lru_cache(maxsize=2)
def advances(face):
    with TTFont(ROOT / "fonts" / (FONT_FILES[face] + ".woff")) as font:
        widths = font["hmtx"]
        upem = font["head"].unitsPerEm
        return {chr(code): widths[glyph][0] / upem
                for code, glyph in font.getBestCmap().items()}


def width_at(text, face, size):
    widths, fallback = advances(face), advances("body")
    return size * sum(widths.get(ch, fallback.get(ch, 1)) for ch in text)


def wrap(text, face, size, available):
    lines = []
    for paragraph in text.splitlines():
        line = ""
        for word in paragraph.split():
            joined = f"{line} {word}" if line else word
            if line and width_at(joined, face, size) > available:
                lines.append(line)
                line = word
            else:
                line = joined
        lines.append(line)
    return lines


def element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


class Drawing:
    def __init__(self, config):
        self.c = config
        self.p = config["palette"]
        canvas = config["canvas"]
        self.svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(canvas["width"]),
                              height=str(canvas["height"]), viewBox="0 0 900 600", role="img",
                              attrib={"aria-labelledby": "title description", "lang": "en"})
        element(self.svg, "title", id="title").text = config["title"]
        element(self.svg, "desc", id="description").text = config["caption"]
        defs = element(self.svg, "defs")
        css, notices = [], []
        for key, stem in FONT_FILES.items():
            folder = ROOT / "fonts"
            data = base64.b64encode((folder / (stem + ".woff")).read_bytes()).decode()
            family = config["fonts"][key]
            css.append(f"@font-face{{font-family:'{family}';src:url(data:font/woff;base64,{data}) format('woff')}}")
            notices.append((folder / (stem + "-OFL.txt")).read_text(encoding="utf-8"))
        element(defs, "style").text = "\n".join(css)
        element(self.svg, "metadata").text = config["source"] + "\n" + "\n".join(notices)
        for color in ("navy", "sage", "plum", "ink", "ochre", "muted"):
            marker = element(defs, "marker", id="tip-"+color, viewBox="0 0 10 8",
                             refX=9, refY=4, markerWidth=9, markerHeight=8,
                             markerUnits="userSpaceOnUse", orient="auto")
            element(marker, "path", d="M1 0.8 Q4.6 3.7 9 4 Q4.5 4.8 1 7.2", fill="none",
                    stroke=self.p[color], stroke_width=1.65, stroke_linecap="round")
        self.rect(0, 0, 900, 600, "paper")
        m = canvas["margin"]
        title = config["title"]
        available = 900 - 2*m
        split = config.get("titleBreakBefore")
        if split:
            first, found, rest = title.partition(split)
            if not found or not first.strip():
                raise ValueError("titleBreakBefore must identify a phrase inside the title")
            title_lines = [first.rstrip(), found + rest]
        else:
            title_lines = [title]
        title_size = min(36, int(available / max(width_at(line, "latin", 1) for line in title_lines)))
        if title_size < 30:
            title_size = 32
            title_lines = wrap(title, "latin", title_size, available)
        first_y = 94 - 38*(len(title_lines) - 1)
        for i, line in enumerate(title_lines):
            self.text(m, first_y + 38*i, line, title_size, face="latin")
        self.path(f"M{m} 544 Q450 547 {900-m} 544", "line", 1.2)
        notes = wrap(config["foot"], "body", 15.5, available)
        first_y = 576 if len(notes) == 1 else 567
        for i, line in enumerate(notes):
            self.text(m, first_y + 19*i, line, 15.5, "muted", face="body")

    def text(self, x, y, s, size=20, color="ink", anchor="start", face=None):
        fonts = self.c["fonts"]
        face = face or ("body" if size <= 18.5 else "latin")
        fallback = "body" if face == "latin" else "latin"
        family = f"'{fonts[face]}', '{fonts[fallback]}', sans-serif"
        for i, line in enumerate(str(s).splitlines()):
            element(self.svg, "text", x=x, y=y+i*size*1.14, text_anchor=anchor, font_size=size,
                    font_family=family, fill=self.p[color]).text = line

    def path(self, d, color="ink", width=2, fill=None, arrow=False, dash=None):
        attrs = {}
        if arrow:
            attrs["marker_end"] = f"url(#tip-{color})"
        if dash:
            attrs["stroke_dasharray"] = dash
        element(self.svg, "path", d=d, fill=self.p[fill] if fill else "none",
                stroke=self.p[color], stroke_width=width, stroke_linejoin="round",
                stroke_linecap="round", **attrs)

    def line(self, x, y, x2, y2, color="line", w=1.3, **kw):
        self.path(f"M{x} {y} L{x2} {y2}", color, w, **kw)

    def rect(self, x, y, w, h, color, rx=0):
        element(self.svg, "rect", x=x, y=y, width=w, height=h, rx=rx, fill=self.p[color])

    def dot(self, x, y, r, fill, edge=None):
        element(self.svg, "circle", cx=x, cy=y, r=r, fill=self.p[fill],
                stroke=self.p[edge or fill], stroke_width=1.6)


def render(filename, draw):
    folder = Path(filename).resolve().parent
    config = json.loads((folder / "figure.json").read_text(encoding="utf-8"))
    page = Drawing(config)
    draw(page, config)
    path = folder / "figure.svg"
    ET.ElementTree(page.svg).write(path, encoding="utf-8", xml_declaration=True)
    preview(path, config["canvas"])
