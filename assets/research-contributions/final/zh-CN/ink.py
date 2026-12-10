"""Shared ParaInk paper, lettering and deterministic SVG primitives."""
import base64
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from raster import preview

ROOT = Path(__file__).resolve().parent


def element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


class Drawing:
    def __init__(self, config):
        self.c = config
        self.p = config["palette"]
        canvas = config["canvas"]
        self.svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(canvas["width"]),
                              height=str(canvas["height"]), viewBox="0 0 900 600", role="img",
                              attrib={"aria-labelledby": "title description", "lang": "zh-CN"})
        element(self.svg, "title", id="title").text = config["title"]
        element(self.svg, "desc", id="description").text = config["caption"]
        defs = element(self.svg, "defs")
        css, notices = [], []
        for key, stem in [("chinese", "WenKai"), ("latin", "ComicNeue")]:
            # The approved engineering and LAM drawings used different glyph subsets.
            folder = ROOT / "fonts" / ("engineering" if config["number"] <= 3 else "lam")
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
        self.text(m, 94, config["title"], 36)
        self.path(f"M{m} 544 Q450 547 {900-m} 544", "line", 1.2)
        self.text(m, 576, config["foot"], 15.5, "muted")

    def text(self, x, y, s, size=20, color="ink", anchor="start"):
        fonts = self.c["fonts"]
        element(self.svg, "text", x=x, y=y, text_anchor=anchor, font_size=size,
                font_family=f"'{fonts['latin']}', '{fonts['chinese']}', KaiTi, serif",
                fill=self.p[color]).text = str(s)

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
