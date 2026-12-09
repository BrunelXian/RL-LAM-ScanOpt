"""Render the five method plates using only Python's standard library."""
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
PALETTES = {
    "light": ("#f7f5ed", "#253536", "#516365", "#356961", "#c98160", "#889bb0", "#d4d8cb"),
    "dark": ("#202929", "#e6ebe1", "#c0ccc9", "#91cbb9", "#e9ac8b", "#a6bbd8", "#414f4e"),
}


class Plate:
    def __init__(self, title, description, theme, height):
        self.bg, self.ink, self.muted, self.green, self.clay, self.blue, self.rule = PALETTES[theme]
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" role="img" aria-labelledby="title desc">',
                      f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
                      f'<rect width="760" height="{height}" rx="12" fill="{self.bg}"/>',
                      '<g font-family="DejaVu Sans, Arial, sans-serif">']
        self.text(28, 40, title, 25, bold=True)
        self.line(28, 57, 732, 57, self.rule)

    def text(self, x, y, value, size=17, color=None, bold=False):
        self.parts.append(f'<text x="{x}" y="{y}" fill="{color or self.ink}" font-size="{size}" font-weight="{650 if bold else 400}">{escape(value)}</text>')

    def line(self, x, y, xx, yy, color=None, width=2):
        self.parts.append(f'<path d="M{x} {y} L{xx} {yy}" fill="none" stroke="{color or self.muted}" stroke-width="{width}" stroke-linecap="round"/>')

    def rect(self, x, y, width, height, color):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="2" fill="{color}"/>')

    def write(self, theme, name):
        directory = ROOT / theme
        directory.mkdir(exist_ok=True)
        (directory / (name + ".svg")).write_text("\n".join(self.parts + ["</g></svg>", ""]), encoding="utf-8")


def environment(theme):
    p = Plate("One choice visits a stripe", "Schematic of target, visited and heat channels and an action mask. Drawn cells illustrate the encoding only.", theme, 281)
    grid = ["11111", "00100", "00100", "00100"]
    for k, label in enumerate(["Target", "Visited", "Heat memory"]):
        x = 28 + k * 151
        p.text(x, 89, label, 16, bold=True)
        for r, row in enumerate(grid):
            for c, value in enumerate(row):
                color = p.rule
                if value == "1":
                    if k == 0: color = p.green
                    if k == 1 and c == 0: color = p.green
                    if k == 2 and c <= 1: color = [p.clay, p.blue][c]
                p.rect(x+c*19, 104+r*19, 16, 16, color)
    p.line(462, 84, 462, 199, p.rule)
    p.text(487, 100, "Legal choices", 19, bold=True)
    p.text(487, 131, "In mask • unvisited", 17)
    p.text(487, 161, "Choose one stripe", 17, p.green, True)
    p.text(487, 190, "Update its cells in order", 16)
    p.line(28, 215, 732, 215, p.rule)
    p.text(28, 246, "Schematic   /   Three image planes in the 64 × 64 environment", 16, p.muted)
    p.write(theme, "environment")


def reward(theme):
    p = Plate("Where the stripe reward went", "Absolute reward shares from 20 masked-random rollouts. Lower panel identifies later reward regimes.", theme, 320)
    x = 28
    for label, share, col in [("coverage + finish", 68.7, p.green), ("thermal", 25.1, p.clay), ("travel", 6.2, p.blue)]:
        width = 704 * share/100
        p.rect(round(x,2), 83, round(width-2,2), 30, col)
        x += width
    for i,(share,label,c) in enumerate([("68.7%", "coverage + finish", p.green), ("25.1%", "thermal terms", p.clay), ("6.2%", "travel", p.blue)]):
        x = [28,320,550][i]
        p.rect(x,140,12,12,c)
        p.text(x+20,153,share+"  "+label,17)
    p.text(28, 194, "Observed absolute contributions  •  seeds 100–119", 16, p.muted)
    p.line(28, 214, 732, 214, p.rule)
    p.text(28, 245, "Masked teacher proposal", 17, bold=True)
    p.text(365, 245, "Trained Stage 3 PPO v01", 17, bold=True)
    p.text(28, 276, "Step costs + baseline-relative terminal", 15)
    p.text(365, 276, "0 on legal prefixes • learned terminal score", 15)
    p.write(theme, "reward")


def bilevel(theme):
    p = Plate("Which orders earn a teacher evaluation?", "The LDED adapter exported 46 orders stratified by selection reason. A solver result is required before feedback.", theme, 312)
    p.text(28, 94, "Cheap inner loop", 20, p.green, True)
    p.text(28, 124, "Generate legal permutations", 16)
    p.text(28, 149, "Screen for quality and diversity", 16)
    p.line(298, 122, 366, 122, p.green)
    p.line(354, 114, 366, 122, p.green)
    p.text(387, 94, "Sparse outer loop", 20, p.green, True)
    p.text(387, 124, "Same-mask baseline + candidate", 16)
    p.text(387, 149, "Inputs → solve → ODB metric vector", 16)
    p.line(28, 174, 732, 174, p.rule)
    p.text(28, 207, "First adapter export  /  46 permutations", 18, bold=True)
    p.text(28, 239, "7 anchors   ·   10 high   ·   5 low   ·   8 ambiguous   ·   8 diverse   ·   8 perturbed", 16)
    p.text(28, 282, "Return measured labels to the next screening round.", 16, p.muted)
    p.write(theme, "bilevel")


def teacher(theme):
    p = Plate("From one permutation to a measured label", "Three-track schematic of track-to-event assignment. Downstream checks identify the solved configuration and final field.", theme, 326)
    p.text(28, 92, "Physical region", 16, bold=True)
    p.text(214, 92, "Heating events in time  →", 16, bold=True)
    for track in range(3):
        y=115+track*37
        p.text(28, y+15, f"Track {track}", 16)
        for event, fired in enumerate([2,0,1]):
            p.rect(214+event*111,y,97,21,p.clay if track==fired else p.rule)
    p.text(553, 143, "Example order", 16)
    p.text(553, 180, "(2, 0, 1)", 24, p.green, True)
    p.line(28, 231, 732, 231, p.rule)
    p.text(28, 263, "Check job completion → identify final cooling frame → extract raw fields", 18)
    p.text(28, 293, "Schematic. Retain the support, region, units and extractor with the label.", 15, p.muted)
    p.write(theme, "teacher")


def algorithms(theme):
    p = Plate("What each model was trained to produce", "Supervised order regression, teacher-forced next-track imitation and terminal-reward policy learning have different outputs and validation.", theme, 323)
    columns=[28,194,443]
    for x,s in zip(columns,["Method","Supervision or reward","Output"]):p.text(x,92,s,16,p.green,True)
    rows=[("Engineering rule","Prescribed spatial criterion","Next legal track"),
          ("Trees / GNN","Complete order + measured label","Scalar for screening"),
          ("Pointer MLP","Next recorded track given prefix","Masked next-track scores"),
          ("MaskablePPO","Surrogate at completed order","Policy-generated order")]
    for i,row in enumerate(rows):
        y=132+41*i
        for x,s in zip(columns,row):p.text(x,y,s,15)
        p.line(28,y+12,732,y+12,p.rule,1)
    p.text(28,303,"Only a matched solver job and field extraction give an FEA label.",16,p.muted)
    p.write(theme, "algorithms")


if __name__ == "__main__":
    for palette in PALETTES:
        for draw in [environment, reward, bilevel, teacher, algorithms]:
            draw(palette)
