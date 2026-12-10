"""Redraw this contribution from its local figure.json."""
import base64
from io import BytesIO
from pathlib import Path
import sys

from fontTools import subset
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from matplotlib import get_data_path
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink import element, render


def draw_equation(p, equation, center, baseline, size=43):
    """Use MathText's actual glyph positions and preserve editable SVG lettering."""
    font = FontProperties(size=size, math_fontfamily="stix")
    layout = MathTextParser("path").parse(f'${equation["tex"]}$', dpi=72, prop=font)
    left = center - layout.width / 2
    group = element(p.svg, "g", id="reconstruction-equation", role="img",
                    aria_label=equation["description"], fill=p.p["ink"])
    element(group, "title").text = equation["description"]

    # A standalone combining accent would gain a dotted circle in some browsers.
    # Draw only the accent as its original STIX outline at the typesetter's position.
    fonts = {}
    for face, glyph_size, code, offset_x, offset_y in layout.glyphs:
        x, y = left + offset_x, baseline - offset_y
        if code == 0x0302:
            with TTFont(face.fname) as accent:
                glyphs = accent.getGlyphSet()
                pen = SVGPathPen(glyphs)
                glyphs[accent.getBestCmap()[code]].draw(pen)
                scale = glyph_size / accent["head"].unitsPerEm
                element(group, "path", d=pen.getCommands(),
                        transform=f"translate({x:.4f} {y:.4f}) scale({scale} {-scale})")
            continue

        family = "InkMath" + face.style_name.replace(" ", "")
        fonts.setdefault((face.fname, family), set()).add(code)
        element(group, "text", x=f"{x:.4f}", y=f"{y:.4f}", font_size=glyph_size,
                font_family=family).text = chr(code)

    # Embed just the typeset glyphs so both SVG editors and the PNG use the same math.
    style = p.svg.find("defs/style")
    for (path, family), codes in fonts.items():
        with TTFont(path, recalcTimestamp=False) as font_file:
            subsetter = subset.Subsetter()
            subsetter.populate(unicodes=codes)
            subsetter.subset(font_file)
            for name in font_file["name"].names:
                if name.nameID in (1, 3, 4, 6, 16):
                    name.string = family.encode(name.getEncoding())
            binary = BytesIO()
            font_file.flavor = "woff"
            font_file.save(binary)
            data = base64.b64encode(binary.getvalue()).decode("ascii")
            style.text += f"\n@font-face{{font-family:{family};src:url(data:font/woff;base64,{data}) format('woff')}}"
    license_path = Path(get_data_path()) / "fonts/ttf/LICENSE_STIX"
    p.svg.find("metadata").text += "\n" + license_path.read_text(encoding="utf-8")


def scan_history(p, c):
    left,right,base=327,829,291
    p.text(60,145,c["history"],20)
    p.text(577,143,c["bowNote"],18,"muted","middle")
    for j,(seq,bow) in enumerate(zip(c["orders"],c["bow"])):
        y=187+84*j
        color,fill=[("navy","blue"),("sage","green")][j]
        p.text(60,y,c["heads"][j],21,color)
        tokens=[str(seq[0]),str(seq[1]),"…",str(seq[-2]),str(seq[-1])]
        p.text(60,y+30," → ".join(tokens),18,color)
        apex=102*bow/c["bow"][0]
        curve=f"M{left} {base} Q{(left+right)/2} {base-2*apex} {right} {base}"
        p.path(curve+" Z",color,1,fill)
        p.path(curve,color,2.4)
    p.line(left,base,right,base,"muted",1.1,dash="4 4")
    p.text(574,179,f'+{c["bow"][0]:.2f} {c["unit"]}',26,"navy","middle")
    p.text(576,260,f'+{c["bow"][1]:.2f} {c["unit"]}',25,"sage","middle")
    p.line(577,265,577,280,"sage",1.3,arrow=True)
    p.text(577,319,c["mirrorNote"],16,"muted","middle")

    # Both histories feed the same terminal-field extraction procedure.
    p.path("M255 211 Q272 210 272 223 L272 295 M255 296 Q264 297 272 295",
           "plum",1.2)
    p.path("M272 295 Q273 314 257 314 L169 314 Q153 314 153 330 L153 346",
           "plum",1.4,arrow=True)
    p.text(170,338,c["fieldReadout"],15,"plum")


def terminal_field(p, c):
    p.text(55,373,c["plastic"],22,"plum")
    # Section and kernel diagrams show factors in the signed projection, not a fabricated field.
    x0,x1=61,274
    p.rect(x0,390,x1-x0,46,"violet")
    p.path(f"M{x0} 390 H{x1} V436 H{x0} Z","plum",1.3)
    p.line(x0,413,x1,413,"plum",1,dash="4 3")
    p.dot(163,398,3,"plum")
    p.dot(163,428,3,"plum")
    p.line(177,413,177,398,"plum",1.3,arrow=True)
    p.line(177,413,177,428,"plum",1.3,arrow=True)
    p.text(196,408,c["arm"],15,"plum")
    pts=[]
    for n in range(61):
        xi=n/60
        pts.append(f"{x0+(x1-x0)*xi:.2f} {470-55*(xi-2*xi**3+xi**4):.3f}")
    p.line(x0,470,x1,470,"line",1)
    p.path("M"+" L".join(pts),"plum",1.6)
    p.text(167,493,c["kernel"],15,"plum","middle")
    p.text(167,521,c["pairing"],16,"muted","middle")
    p.path("M286 423 Q316 419 350 423","plum",1.9,arrow=True)
    p.text(316,389,c["weighting"],15,"plum","middle")
    p.text(316,410,c["integral"],15,"plum","middle")
    p.text(316,451,c["projection"],20,"plum","middle")


def reconstruction(p, c):
    p.path("M356 344 Q605 342 849 344 L849 528 Q605 530 356 528 Z",
           "sage",1.5,"green")
    equation = c["equation"]
    p.text(602,370,equation["heading"],19,"sage","middle")
    draw_equation(p, equation, center=602, baseline=417)
    p.text(602,448,equation["key"],15.5,"ink","middle")
    p.path("M356 462 Q603 464 849 462 L849 528 Q605 530 356 528 Z",
           "sage",1.0,"paper")
    v = c["validation"]
    p.text(370,484,v["scope"].format(**v),15,"muted")
    p.text(370,513,f'{v["concordant"]}/{v["perturbations"]}',22,"sage")
    p.text(435,512,v["direction"],16,"sage")
    p.path("M635 491 Q634 503 635 517","line",1.0)
    p.text(740,513,f'MAE = {c["mae"]:.2f} {c["unit"]}',21,"sage","middle")


def interaction_note(p, c):
    interaction = c["interaction"]
    p.text(259,576,interaction["quantity"],15,"muted")
    start_x, max_width = 585, 158
    for y, label, magnitude in (
        (560, interaction["peakLabel"], interaction["peakMagnitude"]),
        (582, interaction["finalLabel"], interaction["finalMagnitude"]),
    ):
        p.text(573,y+5,label,15,"muted","end")
        end_x = start_x + max_width*magnitude/interaction["peakMagnitude"]
        p.line(start_x,y,end_x,y,"plum",2.0)
        p.line(end_x,y-3,end_x,y+3,"plum",1.3)
        p.text(end_x+10,y+5,f'{magnitude:.2f} {c["unit"]}',15,"plum")


def draw(p, c):
    scan_history(p, c)
    terminal_field(p, c)
    reconstruction(p, c)
    interaction_note(p, c)


if __name__ == "__main__":
    render(__file__, draw)
