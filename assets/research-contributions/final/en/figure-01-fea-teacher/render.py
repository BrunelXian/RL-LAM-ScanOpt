"""Render the cheap proposal/ranking loop and the high-fidelity teacher."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink import render


def sequence(p, x, y, order, ink, fill):
    """One schematic complete permutation."""
    width = 110
    p.path(f"M{x+5} {y-13} Q{x+55} {y-15} {x+width-4} {y-13} "
           f"Q{x+width+1} {y-13} {x+width} {y-7} L{x+width} {y+8} "
           f"Q{x+width} {y+14} {x+width-5} {y+14} Q{x+58} {y+15} {x+4} {y+13} "
           f"Q{x} {y+13} {x} {y+8} L{x} {y-7} Q{x} {y-13} {x+5} {y-13} Z",
           ink, 1.25, fill)
    for i, track in enumerate(order):
        p.text(x+16+26*i, y+6, track, 18, ink, "middle")


def surrogate(p):
    """An abstract learned evaluator, without prescribing an implementation."""
    p.path("M299 251 Q356 247 431 251 Q447 252 448 269 "
           "Q451 318 448 373 Q448 390 431 391 Q357 395 299 391 "
           "Q281 390 280 374 Q278 323 280 270 Q281 253 299 251 Z",
           "ochre", 1.65, "paper")
    inputs = [(305, 282), (305, 322), (305, 362)]
    hidden = [(362, 270), (362, 322), (362, 374)]
    output = (423, 322)
    # A small set of edges leaves the layers legible at README width.
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2)):
        x, y = inputs[i]
        u, v = hidden[j]
        p.path(f"M{x} {y} Q{(x+u)/2} {(y+v)/2+3} {u} {v}", "ochre", 1.3)
    for x, y in hidden:
        p.path(f"M{x} {y} Q391 {(y+output[1])/2+3} {output[0]} {output[1]}",
               "ochre", 1.6)
    p.line(output[0], output[1], 449, output[1], "ochre", 1.6)
    for x, y in inputs:
        p.dot(x, y, 6, "paper", "ochre")
    for x, y in hidden:
        p.dot(x, y, 8, "gold", "ochre")
    p.dot(*output, 7, "gold", "ochre")


def section_grid(p, x, y, cols, rows, pitch, weight):
    for i in range(cols+1):
        p.line(x+i*pitch, y, x+i*pitch, y+rows*pitch, "navy", weight)
    for j in range(rows+1):
        p.line(x, y+j*pitch, x+cols*pitch, y+j*pitch, "navy", weight)


def heated_mesh(p, mesh):
    # Only the front section is meshed. The oblique face locates the physical tracks.
    cols, rows = mesh["elements"]
    first, heated_cols, heated_rows = mesh["heatPatch"]
    x, y, pitch = 646, 295, 3
    width, height = cols*pitch, rows*pitch
    dx, dy = 32, -27
    p.path(f"M{x} {y} l{dx} {dy} h{width} l{-dx} {-dy} Z", "navy", 1.35, "paper")
    p.path(f"M{x+width} {y} l{dx} {dy} v{height} l{-dx} {-dy} Z",
           "navy", 1.25, "blue")
    for i in range(mesh["tracks"] + 1):
        boundary = x+(mesh["marginColumns"]+i*heated_cols)*pitch
        p.line(boundary, y, boundary+dx, y+dy, "line", 0.85)

    # The gold patch denotes the prescribed BF set, not the temperature field.
    hot_x, hot_w = x+first*pitch, heated_cols*pitch
    p.path(f"M{hot_x} {y} l{dx} {dy} h{hot_w} l{-dx} {-dy} Z",
           "ochre", 1.15, "gold")
    p.text(862, 248, mesh["sourceLabel"], 14.5, "ochre", "end")
    p.path(f"M742 253 Q735 254 732 262 L{hot_x+hot_w/2+dx/2} {y+dy/2-1}",
           "ochre", 1.15)

    p.rect(x, y, width, height, "blue")
    p.rect(hot_x, y, hot_w, heated_rows*pitch, "gold")
    section_grid(p, x, y, cols, rows, pitch, 0.44)
    p.path(f"M{x} {y} h{width} v{height} h{-width} Z", "navy", 1.35)
    p.path(f"M{hot_x} {y} h{hot_w} v{heated_rows*pitch} h{-hot_w} Z", "ochre", 1.5)

    # Magnify the same elements with a single column/row of surrounding material.
    zoom_x, zoom_y, cell = 665, 326, 8
    zoom_cols, zoom_rows = heated_cols+2, heated_rows+1
    p.path(f"M{hot_x} {y+heated_rows*pitch} L{hot_x-4} 315 Q698 320 688 325",
           "ochre", 1.05)
    p.rect(zoom_x, zoom_y, zoom_cols*cell, zoom_rows*cell, "blue")
    p.rect(zoom_x+cell, zoom_y, heated_cols*cell, heated_rows*cell, "gold")
    section_grid(p, zoom_x, zoom_y, zoom_cols, zoom_rows, cell, 0.88)
    for i, j in ((1, 0), (2, 0), (2, 1), (1, 1)):
        p.dot(zoom_x+i*cell, zoom_y+j*cell, 1.1, "navy")
    p.text(720, 344, mesh["sectionLabel"], 15, "navy")


def draw(p, c):
    for x, line_start, end, label in zip((48, 605), (200, 779), (548, 850), c["bands"]):
        p.text(x, 147, label, 16, "muted")
        p.path(f"M{line_start} 141 Q{(line_start+end)/2} 145 {end} 141", "line", 1.1)
    for x, label, method, ink in zip((50, 282, 605), c["heads"], c["methods"],
                                     ("navy", "ochre", "sage")):
        p.text(x, 192, label, 23, ink)
        p.text(x+1, 221, method, 16, "muted")

    for i, (order, name) in enumerate(zip(c["orders"], c["candidateLabels"], strict=True)):
        y = 262 + 39*i
        p.path(f"M187 {y} C215 {y} 230 322 250 322", "navy", 1.35)
        sequence(p, 76, y, order, "navy", "blue")
        p.text(62, y+5, name, 16, "navy", "middle")
    p.path("M249 322 Q261 321 276 322", "navy", 1.8, arrow=True)
    surrogate(p)
    p.path("M449 322 Q461 320 478 322", "ochre", 1.6, arrow=True)

    # Candidate IDs preserve the link to the proposals without repeating the arrays.
    p.text(508, 251, c["rankLabel"], 15.5, "muted", "middle")
    p.path("M488 261 Q506 259 524 261 L524 372 Q506 374 488 372 Z",
           "line", 1.05, "paper")
    for rank, candidate in enumerate(c["ranking"]):
        y = 276 + 27*rank
        selected = rank < c["keep"]
        if selected:
            p.rect(491, y-10, 30, 20, "gold", 3)
            p.path(f"M525 {y} C541 {y} 550 291 562 291", "ochre", 1.5)
        p.text(506, y+6, c["candidateLabels"][candidate], 17,
               "ochre" if selected else "muted", "middle")
    p.path("M562 291 Q593 291 631 296", "ochre", 2.0, arrow=True)
    p.text(583, 263, c["selected"], 16, "ochre", "middle")
    heated_mesh(p, c["mesh"])
    p.text(729, 373, c["heat"], 16.5, "sage", "middle")
    p.text(729, 394, c["outputs"], 16, "ink", "middle")

    # The two return paths land on different recipients and carry different signals.
    p.path("M741 422 C735 461 672 462 587 462 C485 462 400 466 397 394",
           "sage", 2.2, arrow=True)
    p.path("M361 394 C356 455 313 461 245 462 C180 463 133 456 130 407",
           "navy", 2.1, arrow=True)
    p.text(613, 495, c["training"], 18, "sage", "middle")
    p.text(225, 495, c["reward"], 18, "navy", "middle")


if __name__ == "__main__":
    render(__file__, draw)
