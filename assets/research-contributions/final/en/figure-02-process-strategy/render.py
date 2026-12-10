"""Compare measured group minima and plot the actual N32 visiting orders."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink import render


def current_track_marker(p, center, tip):
    """Point exactly to the native track visited at the displayed step."""
    p.path(f"M{center-3.2} {tip-5.3} Q{center} {tip-5.6} {center+3.2} {tip-5.3} "
           f"L{center} {tip} Z", "ochre", 0.9, "gold")


def track_snapshot(p, x, y, width, height, order, step):
    """Top view: one fixed slot per native track, shaded after its first visit."""
    pitch = width / len(order)
    visited = set(order[:step])
    p.rect(x, y, width, height, "paper")
    for track in range(len(order)):
        left = x + track * pitch
        middle = left + pitch / 2
        if track in visited:
            p.rect(left, y, pitch, height, "blue")
            p.line(middle, y+1.5, middle, y+height-1.5, "navy", 1.65)
        else:
            p.line(middle, y+2, middle, y+height-2, "line", 0.5)
    p.path(f"M{x} {y} h{width} v{height} h{-width} Z", "line", 0.9)
    current_track_marker(p, x + (order[step-1]+0.5)*pitch, y-0.5)


def candidate_views(p, c):
    order = c["candidate"]["order"]
    focus = c["highlight"]
    start = order.index(focus[0])
    assert order[start:start+len(focus)] == focus

    # Spatial view after completing the first parity group.
    x, y, width, height = 602, 190, 236, 24
    pitch = width / len(order)
    first_group = set(order[:len(order)//2])
    for track in range(len(order)):
        left = x + track*pitch
        mid = left + pitch/2
        if track in first_group:
            p.rect(left, y, pitch, height, "green")
            p.line(mid, y+1, mid, y+height-1, "sage", 2.1)
        else:
            p.line(mid, y+2, mid, y+height-2, "line", 0.7)
    p.path(f"M{x} {y} h{width} v{height} h{-width} Z", "line", 1)
    p.text(470, 203, c["globalView"], 17, "sage")
    p.text(470, 226, c["groupOrder"], 14.5, "muted")

    # The bracket locates the actual five-step excerpt on the same plate.
    left = x + min(focus)*pitch
    right = x + (max(focus)+1)*pitch
    p.path(f"M{left:.2f} 216 v4 Q{(left+right)/2:.2f} 222 {right:.2f} 220 v-4",
           "ochre", 1.3)
    p.path(f"M{(left+right)/2:.2f} 221 Q810 228 795 236", "ochre", 1.1)

    # Temporal view: horizontal position is visit step, vertical position is track ID.
    lo, hi = min(focus), max(focus)
    points = [(606+i*222/(len(focus)-1), 273-(track-lo)*32/(hi-lo))
              for i,track in enumerate(focus)]
    path = "M" + " L".join(f"{a:.2f} {b:.2f}" for a,b in points)
    p.path(path, "ochre", 2.1)
    for (a, b), track in zip(points, focus, strict=True):
        p.dot(a, b, 3, "gold", "ochre")
        p.text(a, b+23, track, 16, "ochre", "middle")
    p.text(470, 264, c["localView"], 17, "ochre")
    p.text(470, 287, c["candidate"]["label"], 14.5, "muted")


def draw(p, c):
    p.text(51, 148, c["headings"][0], 22, "navy")
    p.rect(87, 162, 13, 12, "blue")
    for x in (89, 93, 97):
        p.line(x, 163, x, 173, "navy", 1.65)
    p.text(106, 173, c["visitedKey"], 14.5, "muted")
    current_track_marker(p, 239, 170)
    p.text(250, 173, c["currentKey"], 14.5, "muted")
    p.text(470, 148, c["headings"][1], 19.5, "sage")
    p.path("M450 151 Q449 230 451 315", "line", 1.05)
    for row,step in enumerate(c["snapshotSteps"]):
        y = 193 + 33*row
        p.text(78, y+14, f'{c["stepUnit"]} {step}', 14, "muted", "end")
        for col,rule in enumerate(c["rules"]):
            x = 86+116*col
            track_snapshot(p, x, y, 106, 18, rule["order"], step)
    for col,rule in enumerate(c["rules"]):
        p.text(139+116*col, 301, rule["label"], 17, "navy", "middle")

    candidate = c["candidate"]
    candidate_views(p, c)

    p.path("M50 323 Q450 326 849 323", "line", 1.2)
    p.text(52, 364, c["metric"], 23)
    p.text(843, 363, c["direction"], 17, "muted", "end")
    # Both measured minima describe complete sequences, not the displayed excerpt.
    origin, width = 237, 456
    p.line(origin, 390, origin, 495, "line", 1)
    p.text(origin, 519, "0", 15, "muted", "middle")
    winners = (c["rules"][-1]["label"], candidate["id"])
    for i,(value,label,winner,ink,fill) in enumerate(zip(
            c["values"], c["best"], winners, ("navy","sage"), ("blue","green"))):
        y = 413+70*i
        end = origin+width*value/c["chartMax"]
        p.text(55, y, label, 17.5, ink)
        p.text(55, y+21, winner, 15.5, "muted")
        p.rect(origin, y-9, end-origin, 18, fill)
        p.line(origin, y, end, y, ink, 1.8)
        p.dot(end, y, 5, fill, ink)
        p.text(end+15, y+9, f'{value:.2f} {c["unit"]}', 31, ink)


if __name__ == "__main__":
    render(__file__, draw)
