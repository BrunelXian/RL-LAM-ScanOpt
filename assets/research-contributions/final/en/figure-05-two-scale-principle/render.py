"""Show the same illustrative visits in the plate plane and in event time."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink import render


def plate(p, c):
    left, top, width, height = 50, 233, 383, 113
    region_width = width / len(c["regions"])
    pitch = region_width / c["tracksPerRegion"]
    positions = {}
    for region_id, region in enumerate(c["regions"]):
        start = left + region_width * region_id
        p.rect(start, top, region_width, height, region["fill"])
        for track in range(c["tracksPerRegion"]):
            x = start + (track + 0.5) * pitch
            positions[region_id, track] = x
            visited = [region_id, track] in c["visits"]
            p.line(x, top + 9, x, top + height - 10,
                   region["ink"] if visited else "line", 2.2 if visited else 1)
        p.text(start + region_width / 2, 376, c["zoneLabel"].format(**region),
               21, region["ink"], "middle")
    p.path(f"M{left} {top} h{width} v{height} h{-width} Z", "ink", 1.4)

    for step, (region, track) in enumerate(c["visits"], start=1):
        x = positions[region, track]
        color = c["regions"][region]["ink"]
        p.dot(x, 290, 10, "paper", color)
        p.text(x, 295, step, 15, color, "middle")
        if region == c["localRegion"]:
            p.rect(x-9, 319, 18, 19, c["regions"][region]["fill"])
            p.text(x, 333, c["localTracks"][str(track)], 16, color, "middle")

    first, second = (positions[tuple(visit)] for visit in c["visits"][:2])
    p.path(f"M{first} 225 C{first+36} 181 {second-50} 181 {second} 225",
           "navy", 2, arrow=True)
    p.text((first+second)/2, 183, c["jump"], 16, "navy", "middle")

    # Region order is read from exactly the same events as the two drawings.
    p.text(50, 426, c["sequenceLabel"], 17, "muted")
    for i, (region_id, _) in enumerate(c["visits"]):
        x = 146 + i * 55
        region = c["regions"][region_id]
        p.dot(x, 419, 14, region["fill"], region["ink"])
        p.text(x, 425, region["name"], 18, region["ink"], "middle")
        if i < len(c["visits"]) - 1:
            p.path(f"M{x+18} 419 q8 -1.4 17 0", "muted", 1.1, arrow=True)


def timing(p, c):
    # Enlarged from the three selected tracks only, not from the full specimen.
    p.path("M307 237 H382 V342 H307 Z", "sage", 0.9, dash="3 4")
    p.path("M382 237 Q432 223 478 216", "sage", 1.2, dash="4 5")
    p.path("M382 342 Q430 360 478 378", "sage", 1.2, dash="4 5")
    p.path("M492 194 Q664 190 843 195 Q855 308 844 440 "
           "Q668 445 490 440 Q476 320 492 194 Z", "sage", 1.45, "green")

    local_rows = {int(track): 281 + i*30 for i, track in enumerate(c["localTracks"])}
    away_y = 231
    p.text(548, away_y-4, c["away"], 15, "muted", "end")
    p.path("M510 254 Q666 252.5 830 254", "line", 1, dash="3 5")
    for track, y in local_rows.items():
        p.text(548, y+5, c["neighbor"] + " " + c["localTracks"][str(track)], 15.5, "sage", "end")

    time_x = [568 + i*50 for i in range(len(c["visits"]))]
    for y in [away_y, *local_rows.values()]:
        p.line(time_x[0]-4, y, time_x[-1]+4, y, "line", 0.85)

    events = []
    for x, (region, track) in zip(time_x, c["visits"]):
        y = local_rows[track] if region == c["localRegion"] else away_y
        events.append((x, y))
    # Connecting consecutive visits puts the two local time intervals on one scale.
    for (x1, y1), (x2, y2) in zip(events, events[1:]):
        p.line(x1, y1, x2, y2, "muted", 1.35)
    for i, ((x, y), (region_id, _)) in enumerate(zip(events, c["visits"]), start=1):
        region = c["regions"][region_id]
        p.dot(x, y, 4.8, region["fill"], region["ink"])
        p.text(x, 375, i, 16, "muted", "middle")
    p.text(548, 375, c["stepLabel"], 15.5, "muted", "end")
    p.path("M566 355 Q691 355.8 827 355", "muted", 1, arrow=True)

    # The brackets refer to event indices; both have a local track at each end.
    x2, x3, x4, x5 = time_x[1:5]
    p.path(f"M{x2} 385 v5 Q{x2+22} 393 {x3} 390 v-5", "sage", 1.5)
    p.text((x2+x3)/2, 414, c["localGroup"], 16, "sage", "middle")
    p.path(f"M{x3+5} 385 v5 Q{x4} 393 {x5} 390 v-5", "plum", 1.5)
    p.text((x3+x5)/2+3, 414, c["gap"], 16, "plum", "middle")


def draw(p, c):
    p.text(50, 158, c["global"], 24, "navy")
    p.text(486, 158, c["local"], 24, "sage")
    plate(p, c)
    timing(p, c)
    p.path("M50 481 Q49 492 50 505", "ochre", 2.1)
    p.text(62, 499, c["example"], 18, "ochre")
    p.text(163, 489, c["principle"], 18, "ink")


if __name__ == "__main__":
    render(__file__, draw)
