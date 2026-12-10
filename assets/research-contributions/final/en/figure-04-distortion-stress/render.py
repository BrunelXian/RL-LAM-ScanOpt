"""Redraw this contribution from its local figure.json."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink import render


def comparison_key(p, c):
    p.text(52, 137, c["background"], 18, "muted")
    for i, x in enumerate((277, 585)):
        ink = ("navy", "sage")[i]
        p.line(x, 132, x + 30, 132, ink, 2.5, dash="6 3" if i == 0 else None)
        p.text(x + 41, 138, f'{c["names"][i]} {c["ids"][i]}', 18, ink)
    p.path("M508 132 Q534 130 558 132", "muted", 1.4, arrow=True)


def comparison_context(p, c):
    context = c["context"]
    baseline_u2, baseline_stress = c["measures"][0]
    improved_count = 0
    p.path("M52 481 Q412 483 845 481", "line", 1)
    p.text(52, 511, context["heading"], 17, "muted")
    for i, (case_id, u2, stress) in enumerate(context["variants"]):
        x = 231 + i * 58
        improved = u2 < baseline_u2 and stress < baseline_stress
        if improved:
            improved_count += 1
            p.dot(x, 498, 7, "green", "sage")
            p.path(f"M{x-3.6} 498 Q{x-2.1} 499.2 {x-0.9} 500.8 L{x+3.8} 495.3",
                   "sage", 1.5)
        else:
            p.dot(x, 498, 4.9, "paper", "line")
        p.text(x, 526, case_id.split("_")[1], 16, "sage" if improved else "muted", "middle")
    p.text(661, 511, f'{improved_count}/{len(context["variants"])}', 22, "sage")
    p.text(699, 511, context["outcome"], 16, "sage")


def draw(p,c):
    comparison_key(p, c)
    p.text(53,187,c["heads"][0],27,"ink")
    p.text(519,187,c["heads"][1],25,"ink")
    p.text(52,217,c["profileNote"],16,"muted")
    p.text(519,217,c["stress"],16,"muted")
    left,right,y0=55,440,267
    p.line(left,y0,right,y0,"line",1.15,dash="4 4")
    p.text(right,255,c["reference"],14,"muted","end")
    for i,profile in enumerate(c["profiles"]):
        xy=[(left+(right-left)*x/84,y0-0.083*u) for x,u in profile]
        color=["navy","sage"][i]
        p.path("M"+" L".join(f"{x:.3f} {y:.3f}" for x,y in xy),color,2.7,
               dash="6 3" if i==0 else None)
    # Physical location and stress direction are schematic; the bars use exact maxima.
    p.rect(573,247,203,27,"blue")
    p.path("M573 247 H776 V274 H573 Z","muted",1.4)
    p.line(574,274,775,274,"ochre",3.2)
    p.line(657,283,601,283,"ochre",1.9,arrow=True)
    p.line(696,283,751,283,"ochre",1.9,arrow=True)
    p.text(677,310,c["tension"],15,"muted","middle")
    max_stress=max(row[1] for row in c["measures"])
    for i,row in enumerate(c["measures"]):
        color,fill=[("navy","blue"),("sage","green")][i]
        y=342+i*39
        width=192*row[1]/max_stress
        p.rect(524,y-9,width,16,fill)
        p.line(524,y-1,524+width,y-1,color,2)
        p.line(524+width,y-8,524+width,y+6,color,1.7)
        p.text(738,y+5,c["names"][i],17,color)
    p.text(51,431,c["metric"],17,"muted")
    p.text(52,462,f'{c["measures"][0][0]:.2f} → {c["measures"][1][0]:.2f} {c["unit"][0]}',27)
    p.path("M475 178 Q470 292 474 448","line",1)
    p.text(523,433,c["stressChange"],17,"muted")
    p.text(523,463,f'{c["measures"][0][1]:.2f} → {c["measures"][1][1]:.2f} {c["unit"][1]}',27)
    comparison_context(p, c)


if __name__ == "__main__":
    render(__file__, draw)
