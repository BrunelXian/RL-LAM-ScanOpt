"""AgentHub's evidence-driven research loop with one documented change of question."""
from copy import copy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink import element, render


def researcher(p, c):
    # The human sets the remit of the whole loop. The person-and-tablet outline
    # comes from the Researcher mark in the supplied VeriCAE architecture figure.
    p.path("M56 116 Q252 113 504 116 Q518 116 519 128 L519 165 "
           "Q519 178 506 178 Q258 180 57 178 Q45 178 45 166 L45 128 "
           "Q45 117 56 116 Z", "muted", 1.45, "paper")
    person = element(p.svg, "g", id="researcher-at-desk", aria_hidden="true",
                     transform="translate(54 123) scale(0.99)", stroke=p.p["ink"],
                     stroke_width=2, stroke_linecap="round", stroke_linejoin="round")
    element(person, "circle", cx=23, cy=13, r=8, fill=p.p["gold"])
    element(person, "path", d="M8 43 Q8 25 22 25 Q36 24 39 39 M3 46 Q23 45 48 46",
            fill="none")
    element(person, "path", d="M22 34 L32 39 L44 31 M32 37 L39 22 L54 21 L47 36 Z",
            fill=p.p["paper"])
    p.text(119, 142, c["researcher"], 21)
    p.text(119, 165, c["objective"], 16, "navy")
    p.path("M311 127 Q310 145 311 167", "line", 1)
    p.text(323, 141, c["scope"], 15.5, "muted")
    p.text(323, 165, c["authority"], 15.5, "muted")


def hypothesis(p):
    # The research note sits beside its label, leaving room for the human remit.
    p.path("M191 197 Q207 195 225 197 L225 223 Q209 222 192 225 Z",
           "navy",1.2,"blue")
    p.path("M197 192 Q214 190 230 192 L232 218 Q214 217 198 220 Z",
           "navy",1.6,"paper")
    p.path("M202 199 Q207 200 212 199 M202 205 Q206 206 211 205 M202 212 Q206 213 211 212",
           "line",1.3)
    p.text(222,214,"?",20,"navy","middle")


def controlled_swap(p):
    # Two transposed visits above an otherwise identical specimen mesh.
    x,y,w,h = 85,341,72,25
    p.rect(x,y,w,h,"blue")
    for i in range(7):
        p.line(x+i*w/6,y,x+i*w/6,y+h,"navy",1)
    for j in range(3):
        p.line(x,y+j*h/2,x+w,y+j*h/2,"navy",1)
    p.path("M99 334 Q117 305 143 332", "navy",1.5,arrow=True)
    p.path("M142 334 Q124 345 106 334", "navy",1.4,arrow=True)


def inspect_field(p):
    x,y,w,h = 382,321,57,38
    p.rect(x,y,w,h,"violet")
    for i in range(6):
        p.line(x+i*w/5,y,x+i*w/5,y+h,"plum",0.9)
    for j in range(4):
        p.line(x,y+j*h/3,x+w,y+j*h/3,"plum",0.9)
    # An open lens preserves the underlying sampling position.
    p.path("M430 316 C451 315 452 344 433 347 C412 351 406 320 430 316 Z","plum",2)
    p.path("M442 344 Q451 354 459 362", "plum",3)


def section_icon(p, name, x, y, ink):
    """Create an editable icon group centred on the adjacent heading."""
    return element(p.svg, "g", id=name, transform=f"translate({x} {y})",
                   aria_hidden="true", fill="none", stroke=p.p[ink], stroke_width=1.45,
                   stroke_linecap="round", stroke_linejoin="round")


def evidence_icons(p, x):
    warning = section_icon(p, "counterexample-mark", x, 182, "ochre")
    element(warning, "path", fill=p.p["gold"],
            d="M-9 6 Q-6 0 -1.4 -8.1 Q0 -10.2 1.5 -7.9 L9 5.6 "
              "Q10.2 7.9 7.5 8.1 Q0 8.6 -7.8 8 Q-10 8 -9 6 Z")
    element(warning, "path", d="M0 -3.2 Q0.3 -0.6 0.1 1.6")
    element(warning, "circle", cx=0.1, cy=4.5, r=1.0, fill=p.p["ochre"], stroke="none")

    turn = section_icon(p, "revised-question-mark", x, 304, "ochre")
    element(turn, "path", d="M-3 0 Q2 0.3 8.7 0.7", stroke=p.p["line"],
            stroke_dasharray="2 2.5")
    element(turn, "path", d="M-9 7 C-8.2 3 -6 0.8 -3.1 0 "
                            "C1.5 -1.4 3 -6.1 7.6 -7.5 M3.1 -8.2 L8 -7.6 L7 -3.1")

    bulb = section_icon(p, "scientific-finding-mark", x, 420, "sage")
    element(bulb, "path", fill=p.p["paper"],
            d="M-3.1 4.1 C-3.4 1.5 -6.4 0.5 -6.5 -3.4 C-6.9 -11.8 6.4 -12.1 6.6 -3.8 "
              "C6.8 0.1 3.7 1.6 3.2 4.1 Q0.2 4.5 -3.1 4.1 Z")
    element(bulb, "path", d="M-2 -2.7 L0 0 L2.2 -2.7 M0 0 L0.1 4.1 "
                            "M-3 6.7 Q0 7.1 3 6.7 M-1.6 9 Q0 9.5 1.6 9 "
                            "M-10.3 -6.5 L-9 -5.7 M8.9 -6.9 L10.3 -7.8", stroke_width=1.2)


def research_loop(p,c):
    # Counterclockwise hypothesis -> experiment -> evidence; the evidence has two exits.
    p.path("M182 213 C147 223 122 258 121 301", "navy",2.1,arrow=True)
    # With level endpoints, a quadratic reaches half its control-point depth.
    control_y = 431 + 2 * c["caeToOdbSag"]
    p.path(f"M150 431 Q272 {control_y} 394 431", "navy", 2.1, arrow=True)
    p.path("M417 301 C417 259 398 229 376 217", "ochre",2.4,arrow=True)
    p.text(469,220,c["revise"],16.5,"ochre","middle")

    hypothesis(p)
    controlled_swap(p)
    inspect_field(p)
    for x, y, name_y, role, ink in ((304,218,241,"hypothesis","navy"),
                                    (121,388,426,"experiment","navy"),
                                    (417,388,426,"evidence","plum")):
        label, name = c[role]
        p.text(x,y,label,16.5,ink,"middle")
        p.text(x,name_y,name,16,"muted","middle")
    p.text(269,304,c["hub"],29,"ink","middle")
    p.text(269,332,c["coordinate"],17,"muted","middle")


def draw(page, c):
    p = copy(page)
    p.svg = element(page.svg, "g", id="research-body",
                    transform=f"translate(0 {c['bodyOffsetY']})")
    offset = c["loopOffsetY"]
    researcher(p, c)
    p.path(f"M262 181 Q262 {190+offset/2} 266 {198+offset}",
           "muted", 1.5, arrow=True)

    loop = copy(p)
    loop.svg = element(p.svg, "g", id="agenthub-loop", transform=f"translate(0 {offset})")
    research_loop(loop, c)
    p.path(f"M469 {343+offset} C494 {343+offset} 511 343 535 343",
           "plum", 1.8, arrow=True)

    # A single observation, revised question and finding form a short evidence margin.
    p.path("M552 160 Q692 156 849 160 L848 505 Q699 503 552 506 Z",
           "line",1.2,"paper")
    p.path("M552 400 Q704 397 848 401 L848 505 Q699 503 552 506 Z",
           "sage",1.3,"green")
    x = 568
    heading_x = x + 29
    evidence_icons(p, x+10)
    p.text(heading_x,189,c["exampleTitle"],17,"ochre",face="latin")
    p.text(x,211,c["firstRun"],15.5,"muted")
    for i, line in enumerate(c["observations"]):
        p.text(x,232+20*i,line,16)
    p.path("M568 284 Q687 286 830 283","line",1)
    p.text(heading_x,310,c["questionTag"],17,"ochre",face="latin")
    p.text(x,338,c["nextQuestion"],18.5,face="latin")
    p.text(x,384,c["secondRun"]+" · "+c["test"],15,"muted")
    p.text(heading_x,427,c["findingTag"],17,"sage",face="latin")
    p.text(x,460,c["finding"][0],21,"sage")
    p.text(x,485,c["finding"][1],21,"sage")


if __name__ == "__main__":
    render(__file__, draw)
