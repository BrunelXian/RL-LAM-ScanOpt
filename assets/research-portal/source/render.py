"""Build the research portal SVGs, light and dark, from the adjacent frozen data slice."""
import json
from pathlib import Path
from sketches import Sheet, qa_support

HERE=Path(__file__).resolve().parent
CONFIG=json.loads((HERE/"figure.json").read_text(encoding="utf-8"))
DATA=json.loads((HERE/"chart-data.json").read_text(encoding="utf-8"))

def research_evolution(s):
    s.text(108,119,"Scientific question",19,"positive",bold=True)
    s.text(465,119,"Research method",19,"negative",bold=True)
    stages=[
        ("01","Can a cheap proxy rank paths?","Thermal-memory proxy and early RL"),
        ("02","Which full N32 orders reduce U2?","Engineering controls and FEA teacher"),
        ("03","Can search transfer across N?","Surrogate search and learned policies"),
        ("04","Will the deposition model solve?","Activation trials and failure diagnosis"),
        ("05","Which field carries the bow signal?","Frozen hypotheses and counterexamples"),
    ]
    s.path("M59,147 C57,196 63,261 59,328 C59,351 58,372 59,389","rule",2.4)
    for i,(n,question,method) in enumerate(stages):
        y=159+52*i
        s.circle(59,y-5,16,"pale","rule"); s.text(59,y+1,n,16,anchor="middle",bold=True)
        s.text(108,y,question,17);s.text(465,y,method,16)
        if i<4:s.path(f"M109,{y+17} Q405,{y+15} 764,{y+17}","rule",0.7)
    s.text(108,411,"Experimental validation is currently in progress.",16,"secondary")

def order_and_teacher(s):
    s.text(31,112,"Order",17,bold=True)
    s.text(157,112,"Visit time →",16,"secondary")
    s.text(486,112,"Tracks visited by event 3",16,"secondary")
    for i,(label,order) in enumerate([("Raster",[0,1,2,3,4,5]),("Interlaced",[0,2,4,1,3,5])]):
        y=149+i*55;s.text(31,y+4,label,17)
        for j,n in enumerate(order):
            x=170+j*45
            s.circle(x,y-2,15,"pale","rule");s.text(x,y+4,n,16,anchor="middle")
        for n in range(6):
            x=500+n*36
            visited=n in order[:3]
            s.rect(x,y-15,33,24,"positive" if visited else "paper","positive" if visited else "rule")
            s.text(x+16,y+3,n,15,"paper" if visited else "secondary",anchor="middle")
    s.path("M30,241 Q400,237 767,241","rule",1)
    s.text(32,277,"Candidate order",18,bold=True);s.text(289,277,"Surrogate shortlist",18,bold=True);s.text(574,277,"FEA teacher",18,bold=True)
    s.path("M181,270 Q223,261 265,270 m-7,-5 l7,5 -8,2","positive",2)
    s.path("M464,270 Q510,263 552,270 m-7,-5 l7,5 -8,2","positive",2)
    s.path("M649,286 C650,342 436,349 379,299 m-1,9 l1,-9 8,3","positive",1.8)
    s.text(263,370,"Terminal field labels update the surrogate.",16,"secondary")
    s.text(32,404,"A track meets a different thermal and plastic state when it is reached later.",16)

def rows_chart(s, records, x0, width, maximum, ticks, y0, dy, tick_format, value_format):
    yend=y0+dy*(len(records)-1)+17
    for tick in ticks:
        x=x0+tick/maximum*width
        s.line(x,y0-20,x,yend,"rule",0.8)
        s.text(x,yend+22,tick_format(tick),14,"secondary","middle")
    for idx,(label,value,colour) in enumerate(records):
        y=y0+idx*dy
        s.text(30,y+5,label,16)
        px=x0+value/maximum*width
        s.line(x0,y,px,y,colour,4)
        s.circle(px,y,4.5,colour)
        s.text(765,y+5,value_format(value),16,"ink","end",True)

def fixed_n(s):
    names=["Raster","Odd–even","Center-out","Edge-in","Greedy maximin","RLU2M_A28_V01"]
    records=[(name,row[1],"negative" if i==5 else "positive") for i,(name,row) in enumerate(zip(names,DATA["fixed_N32_strategy_min_um"]))]
    rows_chart(s,records,216,445,1200,[0,300,600,900,1200],118,34,str,lambda v:f"{v:,.4f}")
    s.text(30,356,"9 labelled engineering controls; 234 labelled GNN/RL-family candidates.",15,"secondary")
    s.text(30,380,"Observed best values compare unequal pools.",15,"secondary")

def variable_n(s):
    records=DATA["variable_N_count_and_min_um"]
    s.text(99,113,"Teacher records",18,bold=True);s.text(390,113,"Observed minimum U2 (µm)",18,bold=True)
    s.text(32,147,"N",16,bold=True)
    for x,label,c in [(102,"Native","positive"),(195,"PPO","negative"),(599,"Native","positive"),(695,"PPO","negative")]:
        s.text(x,147,label,16,c,bold=True)
    for i,(n,native,ppo,mn,mp) in enumerate(records):
        y=183+47*i
        s.text(32,y,n,17,bold=True)
        s.text(105,y,native,17,"positive");s.text(198,y,ppo,17,"negative")
        x1=298+mn/350*267;x2=298+mp/350*267
        s.line(x1,y-6,x2,y-6,"rule",2.5)
        s.circle(x1,y-6,4.5,"positive")
        s.path(f"M{x2},{y-12} l6,6 -6,6 -6,-6 z","negative",1,"paper")
        s.text(651,y,f"{mn:.4f}",16,"positive","end")
        s.text(765,y,f"{mp:.4f}",16,"negative","end")
    for v in [0,100,200,300]:
        x=298+v/350*267;s.line(x,345,x,350,"rule");s.text(x,368,v,14,"secondary","middle")
    s.line(298,345,565,345,"rule")
    s.text(31,405,"Native 552 and PPO 320 records; the 332 legacy N32 rows are a separate pool.",16,"secondary")

def reversal(s):
    s.text(154,111,"Full U2 range",16,"positive",bold=True);s.text(363,111,"Signed bow",16,"negative",bold=True)
    for i,(name,ur,b) in enumerate(DATA["run006_range_bow_um"]):
        y=151+i*50;s.text(41,y,name,18,bold=True)
        for j,(value,c) in enumerate([(ur,"positive"),(b,"negative")]):
            yy=y-10+j*13;w=value/200*435
            s.rect(135,yy,w,6,c)
        s.text(647,y-1,f"{ur:.3f}",16,"positive","end");s.text(759,y-1,f"+{b:.3f}",16,"negative","end")
    s.line(135,327,570,327,"rule")
    for v in [0,50,100,150,200]:
        x=135+v/200*435;s.line(x,327,x,332,"rule");s.text(x,352,v,14,"secondary","middle")
    s.text(31,390,"A and M retain visit chronology; R and MR reverse it.",16,"secondary")

def teacher(s):
    l,r,t,b=91,706,161,212
    s.rect(l,t,r-l,b-t,"pale","ink",2)
    for i in range(41):
        x=l+14+i*(r-l-28)/40
        s.line(x,t,x,b,"rule",0.7)
    dx=(r-l-28)/40
    s.rect(l+14+10*dx,t,dx,b-t,"positive")
    s.path(f"M{l+14+10.5*dx},157 Q263,125 330,125","positive",1.4)
    s.text(337,130,"Active body-heat region",16,"positive")
    qa_support(s,l,b);qa_support(s,r,b,True)
    s.text(29,280,"U1 = U2 = 0",16,bold=True);s.text(650,280,"U2 = 0",16,bold=True)
    s.text(396,245,"84 mm × 3 mm",17,anchor="middle",bold=True)
    s.text(29,320,"40 track regions  ·  1,008 CPE4T elements  ·  4,032 native integration points",17)
    s.text(29,354,"Each visit: 0.2 s of heating and 3.4 s of cooling. Final cooling: 1,200 s.",16,"secondary")
    s.text(29,383,"Partition lines indicate tracks; they do not depict the element mesh.",15,"secondary")

def kernel(s):
    left,right,top,bottom=92,730,106,327
    yy=lambda val: (top+bottom)/2-val/1.4*(bottom-top)
    xx=lambda v:left+v*(right-left)
    for val in [-0.6,-0.3,0,0.3,0.6]:
        y=yy(val);s.line(left,y,right,y,"rule",1 if val==0 else 0.6);s.text(left-12,y+5,f"{val:g}",14,"secondary","end")
    for i in range(5):
        x=xx(i/4);s.line(x,bottom,x,bottom+5,"rule");s.text(x,bottom+23,f"{i/4:g}",14,anchor="middle")
    s.line(left,top,left,bottom,"rule")
    for derivative,col in [(False,"positive"),(True,"negative")]:
        pts=[]
        for i in range(201):
            v=i/200
            value=5/8*(1-6*v*v+4*v**3) if derivative else 5/8*(v-2*v**3+v**4)
            pts.append(f"{xx(v):.3f},{yy(value):.3f}")
        s.path("M"+" L".join(pts),col,2.8,dash="7 5" if derivative else None)
    s.text(221,387,"K/L",17,"positive",bold=True);s.text(328,387,"dK/dx",17,"negative",bold=True)
    s.text(524,387,"ξ = (x − xₘᵢₙ)/L",17,"secondary")

def models(s):
    order=[("Baseline only","constant_baseline"),("Direct C11","zero_offset_error_um"),("Shared reference offset","shared_R_offset_error_um"),("Local offset, slope = 1","M2_prediction_minus_observed_um"),("Local offset, fitted slope","M3_error_um")]
    records=[(name,DATA["run009_MAE_um"][key],"positive" if i==3 else "secondary") for i,(name,key) in enumerate(order)]
    rows_chart(s,records,238,432,120,[0,30,60,90,120],120,43,str,lambda v:f"{v:.3f}")
    s.text(30,360,"The fitted slope uses eight G1/G2 single swaps. Its 28-case average includes fit cases.",15,"secondary")
    s.path("M30,381 Q401,378 766,381","rule",1)
    s.text(30,411,"Fixed-slope residuals",17,bold=True)
    for i,(case,role) in enumerate([("G3_S1","weak change"),("G3_C12","largest absolute error")]):
        bow,state,error=DATA["run009_exceptions_um"][case]
        y=442+28*i
        s.text(30,y,f"{case}   {role}",16,"secondary")
        s.text(312,y,f"Δbow {bow:+.3f}",16)
        s.text(465,y,f"ΔC11 {state:+.3f}",16)
        s.text(621,y,f"error {error:+.3f} µm",16,"negative")

def native_pe(s):
    field=DATA["run009_G1_B0_field"]
    layers=field["layers_y_mm_signs_C11_um"]
    left,right=77,500
    x=lambda value:left+value/84*(right-left)
    y=lambda value:318-value/3*168
    s.text(78,116,"Sign of native PE11",17,bold=True)
    s.text(544,116,"C11 by depth (µm)",17,bold=True)
    s.rect(left,150,right-left,168,"pale","rule")
    for yy in [0,1.5,3]:
        s.text(left-8,y(yy)+5,f"{yy:g}",14,"secondary","end")
    s.text(30,139,"y (mm)",14,"secondary")
    s.line(left,y(field["centre_mm"]),right,y(field["centre_mm"]),"rule",1.1,"4 3")
    for level,signs,subtotal in layers:
        cy=y(level)
        for sign,col in [("+","positive"),("-","negative"),("0","secondary")]:
            marks=[f"M{x(xv):.2f},{cy-2.8:.2f}v5.6" for xv,sgn in zip(field["x_mm"],signs) if sgn==sign]
            if marks:s.path(" ".join(marks),col,.9)
        p=659+subtotal/400*101
        s.line(659,cy,p,cy,"positive" if subtotal>=0 else "negative",3.8)
    s.line(659,145,659,320,"rule")
    for xx in [0,21,42,63,84]:
        s.text(x(xx),343,xx,14,"secondary","middle")
    for vv in [-400,0,400]:
        s.text(659+vv/400*101,343,vv,14,"secondary","middle")
    s.text(257,368,"x (mm)",15,"secondary")
    s.text(33,395,"Positive",16,"positive",bold=True);s.text(123,395,"Negative",16,"negative",bold=True)
    s.text(238,395,"Dashed line: reference centroid. Vertical scale enlarged.",15,"secondary")
    s.text(33,425,f'Sum of the 12 depth subtotals: {field["C11_um"]:+.3f} µm.',17,bold=True)

def region(s):
    regions=DATA["run010_region_interaction_um"]
    regions=[regions[40],*regions[:40],regions[41]]
    assert all(-40 < v < 80 for _,_,v in regions)
    l,r=81,756
    def yy(v):return 327-(v+40)/120*220
    for val in [-40,-20,0,20,40,60,80]:
        y=yy(val);s.line(l,y,r,y,"rule",0.7);s.text(l-10,y+4,val,14,"secondary","end")
    dx=(r-l)/42
    for i,(num,name,v) in enumerate(regions):
        x=l+(i+0.5)*dx
        if abs(v)>0:
            s.rect(x-4.7,min(yy(v),yy(0)),9.4,abs(yy(v)-yy(0)),"positive" if v>0 else "negative")
        if name in ["left_edge","right_edge","0","5","10","15","20","25","30","35","39"]:
            label={"left_edge":"L","right_edge":"R"}.get(name,name)
            if name!="0" and name!="39":s.text(x,354,label,14,"secondary","middle")
    s.text(29,386,"Track column (0–39) between left (L) and right (R) unheated edges.",15,"secondary")
    s.text(29,413,"Signed sum = −5.540 µm; sum of magnitudes = 161.233 µm.",16,bold=True)

def bow_definition(s):
    data=DATA["run009_G1_B0_bottom"]
    x,u=data["x_mm"],data["u2_um"]
    bow=data["bow_um"]
    xi=[(v-x[0])/(x[-1]-x[0]) for v in x]
    chord=[(1-v)*u[0]+v*u[-1] for v in xi]
    fit=[c+bow*4*v*(1-v) for c,v in zip(chord,xi)]
    px=lambda v:81+v/84*650
    py=lambda v:324-(v+32)/92*185
    for tick in [-20,0,20,40,60]:
        yy=py(tick);s.line(81,yy,731,yy,"rule",0.6);s.text(71,yy+4,tick,14,"secondary","end")
    s.text(29,111,"U2 (µm)",15,"secondary")
    def line(values,col,dash=None):
        pts=[f"{px(a):.2f},{py(b):.2f}" for a,b in zip(x,values)]
        s.path("M"+" L".join(pts),col,2.2,dash=dash)
    line(chord,"secondary","6 5");line(u,"positive");line(fit,"negative")
    j=max(range(len(u)),key=lambda i:abs(u[i]-fit[i]))
    xx=px(x[j]);yy=py(u[j]);yf=py(fit[j])
    s.line(xx,yf,xx,yy,"ink",1.3)
    for y_ in (yy,yf):s.line(xx-4,y_,xx+4,y_,"ink")
    s.path(f"M{xx+3},{(yy+yf)/2:.2f} Q228,157 246,125","ink",1.1)
    s.text(251,125,f"Local residual {u[j]-fit[j]:+.3f} µm",15)
    xx=px((x[0]+x[-1])/2);yy=py(bow)
    s.line(xx,py(0),xx,yy,"ink",1.5)
    for y_ in (py(0),yy):s.line(xx-4,y_,xx+4,y_,"ink")
    s.path(f"M{xx+3},{(py(0)+yy)/2:.2f} Q487,277 507,302","ink",1.1)
    s.text(512,308,f"Midspan b = {bow:+.3f} µm",15)
    for val in [0,21,42,63,84]:s.text(px(val),351,val,14,"secondary","middle")
    s.text(395,377,"Reference x (mm)",15,"secondary","middle")
    s.text(29,408,"Nodal U2",16,"positive",bold=True)
    s.text(155,408,"Chord + bφ",16,"negative",bold=True)
    s.text(300,408,"Chord ≈ reference U2 = 0 under these supports.",16,"secondary")
    s.text(29,440,f"φ = 4ξ(1−ξ) reaches 1 at midspan. Non-bending RMS = {data['non_bow_rms_um']:.3f} µm.",16)

def boundary_alignment(s):
    rows=DATA["n24_bc_c_over_a_bottom"]
    def left(value):return 101+value/9*201
    def right(value):return 480+(value-0.97)/.04*215
    s.text(92,113,"Raw bottom U2 range",17,"negative",bold=True)
    s.text(458,113,"Range normal to the chord",17,"positive",bold=True)
    for value in [0,3,6,9]:
        xx=left(value);s.line(xx,138,xx,380,"rule",.7);s.text(xx,409,value,14,"secondary","middle")
    for value in [.97,.98,.99,1,1.01]:
        xx=right(value)
        s.line(xx,138,xx,380,"ink" if value==1 else "rule",1.4 if value==1 else .7)
        s.text(xx,409,f"{value:.2f}",14,"secondary","middle")
    for i,(label,raw,aligned) in enumerate(rows):
        yy=152+24*i
        s.text(30,yy+5,label,15)
        s.line(left(0),yy,left(raw),yy,"negative",2.9);s.circle(left(raw),yy,3.5,"negative")
        s.text(374,yy+5,f"{raw:.3f}",15,"negative","end")
        s.line(right(1),yy,right(aligned),yy,"positive",2.9);s.circle(right(aligned),yy,3.5,"positive")
        s.text(772,yy+5,f"{aligned:.4f}",15,"positive","end")
    s.text(30,445,"Each pair uses the same order. The right axis is expanded around ratio 1.",16,"secondary")
    s.text(30,474,"Chord-aligned ranking across ten orders: Spearman ρ = 1.0.",17,bold=True)

DRAW={
    "research-evolution":(research_evolution,435),"order-and-teacher":(order_and_teacher,430),
    "fixed-n-comparison":(fixed_n,401),"variable-n-pools":(variable_n,428),"reversal-results":(reversal,414),
    "teacher-section":(teacher,405),"kernel-and-derivative":(kernel,415),"calibration-errors":(models,496),
    "regional-interaction":(region,437),"native-pe11-sign":(native_pe,451),
    "bow-definition":(bow_definition,467),"boundary-alignment":(boundary_alignment,498),
}
if __name__=="__main__":
    for slug,(draw,height) in DRAW.items():
        for theme in CONFIG["themes"]:
            sheet=Sheet(CONFIG,slug,theme,height)
            draw(sheet)
            out=HERE.parent/theme/(slug+".svg")
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_text(sheet.output(),encoding="utf-8",newline="\n")
