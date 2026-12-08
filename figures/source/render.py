"""Generate fourteen light/dark SVG pairs from published tables, formulas and schematics."""
from pathlib import Path
import csv,json,sys
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sketches import steps,track_boxes,arrow
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[1]
CFG=json.loads((SRC/"figure.json").read_text())
def rows(file):
    with (ROOT/file).open(encoding="utf8",newline="") as f:return list(csv.DictReader(f))
def render(index,theme,preview=None):
    pal=CFG[theme];c=pal["groups"];ink=pal["ink"];bg=pal["bg"]
    plt.rcParams.update({"font.family":CFG["font"],"svg.fonttype":"none","svg.hashsalt":"scanopt-science",
                         "text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,
                         "axes.edgecolor":pal["muted"],"axes.facecolor":bg,"figure.facecolor":bg,"font.size":10})
    fig,ax=plt.subplots(figsize=CFG["size"]);fig.subplots_adjust(left=.12,right=.96,bottom=.20,top=.81)
    title=CFG["titles"][index-1];fig.text(.06,.90,title,weight="bold",fontsize=17)
    schematic=index in [1,2,3,4,5,6,14]
    if schematic:ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    else:
        ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",color=pal["grid"],lw=.7);ax.set_axisbelow(True)
    if index==2:
        layout=[(.10,.53,"Human","scope / authorisation"),(.38,.53,"Mechanism","parent requests"),(.70,.82,"CAE","inputs / solver"),(.70,.24,"ODB","fields / checks"),(.93,.53,"Review","reconcile")]
        for i,(x,y,name,detail) in enumerate(layout):
            ax.scatter(x,y,s=100,color=c[i%4]);ax.text(x,y+.055,name,ha="center",va="bottom",weight="bold")
            ax.text(x,y-.065,detail,ha="center",va="top",fontsize=9)
        for a,b in [((.125,.53),(.35,.53)),((.41,.55),(.665,.80)),((.41,.51),(.665,.26)),((.735,.80),(.905,.55)),((.735,.26),(.905,.51))]:
            arrow(ax,a,b,ink,.06)
        ax.text(.39,.10,"AgentHub · SQLite ledger",ha="center",color=pal["muted"])
        ax.text(.70,.99,"AbqJobPilot / Abaqus",ha="center",color=pal["muted"],fontsize=9)
    elif index in (1,3,14):
        labels={
            1:[("Archive","1,368 ODB entries"),("Admit","1,228 orders"),("Intervene","A/B · R/M/MR"),("Calibrate","32 related cases"),("Revisit","8 swap quartets")],
            2:[("Human","scope + execution"),("Mechanism","questions + decisions"),("CAE","decks + solver"),("ODB","field reduction"),("Mechanism","reconcile evidence")],
            3:[("Run007","pre-state marker"),("Freeze","first changed event"),("Run008","three local updates"),("Counterexample","larger final |bow|"),("Revise","separate endpoints")],
            14:[("Case","order + model ID"),("Field","ODB / cache SHA"),("Projection","U2 and PE11"),("Comparison","28 residuals"),("Claim","S5-C12 / scope")]}[index]
        steps(ax,[(x,.55,t,d) for x,(t,d) in zip(np.linspace(.05,.95,5),labels)],ink,c)
        if index==2:ax.text(.5,.12,"AgentHub / SQLite tracks requests and results    ·    AbqJobPilot / Abaqus records execution",ha="center")
        if index==3:arrow(ax,(.94,.31),(.285,.29),pal["muted"],-.16)
    elif index in (4,5):
        seq=[1,4,2,6,3,5]
        if index==4:
            for y,name,order in [(.80,"A",seq),(.50,"R",seq[::-1]),(.20,"M",[7-i for i in seq])]:
                ax.text(.07,y,name,weight="bold",va="center");track_boxes(ax,order,y,c[0])
            ax.text(.92,.50,"event order",ha="center");ax.text(.92,.20,"track labels",ha="center")
        else:
            ax.text(.02,.70,"Reference");ax.text(.02,.32,"Swap")
            track_boxes(ax,seq,.70,c[0],(3,5))
            s=seq.copy();s[3],s[5]=s[5],s[3];track_boxes(ax,s,.32,c[1],(3,5))
            ax.plot([.20,.44],[.12,.12],color=ink);ax.text(.32,.035,"shared prefix",ha="center")
    elif index==6:
        ax.plot([.12,.66,.66,.12,.12],[.25,.25,.73,.73,.25],color=ink)
        ax.plot([.12,.66],[.49,.49],ls="--",color=pal["muted"])
        for y in (.33,.42,.56,.65):
            ax.scatter(np.linspace(.16,.62,9),[y]*9,s=24,color=c[int(y>.5)])
        arrow(ax,(.71,.49),(.71,.66),ink,0);ax.text(.74,.59,"signed arm z",va="center")
        ax.text(.39,.12,"Reference integration points",ha="center")
        ax.text(.39,.82,"PE11 × z × reference area",ha="center",weight="bold")
    elif index==7:
        x=np.linspace(0,1,401);ax.plot(x,5/8*(x-2*x**3+x**4),color=c[0],lw=2.4)
        ax.set(xlabel="Normalized reference position ξ",ylabel="K(ξ) / L",xlim=(0,1))
    elif index==8:
        with np.load(ROOT/"data/Run009/fields/G1_B0.npz") as f:
            order=np.argsort(f["bottom_x_m"].ravel());x=f["bottom_x_m"].ravel()[order].astype(float);u=f["bottom_U2_m"].ravel()[order].astype(float)*1e6
        t=(x-x[0])/(x[-1]-x[0]);chord=u[0]+t*(u[-1]-u[0]);phi=4*t*(1-t)
        b=np.trapezoid((u-chord)*phi,x)/np.trapezoid(phi**2,x)
        for a,l,col,ls in [(u,"169 bottom-node U2",c[0],"-"),(chord,"Endpoint chord",pal["muted"],"--"),(chord+b*phi,"Chord + fitted bow",c[1],"-")]:ax.plot(x*1e3,a,label=l,color=col,ls=ls)
        ax.set(xlabel="Bottom reference x (mm)",ylabel="U2 (µm)");ax.legend(frameon=False)
    elif index in (9,10):
        data=rows("data/Run009/s5_relation_residuals.csv")
        if index==9:
            lim=max(max(abs(float(r[k])) for k in ["delta_C11_um","delta_bow_um"]) for r in data)*1.07
            ax.plot([-lim,lim],[-lim,lim],ls="--",lw=1,color=pal["muted"]);ax.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect="equal",xlabel="ΔC11 (µm)",ylabel="Δbow (µm)")
        else:ax.axhline(0,color=pal["muted"],lw=.9);ax.set(xlabel="Variant within each background",ylabel="Predicted − observed bow (µm)")
        for i,gr in enumerate(("G1","G2","G3","G4")):
            sub=[r for r in data if r["background"]==gr]
            if index==9:x=[float(r["delta_C11_um"]) for r in sub];y=[float(r["delta_bow_um"]) for r in sub]
            else:
                kinds=["S1","S2","S3","S4","C12","C34","P1"];x=[kinds.index(r["kind"])+(i-1.5)*.12 for r in sub];y=[float(r["M2_prediction_minus_observed_um"]) for r in sub];ax.set_xticks(range(7),kinds)
            ax.scatter(x,y,s=30,marker=["o","s","^","D"][i],label=gr,color=c[i],alpha=.88)
        ax.legend(frameon=False,ncol=2,fontsize=8,loc="upper left")
    elif index==11:
        r=rows("data/Run010/all8_interaction_summary.csv");x=np.arange(len(r))
        for i,(k,label) in enumerate([("J_b_final_um","Jb"),("J_C_final_um","JC")]):ax.bar(x+(i-.5)*.31,[float(v[k]) for v in r],.30,color=c[i],label=label)
        ax.set_xticks(x,[v["case_id"] for v in r],rotation=25);ax.set_ylabel("Final interaction (µm)");ax.axhline(0,color=ink,lw=.8);ax.legend(frameon=False)
    elif index==12:
        v=[r for r in rows("data/Run010/all8_endpoint_trajectories.csv") if r["case_id"]=="G3_C34" and int(r["endpoint"])>0]
        for i,(k,label) in enumerate([("J_b_um","Jb"),("J_C_um","JC"),("A_C_um","Σ |regional JC|")]):ax.plot([int(r["endpoint"]) for r in v],[float(r[k]) for r in v],label=label,color=c[i],lw=1.8)
        ax.set(xlabel="Common saved endpoint (ordinal)",ylabel="Interaction (µm)");ax.legend(frameon=False)
    elif index==13:
        v=[r for r in rows("data/numerical_pe_verification_v04/s4_to_s5_time_resolution_check.csv") if r["metric"]=="bow"]
        assert len(v)==2
        for i,r in enumerate(v):ax.plot(range(3),[float(r[k])*1e6 for k in ["RES0","RES1","RES2"]],marker="o",label=r["sequence"],color=c[i])
        ax.set_xticks(range(3),["RES0","RES1","RES2"]);ax.set_ylabel("Signed bow (µm)");ax.legend(frameon=False,title="Scan order")
    note=("Schematic · track values are illustrative" if index in (4,5) else "Schematic" if schematic else "Analytical kernel · fixed projection" if index==7 else "Published numerical data")
    fig.text(.06,.04,note,fontsize=9,color=pal["muted"])
    folder=ROOT/"figures"/theme;folder.mkdir(exist_ok=True)
    out=folder/(CFG["files"][index-1]+".svg")
    fig.savefig(out,format="svg",metadata={"Date":None,"Title":title,"Description":note})
    txt=out.read_text("utf8");pos=txt.index(">",txt.index("<svg"))+1
    out.write_text(txt[:pos]+f"\n <title>{title}</title>\n <desc>{note}. {title}.</desc>\n <!-- Text labels and data coordinates are editable. -->"+txt[pos:],encoding="utf8",newline="\n")
    if preview:fig.savefig(preview/f"{theme}-{index:02}.png",dpi=110)
    plt.close(fig)
if __name__=="__main__":
    preview=Path(sys.argv[1]) if len(sys.argv)>1 else None
    if preview:preview.mkdir(exist_ok=True,parents=True)
    for theme in ("light","dark"):
        for i in range(1,15):render(i,theme,preview)

