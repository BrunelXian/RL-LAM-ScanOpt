"""Re-extract the published chart slice from frozen Git objects and the Run84 tables."""
import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
S3 = "be3476d6c76dcfdc3a5848e6cdab2d7c7bba623a"
S5 = "dd891702fc17ad15ac5579857797bfaa71bb4fc5"
BASE = "https://github.com/BrunelXian/RL-LAM-ScanOpt/blob/"
SOURCES = {
    "legacy": (S3, "outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_combined552_plus_N32_teacher_dataset.csv"),
    "native": (S3, "outputs/stage3_run_78_final_evidence_freeze_package/FROZEN_stage3_native_combined552_teacher_dataset.csv"),
    "ppo": (S3, "outputs/stage3_ppo_final_pool_320_evidence_freeze/frozen_tables/FROZEN_PPO_final_pool_320_teacher_metrics.csv"),
    "reversal": (S5, "data/Run006/independent_final_engineering_metrics.csv"),
    "models": (S5, "data/Run009/s5_model_comparison.csv"),
    "residuals": (S5, "data/Run009/s5_relation_residuals.csv"),
    "regions": (S5, "data/Run010/all8_all42_region_trajectories.csv"),
    "bc_nodes": (S5, "data/N24-BC/bottom_edge_raw_nodes.csv"),
    "bc_paired": (S5, "data/N24-BC/s4_n24_boundary_recomputation.csv"),
}
def rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
def fingerprint(raw):
    return hashlib.sha256(raw).hexdigest()
def bottom_shape(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as cache:
        x=cache["bottom_x_m"].astype(float).ravel()
        sort=np.argsort(x)
        x=x[sort]
        u=cache["bottom_U2_m"].astype(float).ravel()[sort]*1e6
    assert len(x)==169 and np.all(np.diff(x)>0)
    xi=(x-x[0])/(x[-1]-x[0])
    phi=4*xi*(1-xi)
    chord=u[0]+xi*(u[-1]-u[0])
    dx=np.diff(x)
    weights=np.r_[dx,0]+np.r_[0,dx]
    weights=weights/(2*(x[-1]-x[0]))
    bow=np.sum(weights*(u-chord)*phi)/np.sum(weights*phi**2)
    rms=np.sqrt(np.sum(weights*(u-chord-bow*phi)**2))
    assert abs(bow-12.039155842654107)<1e-10 and abs(rms-26.78146812454246)<1e-10
    return {"x_mm":(x*1e3).tolist(),"u2_um":u.tolist(),"bow_um":float(bow),"non_bow_rms_um":float(rms)}
def compare_supports(nodes,paired):
    result=[]
    aligned={"BC-A":[],"BC-C":[]}
    for row in paired:
        name=row["strategy"]
        values={}
        for support in aligned:
            pts=sorted((r for r in nodes if r["strategy"]==name and r["bc_type"]==support),key=lambda r:float(r["X0"]))
            assert len(pts)==105
            x=np.array([float(r["X0"])+float(r["U1"]) for r in pts])
            y=np.array([float(r["Y0"])+float(r["U2"]) for r in pts])
            u=np.array([float(r["U2"]) for r in pts])
            alpha=math.atan2(y[-1]-y[0],x[-1]-x[0])
            normal=(y-y[0])*math.cos(alpha)-(x-x[0])*math.sin(alpha)
            values[support]=(np.ptp(u),np.ptp(normal))
            aligned[support].append((float(np.ptp(normal)),name))
        raw,rotated=np.array(values["BC-C"])/np.array(values["BC-A"])
        assert abs(raw-float(row["bottom_U2_ratio"]))<1e-9 and abs(rotated-float(row["chord_range_ratio"]))<1e-9
        result.append([name,float(raw),float(rotated)])
    ranks=[[n for _,n in sorted(items)] for items in aligned.values()]
    assert len(result)==10 and ranks[0]==ranks[1]
    return result
def field_slice(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as cache:
        bounds=cache["reference_bounds_m"].astype(float)
        x,y=cache["ip_xy_m"].astype(float).T
        w=cache["ip_w0_m2"].astype(float)
        pe=cache["ip_PE11"].astype(float)
    length,thickness=bounds[1]-bounds[0]
    centre=np.average(y,weights=w)
    xi=(x-bounds[0,0])/length
    kernel=(5*length/8)*(xi-2*xi**3+xi**4)
    contribution=kernel*(y-centre)*w*pe/(thickness**3/12)*1e6
    # Coordinate grouping affects only visual row placement; integration above uses native coordinates.
    levels=np.unique(np.round(y,12))
    columns=np.unique(np.round(x,12))
    assert (len(columns),len(levels),len(pe))==(336,12,4032)
    layers=[]
    for level in levels:
        at_level=np.flatnonzero(np.round(y,12)==level)
        points=at_level[np.argsort(x[at_level])]
        assert np.array_equal(np.round(x[points],12),columns)
        signs="".join("+" if v>0 else "-" if v<0 else "0" for v in pe[points])
        layers.append([float(level)*1000,signs,float(contribution[points].sum())])
    assert abs(contribution.sum()-18.114554504937907)<1e-8
    return {"x_mm":(columns*1000).tolist(),"layers_y_mm_signs_C11_um":layers,"centre_mm":float(centre*1000),"C11_um":float(contribution.sum())}
def extract(repo, stage2):
    provenance = {}
    pool = {}
    for name, (sha, path) in SOURCES.items():
        raw = subprocess.check_output(["git", "-C", str(repo), "show", f"{sha}:{path}"])
        provenance[name] = {"source": BASE+sha+"/"+path, "sha256": fingerprint(raw)}
        pool[name] = rows(raw)
    stage2_audit = {
        "engineering":("stage1_full32_baseline10_teacher_metric_table_v01.csv","353ba1d09144b381c7a7c028ed446859469e4df5e9756e43a080d4414d5605c1",9),
        "candidate":("GNN_RL_teacher_metric_table_v01.csv","de3d5959d7ae6c4e0663aea6140a917d2887752900b2916a7dd10633fdf72590",234),
    }
    for key,(name,digest,count) in stage2_audit.items():
        provenance[key]={"private_source_filename":name,"run":"Stage 2 Run84","sha256":digest,"labelled_rows":count}
        if stage2:
            raw=(stage2/name).read_bytes()
            assert fingerprint(raw)==digest
            pool[key]=[r for r in rows(raw) if r["teacher_U2"]]
            assert len(pool[key])==count
    field_path="data/Run009/fields/G1_B0.npz"
    field_raw=subprocess.check_output(["git","-C",str(repo),"show",f"{S5}:{field_path}"])
    field=field_slice(field_raw)
    bottom=bottom_shape(field_raw)
    support=compare_supports(pool["bc_nodes"],pool["bc_paired"])
    provenance["field"]={"source":BASE+S5+"/"+field_path,"sha256":fingerprint(field_raw)}
    selected = ["raster_left_to_right","odd_even_interlaced","center_out","edge_in","greedy_maximin_distance","RLU2M_A28_V01"]
    legacy=[r for r in pool["legacy"] if int(r["n"])==32]
    assert len(legacy)==332
    fixed=[]
    for name in selected:
        match=[r for r in legacy if r["strategy_name"]==name]
        assert len(match)==1
        fixed.append([name,float(match[0]["u2_range"])*1e6])
    if stage2:
        available={r["strategy_id"]:float(r["teacher_U2"])*1e6 for r in pool["engineering"]+pool["candidate"]}
        assert all(available[n]==v for n,v in fixed)
        assert min(pool["candidate"],key=lambda r:float(r["teacher_U2"]))["strategy_id"]==selected[-1]
    variable = []
    for n in [12,16,24,40]:
        records = [[r for r in pool[k] if int(r["n"])==n] for k in ["native","ppo"]]
        variable.append([n,*[len(p) for p in records],*[min(float(r["u2_range"])*1e6 for r in p) for p in records]])
    reversal = [[r["label"],float(r["teacher_u2_range"])*1e6,float(r["bow"])*1e6] for r in pool["reversal"]]
    models = {r["model"]:float(r["MAE_um"]) for r in pool["models"] if r["group"]=="all"}
    variants=pool["residuals"]
    assert len(variants)==28
    for model,stored in models.items():
        col="delta_bow_um" if model=="constant_baseline" else model
        assert abs(sum(abs(float(r[col])) for r in variants)/len(variants)-stored)<1e-8
    exceptions={r["case"]:[float(r[k]) for k in ("delta_bow_um","delta_C11_um","M2_prediction_minus_observed_um")] for r in variants if r["case"] in ("G3_S1","G3_C12")}
    regions = sorted([(int(r["region"]),r["region_name"],float(r["J_C_um"])) for r in pool["regions"] if r["case_id"]=="G3_C34" and r["endpoint"]=="81"])
    assert len(regions)==42 and abs(sum(abs(v) for _,_,v in regions)-161.23288613453812)<1e-6
    assert abs(sum(v for _,_,v in regions)+5.540389949199942)<1e-6
    return {"provenance":provenance,"fixed_N32_strategy_min_um":fixed,"fixed_N32_pool_sizes":[stage2_audit[k][2] for k in ("engineering","candidate")],"variable_N_count_and_min_um":variable,"run006_range_bow_um":reversal,"run009_MAE_um":models,"run009_exceptions_um":exceptions,"run010_region_interaction_um":regions,"run009_G1_B0_field":field,"run009_G1_B0_bottom":bottom,"n24_bc_c_over_a_bottom":support}
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True,help="Local repository containing the frozen Stage 3 and 5 commits")
    parser.add_argument("--stage2-audit",type=Path,help="Optional directory containing the two private Run84 audit CSVs to verify pool counts and labels")
    args=parser.parse_args()
    data=extract(args.repo,args.stage2_audit)
    (HERE/"chart-data.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
