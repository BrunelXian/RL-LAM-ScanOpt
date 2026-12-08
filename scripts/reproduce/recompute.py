"""Recompute signed bow, plastic projection and all eight endpoint quartet interactions."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
def rows(relative):
    with (ROOT / relative).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

def native(path):
    with np.load(path, allow_pickle=False) as cache:
        x, u = (np.asarray(cache[k],dtype="float64").ravel() for k in ("bottom_x_m","bottom_U2_m"))
        order = np.argsort(x)
        x, u = x[order], u[order]
        assert len(x)==169 and np.all(np.diff(x)>0)
        xi = (x-x[0])/(x[-1]-x[0])
        phi = 4*xi*(1-xi)
        chord = u[0]+xi*(u[-1]-u[0])
        bow = np.trapezoid(phi*(u-chord),x)/np.trapezoid(phi**2,x)
        rms = np.sqrt(np.trapezoid((u-chord-bow*phi)**2,x)/(x[-1]-x[0]))
        ref = cache["reference_bounds_m"].astype("float64")
        length, thickness = ref[1]-ref[0]
        ip = cache["ip_xy_m"].astype("float64")
        w = cache["ip_w0_m2"].astype("float64").ravel()
        pe = cache["ip_PE11"].astype("float64").ravel()
        assert len(pe)==4032 and len(w)==4032 and np.all(w>0)
        xi = (ip[:,0]-ref[0,0])/length
        k = 5*length/8*(xi-2*xi**3+xi**4)
        z = ip[:,1]-np.average(ip[:,1],weights=w)
        c11 = np.dot(pe*w,k*z)/(thickness**3/12)
    return float(bow*1e6),float(c11*1e6),float(rms*1e6)

def measure(errors):
    a=np.array(list(errors.values()))
    worst=max(errors,key=lambda key:abs(errors[key]))
    return dict(n=len(a),MAE_um=float(abs(a).mean()),RMSE_um=float(np.sqrt(np.mean(a*a))),
                bias_um=float(a.mean()),maximum_absolute_um=abs(errors[worst]),worst_case=worst)

def compute():
    cases={p.stem:native(p) for p in sorted((ROOT/"data/Run009/fields").glob("*.npz"))}
    scalar=rows("data/Run009/s5_native_reduction.csv")
    assert len(cases)==len(scalar)==32
    for row in scalar:
        vals=[float(row[k]) for k in ("bow_um","C11_um","nonbow_RMS_um")]
        np.testing.assert_allclose(cases[row["case"]],vals,atol=2e-6,rtol=0)
    errors={}; agreement=0
    for row in rows("data/Run009/s5_relation_residuals.csv"):
        key=row["case"]; b,c,_=cases[key]; b0,c0,_=cases[key[:2]+"_B0"]
        db,dc=b-b0,c-c0
        errors[key]=dc-db
        agreement+=int(dc*db>0)
        np.testing.assert_allclose([db,dc,errors[key]],[float(row[k]) for k in
            ("delta_bow_um","delta_C11_um","M2_prediction_minus_observed_um")],rtol=0,atol=2e-6)
    by={g:measure({k:v for k,v in errors.items() if k.startswith(g)}) for g in ("G1","G2","G3","G4")}
    assert all(v["n"]==7 for v in by.values()) and agreement==28
    spatial=rows("data/Run010/all8_all42_region_trajectories.csv")
    temporal=rows("data/Run010/all8_endpoint_trajectories.csv")
    assert len(spatial)==8*81*42 and len(temporal)==8*82
    quartets={}
    for row in rows("data/Run010/all8_interaction_summary.csv"):
        key=row["case_id"]; group,kind=key.split("_")
        left,right=[cases[group+"_S"+digit] for digit in kind[1:]]
        base=cases[group+"_B0"]
        jb,jc=(cases[key][i]-left[i]-right[i]+base[i] for i in (0,1))
        tr=sorted((r for r in temporal if r["case_id"]==key and int(r["endpoint"])>0),key=lambda r:int(r["endpoint"]))
        reg=[r for r in spatial if r["case_id"]==key]
        for t in tr:
            vals=[float(r["J_C_um"]) for r in reg if r["endpoint"]==t["endpoint"]]
            assert len(vals)==42
            np.testing.assert_allclose([sum(vals),sum(map(abs,vals))],
                [float(t["J_C_um"]),float(t["A_C_um"])],atol=2e-6,rtol=0)
        ax=float(tr[-1]["A_C_um"])
        path=[float(t["J_C_um"]) for t in tr]
        tv=float(np.abs(np.diff(path)).sum())
        eta_x=1-abs(jc)/ax
        eta_t=1-abs(path[-1]-path[0])/tv
        result=[jb,jc,ax,tv,eta_x,eta_t]
        cols=["J_b_final_um","J_C_final_um","A_C_final_um","V_C_first_endpoint_to_final_um","eta_x","eta_t_first_endpoint_to_final"]
        np.testing.assert_allclose(result,[float(row[k]) for k in cols],atol=2e-6,rtol=0)
        quartets[key]=dict(zip(cols,result))
    assert len(quartets)==8
    return dict(field_cases=32,variants=28,direction_agreements=agreement,overall=measure(errors),
                backgrounds=by,quartets=quartets,scope="Observed final FEA PE11 with background-specific FEA calibration")

if __name__=="__main__":
    print(json.dumps(compute(),indent=2))

