"""Validate the public checkout and print a deterministic acceptance record."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree as ET
import numpy as np
from recompute import compute, rows, ROOT


def check(ok,description):
    if not ok:
        raise ValueError(description)

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()

def files():
    return [p for p in ROOT.rglob("*") if p.is_file() and
            not any(n.startswith(".") or n=="__pycache__" for n in p.relative_to(ROOT).parts)]

def verify():
    entries=rows("evidence/evidence-manifest.csv")
    public=rows("PUBLIC_EVIDENCE_MANIFEST.csv")
    check(public==[r for r in entries if r["release_file"]],"public visibility projection")
    for r in public:
        check(digest(ROOT/r["release_file"])==r["release_sha256"],r["release_file"])
        check(re.fullmatch("[a-f0-9]{64}",r["source_sha256"]),r["evidence_id"])
    eids={r["evidence_id"] for r in entries}
    claims=rows("evidence/claim-evidence-matrix.csv")
    for r in claims:
        check(set(r["evidence_ids"].split("|"))<=eids,r["claim_id"])
    for i in range(1,11):
        where=f"research/stage-05/runs/Run{i:03}"
        check((ROOT/where/"README.md").is_file(),where)
        check(all(r["evidence_id"] in eids for r in rows(where+"/EVIDENCE_MANIFEST.csv")),where)
    check(len(list((ROOT/"research/stage-05/pre-hub").glob("*/README.md")))==5,"pre-Hub studies")
    admission=rows("data/mechanism_phenomenology_autonomous_v01/case_inventory.csv")
    check(len(admission)==1368 and sum(r["formal_analysis_eligible"].lower() in ["true","1","1.0"] for r in admission)==1228,"cohort admission")
    check(len(rows("data/mechanism_discovery_v02/candidate_law_registry.csv"))==7,"seven candidate laws")
    check(Counter(r["task_status"] for r in rows("agentic-research/task-ledger.csv"))=={"COMPLETED":65,"PENDING":1},"task ledger")
    fields={(r["table"],r["column"]) for r in rows("data/dictionary.csv") if r["unit_or_encoding"] and r["description"]}
    ntab=nrows=0
    seen_tables=set()
    for r in public:
        if not r["release_file"].endswith(".csv") or r["release_file"] in seen_tables:continue
        seen_tables.add(r["release_file"])
        with (ROOT/r["release_file"]).open(encoding="utf8",newline="") as f:
            rd=csv.reader(f,strict=True); header=next(rd);check(all((r["release_file"],k) in fields for k in header),r["release_file"])
            for row in rd:
                check(len(row)==len(header),r["release_file"])
                nrows+=1
            ntab+=1
    identity=rows("evidence/external-assets/run009-identity.csv");check(len(identity)==32,"32 case receipts")
    for r in identity:
        check(len(set(json.loads(r["order"])))==40 and sorted(json.loads(r["order"]))==list(range(40)),r["case"])
        check(all(re.fullmatch("[a-f0-9]{64}",r[k]) for k in ["inp_sha256","odb_sha256","source_cache_sha256","receipt_sha256"]),r["case"])
    trace=rows("evidence/claim-trace.csv")
    check({r["claim_id"] for r in trace}=={r["claim_id"] for r in claims},"claim trace completeness")
    for r in trace:
        check(r["published_evidence"] and all((ROOT/p).is_file() for p in r["published_evidence"].split("|")),"public evidence for "+r["claim_id"])
        check((ROOT/r["extraction_or_interpretation"]).is_file(),"interpretation in "+r["claim_id"])
    nodes=list((ROOT/"data/bottom_boundary_full_database").glob("bottom-nodes-N*.csv"))
    node_rows=0
    for p in nodes:
        node_rows+=len(rows(str(p.relative_to(ROOT))))
    check(node_rows==165450,"bottom boundary row count")
    for fig in rows("figures/figure-provenance.csv"):
        for key in ("source","light","dark"):
            check(digest(ROOT/fig[key])==fig[key+"_sha256"],fig["name"]+" "+key)
    cfg=json.loads((ROOT/"figures/source/figure.json").read_text())
    ns="{http://www.w3.org/2000/svg}"
    for name in cfg["files"]:
        labels=[]
        for theme in ("light","dark"):
            dom=ET.parse(ROOT/f"figures/{theme}/{name}.svg").getroot()
            check(dom.find(ns+"title") is not None and dom.find(ns+"desc") is not None,"SVG semantics: "+name)
            labels.append(["".join(e.itertext()) for e in dom.iter(ns+"text")])
        check(labels[0]==labels[1] and len(labels[0])>=3,"theme parity: "+name)
    links=0
    for p in files():
        check(p.stat().st_size<48*1024**2,"oversized asset: "+p.name)
        check(p.suffix.lower() not in {".sqlite",".sqlite3",".db",".odb",".inp",".cae",".env",".log",".zip",".pem",".key"},p.name)
        if p.suffix not in {".csv",".py",".md",".json",".svg"}:continue
        text=p.read_text("utf8")
        forbidden=[r"(?i)(?<![a-z0-9])[a-z]:[\\/]",r"(?i)\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b",
                   r"\b(?:gh[pousr]_[A-Za-z0-9_]{25,}|github_pat_[A-Za-z0-9_]{24,}|(?:AKIA|ASIA)[A-Z0-9]{16}|sk-(?:proj-)?[A-Za-z0-9_-]{24,})\b",
                   r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----",r"(?i)https?://[^\s/@:]+:[^\s/@]+@",r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b",
                   r"(?i)\b(?:api_key|lease_token|password|access_token|client_secret)\s*[:=]\s*['\x22]?[a-z0-9_/+=.-]{14,}"]
        check(not any(re.search(rx,text) for rx in forbidden),"sensitive content: "+str(p.relative_to(ROOT)))
        if p.suffix!=".md":continue
        for ref in re.findall(r"\]\(([^)\n]+)\)",text)+re.findall(r'(?:src|srcset)="([^"]+)"',text):
            if ref.startswith(("http://","https://","#")):continue
            dest=(p.parent/unquote(ref.split("#")[0])).resolve()
            check(dest.is_relative_to(ROOT) and dest.exists(),f"Broken link: {p.name} -> {ref}")
            links+=1
    return dict(checks="PASS",claim_rows=len(claims),evidence_records=len(entries),public_evidence_projections=len(public),
                external_identity_records=len(entries)-len(public),public_source_files=len({r["release_file"] for r in public}),
                numerical_csvs=len({r["release_file"] for r in public if r["type"] in ("numerical table","bottom-node observation partition")}),bottom_observations=node_rows,
                public_source_csvs_checked=ntab,source_csv_data_rows=nrows,dictionary_fields=len(fields),local_links_checked=links,
                figure_pairs=len(cfg["files"]),pre_hub_studies=5,numbered_runs=10,public_case_fields=len(identity),
                cohort_inventory=len(admission),mechanism_cohort=1228,reduction=compute())

if __name__=="__main__":
    print(json.dumps(verify(),indent=2,ensure_ascii=False))

