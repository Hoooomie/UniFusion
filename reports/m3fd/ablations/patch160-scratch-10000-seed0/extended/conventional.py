import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from Metric_torch import Qabf_function, Qy_function, SSIM_function, VIF_function
from no_reference import niqe, NoReferenceMetrics
from audit_archive_metrics import gray, mi
from patch_inputs import sources, candidates, output

root = Path("runs/vif_m3fd")
external = Path("runs/p0-two-day")
reward = root / "reward-0p01-scratch-10000/eval-10000"
existing = {"patch160": list(output.parent.glob("metrics-rank*.csv"))}
columns = ["MI", "VIF", "Qabf", "Qy"]
saved = {}
for model, files in existing.items():
    all_rows=[]
    for path in files:
        with path.open(newline="") as handle:
            all_rows.extend(csv.DictReader(handle))
    saved[model]={r["id"]:[float(r[k]) for k in columns] for r in all_rows}
    assert len(all_rows)==300 and saved[model].keys()==sources["ir"].keys()
noref=NoReferenceMetrics()
torch.set_num_threads(1)

def score(key):
    a,b=[gray(sources[name][key]) for name in ("ir","vi")]
    rows={}
    for model, files in candidates.items():
        f=gray(files[key])
        assert a.shape==b.shape==f.shape,(model,key)
        x,y,z=[arr.astype(np.float32) for arr in (a,b,f)]
        if model=="author":
            ta,tb,tf=[torch.from_numpy(arr) for arr in (x,y,z)]
            with np.errstate(divide="ignore",invalid="ignore"):
                base=[mi(a,f)+mi(b,f),float(VIF_function(ta,tb,tf)),
                      float(Qabf_function(*(arr.astype(np.float64) for arr in (a,b,f)))),
                      float(Qy_function(ta,tb,tf))]
        else:
            base=saved[model][key]
        try:
            niqe_value=niqe(z)
        except ValueError as exc:
            niqe_value=None
            print(f"{model}/{key} NIQE undefined: {exc}",flush=True)
        rows[model]=[*base,SSIM_function(x,y,z),niqe_value,noref.brisque(z)]
    return key,rows

out=output/"conventional"
out.mkdir(parents=True,exist_ok=True)
columns+=["SSIM","NIQE","BRISQUE"]
keys=sorted(sources["ir"])
print("Running conventional scores on 300 pairs",flush=True)
records={}
journal=out/"scores.jsonl"
with torch.inference_mode(), ProcessPoolExecutor(max_workers=16) as pool, journal.open("w") as handle:
    for i,(key,rows) in enumerate(pool.map(score,keys,chunksize=1),1):
        records[key]=rows
        handle.write(json.dumps((key,rows))+"\n")
        handle.flush()
        if i==1 or i%25==0:
            print(f"Conventional {i}/300",flush=True)
summary={}
for name in candidates:
    matrix=np.asarray([records[key][name] for key in keys],dtype=float)
    assert matrix.shape==(300,len(columns)) and np.isfinite(np.delete(matrix,5,axis=1)).all()
    with (out/f"{name}.csv").open("w",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(("id",*columns))
        writer.writerows((key,*records[key][name]) for key in keys)
    summary[name]=dict(means=dict(zip(columns,np.nanmean(matrix,axis=0).tolist())),
                       coverage=dict(zip(columns,np.isfinite(matrix).sum(axis=0).tolist())))
(out/"summary.json").write_text(json.dumps(dict(n=300,methods=summary),indent=2)+"\n")
print(json.dumps(summary,indent=2),flush=True)
