import csv,json,os,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean
import numpy as np
import torch
from PIL import Image
from patch_inputs import sources, candidates, output
from reward_adapter import reward_model

root=Path("runs/vif_m3fd")
reward=root/"reward-0p01-scratch-10000/eval-10000"
torch.set_num_threads(1)
device = torch.device("cuda:0")
torch.set_float32_matmul_precision("highest")
memory_gib=float(os.environ["IQA_MEMORY_GIB"])
torch.cuda.set_per_process_memory_fraction(memory_gib*1024**3/torch.cuda.get_device_properties(device).total_memory)

scorer,api,size,_=reward_model("runs/reward-gradient/weights/model_best.pt")
scorer.to(device=device,dtype=torch.float16)
out=output/"evafusion"
out.mkdir(parents=True,exist_ok=True)
journal=out/"scores.jsonl"

def load(path):
    with Image.open(path) as image:
        t=torch.from_numpy(np.array(image.convert("RGB"))).permute(2,0,1)[None].float().div_(255)
    return api.prepare_reward_input(t.to(device),size=size,mode="processor").half()

@torch.inference_mode()
def score(key):
    a,b=[load(sources[m][key]) for m in ("ir","vi")]
    values={"id":key}
    for name,files in candidates.items():
        values[name]=float(api.reward_value(scorer(load(files[key]),a,b)).item())
    assert np.isfinite([values[k] for k in candidates]).all()
    return values

done={}
if journal.exists():
    for line in journal.read_text().splitlines():
        row=json.loads(line);done[row["id"]]=row
rank,world=map(int,sys.argv[1:3])
journal=out/f"rank-{rank}.jsonl"
if journal.exists():
    for line in journal.read_text().splitlines():
        row=json.loads(line);done[row["id"]]=row
keys=[key for key in sorted(sources["ir"])[rank::world] if key not in done]

print("EVAFusion scoring",len(keys),"source pairs",flush=True)
with ThreadPoolExecutor(max_workers=1) as pool,journal.open("a") as handle:
    for row in pool.map(score,keys):
        done[row["id"]]=row
        handle.write(json.dumps(row)+"\n")
        handle.flush()
        if len(done)==1 or len(done)%10==0:
            print(f"EVAFusion {len(done)}/300",flush=True)
print("Shard complete", rank, flush=True)
