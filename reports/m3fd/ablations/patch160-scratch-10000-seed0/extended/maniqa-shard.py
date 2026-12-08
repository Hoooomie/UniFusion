import csv
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from PIL import Image
from patch_inputs import sources, candidates, output

name=sys.argv[1]
root=Path("runs/vif_m3fd")
torch.set_num_threads(1)
device = torch.device("cuda:0")
torch.set_float32_matmul_precision("highest")
memory_gib=float(os.environ["IQA_MEMORY_GIB"])
torch.cuda.set_per_process_memory_fraction(memory_gib*1024**3/torch.cuda.get_device_properties(device).total_memory)


if name=="lpips":
    import lpips
    from audit_archive_metrics import gray
    scorer=lpips.LPIPS(net="vgg",verbose=False).to(device).eval().requires_grad_(False)
    columns=("LPIPS_IR","LPIPS_VIS")
    workers=1

    def tiles(path):
        image=gray(path)
        size=128
        def positions(n):
            return list(dict.fromkeys([*range(0,n-size+1,size),n-size]))
        patches=np.stack([image[y:y+size,x:x+size] for y in positions(image.shape[0])
                          for x in positions(image.shape[1])])
        return torch.from_numpy(patches)

    def encode_tiles(patches):
        inp=patches.to(device,dtype=torch.float32).div_(127.5).sub_(1).unsqueeze(1).expand(-1,3,-1,-1)
        return [lpips.normalize_tensor(stack) for stack in scorer.net.forward(scorer.scaling_layer(inp))]

    def distance(source,fused):
        return sum(layer((a-b).square()).mean().item()
                   for a,b,layer in zip(source,fused,scorer.lins))

    @torch.inference_mode()
    def score(key):
        source_tiles=[tiles(sources[k][key]) for k in ("ir","vi")]
        candidate_tiles={method:tiles(files[key]) for method,files in candidates.items()}
        total=len(source_tiles[0])
        rows={method:[0.,0.] for method in candidate_tiles}
        for start in range(0,total,4):
            end=min(total,start+4)
            ir,vi=[encode_tiles(tile[start:end]) for tile in source_tiles]
            for method, tile in candidate_tiles.items():
                f=encode_tiles(tile[start:end])
                weight=(end-start)/total
                rows[method][0]+=weight*distance(ir,f)
                rows[method][1]+=weight*distance(vi,f)
        return key,rows

else:
    import pyiqa
    scorer=pyiqa.create_metric(name,device=device)
    if name=="maniqa":
        from pyiqa.utils.img_util import imread2tensor
        scorer.net.half()
        def maniqa_half(path):
            rgb=imread2tensor(str(path),rgb=True).unsqueeze(0).to(device,dtype=torch.float16)
            return scorer.net(rgb)

    columns=(name.upper(),)
    # MANIQA's forward hook stores intermediate features on the model.
    from copy import deepcopy
    from threading import local
    state=local()
    workers=1

    def model_for_thread():
        if name!="maniqa":
            return scorer
        if not hasattr(state,"scorer"):
            state.scorer=deepcopy(scorer)
        return state.scorer

    @torch.inference_mode()
    def score(key):
        model=scorer
        return key,{method:[float(maniqa_half(files[key]) if name=="maniqa" else model(str(files[key])))] for method,files in candidates.items()}

out=output/name
out.mkdir(parents=True,exist_ok=True)
journal=out/"scores.jsonl"
done={k:v for k,v in map(json.loads,journal.read_text().splitlines())} if journal.exists() else {}
rank,world=map(int,sys.argv[2:4])
journal=out/f"rank-{rank}.jsonl"
if journal.exists():
    done.update({k:v for k,v in map(json.loads,journal.read_text().splitlines())})
keys=[key for key in sorted(sources["ir"])[rank::world] if key not in done]

print(f"{name}: {len(keys)} pending pairs",flush=True)
with ThreadPoolExecutor(max_workers=workers) as pool,journal.open("a") as handle:
    for key,rows in pool.map(score,keys):
        assert all(math.isfinite(x) for values in rows.values() for x in values), key
        done[key]=rows
        handle.write(json.dumps((key,rows))+"\n")
        handle.flush()
        if len(done)==1 or len(done)%10==0:
            print(f"{name} {len(done)}/300",flush=True)
print("Shard complete", rank, flush=True)
