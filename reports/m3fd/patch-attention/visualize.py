from pathlib import Path
from itertools import product
import hashlib
import json
import sys
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as recompute

from models.network_dinov3 import DinoFusion
from models.network_dinov3_joint import load_dino_backbone

root = Path('runs/vif_m3fd')
out = root / 'patch-attention'
checkpoint = Path('checkpoints/m3fd3690-xattn-bilevel-rec4-in8e-4-out2e-4-r4to1-10k-s0-G.pth')
device = 'cuda:0'
model = DinoFusion(extractor=load_dino_backbone(), embed_dim=64, in_chans=3, img_range=1., rec_depth=4)
model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
model.eval().requires_grad_(False).to(device)
layers = [2, 5, 8, 11]
config = dict(checkpoint=str(checkpoint), sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              blocks_zero_based=layers, patch=16, fusion_blocks=list(range(4)),
              precision='FP32', tiles=[6, 8])
dino_only='--dino-only' in sys.argv
summary=json.loads((out/'results.json').read_text())['scenes'] if dino_only else {}

def array(x):
    return x.detach().float().cpu().numpy()

def normal(x):
    s = np.nanpercentile(np.abs(x), 99)
    return np.clip(x / max(s, 1e-12), 0, 1)

def emit(fig, name):
    fig.savefig(out / name, dpi=135, bbox_inches='tight')
    plt.close(fig)

def tile_slices(h, w):
    ys, xs = np.linspace(0, h, 7, dtype=int), np.linspace(0, w, 9, dtype=int)
    return [(slice(ys[i],ys[i+1]),slice(xs[j],xs[j+1])) for i,j in product(range(6),range(8))]

def replace_tile(feature, tile):
    sy,sx = tile
    h,w=feature.shape[-2:]
    y0,y1,x0,x1=sy.start,sy.stop,sx.start,sx.stop
    py0,py1,px0,px1=max(0,y0-8),min(h,y1+8),max(0,x0-8),min(w,x1+8)
    ring=feature[...,py0:py1,px0:px1]
    area=(py1-py0)*(px1-px0)-(y1-y0)*(x1-x0)
    mean=(ring.sum((-2,-1),keepdim=True)-feature[...,sy,sx].sum((-2,-1),keepdim=True))/area
    changed=feature.clone()
    changed[...,sy,sx]=mean
    return changed

for key, box in {'00725':(517,230,747,673),'00000':(46,372,82,478)}.items():
    imgs=[]
    for branch in ('ir','vi'):
        with Image.open(Path('data/M3FD/test')/branch/f'{key}.png') as im:
            imgs.append(np.array(im.convert('RGB')))
    h,w=imgs[0].shape[:2]
    x0,y0,x1,y1=box
    roi=(slice(y0,y1),slice(x0,x1))
    target=((y0+y1)//32,(x0+x1)//32)
    fg_center=((x0+x1)//2,(y0+y1)//2)
    bg_center=(min(w-17,x1+64) if x1+64<w-16 else max(16,x0-64),fg_center[1])
    boxes=[]
    annotation=root/'m3fd-t1-four-dimension/detection-labels'/f'{key}.xml'
    for obj in ET.parse(annotation).findall('object'):
        boxes.append(tuple(int(obj.findtext('bndbox/'+axis)) for axis in ('xmin','ymin','xmax','ymax')))
    candidates=[(py,px) for py in range(h//16) for px in range(w//16)
                if all(px*16+16<=a or px*16>=c or py*16+16<=b or py*16>=d for a,b,c,d in boxes)]
    background=min(candidates,key=lambda p:(16*p[0]+8-bg_center[1])**2+(16*p[1]+8-bg_center[0])**2)
    tensors=[torch.from_numpy(im).to(device).permute(2,0,1)[None].float()/255 for im in imgs]
    maps={}
    attention_stats={}
    side=[0]
    grid=[None]
    prefix=1+model.extractor.n_storage_tokens
    patches=[target,background]
    handles=[]
    originals={}
    for layer in layers:
        block=model.extractor.blocks[layer]
        attn=block.attn
        original=attn.compute_attention
        originals[attn]=original
        def inspect(qkv,attn_bias=None,rope=None,*,module=attn, original=original, layer=layer):
            gh,gw=grid[0]
            _,n,_=qkv.shape
            q,k,_=qkv.reshape(1,n,3,module.num_heads,-1).unbind(2)
            q,k=q.transpose(1,2),k.transpose(1,2)
            if rope is not None:
                q,k=module.apply_rope(q,k,rope)
            qi=[0]+[prefix+py*gw+px for py,px in patches]
            prob=((q[:,:,qi]@k.transpose(-1,-2))*module.scale).softmax(-1)
            maps[side[0],layer,'attn']=array(prob[0,:,:,prefix:].mean(0)).reshape(3,gh,gw)
            return original(qkv,attn_bias,rope)
        attn.compute_attention=inspect
        def feature_hook(_,args,features,layer=layer):
            gh,gw=grid[0]
            tokens=F.normalize(model.extractor.norm(features[:,prefix:]),dim=-1)
            queried=[py*gw+px for py,px in patches]
            maps[side[0],layer,'cos']=array((tokens[:,queried]@tokens.transpose(-1,-2))[0]).reshape(2,gh,gw)
        handles.append(block.register_forward_hook(feature_hook))
    features=[]
    with torch.no_grad():
        for i,(t,adapter) in enumerate(zip(tensors,(model.dino_proessor_A,model.dino_proessor_B))):
            side[0]=i
            x=(model.check_image_size(t)-model.mean.to(t))*model.img_range
            grid[0]=(x.shape[-2]//16,x.shape[-1]//16)
            features.append(adapter(x))
        reference_feats=model.encode(*tensors)
        assert all(torch.equal(a,b) for a,b in zip(features,reference_feats))
    for mod,fn in originals.items(): mod.compute_attention=fn
    for hook in handles: hook.remove()
    fig, axes=plt.subplots(8,6,figsize=(16,18),layout='constrained')
    for i in range(2):
        for j,layer in enumerate(layers):
            ax=axes[i*4+j]
            gh,gw=maps[i,layer,'attn'].shape[-2:]
            ax[0].imshow(imgs[i])
            for (py,px),color in zip(patches,('red','cyan')):
                ax[0].add_patch(Rectangle((px*16,py*16),16,16,fill=False,edgecolor=color,linewidth=1.5))
            ax[0].set_title(f'{"IR" if i==0 else "VIS"} L{layer+1}')
            for panel,(a,m,title) in enumerate(zip(ax[1:],[*maps[i,layer,'attn'],*maps[i,layer,'cos']],
                                 ('CLS attention','Person attention','Background attention','Person cosine','Background cosine'))):
                if panel:
                    py,px=patches[(panel-1)%2]
                    m=m.copy()
                    m[py,px]=np.nan
                    a.add_patch(Rectangle((px-.5,py-.5),1,1,fill=False,edgecolor='lime',linewidth=.8))
                if title.endswith('cosine'):
                    a.imshow(m,cmap='coolwarm',vmin=-1,vmax=1,interpolation='nearest')
                else:
                    a.imshow(normal(m),cmap='inferno',vmin=0,vmax=1,interpolation='nearest')
                a.set_title(title)
            for a in ax:a.axis('off')
            yy,xx=np.mgrid[:gh,:gw]
            mask=(xx*16+8>=x0)&(xx*16+8<x1)&(yy*16+8>=y0)&(yy*16+8<y1)
            aa=maps[i,layer,'attn'].copy()
            for query,(py,px) in enumerate(patches,1):
                aa[query,py,px]=0
            attention_stats[f'{i}/{layer+1}']=[float(a[mask].sum()/a.sum()) for a in aa]
    emit(fig,f'{key}-dino.jpg')
    if dino_only:
        summary[key]['patch_token_mass_within_roi']=attention_stats
        continue

    stage={}
    matrices={}
    handles=[]
    modules={}
    for branch in ('A','B'):
        for idx in range(4):
            name=f'{branch}{idx}'
            mod=getattr(model,f'crossformer_{name}')
            modules[name]=mod
            def qk(m,args,name=name):
                with torch.no_grad():
                    q=m.q_dwconv(m.q(args[0])).reshape(1,m.num_heads,8,-1)
                    k=m.kv_dwconv(m.kv(args[1])).chunk(2,dim=1)[0].reshape_as(q)
                    a=((F.normalize(q,dim=-1)@F.normalize(k,dim=-1).transpose(-2,-1))*m.temperature).softmax(-1)
                    matrices[name]=array(a[0])
            def save(m,args,output,name=name):
                stage[name]=output
            handles.extend((mod.attn.register_forward_pre_hook(qk),mod.register_forward_hook(save)))
    x,y=[t.detach().requires_grad_(True) for t in features]
    recomputed = {module: module.forward for module in [*modules.values(), model.former_last]}
    for module,forward in recomputed.items():
        module.forward=lambda *args, forward=forward: recompute(forward,*args,use_reentrant=False)
    fused=model.fuse(x,y)[...,:h,:w]
    luminance=fused.new_tensor([.299,.587,.114])[None,:,None,None]
    objective=(fused[...,roi[0],roi[1]]*luminance).sum(1).mean()
    gradients=torch.autograd.grad(objective,list(stage.values()))
    saliency={k:array((v*g).abs().sum(1)[0,:h,:w]) for (k,v),g in zip(stage.items(),gradients)}
    for hook in handles: hook.remove()
    for module,forward in recomputed.items(): module.forward=forward
    base=fused.detach()
    del fused, gradients, stage, objective, x, y
    torch.cuda.empty_cache()
    assert torch.isfinite(base).all()
    def delta(pred):
        return float((pred[...,roi[0],roi[1]]-base[...,roi[0],roi[1]]).abs().mean())
    tiles=tile_slices(h,w)
    stats={}
    with torch.no_grad():
        fig,axes=plt.subplots(2,4,figsize=(13,6),layout='constrained')
        for i,ax in enumerate(axes):
            response=array(features[i].square().mean(1).sqrt()[0,:h,:w])
            scores=[]
            for tile in tiles:
                pair=list(features)
                pair[i]=replace_tile(pair[i],tile)
                scores.append(delta(model.fuse(*pair)[...,:h,:w]))
            activity=[float(response[tile].mean()) for tile in tiles]
            rho=float(spearmanr(activity,scores).statistic)
            stats['IR' if i==0 else 'VIS']=dict(rho=rho,top_tile=int(np.argmax(scores)),
                max_roi_delta=max(scores),median_roi_delta=float(np.median(scores)))
            ax[0].imshow(imgs[i])
            ax[0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='red',linewidth=1.5))
            ax[1].imshow(normal(response),cmap='inferno',vmin=0,vmax=1)
            mesh=ax[2].imshow(np.array(scores).reshape(6,8),cmap='magma',vmin=0)
            fig.colorbar(mesh,ax=ax[2],shrink=.6)
            ax[3].imshow(array(base[0].permute(1,2,0)).clip(0,1))
            for a,title in zip(ax,('Source and output ROI','Adapter channel RMS','Tile occlusion: ROI MAE','Fused output')):
                a.set_title(title)
                a.axis('off')
        emit(fig,f'{key}-adapter.jpg')

        fig,axes=plt.subplots(8,8,figsize=(15,15),layout='constrained')
        fig2,axes2=plt.subplots(2,4,figsize=(13,6),layout='constrained')
        interventions={}
        for i,name in enumerate(modules):
            for head,ax in enumerate(axes[i]):
                ax.imshow(matrices[name][head],cmap='viridis',vmin=0,vmax=1)
                ax.set_title(f'{name} h{head+1}')
                ax.set_xticks([]);ax.set_yticks([])
            a=axes2.flat[i]
            a.imshow(normal(saliency[name]),cmap='inferno',vmin=0,vmax=1)
            a.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='cyan',linewidth=1))
            a.set_title(name+' | grad × activation')
            a.axis('off')
            tile_score=[float(saliency[name][ts].mean()) for ts in tiles]
            results={}
            for label,index in [('high',int(np.argmax(tile_score))),('low',int(np.argmin(tile_score)))]:
                for candidate in sorted(range(48),key=lambda j:tile_score[j]):
                    if label=='low' and all((sl.stop-sl.start)==(other.stop-other.start) for sl,other in zip(tiles[candidate],tiles[results['high']['tile']])):
                        index=candidate
                        break
                hook=modules[name].register_forward_hook(lambda m,args,z:replace_tile(z,tiles[index]))
                try: effect=delta(model.fuse(*features)[...,:h,:w])
                finally: hook.remove()
                results[label]=dict(tile=index,roi_delta=effect)
            interventions[name]=results
        emit(fig,f'{key}-channel.jpg')
        emit(fig2,f'{key}-spatial.jpg')
    summary[key]=dict(size=[w,h],grid=list(grid[0]),roi=box,person_patch=target,background_patch=background,
                      patch_token_mass_within_roi=attention_stats,adapter=stats,fusion=interventions)
    (out/'results.json').write_text(json.dumps(dict(protocol=config,scenes=summary),indent=2)+'\n')
    print(key,stats,flush=True)

if dino_only:
    (out/'results.json').write_text(json.dumps(dict(protocol=config,scenes=summary),indent=2)+'\n')
