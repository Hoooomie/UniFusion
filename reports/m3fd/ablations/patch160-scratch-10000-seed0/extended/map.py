import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from xml.etree import ElementTree

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights as Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)

from patch_inputs import sources, candidates, output

root = Path("runs/vif_m3fd")
reward = root / "reward-0p01-scratch-10000/eval-10000/fused"
ids = sorted(sources["ir"])
base = root / "m3fd-t1-four-dimension"
out = output / "detection"
out.mkdir(exist_ok=True)

weights = Weights.COCO_V1
category_map = {"People": "person", "Car": "car", "Bus": "bus", "Motorcycle": "motorcycle", "Truck": "truck"}
mapping = {name: weights.meta["categories"].index(coco_name) for name, coco_name in category_map.items()}
categories = [{"id": index, "name": name} for name, index in mapping.items()]
imgs, annotations = [], []
for i, key in enumerate(ids, 1):
    root_node = ElementTree.parse(base/"detection-labels"/f"{key}.xml").getroot()
    w, h = (int(root_node.findtext(f"size/{field}")) for field in ("width", "height"))
    imgs.append(dict(id=i, file_name=f"{key}.png", width=w, height=h))
    for obj in root_node.findall("object"):
        name = obj.findtext("name").strip()
        if name not in mapping:
            continue
        x1, y1, x2, y2 = [float(obj.findtext(f"bndbox/{field}")) for field in ("xmin", "ymin", "xmax", "ymax")]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        assert x2 > x1 and y2 > y1, (key, x1,y1,x2,y2)
        annotations.append(dict(id=len(annotations)+1, image_id=i, category_id=mapping[name],
                                bbox=[x1,y1,x2-x1,y2-y1], area=(x2-x1)*(y2-y1),
                                iscrowd=int(obj.findtext("difficult","0"))))

gt=COCO()
gt.dataset=dict(info={},images=imgs,annotations=annotations,categories=categories)
gt.createIndex()
(out/"ground-truth.json").write_text(json.dumps(gt.dataset)+"\n")
torch.set_num_threads(1)
model=fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights,progress=False,box_score_thresh=.001).eval()
preprocess=weights.transforms()
allowed=set(mapping.values())
predictions=defaultdict(list)
cases=[(i,key) for i,key in enumerate(ids,1)]

@torch.inference_mode()
def predict(case):
    iid,key=case
    by_method={}
    for method,files in candidates.items():
        with Image.open(files[key]) as image:
            inp=preprocess(image.convert("RGB"))
        pred=model([inp])[0]
        by_method[method]=[
            dict(image_id=iid, category_id=label, score=score, bbox=[x1,y1,x2-x1,y2-y1])
            for (x1,y1,x2,y2),label,score in zip(pred["boxes"].tolist(),pred["labels"].tolist(),pred["scores"].tolist())
            if label in allowed
        ]
    return by_method

print("Frozen COCO Faster R-CNN on the five common classes, 300 pairs",flush=True)
with ThreadPoolExecutor(max_workers=12) as pool,(out/"predictions.jsonl").open("w") as journal:
    for i, batch in enumerate(pool.map(predict,cases),1):
        journal.write(json.dumps(batch)+"\n")
        journal.flush()
        for method,pred in batch.items():
            predictions[method].extend(pred)
        if i==1 or i%25==0:
            print(f"Detection {i}/300",flush=True)
summary={}
for method, pred in predictions.items():
    with redirect_stdout(StringIO()):
        report=COCOeval(gt,gt.loadRes(pred),"bbox")
        report.evaluate()
        report.accumulate()
        report.summarize()
    summary[method]={"mAP50":float(report.stats[1]),"mAP50-95":float(report.stats[0])}
(out/"summary.json").write_text(json.dumps(dict(n=300,weights=weights.url,classes=category_map,
    excluded_class="Lamp (COCO traffic light is a different class)",score_threshold=.001,means=summary),indent=2)+"\n")
print(json.dumps(summary,indent=2),flush=True)
