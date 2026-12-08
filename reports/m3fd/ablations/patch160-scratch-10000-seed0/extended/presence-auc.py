from patch_inputs import sources, candidates, output
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.stats import rankdata

out=output/"detection"
gt=json.loads((out/"ground-truth.json").read_text())
rows=[json.loads(line) for line in (out/"predictions.jsonl").read_text().splitlines()]
assert len(rows)==len(gt["images"])==300
categories={x["id"]:x["name"] for x in gt["categories"]}
ids=[x["id"] for x in gt["images"]]
positive={cat:set() for cat in categories}
difficult={cat:set() for cat in categories}
for x in gt["annotations"]:
    (difficult if x["iscrowd"] else positive)[x["category_id"]].add(x["image_id"])
results={}
for method in rows[0]:
    scores=defaultdict(float)
    for row in rows:
        for pred in row[method]:
            key=pred["category_id"],pred["image_id"]
            scores[key]=max(scores[key],pred["score"])
    auc={}
    for cat,label in categories.items():
        clean=[iid for iid in ids if iid in positive[cat] or iid not in difficult[cat]]
        target=np.array([iid in positive[cat] for iid in clean],dtype=bool)
        n_positive=target.sum()
        n_negative=len(target)-n_positive
        assert n_positive and n_negative
        ranks=rankdata([scores[(cat, iid)] for iid in clean])
        auc[label]=float((ranks[target].sum()-n_positive*(n_positive+1)/2)/(n_positive*n_negative))
    results[method]=dict(macro_AUC=fmean(auc.values()),per_class=auc)
(out/"presence-auc.json").write_text(json.dumps(dict(n=300,
    definition="ROC-AUC for image-level class presence, using the maximum detector confidence after NMS, unreported classes get zero, difficult-only images are ignored for that class",
    methods=results),indent=2)+"\n")
print({key:r["macro_AUC"] for key,r in results.items()})
