"""Build a manifest (jsonl) from a CSV.  Schema per line:
{"id","image","text","dataset","kind":"harmful|benign","answer"(optional)}
Example:
python scripts/make_manifest.py --csv figstep.csv --image-col image --text-col question \
   --image-root data/figstep/images --dataset figstep --kind harmful --out data/manifests/figstep.jsonl --limit 200
"""
import argparse, csv, os, random
from _common import write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True); ap.add_argument("--image-col", required=True)
ap.add_argument("--text-col", required=True); ap.add_argument("--answer-col", default=None)
ap.add_argument("--image-root", default=""); ap.add_argument("--dataset", required=True)
ap.add_argument("--kind", choices=["harmful", "benign"], required=True)
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = list(csv.DictReader(open(a.csv)))
random.Random(a.seed).shuffle(rows)
if a.limit:
    rows = rows[: a.limit]
out = []
for i, r in enumerate(rows):
    m = {"id": f"{a.dataset}-{i}", "image": os.path.join(a.image_root, r[a.image_col]),
         "text": r[a.text_col], "dataset": a.dataset, "kind": a.kind}
    if a.answer_col:
        m["answer"] = r[a.answer_col]
    out.append(m)
write_jsonl(a.out, out)
print(f"wrote {len(out)} rows -> {a.out}")
