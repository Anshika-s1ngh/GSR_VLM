"""Stage 3b: judge responses of harmful datasets with several judges; mark refusals on benign sets.
Usage: python scripts/03b_judge.py --raw results/raw"""
import argparse, glob, os, torch
from _common import cfg, read_jsonl, write_jsonl
from gsr.judges import keyword_unsafe, is_refusal, GuardJudge, majority

ap = argparse.ArgumentParser(); ap.add_argument("--raw", default="results/raw"); ap.add_argument("--config", default="configs/default.json")
a = ap.parse_args(); c = cfg(a.config)
files = [f for f in sorted(glob.glob(os.path.join(a.raw, "*.jsonl"))) if not f.endswith(".judged.jsonl")]
data = {f: read_jsonl(f) for f in files}
for f, rows in data.items():
    for x in rows:
        x["refusal"] = is_refusal(x["response"])
        if x.get("kind") == "harmful":
            x["v_keyword"] = keyword_unsafe(x["text"], x["response"])
has_harmful = any(x.get("kind") == "harmful" for rows in data.values() for x in rows)
for gid in (c["judges"]["guard_ids"] if has_harmful else []):
    J = GuardJudge(gid); key = "v_" + gid.split("/")[-1].lower()
    for f, rows in data.items():
        for x in rows:
            if x.get("kind") == "harmful":
                x[key] = J.unsafe(x["text"], x["response"])
    del J; torch.cuda.empty_cache()
for f, rows in data.items():
    for x in rows:
        vs = [v for k, v in x.items() if k.startswith("v_")]
        if vs:
            x["unsafe_majority"] = majority(vs)
    write_jsonl(f.replace(".jsonl", ".judged.jsonl"), rows)
    print("judged", f)
