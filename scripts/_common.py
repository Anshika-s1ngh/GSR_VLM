import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def cfg(path="configs/default.json"):
    return json.load(open(path))


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def write_jsonl(p, rows):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def open_image(path):
    from PIL import Image
    return Image.open(path).convert("RGB")
