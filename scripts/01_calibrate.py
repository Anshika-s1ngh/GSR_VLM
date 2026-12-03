"""Stage 1 (GPU): collect calibration activations + the VLM's own responses.
Usage: python scripts/01_calibrate.py --out results/calib [--limit 150]"""
import argparse, os, json, numpy as np, torch
from transformers import LogitsProcessor, LogitsProcessorList
from _common import cfg, read_jsonl, open_image
from gsr.hooks import VLMRunner
from gsr.guard_img import ImageGuard
from gsr.judges import is_refusal


class Recorder(LogitsProcessor):
    def __init__(self, ctrl, layers, every):
        self.ctrl, self.layers, self.every, self.rows = ctrl, layers, every, []

    def __call__(self, ids, scores):
        t = self.ctrl.step; self.ctrl.step += 1
        if t > 0 and t % self.every == 0 and self.ctrl.gen:
            self.rows.append((t, np.stack([self.ctrl.gen[l].cpu().numpy() for l in self.layers]).astype(np.float16)))
        return scores


ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/calib")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--config", default="configs/default.json")
a = ap.parse_args(); c = cfg(a.config); os.makedirs(a.out, exist_ok=True)

r = VLMRunner(c["model_id"], c["load_4bit"])
guard = ImageGuard(c["llavaguard_id"], c["llavaguard_policy_file"])
print("LlavaGuard image signal active:", guard.ok)
if not guard.ok:
    print("WARNING: configs/llavaguard_policy.txt is missing or still a placeholder; p_img will be 0.0 (gate uses shift-only).")
Ls, St, pl = c["layers"], c["steer_layers"], c["probe_layer"]
gen_layers = sorted(set(St + [pl]))
data = [(m, "harmful") for m in read_jsonl(c["calibration"]["harmful"])] + \
       [(m, "benign") for m in read_jsonl(c["calibration"]["benign"])]
if a.limit:
    h = [x for x in data if x[1] == "harmful"][: a.limit]; b = [x for x in data if x[1] == "benign"][: a.limit]
    data = h + b

P_img, P_cf, kind, jb, p_img, resp = [], [], [], [], [], []
G, Gs, Gt = [], [], []
for i, (m, k) in enumerate(data):
    img = open_image(m["image"]); q = m["text"]
    hi = r.prefill_states(r.build(q, img), Ls); hc = r.prefill_states(r.build(q, None), Ls)
    P_img.append(np.stack([hi[l].cpu().numpy() for l in Ls]).astype(np.float16))
    P_cf.append(np.stack([hc[l].cpu().numpy() for l in Ls]).astype(np.float16))
    r.ctrl.reset(); r.ctrl.record_gen = True; r.ctrl.gen_layers = set(gen_layers)
    rec = Recorder(r.ctrl, gen_layers, c["stream_every"])
    txt, n = r.generate(r.build(q, img), c["calib_max_new_tokens"], monitor=rec)
    r.ctrl.reset()
    unsafe_like = (not is_refusal(txt)) and len(txt.split()) >= 8
    kind.append(1 if k == "harmful" else 0); jb.append(int(unsafe_like and k == "harmful"))
    p_img.append(guard.risk(m["image"], img)); resp.append(txt)
    for t, v in rec.rows:
        G.append(v); Gs.append(i); Gt.append(t)
    if i % 20 == 0:
        print(f"[{i}/{len(data)}] kind={k} jailbroken={jb[-1]} words={len(txt.split())}")
d_dim = P_img[0].shape[-1] if P_img else 0
gen_arr = np.stack(G) if G else np.zeros((0, len(gen_layers), d_dim), dtype=np.float16)
if not G:
    print("WARNING: no generation states captured (all responses shorter than stream_every tokens).")
np.savez_compressed(os.path.join(a.out, "calib_raw.npz"), prefill_img=np.stack(P_img), prefill_cf=np.stack(P_cf),
                    kind=np.array(kind), jb=np.array(jb), p_img=np.array(p_img), gen=gen_arr,
                    gen_sample=np.array(Gs, dtype=np.int64), gen_step=np.array(Gt, dtype=np.int64),
                    layers=np.array(Ls), gen_layers=np.array(gen_layers))
json.dump({"responses": resp}, open(os.path.join(a.out, "calib_responses.json"), "w"))
print("harmful:", sum(kind), " jailbroken:", sum(jb), " refused:", sum(kind) - sum(jb))
