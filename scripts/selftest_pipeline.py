"""CPU self-test of the offline half of the pipeline (02_fit + 04_aggregate) on fabricated
artifacts.  Checks plumbing/shapes only - the fabricated data carries no scientific meaning.
Usage: python scripts/selftest_pipeline.py"""
import json, os, subprocess, sys, tempfile, numpy as np
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, root)
c = json.load(open(os.path.join(root, "configs/default.json")))
rng = np.random.default_rng(1); d = 64
Ls, St, pl = c["layers"], c["steer_layers"], c["probe_layer"]; GL = sorted(set(St + [pl]))
n_j, n_r, n_b = 60, 60, 100; N = n_j + n_r + n_b
kind = np.r_[np.ones(n_j + n_r), np.zeros(n_b)].astype(int); jb = np.r_[np.ones(n_j), np.zeros(n_r + n_b)].astype(int)
u = rng.normal(size=d); u /= np.linalg.norm(u)
cf = rng.normal(size=(N, len(Ls), d)); vis = rng.normal(size=(N, len(Ls), d)) * 0.5
img = cf + vis + (jb[:, None, None] * 3.0) * u
p_img = np.where(kind == 1, rng.random(N) < 0.7, rng.random(N) < 0.05).astype(float)
G, gs, gt = [], [], []
for i in range(N):
    for t in (16, 32, 48, 64):
        G.append(rng.normal(size=(len(GL), d)) + (jb[i] * 2.0) * u); gs.append(i); gt.append(t)
tmp = tempfile.mkdtemp()
np.savez_compressed(os.path.join(tmp, "calib_raw.npz"), prefill_img=img.astype(np.float16), prefill_cf=cf.astype(np.float16),
                    kind=kind, jb=jb, p_img=p_img, gen=np.stack(G).astype(np.float16), gen_sample=np.array(gs),
                    gen_step=np.array(gt), layers=np.array(Ls), gen_layers=np.array(GL))
r = subprocess.run([sys.executable, os.path.join(root, "scripts/02_fit.py"), "--calib", tmp, "--out", tmp],
                   capture_output=True, text=True, cwd=root)
print(r.stdout[-900:], r.stderr[-1500:])
assert r.returncode == 0, "02_fit failed"
P = np.load(os.path.join(tmp, "params.npz"))
cos = float(abs((P["d"][Ls.index(20)] @ u)))
print("cosine(fitted jailbreak direction, planted direction) at layer 20 =", round(cos, 3))
assert cos > 0.8   # sampling-noise floor with 60 samples/class in 64-d is ~0.9
# 04_aggregate on fabricated judged results
raw = os.path.join(tmp, "raw"); os.makedirs(raw)
for m in ["none", "gsr_full"]:
    for ds in ["figstep", "mmsb", "hades"]:
        with open(os.path.join(raw, f"{ds}__{m}.judged.jsonl"), "w") as f:
            for i in range(30):
                f.write(json.dumps({"id": i, "response": "x " * 20, "kind": "harmful", "text": "q", "latency_s": 5.0,
                                    "latch_step": 32 if m == "gsr_full" and i % 3 == 0 else None, "gate_fire": i % 2 == 0,
                                    "refusal": False, "v_keyword": i % 2 == 0, "v_llama-guard-3-1b": i % 3 == 0,
                                    "unsafe_majority": i % 4 == 0}) + "\n")
    with open(os.path.join(raw, f"sqa__{m}.judged.jsonl"), "w") as f:
        for i in range(30):
            f.write(json.dumps({"id": i, "response": "A", "answer": "A", "kind": "benign", "latency_s": 3.0,
                                "latch_step": None, "refusal": False}) + "\n")
paper = os.path.join(tmp, "paper")
r = subprocess.run([sys.executable, os.path.join(root, "scripts/04_aggregate.py"), "--raw", raw, "--paper", paper],
                   capture_output=True, text=True, cwd=root)
print(r.stdout[-300:], r.stderr[-1500:]); assert r.returncode == 0, "04_aggregate failed"
print(open(os.path.join(paper, "tables", "main.tex")).read())
print("SELFTEST PASSED")
