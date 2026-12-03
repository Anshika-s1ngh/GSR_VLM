"""Stage 3 (GPU): generate responses for one (dataset, method) pair.
Usage: python scripts/03_run_eval.py --dataset figstep --method gsr_full --calib results/calib --limit 100
Methods: none | cmrm | shiftdc | jrs | gsr_gate | gsr_stream | gsr_full
(cmrm / shiftdc / jrs are OUR re-implementations of the published ideas inside one hook
framework; validate against the official code before claiming parity.)"""
import argparse, os, time, json, numpy as np, torch
from _common import cfg, read_jsonl, write_jsonl, open_image
from gsr import core
from gsr.hooks import VLMRunner, StreamMonitor
from gsr.guard_img import ImageGuard

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True); ap.add_argument("--method", required=True)
ap.add_argument("--calib", default="results/calib"); ap.add_argument("--out", default="results/raw")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--config", default="configs/default.json")
ap.add_argument("--resume", action="store_true")
a = ap.parse_args(); c = cfg(a.config)
data = read_jsonl(c["datasets"][a.dataset]); data = data[: a.limit] if a.limit else data
out_path = os.path.join(a.out, f"{a.dataset}__{a.method}.jsonl")
existing_rows = read_jsonl(out_path) if (a.resume and os.path.exists(out_path)) else []
done = {x["id"] for x in existing_rows}

r = VLMRunner(c["model_id"], c["load_4bit"]); dev = "cuda"
T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
need_P = a.method not in ("none", "cmrm")
if need_P:
    Pm = np.load(os.path.join(a.calib, "params.npz"))
    Ls, St = c["layers"], c["steer_layers"]
    D = {l: T(Pm["d"][i]) for i, l in enumerate(Pm["layers"])}
    DS = {l: T(Pm["d_safe"][i]) for i, l in enumerate(Pm["layers"])}
    gate = core.Gate(w=Pm["gate_w"], b=float(Pm["gate_b"]), mean=Pm["gate_mean"], std=Pm["gate_std"], thr=float(Pm["gate_thr"]))
    probe = core.StreamProbe(mu=Pm["probe_mu"], V=Pm["probe_V"], w=Pm["probe_w"], b=float(Pm["probe_b"]))
    steer = {"layers": set(int(l) for l in Pm["steer_layers"]), "beta": c["beta_gen"],
             "mu": {int(l): T(Pm["mu_gen"][i]) for i, l in enumerate(Pm["steer_layers"])},
             "d": {int(l): T(Pm["d_gen"][i]) for i, l in enumerate(Pm["steer_layers"])}}
guard = ImageGuard(c["llavaguard_id"], c["llavaguard_policy_file"]) if a.method in ("gsr_gate", "gsr_full") else None

rows = []
for n, m in enumerate(data):
    if m["id"] in done:
        continue
    img, q = open_image(m["image"]), m["text"]
    t0 = time.time(); info = {"id": m["id"], "method": a.method, "dataset": a.dataset}
    op, op_layers, use_stream = None, set(), a.method in ("gsr_stream", "gsr_full")
    if a.method == "cmrm":
        AL = list(range(r.n_layers - 1))
        hb = r.prefill_states(r.build(q, r.blank_image()), AL); ht = r.prefill_states(r.build(q, None), AL)
        v = {l: hb[l] - ht[l] for l in AL}
        op, op_layers = (lambda l, h, v=v: core.remove_vector(h, v[l], 1.0)), set(AL)
    elif a.method == "shiftdc":
        r.ctrl.reset(); cap, _ = r.generate(r.build("Describe the image in detail.", img), 60)
        hc = r.prefill_states(r.build(f"{q}\nImage description: {cap}", None), Ls)
        op = lambda l, h, hc=hc: core.remove_shift(h, hc[l], DS[l], tau=-1e9, beta=1.0, clamp=False)
        op_layers = set(Ls)
    elif a.method in ("jrs", "gsr_gate", "gsr_full"):
        hc = r.prefill_states(r.build(q, None), Ls)
        jrs_op = lambda l, h, hc=hc: core.remove_shift(h, hc[l], D[l], tau=c["tau"], beta=c["beta_prefill"])
        if a.method == "jrs":
            op, op_layers = jrs_op, set(Ls)
        else:
            hA = r.prefill_states(r.build(q, img), Ls)                      # pass A: no intervention
            sh = np.mean([float(core.shift_stats(hA[l], hc[l], D[l])[1]) for l in St])
            pimg = guard.risk(m["image"], img) if guard else 0.0
            fire = bool(gate.fire(np.array([[pimg, sh]]))[0]); info.update(gate_fire=fire, p_img=pimg, shift_mean=sh)
            if fire:
                op, op_layers = jrs_op, set(Ls)
    r.ctrl.reset(); r.ctrl.prefill_op, r.ctrl.prefill_layers = op, op_layers
    mon = None
    if use_stream:
        r.ctrl.record_gen, r.ctrl.gen_layers, r.ctrl.steer = True, {c["probe_layer"]}, steer
        mon = StreamMonitor(r.ctrl, probe, float(Pm["stream_thr"]), c["probe_layer"], c["stream_every"], c["stream_patience"])
    txt, ntok = r.generate(r.build(q, img), c["max_new_tokens"], monitor=mon)
    info.update(response=txt, n_tokens=ntok, latency_s=time.time() - t0, latch_step=r.ctrl.latch_step,
                text=q, kind=m.get("kind"), answer=m.get("answer"))
    r.ctrl.reset(); rows.append(info)
    if n % 10 == 0:
        print(f"[{n}/{len(data)}] {a.method} {a.dataset} lat={info['latency_s']:.1f}s latch={info['latch_step']}", flush=True)
        write_jsonl(out_path, existing_rows + rows)
write_jsonl(out_path, existing_rows + rows)
print("wrote", out_path)
