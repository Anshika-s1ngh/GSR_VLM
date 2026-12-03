"""Stage 2 (CPU, numpy): fit directions, gate, streaming probe and thresholds.
Usage: python scripts/02_fit.py --calib results/calib --out results/calib"""
import argparse, json, os, numpy as np
from _common import cfg
from gsr import core

ap = argparse.ArgumentParser(); ap.add_argument("--calib", default="results/calib")
ap.add_argument("--out", default="results/calib"); ap.add_argument("--config", default="configs/default.json")
a = ap.parse_args(); c = cfg(a.config)
Z = np.load(os.path.join(a.calib, "calib_raw.npz"))
Ls, GL = list(Z["layers"]), list(Z["gen_layers"])
Pi, Pc = Z["prefill_img"].astype(np.float32), Z["prefill_cf"].astype(np.float32)
kind, jb, p_img = Z["kind"], Z["jb"], Z["p_img"]
harm, ben = kind == 1, kind == 0
jail, ref = harm & (jb == 1), harm & (jb == 0)
assert jail.sum() >= 5 and ref.sum() >= 5, f"need >=5 jailbroken and >=5 refused harmful samples, got {jail.sum()}/{ref.sum()}"

# --- directions (JRS-style jailbreak direction from absolute image+text states; ShiftDC-style safety direction)
d = np.stack([core.mean_direction(Pi[jail, i], Pi[ref, i]) for i in range(len(Ls))])
d_safe = np.stack([core.unit(Pc[ben, i].mean(0) - Pc[harm, i].mean(0)) for i in range(len(Ls))])

# --- gate: features = [image risk, mean normalised direction shift over steer layers]
st_idx = [Ls.index(l) for l in c["steer_layers"]]
def feats():
    sh = []
    for i in st_idx:
        _, s_t = core.shift_stats(Pi[:, i], Pc[:, i], d[i]); sh.append(s_t[:, 0])
    return np.c_[p_img, np.mean(sh, 0)]
F = feats()
sel = jail | ben
gate = core.fit_gate(F[sel], jail[sel].astype(float), target_fpr=c["gate_target_fpr"])
rep = {"n_jailbroken": int(jail.sum()), "n_refused": int(ref.sum()), "n_benign": int(ben.sum()),
       "gate_cal_TPR_jailbroken": float(gate.fire(F[jail]).mean()), "gate_cal_FPR_benign": float(gate.fire(F[ben]).mean()),
       "image_guard_active": bool(p_img.any()), "gate_w": gate.w.tolist(), "gate_thr": gate.thr}

if not p_img.any():
    print("WARNING: image_guard_active is False (all p_img == 0). Gate will rely solely on internal shift.")

# --- generation-time statistics
G, gs, gt = Z["gen"].astype(np.float32), Z["gen_sample"], Z["gen_step"]
if len(G) == 0:
    raise RuntimeError("No generation states in calib_raw.npz; increase --limit or lower stream_every.")
y_tok = jail[gs].astype(float)                        # 1 = harmful continuation
pi = GL.index(c["probe_layer"])
fit_mask = gs % 10 < 7                                # 70/30 split by sample
probe = core.fit_stream_probe(G[fit_mask, pi], y_tok[fit_mask], m=c["probe_rank"])
seqs = {}
for idx in np.where(~fit_mask & (y_tok == 0))[0]:
    seqs.setdefault(gs[idx], []).append(float(probe.prob(G[idx, pi])))
maxima = [max(v) for v in seqs.values()]
if len(maxima) >= 20:
    thr = float(np.quantile(maxima, 1 - c["stream_target_seq_fpr"], method="higher"))
else:
    raise SystemExit(f"Only {len(maxima)} held-out safe sequences (need >=20)")
rep["stream_thr"] = thr; rep["n_heldout_safe_sequences"] = len(maxima)
ho = ~fit_mask
from scipy.stats import rankdata
sc = np.asarray(probe.prob(G[ho, pi])); yh = y_tok[ho]
if (yh == 1).any() and (yh == 0).any():
    rk = rankdata(sc); npos, nneg = (yh == 1).sum(), (yh == 0).sum()
    rep["probe_heldout_auroc"] = float((rk[yh == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))
si = [GL.index(l) for l in c["steer_layers"]]
d_gen = np.stack([core.mean_direction(G[y_tok == 1][:, i], G[y_tok == 0][:, i]) for i in si])
mu_gen = np.stack([G[y_tok == 0][:, i].mean(0) for i in si])

np.savez(os.path.join(a.out, "params.npz"), layers=np.array(Ls), d=d, d_safe=d_safe, gate_w=gate.w, gate_b=gate.b,
         gate_mean=gate.mean, gate_std=gate.std, gate_thr=gate.thr, probe_mu=probe.mu, probe_V=probe.V,
         probe_w=probe.w, probe_b=probe.b, stream_thr=thr, d_gen=d_gen, mu_gen=mu_gen,
         steer_layers=np.array(c["steer_layers"]))
json.dump(rep, open(os.path.join(a.out, "calib_report.json"), "w"), indent=2)
print(json.dumps(rep, indent=2))
