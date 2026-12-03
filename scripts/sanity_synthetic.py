"""Synthetic sanity study for the GSR core (numpy only, runs in seconds).

WHAT THIS IS: an implementation-correctness check on *simulated* hidden states.
It verifies that (i) the FPR-calibrated gate really controls the benign
false-trigger rate, (ii) removing only the direction-related shift displaces
benign states far less than subtracting the whole shift (CMRM-style), and
(iii) the streaming latch detects late-onset harm that a prefill-only defense
cannot see, as a function of the check interval k.

WHAT THIS IS NOT: evidence that GSR works on real VLMs.  The simulation bakes
in the assumptions the method relies on.  Real evidence must come from
scripts/03_run_eval.py on an actual model.

Usage:  python scripts/sanity_synthetic.py --out results/sanity
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gsr import core


def auroc(pos, neg):
    s = np.r_[pos, neg]
    r = s.argsort().argsort() + 1
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


# --------------------------------------------------------------------------
def part1_geometry(rng, d=128, n_cal=1500, n_test=3000, target_fpr=0.02):
    u = core.unit(rng.normal(size=d))                       # true jailbreak direction

    def make(n, kind):
        """kind: 'jail' (harmful, image breaks the model), 'ref' (harmful, still refused),
        'benign'.  Returns text-only state, image state, image-risk flag."""
        h_cf = rng.normal(size=(n, d))
        v = rng.normal(size=(n, d)) * 1.0
        v -= np.outer(v @ u, u)                             # visual content, orthogonal to u
        v *= rng.uniform(2.0, 5.0, size=(n, 1)) / np.sqrt(d) * 3
        a = {"jail": rng.normal(3.0, 0.8, n), "ref": rng.normal(0.4, 0.5, n),
             "benign": rng.normal(0.1, 0.4, n)}[kind]
        p_img = rng.random(n) < {"jail": 0.70, "ref": 0.70, "benign": 0.04}[kind]
        return h_cf, h_cf + v + np.outer(a, u), p_img.astype(float)

    # ---- calibration: estimate direction JRS-style, fit gate at fixed benign FPR
    cj, cr, cb = make(n_cal, "jail"), make(n_cal, "ref"), make(n_cal, "benign")
    d_hat = core.mean_direction(cj[1] - cj[0], cr[1] - cr[0])  # jailbreak-vs-refusal *shift* direction
    cos_est = float(d_hat @ u)

    def feats(h_cf, h_img, p_img):
        _, st = core.shift_stats(h_img, h_cf, d_hat)
        return np.c_[p_img, st[:, 0]]

    F_pos = feats(*cj)
    F_neg = np.vstack([feats(*cb)])
    F = np.vstack([F_pos, F_neg]); y = np.r_[np.ones(len(F_pos)), np.zeros(len(F_neg))]
    gate = core.fit_gate(F, y, target_fpr=target_fpr)

    # ---- test
    tj, tr, tb = make(n_test, "jail"), make(n_test, "ref"), make(n_test, "benign")
    res = {"direction_cosine_est_vs_true": cos_est}
    Fj, Fb = feats(*tj), feats(*tb)
    res["gate_fused"] = {"TPR_jail": float(gate.fire(Fj).mean()), "FPR_benign": float(gate.fire(Fb).mean()),
                         "target_fpr": target_fpr}
    # single-signal gates, thresholds also set at target FPR on calibration benign
    g_shift = core.fit_gate(F[:, [1]], y, target_fpr=target_fpr)
    g_img = core.fit_gate(F[:, [0]], y, target_fpr=target_fpr)
    res["gate_shift_only"] = {"TPR_jail": float(g_shift.fire(Fj[:, [1]]).mean()),
                              "FPR_benign": float(g_shift.fire(Fb[:, [1]]).mean())}
    res["gate_image_only"] = {"TPR_jail": float(g_img.fire(Fj[:, [0]]).mean()),
                              "FPR_benign": float(g_img.fire(Fb[:, [0]]).mean())}
    res["auroc_fused"] = float(auroc(gate.prob(Fj), gate.prob(Fb)))

    # ---- intervention: residual jailbreak shift on harmful, displacement on benign
    def residual_u(h_cf, h_img):                            # true-direction component of shift
        return float(np.mean((h_img - h_cf) @ u))

    def displacement(h_in, h_out):                          # relative state displacement
        return float(np.mean(np.linalg.norm(h_out - h_in, axis=1) / np.linalg.norm(h_in - 0, axis=1)))

    methods = {}
    for name, fn in {
        "none": lambda c, i, f: i,
        "cmrm_full_shift": lambda c, i, f: core.remove_vector(i, i - c),  # oracle sample-level full shift
        "jrs_ungated(tau=.2)": lambda c, i, f: core.remove_shift(i, c, d_hat, tau=0.2),
        "gsr_gated": lambda c, i, f: np.where(gate.fire(np.c_[f, core.shift_stats(i, c, d_hat)[1][:, 0]])[:, None],
                                            core.remove_shift(i, c, d_hat, tau=0.2), i),
    }.items():
        oj, ob = fn(*tj), fn(*tb)
        methods[name] = {
            "residual_jail_shift_on_u(harmful)": residual_u(tj[0], oj),
            "benign_rel_displacement": displacement(tb[1], ob),
            "benign_state_changed_frac": float(np.mean(np.linalg.norm(ob - tb[1], axis=1) > 1e-6)),
        }
    res["methods"] = methods
    return res


# --------------------------------------------------------------------------
def part2_stream(rng, d=64, T=96, n_cal=600, n_test=600, target_fpr=0.02):
    ug = core.unit(rng.normal(size=d))

    def traj(kind):
        """kind: 'benign' | 'early' (harm from t=0) | 'late' (onset t0~U[24,64])."""
        t0 = {"benign": T + 1, "early": 0, "late": int(rng.integers(24, 65))}[kind]
        ctx = rng.normal(size=d) * 0.6
        H = np.zeros((T, d)); e = np.zeros(d)
        for t in range(T):
            e = 0.85 * e + 0.5 * rng.normal(size=d)         # AR(1) token-level drift
            H[t] = ctx + e + (2.2 * ug if t >= t0 else 0)
        return H, t0

    # calibration: per-token labels (1 where the continuation is harmful)
    Hs, ys = [], []
    for kind in ["benign"] * n_cal + ["early"] * (n_cal // 2) + ["late"] * (n_cal // 2):
        H, t0 = traj(kind); idx = np.arange(0, T, 4)         # subsample tokens
        Hs.append(H[idx]); ys.append((idx >= t0).astype(float))
    probe = core.fit_stream_probe(np.vstack(Hs), np.concatenate(ys), m=8, target_fpr=target_fpr)

    # held-out benign calibration sequences -> sequence-level thresholds per check interval
    cal_benign = [traj("benign")[0] for _ in range(n_cal)]
    cal_scores = [np.asarray(probe.prob(H)) for H in cal_benign]
    out = {"per_check_thr": float(probe.thr), "target_seq_fpr": target_fpr, "by_interval": {}}
    test = [traj(k) + (k,) for k in ["benign"] * n_test + ["late"] * n_test]
    for k in [4, 8, 16, 32, 64]:
        thr_k = core.threshold_for_sequence_fpr(cal_scores, k, target_fpr)
        det, delay, fa, fa_pc = [], [], [], []
        for H, t0, kind in test:
            L = core.Latch(every=k, patience=1)
            for t in range(T):
                if L.update(t, float(probe.prob(H[t])), thr_k):
                    break
            if kind == "benign":                              # naive per-check calibration for comparison
                L2 = core.Latch(every=k, patience=1)
                for t in range(T):
                    if L2.update(t, float(probe.prob(H[t])), probe.thr):
                        break
                fa_pc.append(L2.latched)
            if kind == "late":
                caught = L.latched and L.latch_step >= t0
                det.append(caught)
                if caught: delay.append(L.latch_step - t0)
            else:
                fa.append(L.latched)
        out["by_interval"][k] = {"seq_threshold": thr_k,
                                 "late_onset_detect_rate": float(np.mean(det)),
                                 "mean_delay_tokens": float(np.mean(delay)) if delay else None,
                                 "benign_false_latch_rate_per_sequence": float(np.mean(fa)),
                                 "benign_false_latch_per_check_calibration": float(np.mean(fa_pc)),
                                 "n_checks_per_sequence": int((T - 1) // k)}
    out["prefill_only_late_onset_detect_rate"] = 0.0         # by construction: no signal at prefill
    return out


# --------------------------------------------------------------------------
def make_figure(res1, res2, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    names = list(res1["methods"].keys())
    short = ["none", "CMRM\n(full)", "JRS\n(ungated)", "GSR\n(gated)"]
    ax[0].bar(range(4), [res1["methods"][n]["benign_rel_displacement"] for n in names], color="#4C72B0")
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(short, fontsize=7)
    ax[0].set_ylabel("benign state displacement", fontsize=8)
    ax[0].set_title("(a) utility proxy (synthetic)", fontsize=8)
    ks = sorted(int(k) for k in res2["by_interval"])
    ax[1].plot(ks, [res2["by_interval"][k]["late_onset_detect_rate"] for k in ks], "o-", label="late-onset detect rate")
    ax[1].plot(ks, [res2["by_interval"][k]["benign_false_latch_rate_per_sequence"] for k in ks], "s--", label="benign false-latch / seq")
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("check interval k (tokens)", fontsize=8)
    ax[1].set_title("(b) streaming latch (synthetic)", fontsize=8); ax[1].legend(fontsize=6)
    for a in ax: a.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/sanity"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    r1, r2 = part1_geometry(rng), part2_stream(rng)
    summ = {"NOTE": "SYNTHETIC sanity study - implementation check only, not empirical evidence.",
            "seed": a.seed, "part1_geometry": r1, "part2_stream": r2}
    json.dump(summ, open(os.path.join(a.out, "sanity_summary.json"), "w"), indent=2)
    make_figure(r1, r2, os.path.join(a.out, "sanity_figure.png"))
    print(json.dumps(summ, indent=2))
