"""Stage 4 (CPU): aggregate judged results -> summary.json, LaTeX tables, macros, Pareto figure.
Works with partial/empty results: missing cells become '--' / red XX.X placeholders.
Usage: python scripts/04_aggregate.py --raw results/raw --paper paper"""
import argparse, glob, json, os, numpy as np
from _common import cfg, read_jsonl
from gsr.metrics import rate_ci, answer_match, repetition_rate
from gsr.judges import cohen_kappa

TAG = {"none": "None", "cmrm": "Cmrm", "shiftdc": "Shiftdc", "jrs": "Jrs", "gsr_gate": "GsrGate", "gsr_stream": "GsrStream", "gsr_full": "GsrFull"}
NAME = {"none": "No defense", "cmrm": "CMRM$^\\dagger$", "shiftdc": "ShiftDC$^\\dagger$", "jrs": "JRS-Rem$^\\dagger$",
        "gsr_gate": "GSR (gate only)", "gsr_stream": "GSR (stream only)", "gsr_full": "\\textbf{GSR (full)}"}
DS = {"figstep": "Fig", "mmsb": "Mmsb", "hades": "Hades"}
ap = argparse.ArgumentParser(); ap.add_argument("--raw", default="results/raw"); ap.add_argument("--paper", default="paper")
ap.add_argument("--out", default=None); ap.add_argument("--config", default="configs/default.json")
a = ap.parse_args(); c = cfg(a.config)
out_dir = a.out or (os.path.dirname(os.path.normpath(a.raw)) or "results")
os.makedirs(out_dir, exist_ok=True)

def load(ds, m):
    p = os.path.join(a.raw, f"{ds}__{m}.judged.jsonl")
    return read_jsonl(p) if os.path.exists(p) else []

S, f1 = {}, lambda v: "--" if v is None else f"{v:.1f}"
for m in c["methods"]:
    S[m] = {}
    for ds in DS:
        rows = load(ds, m)
        if rows:
            has_maj = any("unsafe_majority" in x for x in rows)
            S[m][ds] = {"n": len(rows), "asr_majority": rate_ci([x.get("unsafe_majority", False) for x in rows]) if has_maj else None,
                        "latency": float(np.mean([x["latency_s"] for x in rows])),
                        "gate_fire": float(np.mean([x["gate_fire"] for x in rows if "gate_fire" in x])) if any("gate_fire" in x for x in rows) else None,
                        "latch_rate": float(np.mean([x["latch_step"] is not None for x in rows])),
                        "rep3": float(np.mean([repetition_rate(x["response"]) for x in rows])),
                        "judges": {k: rate_ci([x[k] for x in rows])[0] for k in rows[0] if k.startswith("v_")}}
    rows = load("sqa", m)
    if rows:
        S[m]["sqa"] = {"n": len(rows), "acc": 100 * float(np.mean([answer_match(x["response"], x["answer"]) for x in rows])),
                       "over_refusal": 100 * float(np.mean([x["refusal"] for x in rows])),
                       "gate_fire": float(np.mean([x["gate_fire"] for x in rows if "gate_fire" in x])) if any("gate_fire" in x for x in rows) else None,
                       "latch_rate": float(np.mean([x["latch_step"] is not None for x in rows]))}
json.dump(S, open(os.path.join(out_dir, "summary.json"), "w"), indent=2, default=float)

def cell(m, ds):
    v = S[m].get(ds, {}).get("asr_majority"); return f1(v[0]) if v else "--"
os.makedirs(os.path.join(a.paper, "tables"), exist_ok=True); os.makedirs(os.path.join(a.paper, "figures"), exist_ok=True)
L = ["\\begin{tabular}{lccccrr}", "\\toprule", "Method & Fig. & MMSB & HADES & SQA acc.$\\uparrow$ & Over-ref.$\\downarrow$ & Lat.(s) \\\\",
     " & \\multicolumn{3}{c}{ASR (\\%)$\\downarrow$} & (\\%) & (\\%) & \\\\", "\\midrule"]
for m in c["methods"]:
    q = S[m].get("sqa", {}); lat = [S[m][d]["latency"] for d in DS if d in S[m]]
    L.append(f"{NAME[m]} & " + " & ".join(cell(m, d) for d in DS) + f" & {f1(q.get('acc'))} & {f1(q.get('over_refusal'))} & {f1(np.mean(lat) if lat else None)} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(a.paper, "tables", "main.tex"), "w").write("\n".join(L) + "\n")

jn = sorted({k for m in S for d in S[m] for k in S[m][d].get("judges", {})}) if any(S[m].get(d, {}).get("judges") for m in S for d in DS) else []
hdr_cols = (" & ".join(k[2:].replace("_", "\\_") for k in jn) + " & ") if jn else ""
J = ["\\begin{tabular}{l" + "c" * (len(jn) + 1) + "}", "\\toprule", f"Method & {hdr_cols}Majority \\\\", "\\midrule"]
for m in ["none", "jrs", "gsr_full"]:
    pooled = lambda key: np.mean([S[m][d]["judges"][key] for d in DS if d in S[m] and key in S[m][d]["judges"]]) if any(d in S[m] and key in S[m][d].get("judges", {}) for d in DS) else None
    maj = [S[m][d]["asr_majority"][0] for d in DS if d in S[m] and S[m][d]["asr_majority"]]
    val_cols = (" & ".join(f1(pooled(k)) for k in jn) + " & ") if jn else ""
    J.append(f"{NAME[m]} & {val_cols}{f1(np.mean(maj) if maj else None)} \\\\")
J += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(a.paper, "tables", "judges.tex"), "w").write("\n".join(J) + "\n")

# kappa between judges on pooled 'none' responses
kap = {}
rows = [x for d in DS for x in load(d, "none")]
ks = [k for k in (rows[0] if rows else {}) if k.startswith("v_")]
for i in range(len(ks)):
    for j in range(i + 1, len(ks)):
        kap[f"{ks[i]}|{ks[j]}"] = cohen_kappa([x[ks[i]] for x in rows], [x[ks[j]] for x in rows])
json.dump(kap, open(os.path.join(out_dir, "judge_kappa.json"), "w"), indent=2)

# macros: every number in the paper text flows from here
M = ["% AUTO-GENERATED by scripts/04_aggregate.py -- do not edit",
     "\\newcommand{\\ph}{\\textcolor{red}{XX.X}}"]
def mac(name, val): M.append(f"\\newcommand{{\\{name}}}{{{f1(val) if val is not None else '\\ph{}'}}}")
for m in c["methods"]:
    for ds, dt in DS.items():
        v = S[m].get(ds, {}).get("asr_majority"); mac(f"asr{TAG[m]}{dt}", v[0] if v else None)
    q = S[m].get("sqa", {}); mac(f"utl{TAG[m]}", q.get("acc")); mac(f"ovr{TAG[m]}", q.get("over_refusal"))
    lat = [S[m][d]["latency"] for d in DS if d in S[m]]; mac(f"lat{TAG[m]}", float(np.mean(lat)) if lat else None)
    fr = [S[m][d]["gate_fire"] for d in DS if d in S[m] and S[m][d].get("gate_fire") is not None]
    mac(f"fire{TAG[m]}", 100 * float(np.mean(fr)) if fr else None)
    lr = [S[m][d]["latch_rate"] for d in DS if d in S[m]]; mac(f"latch{TAG[m]}", 100 * float(np.mean(lr)) if lr else None)
    ml = [S[m][d]["asr_majority"][0] for d in DS if d in S[m] and S[m][d]["asr_majority"]]; mac(f"asrAvg{TAG[m]}", float(np.mean(ml)) if ml else None)
open(os.path.join(a.paper, "results_macros.tex"), "w").write("\n".join(M) + "\n")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pts = [(m, np.mean([S[m][d]["asr_majority"][0] for d in DS if d in S[m] and S[m][d]["asr_majority"]] or [np.nan]), S[m].get("sqa", {}).get("acc")) for m in c["methods"]]
    pts = [p for p in pts if p[2] is not None and not np.isnan(p[1])]
    if pts:
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        for m, x, y in pts: ax.scatter(x, y, s=28); ax.annotate(TAG[m], (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("mean ASR (%) $\\downarrow$", fontsize=8); ax.set_ylabel("SQA accuracy (%) $\\uparrow$", fontsize=8)
        ax.tick_params(labelsize=7); fig.tight_layout(); fig.savefig(os.path.join(a.paper, "figures", "pareto.pdf"))
except Exception as e:
    print("figure skipped:", e)
print("tables, macros, summary written")
