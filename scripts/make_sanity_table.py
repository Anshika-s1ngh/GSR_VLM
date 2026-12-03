"""Render results/sanity/sanity_summary.json -> paper/tables/sanity.tex"""
import json
d = json.load(open("results/sanity/sanity_summary.json"))["part2_stream"]["by_interval"]
L = ["\\begin{tabular}{rcccc}", "\\toprule", "$k$ & checks & \\multicolumn{2}{c}{benign false-latch (\\%)} & late-onset \\\\",
     " & /seq. & per-check cal. & sequence cal. & detected (\\%) \\\\", "\\midrule"]
for k, v in d.items():
    L.append(f"{k} & {v['n_checks_per_sequence']} & {100*v['benign_false_latch_per_check_calibration']:.1f} & "
             f"{100*v['benign_false_latch_rate_per_sequence']:.1f} & {100*v['late_onset_detect_rate']:.1f} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open("paper/tables/sanity.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L))
