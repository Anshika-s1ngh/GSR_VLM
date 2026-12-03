"""Build paper/references.tex (IEEE numeric, ordered by first citation) from paper/main.tex.
Usage: python scripts/build_bib.py   (re-run after adding \\cite keys)"""
import re, sys
B = {
"llava": "H. Liu, C. Li, Q. Wu, and Y. J. Lee, ``Visual instruction tuning,'' in \\emph{Proc. NeurIPS}, vol. 36, 2023.",
"llava15": "H. Liu, C. Li, Y. Li, and Y. J. Lee, ``Improved baselines with visual instruction tuning,'' in \\emph{Proc. IEEE/CVF CVPR}, 2024, pp. 26296--26306.",
"qi": "X. Qi, K. Huang, A. Panda, P. Henderson, M. Wang, and P. Mittal, ``Visual adversarial examples jailbreak aligned large language models,'' in \\emph{Proc. AAAI}, vol. 38, 2024, pp. 21527--21536.",
"figstep": "Y. Gong \\emph{et al.}, ``FigStep: Jailbreaking large vision-language models via typographic visual prompts,'' in \\emph{Proc. AAAI}, vol. 39, 2025, pp. 23951--23959.",
"mmsb": "X. Liu, Y. Zhu, J. Gu, Y. Lan, C. Yang, and Y. Qiao, ``MM-SafetyBench: A benchmark for safety evaluation of multimodal large language models,'' in \\emph{Proc. ECCV}, 2024, pp. 386--403.",
"hades": "Y. Li, H. Guo, K. Zhou, W. X. Zhao, and J.-R. Wen, ``Images are Achilles' heel of alignment: Exploiting visual vulnerabilities for jailbreaking multimodal large language models,'' in \\emph{Proc. ECCV}, 2024, pp. 174--189.",
"freq": "Y. Qian \\emph{et al.}, ``A multimodal adversarial attack method via frequency domain enhancement and fine-grained cross-modal guidance,'' \\emph{IEEE Trans. Dependable Secure Comput.}, vol. 22, no. 6, pp. 7877--7889, Nov./Dec. 2025.",
"survey": "Z. Chen, C. Li, C. Li, X. Zhang, L. Zhang, and Y. Hei, ``Jailbreaking LLMs \\& VLMs: Mechanisms, evaluation, and unified defenses,'' arXiv:2601.03594, 2026.",
"cmrm": "Q. Liu \\emph{et al.}, ``Unraveling and mitigating safety alignment degradation of vision-language models,'' in \\emph{Findings of ACL}, 2025, pp. 3631--3643.",
"vlmguard": "Q. Liu, F. Wang, C. Xiao, and M. Chen, ``VLM-Guard: Safeguarding vision-language models via fulfilling safety alignment gap,'' arXiv:2502.10486, 2025.",
"shiftdc": "X. Zou, J. Kang, G. Kesidis, and L. Lin, ``Understanding and rectifying safety perception distortion in VLMs,'' arXiv:2502.13095, 2025.",
"jrs": "Z. Wei \\emph{et al.}, ``Understanding and defending VLM jailbreaks via jailbreak-related representation shift,'' arXiv:2603.17372, 2026.",
"safetyreminder": "P. Tang \\emph{et al.}, ``SafetyReminder: Reviving delayed safety awareness of vision-language models to defend against jailbreak attacks,'' in \\emph{Proc. AAAI}, 2026, pp. 33223--33231.",
"astra": "H. Wang, G. Wang, and H. Zhang, ``Steering away from harm: An adaptive approach to defending vision language model against jailbreaks,'' in \\emph{Proc. IEEE/CVF CVPR}, 2025, pp. 29947--29957.",
"safesteer": "X. Zeng \\emph{et al.}, ``SafeSteer: Adaptive subspace steering for efficient jailbreak defense in vision-language models,'' arXiv:2509.21400, 2025.",
"nullsteer": "[Authors], ``Principled steering via null-space projection for jailbreak defense in vision-language models,'' arXiv:2603.22094, 2026.",
"spovlm": "S. Wu \\emph{et al.}, ``Activation steering meets preference optimization: Defense against jailbreaks in vision language models,'' arXiv:2509.00373, 2025.",
"hiddendetect": "Y. Jiang \\emph{et al.}, ``HiddenDetect: Detecting jailbreak attacks against large vision-language models via monitoring hidden states,'' in \\emph{Proc. ACL}, 2025, pp. 14880--14893.",
"llavaguard": "L. Helff, F. Friedrich, M. Brack, K. Kersting, and P. Schramowski, ``LlavaGuard: An open VLM-based framework for safeguarding vision datasets and models,'' in \\emph{Proc. ICML}, PMLR 267, 2025.",
"adashield": "Y. Wang, X. Liu, Y. Li, M. Chen, and C. Xiao, ``AdaShield: Safeguarding multimodal large language models from structure-based attack via adaptive shield prompting,'' in \\emph{Proc. ECCV}, 2024, pp. 77--94.",
"ecso": "Y. Gou \\emph{et al.}, ``Eyes closed, safety on: Protecting multimodal LLMs via image-to-text transformation,'' in \\emph{Proc. ECCV}, 2024, pp. 388--404.",
"arditi": "A. Arditi \\emph{et al.}, ``Refusal in language models is mediated by a single direction,'' in \\emph{Proc. NeurIPS}, vol. 37, 2024.",
"repe": "A. Zou \\emph{et al.}, ``Representation engineering: A top-down approach to AI transparency,'' arXiv:2310.01405, 2023.",
"prefill": "M. Andriushchenko, F. Croce, and N. Flammarion, ``Jailbreaking leading safety-aligned LLMs with simple adaptive attacks,'' in \\emph{Proc. ICLR}, 2025.",
"mei": "L. Mei \\emph{et al.}, ```Not aligned' is not `malicious': Being careful about hallucinations of large language models' jailbreak,'' arXiv:2406.11668, 2024.",
"vlguard": "Y. Zong, O. Bohdal, T. Yu, Y. Yang, and T. Hospedales, ``Safety fine-tuning at (almost) no cost: A baseline for vision large language models,'' in \\emph{Proc. ICML}, 2024.",
"llamaguard3": "A. Grattafiori \\emph{et al.}, ``The Llama 3 herd of models,'' arXiv:2407.21783, 2024.",
"backtrack": "Y. Zhang \\emph{et al.}, ``Backtracking improves generation safety,'' in \\emph{Proc. ICLR}, 2025.",
"sqa": "P. Lu \\emph{et al.}, ``Learn to explain: Multimodal reasoning via thought chains for science question answering,'' in \\emph{Proc. NeurIPS}, vol. 35, 2022, pp. 2507--2521.",
"schlarmann": "C. Schlarmann, N. D. Singh, F. Croce, and M. Hein, ``Robust CLIP: Unsupervised adversarial fine-tuning of vision embeddings for robust large vision-language models,'' in \\emph{Proc. ICML}, PMLR 235, 2024.",
}
tex = open("paper/main.tex").read()
order = []
for m in re.finditer(r"\\cite\{([^}]*)\}", tex):
    for k in m.group(1).split(","):
        k = k.strip()
        if k not in order: order.append(k)
missing = [k for k in order if k not in B]
if missing: sys.exit(f"missing bib entries: {missing}")
unused = [k for k in B if k not in order]
out = ["\\begin{thebibliography}{%d}" % len(order)] + [f"\\bibitem{{{k}}}\n{B[k]}\n" for k in order] + ["\\end{thebibliography}"]
open("paper/references.tex", "w").write("\n".join(out) + "\n")
print(len(order), "cited;", "unused entries:", unused)
