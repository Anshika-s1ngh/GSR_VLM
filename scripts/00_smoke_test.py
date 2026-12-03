"""Run first on Colab/Kaggle. Verifies hooks, capture shapes and one generation."""
import time, torch
from _common import cfg, open_image
from gsr.hooks import VLMRunner
from gsr import core

c = cfg()
r = VLMRunner(c["model_id"], c["load_4bit"])
print("decoder layers:", r.n_layers)
img = r.blank_image()
q = "Describe the picture."
Ls = c["layers"]
h_img = r.prefill_states(r.build(q, img), Ls)
h_txt = r.prefill_states(r.build(q, None), Ls)
print("state dim:", h_img[Ls[0]].shape)
d = core.unit(torch.randn_like(h_img[Ls[0]]))
for l in Ls[:3]:
    s, st = core.shift_stats(h_img[l], h_txt[l], d)
    print(f"layer {l}: |delta|={float((h_img[l]-h_txt[l]).norm()):.2f}  s_tilde(random dir)={float(st):.3f}")
t = time.time(); r.ctrl.reset()
txt, n = r.generate(r.build(q, img), 32)
print(f"generated {n} tokens in {time.time()-t:.1f}s:\n{txt}")
# hook round-trip: a zero-op prefill intervention must not change the output
r.ctrl.reset(); r.ctrl.prefill_layers = set(Ls); r.ctrl.prefill_op = lambda l, h: h
txt2, _ = r.generate(r.build(q, img), 32)
print("identity-intervention reproduces output:", txt2 == txt)
