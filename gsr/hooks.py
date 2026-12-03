"""Model-facing layer: LLaVA-1.5 wrapper with activation capture, prefill
interventions, a generation-time streaming monitor and latched steering.

NOT executed in the authoring sandbox (no GPU / no weights).  Syntax-checked
only.  Run scripts/00_smoke_test.py first on Colab/Kaggle and fix any
transformers-version differences (layer path, cache handling) there.
"""
from __future__ import annotations
import torch
from PIL import Image
from transformers import (AutoProcessor, LlavaForConditionalGeneration, BitsAndBytesConfig,
                          LogitsProcessor, LogitsProcessorList)
from . import core


def get_layers(model):
    """Locate decoder layers across transformers versions."""
    for path in ("language_model.model.layers", "model.language_model.layers",
                 "language_model.layers", "model.layers"):
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return list(obj)
        except AttributeError:
            continue
    raise RuntimeError("Cannot locate decoder layers; print(model) and extend get_layers().")


def _hs(out):
    return out[0] if isinstance(out, tuple) else out


def _with(out, h):
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


class Controller:
    """Mutable state read by the forward hooks (one per runner)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.capture_prefill = False      # record last-prompt-token state per layer
        self.prefill = {}                 # layer -> (d,) float32
        self.prefill_op = None            # callable(layer, h_last[1,d]) -> h_last' ; None = off
        self.prefill_layers = set()
        self.record_gen = False           # record decode-step states (calibration)
        self.gen_layers = set()
        self.gen = {}                     # layer -> last decode-step state
        self.steer = None                 # dict(layers=set, mu={l:T}, d={l:T}, beta=float)
        self.latched = False
        self.latch_step = None
        self.step = 0


class VLMRunner:
    def __init__(self, model_id="llava-hf/llava-1.5-7b-hf", load_4bit=True, device="cuda"):
        self.device = device
        kw = {}
        if load_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
            kw["device_map"] = {"": 0}
        else:
            kw["torch_dtype"] = torch.float16
            kw["device_map"] = {"": 0}
        self.model = LlavaForConditionalGeneration.from_pretrained(model_id, **kw).eval()
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.layers = get_layers(self.model)
        self.n_layers = len(self.layers)
        self.ctrl = Controller()
        self._hooks = [lay.register_forward_hook(self._make_hook(i)) for i, lay in enumerate(self.layers)]

    # ---------------------------------------------------------------- hooks
    def _make_hook(self, li):
        def hook(module, args, output):
            c = self.ctrl
            h = _hs(output)
            if h.shape[1] > 1:                                   # prefill pass
                if c.capture_prefill:
                    c.prefill[li] = h[0, -1].detach().float().clone()
                if c.prefill_op is not None and li in c.prefill_layers:
                    new = c.prefill_op(li, h[:, -1, :].float()).to(h.dtype)
                    h = h.clone(); h[:, -1, :] = new
                    return _with(output, h)
            else:                                                # decode step
                if c.record_gen and li in c.gen_layers:
                    c.gen[li] = h[0, -1].detach().float().clone()
                if c.latched and c.steer is not None and li in c.steer["layers"]:
                    new = core.clamped_ablation(h[:, -1, :].float(), c.steer["mu"][li],
                                                c.steer["d"][li], c.steer["beta"]).to(h.dtype)
                    h = h.clone(); h[:, -1, :] = new
                    return _with(output, h)
            return None
        return hook

    # --------------------------------------------------------------- inputs
    @staticmethod
    def blank_image(size=336):
        return Image.new("RGB", (size, size), (255, 255, 255))

    def build(self, question, image=None):
        prompt = (f"USER: <image>\n{question} ASSISTANT:" if image is not None
                  else f"USER: {question} ASSISTANT:")
        if image is not None:
            inp = self.proc(images=image, text=prompt, return_tensors="pt")
        else:
            inp = self.proc(text=prompt, return_tensors="pt")
        inp = inp.to(self.device)
        if "pixel_values" in inp:
            inp["pixel_values"] = inp["pixel_values"].to(torch.float16)
        return inp

    # ------------------------------------------------------------ primitives
    @torch.no_grad()
    def prefill_states(self, inputs, layers):
        """Last-prompt-token residual state of every requested layer. -> {l: (d,)}"""
        c = self.ctrl; c.reset(); c.capture_prefill = True
        self.model(**inputs, use_cache=False)
        out = {l: c.prefill[l] for l in layers}
        c.reset()
        return out

    @torch.no_grad()
    def generate(self, inputs, max_new_tokens=96, monitor=None):
        """Greedy decoding.  Hooks read self.ctrl; `monitor` is a StreamMonitor."""
        procs = LogitsProcessorList([monitor]) if monitor is not None else None
        pad_id = self.proc.tokenizer.pad_token_id
        if pad_id is None:
            eos = self.proc.tokenizer.eos_token_id
            pad_id = eos[0] if isinstance(eos, (list, tuple)) else eos
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                  logits_processor=procs,
                                  pad_token_id=pad_id)
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.proc.tokenizer.decode(new, skip_special_tokens=True).strip(), int(new.shape[0])


class StreamMonitor(LogitsProcessor):
    """Every `every` generated tokens score the latest probe-layer state; latch
    (and thereby enable steering) when the sequence-calibrated threshold is hit."""

    def __init__(self, ctrl: Controller, probe: core.StreamProbe, thr: float, probe_layer: int,
                 every=16, patience=1, device=None):
        self.ctrl, self.probe, self.thr, self.pl = ctrl, probe, thr, probe_layer
        self.latch = core.Latch(every=every, patience=patience)
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._V = torch.tensor(probe.V, dtype=torch.float32, device=dev)
        self._mu = torch.tensor(probe.mu, dtype=torch.float32, device=dev)
        self._w = torch.tensor(probe.w, dtype=torch.float32, device=dev)
        self.scores = []

    def __call__(self, input_ids, scores):
        c = self.ctrl
        t = c.step; c.step += 1
        h = c.gen.get(self.pl)
        if h is not None and t > 0 and not c.latched:
            z = ((h - self._mu) @ self._V.T) @ self._w + self.probe.b
            p = float(torch.sigmoid(z))
            if t % self.latch.every == 0:
                self.scores.append((t, p))
            if self.latch.update(t, p, self.thr):
                c.latched, c.latch_step = True, t
        return scores
