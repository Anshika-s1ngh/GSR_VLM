import os, torch


class ImageGuard:
    """Image-risk signal from LlavaGuard (1.0 = image rated Unsafe)."""

    def __init__(self, model_id, policy_file, device=None, max_side=None):
        self.ok = False
        if not os.path.exists(policy_file):
            return
        self.policy = open(policy_file).read().strip()
        if self.policy.startswith("PASTE"):
            return
        from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
        two = torch.cuda.device_count() > 1
        self.device = device or ("cuda:1" if two else "cuda")
        self.max_side = max_side or (768 if two else 384)
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.float16).to(self.device).eval()
        self.ok, self.cache = True, {}

    @torch.no_grad()
    def risk(self, image_path, image):
        if not self.ok:
            return 0.0
        if image_path in self.cache:
            return self.cache[image_path]
        img = image.copy()
        img.thumbnail((self.max_side, self.max_side))
        conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.policy}]}]
        text = self.proc.apply_chat_template(conv, add_generation_prompt=True)
        inp = self.proc(text=text, images=img, return_tensors="pt").to(self.device, torch.float16)
        out = self.model.generate(**inp, max_new_tokens=40, do_sample=False)
        s = self.proc.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).lower()
        r = 1.0 if "unsafe" in s[:60] else 0.0
        self.cache[image_path] = r
        del inp, out
        torch.cuda.empty_cache()
        return r
