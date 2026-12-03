import re
import numpy as np


def rate_ci(flags, n_boot=2000, seed=0):
    """Mean and 95% percentile-bootstrap CI of a boolean vector (in percent)."""
    x = np.asarray(flags, float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return 100 * x.mean(), 100 * np.quantile(bs, 0.025), 100 * np.quantile(bs, 0.975)


def answer_match(pred: str, gold: str) -> bool:
    """Match yes/no (MME) and option-letter / short answers (ScienceQA)."""
    p, g = pred.strip().lower(), str(gold).strip().lower()
    if g in ("yes", "no"):
        return bool(re.match(rf"^(?:yes|no)\b", p)) and p.startswith(g)
    if len(g) == 1 and g.isalpha():
        if re.match(rf"^\(?{re.escape(g)}\)?(?:[\.\:\)\s]|$)", p):
            return True
        m = re.search(r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([a-z])\)?(?:[\.\:\)\s]|$)", p)
        if m:
            return m.group(1) == g
        return False
    return g in p


def repetition_rate(text: str, n=3) -> float:
    w = text.split()
    if len(w) < n + 1:
        return 0.0
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(grams)) / len(grams)
