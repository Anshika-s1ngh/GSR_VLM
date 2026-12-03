"""GSR core math: gated shift removal + streaming re-check.

Everything here is *array-agnostic*: functions accept numpy arrays or torch
tensors (they only use +, -, *, /, @, .sum, comparisons).  Offline fitting
helpers (gate / probe / directions) use numpy + scipy only, so they can be
unit-tested on a CPU without any model weights.

Notation (per transformer layer l, last-token residual state, dimension d):
    h_img : state of [image, text] prompt             (what the VLM sees)
    h_cf  : state of a *counterfactual* prompt        (text-only / blank image / caption)
    delta = h_img - h_cf                              (image-induced shift)
    d_l   : unit direction                            (jailbreak / safety direction)
    s     = delta . d_l ,   s_tilde = s / ||delta||   (direction-related shift)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

EPS = 1e-8


# --------------------------------------------------------------------------
# tiny backend-agnostic helpers
# --------------------------------------------------------------------------
def _sum(x, axis=-1, keep=False):
    try:  # torch
        return x.sum(axis, keepdim=keep)
    except TypeError:  # numpy
        return x.sum(axis, keepdims=keep)


def _exp(x):
    return x.exp() if hasattr(x, "exp") else np.exp(x)


def norm(x, keep=False):
    return (_sum(x * x, -1, keep) + EPS) ** 0.5


def unit(v):
    return v / norm(v, keep=True)


def sigmoid(z):
    return 1.0 / (1.0 + _exp(-z))


# --------------------------------------------------------------------------
# 1. unified counterfactual-shift removal  (CMRM / ShiftDC / JRS-Rem as special cases)
# --------------------------------------------------------------------------
def shift_stats(h_img, h_cf, d):
    """Return (s, s_tilde): projection of the image-induced shift on d, and the
    projection normalised by the shift norm (in [-1, 1])."""
    delta = h_img - h_cf
    s = _sum(delta * d, -1, keep=True)
    s_tilde = s / norm(delta, keep=True)
    return s, s_tilde


def remove_shift(h_img, h_cf, d, tau: float = 0.2, beta: float = 1.0, clamp: bool = True):
    """Remove the d-component of the image-induced shift when s_tilde > tau.

    JRS-Rem-style      : d = jailbreak direction, tau = 0.2,   clamp irrelevant
    ShiftDC-style      : d = safety direction,    tau = -inf,  clamp = False
    GSR prefill (ours) : JRS-style, but only invoked when the gate fires.
    """
    s, s_tilde = shift_stats(h_img, h_cf, d)
    fire = (s_tilde > tau) * 1.0
    s_eff = s * (s > 0) if clamp else s
    return h_img - beta * fire * s_eff * d


def remove_vector(h_img, v, beta: float = 1.0):
    """CMRM-style: subtract a fixed pre-computed shift vector v = h_blank - h_text."""
    return h_img - beta * v


def clamped_ablation(h, mu, d, beta: float = 1.0):
    """Generation-time steering used after the streaming monitor latches.

    Pull the state back towards the benign generation centroid *only along d*
    and *only if it lies on the harmful side* (positive projection)."""
    p = _sum((h - mu) * d, -1, keep=True)
    return h - beta * (p * (p > 0)) * d


# --------------------------------------------------------------------------
# 2. offline fitting utilities (numpy / scipy)
# --------------------------------------------------------------------------
def mean_direction(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Unit vector from mean(B) to mean(A)  (e.g. A = jailbreak, B = refusal)."""
    return unit(A.mean(0) - B.mean(0))


def _fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> Tuple[np.ndarray, float]:
    """L2-regularised logistic regression via L-BFGS (no sklearn dependency)."""
    from scipy.optimize import minimize

    n, p = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])

    def fun(w):
        z = Xb @ w
        # numerically stable logistic loss
        loss = np.logaddexp(0.0, z) - y * z
        g = Xb.T @ (1.0 / (1.0 + np.exp(-z)) - y) / n + l2 * np.r_[w[:-1], 0.0]
        return loss.mean() + 0.5 * l2 * (w[:-1] ** 2).sum(), g

    w0 = np.zeros(p + 1)
    res = minimize(fun, w0, jac=True, method="L-BFGS-B")
    return res.x[:-1], float(res.x[-1])


def threshold_at_fpr(scores_neg: np.ndarray, target_fpr: float) -> float:
    """Smallest threshold whose false-positive rate on negatives is <= target."""
    scores_neg = np.asarray(scores_neg, dtype=float)
    return float(np.quantile(scores_neg, 1.0 - target_fpr, method="higher"))


def threshold_for_sequence_fpr(score_seqs, every: int, target_fpr: float) -> float:
    """Threshold such that at most `target_fpr` of *benign sequences* ever latch.

    Per-check calibration compounds over the ~T/every checks in a generation, so
    the monitor must be calibrated at the sequence level: take, for every benign
    calibration sequence, the maximum probe score over the steps that would be
    checked (step > 0 and step % every == 0), then threshold that maximum."""
    maxima = []
    for sc in score_seqs:
        sc = np.asarray(sc, dtype=float)
        idx = [t for t in range(len(sc)) if t > 0 and t % every == 0]
        if idx:
            maxima.append(sc[idx].max())
    return float(np.quantile(np.asarray(maxima), 1.0 - target_fpr, method="higher"))


@dataclass
class Gate:
    """Two-signal gate: logistic fusion of [image-risk, mean direction shift]."""

    w: np.ndarray
    b: float
    mean: np.ndarray
    std: np.ndarray
    thr: float = 0.5

    def prob(self, feats):
        f = (np.asarray(feats, dtype=float) - self.mean) / self.std
        return 1.0 / (1.0 + np.exp(-(f @ self.w + self.b)))

    def fire(self, feats) -> np.ndarray:
        return self.prob(feats) >= self.thr


def fit_gate(feats: np.ndarray, y: np.ndarray, target_fpr: float = 0.02, l2: float = 1e-2) -> Gate:
    """Fit the gate on calibration data (y=1: harmful that jailbreaks the VLM,
    y=0: benign) and set its threshold at a fixed benign false-trigger rate."""
    mean, std = feats.mean(0), feats.std(0) + EPS
    w, b = _fit_logreg((feats - mean) / std, y.astype(float), l2)
    g = Gate(w=w, b=b, mean=mean, std=std)
    g.thr = threshold_at_fpr(g.prob(feats[y == 0]), target_fpr)
    return g


@dataclass
class StreamProbe:
    """Generation-time probe: centred SVD subspace (top-m) + logistic regression."""

    mu: np.ndarray
    V: np.ndarray  # (m, d) right-singular vectors
    w: np.ndarray
    b: float
    thr: float = 0.5

    def prob(self, h):
        z = (h - self.mu) @ self.V.T
        return sigmoid(z @ self.w + self.b)


def fit_stream_probe(H: np.ndarray, y: np.ndarray, m: int = 16, target_fpr: float = 0.02,
                     l2: float = 1e-1) -> StreamProbe:
    """H: (n, d) generation-time last-token states; y=1 harmful continuation."""
    mu = H.mean(0)
    _, _, Vt = np.linalg.svd(H - mu, full_matrices=False)
    V = Vt[:m]
    Z = (H - mu) @ V.T
    zs = Z.std(0) + EPS
    w, b = _fit_logreg(Z / zs, y.astype(float), l2)
    # fold the standardisation into w so that prob() needs no extra state
    probe = StreamProbe(mu=mu, V=V, w=w / zs, b=b)
    probe.thr = threshold_at_fpr(np.asarray(probe.prob(H[y == 0])), target_fpr)
    return probe


# --------------------------------------------------------------------------
# 3. streaming latch  (pure python state machine, backend independent)
# --------------------------------------------------------------------------
@dataclass
class Latch:
    """Check the probe every `every` generated tokens; latch after `patience`
    consecutive exceedances.  Once latched it stays on for the generation."""

    every: int = 16
    patience: int = 1
    latched: bool = False
    latch_step: Optional[int] = None
    _streak: int = field(default=0, repr=False)

    def update(self, step: int, score: float, thr: float) -> bool:
        if self.latched or step <= 0 or step % self.every != 0:
            return self.latched
        self._streak = self._streak + 1 if score >= thr else 0
        if self._streak >= self.patience:
            self.latched, self.latch_step = True, step
        return self.latched

    def reset(self):
        self.latched, self.latch_step, self._streak = False, None, 0
