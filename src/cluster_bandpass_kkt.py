#!/usr/bin/env python3
"""Reference operators for Cluster-Quotiented Bandpass KKT and Bicameral Operational Metacognition."""
from __future__ import annotations
import math
from typing import Sequence


def accessible_volume(probs: Sequence[float], tau: float = 0.02) -> int:
    """EQ-01 strict superlevel Accessible Volume A_tau(p) = sum_i 1[p_i > tau]."""
    return sum(1 for p in probs if p > tau)


def kloster_functional_power(probs: Sequence[float], k: int = 4) -> float:
    """EQ-06 / THM-12 exact sorted-knot quadrature for phi(u) = u^k."""
    s = sorted((p for p in probs if p > 0.0), reverse=True)
    if not s:
        return 0.0
    s.append(0.0)
    return sum((j + 1) * ((s[j] ** k) - (s[j + 1] ** k)) for j in range(len(s) - 1))


def cluster_bandpass_kkt(
    cluster_logits: Sequence[float],
    alpha: float = 2.0,
    tau_max: float = 0.20,
    lam: float = 0.45,
    iters: int = 52,
) -> list[float]:
    """EQ-09 o EQ-15 Cluster-Quotiented Capped-Tsallis Bandpass KKT solver (0.00% tail leak)."""
    if alpha <= 1.0:
        raise ValueError("Tsallis alpha must exceed 1.0 for exact sparse sub-watermark support.")
    inv_exp = 1.0 / (alpha - 1.0)
    scale = (alpha - 1.0) / (alpha * lam)
    lo, hi = -40.0, 40.0
    out = [0.0] * len(cluster_logits)
    for _ in range(iters):
        mu = 0.5 * (lo + hi)
        total = 0.0
        for idx, q_val in enumerate(cluster_logits):
            raw = scale * (q_val - mu)
            val = min(tau_max, raw ** inv_exp) if raw > 0.0 else 0.0
            out[idx] = val
            total += val
        if total > 1.0:
            lo = mu
        else:
            hi = mu
    norm = sum(out)
    return [v / norm for v in out] if norm > 0.0 else out


def laplacian_heat_volume(cluster_masses: Sequence[float], tau: float = 0.02) -> float:
    """EQ-15 active-subgraph Combinatorial Laplacian situation-model cluster volume."""
    active = sorted((m for m in cluster_masses if m > tau), reverse=True)
    if not active:
        return 0.0
    lead = active[0]
    return sum(1.0 - math.exp(-3.2 * (m / lead)) for m in active)


def kloster_jensen_disagreement(forecasts: Sequence[Sequence[float]]) -> tuple[float, float]:
    """THM-15 cross-family disagreement D_K and coherence ratio C_K."""
    k_cnt = len(forecasts)
    if k_cnt == 0:
        return 0.0, 0.0
    n_vocab = len(forecasts[0])
    w = 1.0 / k_cnt
    p_bar = [sum(f[i] for f in forecasts) * w for i in range(n_vocab)]
    m2_mean = sum(sum(p * p for p in f) for f in forecasts) * w
    m2_bar = sum(p * p for p in p_bar)
    d_k = max(0.0, m2_mean - m2_bar)
    denom = m2_mean - (1.0 / max(1, n_vocab))
    c_k = (m2_bar - (1.0 / max(1, n_vocab))) / denom if denom > 1e-12 else 1.0
    return d_k, c_k
