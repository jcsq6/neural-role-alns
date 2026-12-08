"""Paired-instance statistics (Section 4.2), percentiles, Student-t distribution; stdlib only."""
from __future__ import annotations

import math
import statistics as st


def paired(diffs: list[float]) -> tuple[float, float, float]:
    """Mean, SE, t of the per-instance differences; SE = s / sqrt(I) (Eq. (19); s divides by I - 1).

    With one value per instance this already is the cluster-robust SE with the G/(G-1) correction."""
    n = len(diffs)
    m = st.fmean(diffs)
    se = st.stdev(diffs) / math.sqrt(n)
    return m, se, (m / se if se > 0 else math.copysign(math.inf, m))


def pct(xs: list[float], q: float) -> float:
    """Linear-interpolated percentile (numpy 'linear' / statistics 'inclusive'), q in [0, 100]."""
    s = sorted(xs)
    if not s:
        return float("nan")
    h = (len(s) - 1) * q / 100.0
    lo = int(math.floor(h))
    if lo + 1 >= len(s):
        return s[-1]
    return s[lo] + (h - lo) * (s[lo + 1] - s[lo])


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-16:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: int) -> float:
    """P(T <= t) for Student's t with ``df`` degrees of freedom."""
    if df <= 0:
        return float("nan")
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2.0, 0.5, x)
    return tail if t <= 0.0 else 1.0 - tail


def t_ppf(p: float, df: int) -> float:
    """Inverse CDF by bisection (exact to ~1e-10)."""
    lo, hi = -200.0, 200.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
