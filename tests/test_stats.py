"""The paired-instance statistics of the reports (Section 4.2, Eq. (19))."""

from __future__ import annotations

import math

import pytest

from nralns.report.stats import paired, t_cdf, t_ppf


def test_paired_mean_se_t_by_hand() -> None:
    # differences 1, 2, 3, 6: mean 3, s^2 = (4 + 1 + 0 + 9) / 3 = 14/3, SE = s / sqrt(4)
    mean, se, t = paired([1.0, 2.0, 3.0, 6.0])
    assert mean == 3.0
    assert se == pytest.approx(math.sqrt(14 / 3) / 2, rel=1e-15)
    assert t == pytest.approx(3.0 / (math.sqrt(14 / 3) / 2), rel=1e-15)


def test_paired_sign_and_zero_spread() -> None:
    assert paired([-1.0, -3.0])[2] < 0
    assert paired([0.5, 0.5, 0.5]) == (0.5, 0.0, math.inf)


def test_student_t() -> None:
    assert t_cdf(0.0, 7) == 0.5
    assert t_ppf(0.975, 10) == pytest.approx(2.228138852, abs=1e-8)
    assert t_cdf(2.228138852, 10) == pytest.approx(0.975, abs=1e-9)
