"""Tests for the live feedback offset and the alternatives it was compared with (synthetic numbers)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import compare_feedback_offset as C  # noqa: E402
from app.processing import feedback as fb  # noqa: E402


def test_live_rule_moves_halfway_after_one_answer():
    """One rating 20 points above the model moves the live score 10 points (K = 1)."""
    assert fb.session_offset([20.0]) == (10.0, 1)
    assert fb.session_offset([]) == (0.0, 0)
    assert fb.session_offset([None, 20.0, None]) == (10.0, 1)


def test_analysis_live_rule_matches_app():
    """The 'shrink K=1' rule in the analysis script is exactly the app's rule."""
    r = [12.0, -4.0, 30.0]
    assert C.offset(C.LIVE, np.array(r)) == pytest.approx(fb.session_offset(r)[0])


def test_rules_on_known_residuals():
    """last = latest difference; K=0 = plain mean; shrinkage approaches the mean as answers add up."""
    r = np.array([10.0, 20.0, 30.0])
    assert C.offset("none", r) == 0.0
    assert C.offset("last", r) == 30.0
    assert C.offset("mean (K=0)", r) == 20.0
    assert C.offset("shrink K=1", r) == pytest.approx(15.0)
    assert C.offset("shrink K=1", np.full(99, 20.0)) == pytest.approx(19.8)


def test_corrected_errors_use_only_earlier_ratings():
    """Block i is corrected only from blocks before it: a constant bias is removed fully by
    'last' and by the plain mean from the second block on."""
    p = np.array([40.0, 50.0, 60.0, 70.0])
    y = p + 15.0                                   # model always 15 points too low
    assert np.allclose(C.corrected_errors(p, y, "last"), 0.0)
    assert np.allclose(C.corrected_errors(p, y, "mean (K=0)"), 0.0)
    assert np.allclose(C.corrected_errors(p, y, "shrink K=1"), [7.5, 5.0, 3.75])
    assert np.allclose(C.corrected_errors(p, y, "none"), 15.0)


def test_shrinkage_helps_when_ratings_are_noisy_and_bias_is_small():
    """Synthetic: no true bias, noisy ratings -> shrinking towards 0 beats copying the last error."""
    rng = np.random.default_rng(0)
    e_last, e_shrink = [], []
    for _ in range(300):
        p = rng.uniform(20, 60, 4)
        y = p + rng.normal(0, 15, 4)
        e_last.append(C.corrected_errors(p, y, "last"))
        e_shrink.append(C.corrected_errors(p, y, "shrink K=1"))
    assert C.rmse(np.concatenate(e_shrink)) < C.rmse(np.concatenate(e_last))


def test_holm_and_exact_sign_flip():
    """Holm adjustment is monotone and capped at 1; an all-positive 4-cluster difference gives
    the smallest exact two-sided p, 2/16."""
    assert C.holm([0.01, 0.04, 0.5]) == pytest.approx([0.03, 0.08, 0.5])
    assert C.sign_flip_p(np.array([1.0, 2.0, 3.0, 4.0]), np.random.default_rng(0)) == pytest.approx(2 / 16)
