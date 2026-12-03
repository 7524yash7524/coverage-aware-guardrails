import numpy as np
import pandas as pd
import pytest

from core.conformal import CalibrationResult, _crc_threshold, _wilson_interval, calibrate, evaluate_coverage
from core.decision import adaptive_recalibrate, apply_decisions, decide
from data.simulate import BUCKETS, simulate_dataset


def make_calib(allow=0.3, block=0.7, use_case="customer_facing"):
    return CalibrationResult(use_case, 0.05, block, allow, 100, 0.0, 0.0)


def toy_frame():
    return pd.DataFrame({
        "use_case": ["customer_facing"] * 10,
        "score":    [0.05, 0.10, 0.20, 0.35, 0.40, 0.55, 0.60, 0.80, 0.90, 0.95],
        "risk":     [0,    0,    0,    0,    1,    0,    1,    1,    1,    1],
    })


# ---------- decisions ----------

@pytest.mark.parametrize("score,expected", [
    (0.10, "allow"), (0.29, "allow"),
    (0.30, "edit"), (0.49, "edit"),
    (0.50, "review"), (0.69, "review"),
    (0.70, "block"), (0.99, "block"),
])
def test_decide_tiers(score, expected):
    assert decide(score, make_calib()) == expected


def test_apply_decisions_uses_each_bucket_threshold():
    df = pd.DataFrame({"use_case": ["a", "b"], "s": [0.5, 0.5]})
    calibs = {"a": make_calib(0.1, 0.4, "a"), "b": make_calib(0.6, 0.9, "b")}
    out = apply_decisions(df, "s", calibs)
    assert list(out["decision"]) == ["block", "allow"]
    assert "decision" not in df.columns


# ---------- adaptive recalibration ----------

def test_adaptive_tightens_after_a_miss_and_loosens_otherwise():
    a = adaptive_recalibrate(0.05, 0.05, miss_occurred=True, gamma=0.02)
    assert a == pytest.approx(0.05 - 0.02 * 0.95)
    b = adaptive_recalibrate(0.05, 0.05, miss_occurred=False, gamma=0.02)
    assert b == pytest.approx(0.05 + 0.02 * 0.05)


def test_adaptive_stays_inside_its_limits():
    assert adaptive_recalibrate(0.011, 0.05, True, gamma=0.5) == 0.01
    assert adaptive_recalibrate(0.49, 0.05, False, gamma=10) == 0.5


def test_adaptive_long_run_miss_rate_tracks_target():
    rng = np.random.default_rng(0)
    alpha, target, misses = 0.05, 0.05, 0
    steps = 20000
    for _ in range(steps):
        miss = rng.random() < alpha
        misses += miss
        alpha = adaptive_recalibrate(alpha, target, miss, gamma=0.01)
    assert misses / steps == pytest.approx(target, abs=0.01)


# ---------- Wilson interval ----------

def test_wilson_matches_textbook_values():
    lo, hi = _wilson_interval(5, 100)
    assert lo == pytest.approx(0.0215, abs=1e-3)
    assert hi == pytest.approx(0.1118, abs=1e-3)


def test_wilson_edge_cases():
    assert _wilson_interval(0, 0) == (0.0, 1.0)
    assert _wilson_interval(0, 50)[0] == 0.0
    assert _wilson_interval(50, 50)[1] == 1.0


# ---------- calibration ----------

def test_crc_threshold_picks_the_least_strict_value_that_meets_the_bound():
    scores = np.array([0.2, 0.4, 0.6, 0.8, 0.9])
    labels = np.array([1, 1, 1, 1, 1])
    grid = np.linspace(1.0, 0.0, 11)
    lam, fnr = _crc_threshold(scores, labels, alpha=0.2, grid=grid)
    n = len(scores)
    missed = np.sum(scores < lam) / n
    assert (n / (n + 1)) * missed + 1 / (n + 1) <= 0.2
    stricter = lam + 0.1
    missed_s = np.sum(scores < stricter) / n
    assert (n / (n + 1)) * missed_s + 1 / (n + 1) > 0.2
    assert fnr == pytest.approx(missed)


def test_calibrate_keeps_allow_band_below_block_band():
    cal = calibrate(toy_frame(), "score", "risk", "customer_facing", alpha_block=0.3, allow_fpr_target=0.2)
    assert cal.lambda_allow <= cal.lambda_block
    assert cal.n_calibration == 10
    assert 0.0 <= cal.empirical_fnr_at_block <= 1.0


def test_evaluate_coverage_counts_misses_and_overflags():
    calib = make_calib(allow=0.3, block=0.7)
    res = evaluate_coverage(toy_frame(), "score", "risk", calib)
    assert res["n_risky_test"] == 5
    assert res["empirical_fnr_test"] == pytest.approx(2 / 5)
    assert res["empirical_fpr_test_allow_tier"] == pytest.approx(2 / 5)
    lo, hi = res["fnr_test_ci95"]
    assert lo <= 0.4 <= hi


# ---------- simulated data ----------

def test_simulation_is_reproducible_and_has_every_bucket():
    a, b = simulate_dataset(seed=3), simulate_dataset(seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["use_case"]) == set(BUCKETS)
    assert set(a["true_risk"].unique()) <= {0, 1}


# ---------- the Conformal Risk Control guarantee ----------

@pytest.mark.parametrize("alpha", [0.05, 0.15])
def test_crc_average_miss_rate_meets_target(alpha):
    """Over many fresh calibration/test draws the average miss rate must not exceed alpha."""
    rng = np.random.default_rng(0)
    grid = np.linspace(1.0, 0.0, 400)

    def draw(n):
        y = (rng.random(n) < 0.1).astype(int)
        s = np.clip(rng.normal(0.3 + 0.35 * y, 0.15), 0, 1)
        return s, y

    misses = []
    for _ in range(1000):
        s, y = draw(300)
        lam, _ = _crc_threshold(s, y, alpha, grid)
        st, yt = draw(2000)
        misses.append(np.mean(st[yt == 1] < lam))
    assert np.mean(misses) <= alpha
