"""Tests for decide() with synthetic metrics. Run from the project root: pytest partB"""
import copy

import pytest

from eta_mlflow import decide

PROD = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 3.0}


def cand(**overrides):
    c = {"mae": 8.0, "mae_rush": 9.0, "mae_rain": 9.0, "p95_ms": 4.0}
    c.update(overrides)
    return c


def test_clear_improvement_is_promoted():
    out = decide(PROD, cand())
    assert out["promote"] is True
    assert set(out) == {"criteria", "promote"}
    assert all(v is True for v in out["criteria"].values())


@pytest.mark.parametrize("mae, ok", [(9.7, True), (9.71, False)])   # 3.0 % vs 2.9 % gain
def test_mae_gain_boundary(mae, ok):
    out = decide(PROD, cand(mae=mae))
    assert out["criteria"]["mae_gain"] is ok
    assert out["promote"] is ok


def test_worse_candidate_is_blocked():
    out = decide(PROD, cand(mae=10.5))
    assert out["criteria"]["mae_gain"] is False and out["promote"] is False


@pytest.mark.parametrize("p95, ok", [(10.0, True), (10.01, False)])
def test_latency_boundary(p95, ok):
    out = decide(PROD, cand(p95_ms=p95))
    assert out["criteria"]["p95_latency"] is ok
    assert out["promote"] is ok


@pytest.mark.parametrize("rush, ok", [(12.6, True), (12.61, False)])   # prod 12.0, +5 % = 12.6
def test_rush_slice_boundary(rush, ok):
    out = decide(PROD, cand(mae_rush=rush))
    assert out["criteria"]["rush_slice"] is ok
    assert out["promote"] is ok


def test_rain_slice_regression_blocks_despite_overall_gain():
    out = decide(PROD, cand(mae=5.0, mae_rain=11.6))        # 50 % better overall, rain 5.5 % worse
    assert out["criteria"]["mae_gain"] is True
    assert out["criteria"]["rain_slice"] is False
    assert out["promote"] is False


def test_custom_thresholds():
    c = cand(mae=5.0)                                       # 50 % gain
    assert decide(PROD, c)["promote"] is True
    assert decide(PROD, c, min_rel_gain=0.60)["promote"] is False
    assert decide(PROD, cand(p95_ms=12.0), max_p95_ms=15.0)["promote"] is True
    assert decide(PROD, cand(mae_rush=13.0), max_slice_regression=0.10)["promote"] is True


def test_decide_is_pure():
    p, c = copy.deepcopy(PROD), cand()
    first = decide(p, c)
    assert p == PROD and c == cand()
    assert decide(p, c) == first
