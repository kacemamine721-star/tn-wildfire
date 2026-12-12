"""Daily danger end to end on synthetic weather (seeded, labelled test data only): the real `Daily` data object and
`run` (forward chaining, every scorer, the benchmark), with fires planted on dry, windy days. Checks that every test
year is scored by models trained on earlier years only (the run refuses otherwise), that the planted weather rule is
found on the day of the fire (`when_auc`), and that the benchmark compares every candidate with the same XGBoost.
"""

import numpy as np
import pandas as pd
import pytest

from chehili.danger import daily as dd
from chehili.geo.grid import Grid
from chehili.settings import load_config
from tests.fixtures import synthetic as syn

YEARS = list(range(2015, 2021))  # 2020 plays the external year (D-079)
EXTERNAL = 2020
SEASON = [5, 6, 7, 8, 9, 10]


def _weather(grid: Grid, days: pd.DatetimeIndex, rng) -> dict:
    """3 x 4 ERA5-like cells over the grid; FWI driven by a smooth random dryness, the other variables noise."""
    lon0, lat0 = grid.to_lonlat(np.array([grid.x0]), np.array([grid.y0]))
    lat, lon = lat0[0] + np.array([0.05, -0.05, -0.15]), lon0[0] + np.array([-0.05, 0.05, 0.15, 0.25])
    n, shape = len(days), (len(days), len(lat), len(lon))
    dry = np.cumsum(rng.normal(size=shape), axis=0)
    dry = (dry - pd.DataFrame(dry.reshape(n, -1)).rolling(20, min_periods=1).mean().to_numpy().reshape(shape))
    season = np.sin(np.pi * (days.dayofyear.to_numpy() - 60) / 300).clip(0)[:, None, None]
    wx = {k: rng.normal(size=shape).astype("float32") for k in dd.WEATHER if k not in ("fwi_7d", "rain_30d", "t2m_7d")}
    wx["fwi"] = (20 * season + 4 * dry).clip(0).astype("float32")
    wx["t2m_c"], wx["rh_pct"] = 20 + 10 * season + rng.normal(size=shape), 60 - 20 * season + rng.normal(size=shape)
    wx["rain24_mm"] = rng.exponential(1.0, size=shape) * (rng.random(shape) < 0.2)
    wx["wind_max_kmh"] = 20 + 5 * rng.normal(size=shape)
    return {"days": days, "lat": lat, "lon": lon, **wx}


@pytest.fixture(scope="module")
def daily(tmp_path_factory):
    rng = np.random.default_rng(syn.SEED)
    grid = Grid("EPSG:32632", 250.0, 500000.0, 4100000.0, 60, 48)  # a whole number of 1 km blocks
    cube = tmp_path_factory.mktemp("cube")
    syn.write_cube(grid, cube, YEARS, [4, 5, 6, 7, 8, 9])
    mask = np.zeros(grid.shape, bool)
    mask[4:44, 4:56] = True
    layers = {k: rng.normal(size=grid.shape) for k in dd.STATIC}
    blocks = dd.make_blocks(grid, mask, layers, 4)
    days = pd.date_range(f"{YEARS[0] - 1}-10-01", f"{YEARS[-1]}-12-31")
    data = dd.Daily(grid, blocks, _weather(grid, days, rng), cube, range(YEARS[0], YEARS[-1] + 1), SEASON)
    # planted rule: a block-day in season burns with a probability that rises with its FWI
    use = np.flatnonzero(days.month.isin(SEASON) & (days.year >= YEARS[0]))
    fwi = data.wx["fwi"][use][:, data.cell]  # (days, blocks)
    p = 4e-4 * np.exp((fwi - fwi.mean()) / fwi.std())
    d, b = np.nonzero(rng.random(p.shape) < p)
    fires = pd.DataFrame({"block": b, "day": use[d], "n_hotspots": rng.integers(1, 8, len(b))})
    cfg = {**load_config("danger")["daily"], "years": [YEARS[0], EXTERNAL - 1], "first_test_year": 2017,
           "calibration": {"scorers": ["xgb", "additive"], "min_years": 2},
           "xgb": {**load_config("danger")["daily"]["xgb"], "n_estimators": 60}, "drop_groups": {}}
    cfg["benchmark"] = {**cfg["benchmark"], "rf": {**cfg["benchmark"]["rf"], "n_estimators": 40},
                        "mlp": {**cfg["benchmark"]["mlp"], "max_iter": 50}}
    return data, fires, cfg


def test_every_test_year_is_scored_from_earlier_years_with_the_planted_rule_found(daily):
    data, fires, cfg = daily
    res = dd.run(data, fires, SEASON, cfg)
    rows, calib = res.rows, res.calib
    assert sorted(rows["test_year"].unique()) == [2017, 2018, 2019]
    when = rows[rows["metric"] == "when_auc"].groupby("scorer")["value"].mean()
    assert when["fwi"] > 0.6 and when["xgb"] > 0.6, when  # the day of the fire stands out by its weather
    assert when["climatology"] == pytest.approx(0.5)  # a map that does not change by day cannot pick the day
    assert set(calib["scorer"]) == {"additive", "xgb", "xgb_no_history"}


def test_benchmark_scores_every_candidate_on_the_same_samples(daily):
    data, fires, cfg = daily
    plain = dd.run(data, fires, SEASON, cfg).rows
    bench = dd.run(data, fires, SEASON, cfg, bench=True).rows
    assert {"logistic", "rf", "hgb", "mlp", "xgb_windows", "xgb_weekday", "xgb"} <= set(bench["scorer"])
    key = ["test_year", "metric", "scorer"]
    same = plain[plain["scorer"].isin(["xgb", "fwi", "climatology"])].merge(bench, on=key, suffixes=("", "_b"))
    np.testing.assert_allclose(same["value"], same["value_b"])  # same samples, same XGBoost, same scores


@pytest.fixture(scope="module")
def forward_and_external(daily):
    data, fires, cfg = daily
    return dd.run(data, fires, SEASON, cfg), dd.run(data, fires, SEASON, cfg, external=EXTERNAL)


def test_the_external_year_changes_no_forward_score(forward_and_external):
    fwd, ext = forward_and_external
    key = ["test_year", "variant", "scorer", "metric"]
    m = fwd.rows.merge(ext.rows[ext.rows["test_year"] < EXTERNAL], on=key, how="outer", indicator=True)
    assert (m["_merge"] == "both").all()
    np.testing.assert_allclose(m["value_x"], m["value_y"], rtol=0, atol=1e-12)
    assert EXTERNAL in set(ext.rows["test_year"]) and ext.external["year"] == EXTERNAL
    assert set(fwd.preds["scorer"]) == {"xgb", "additive"} and fwd.external is None


def test_calibration_uses_earlier_years_only_and_keeps_the_ranking(forward_and_external):
    _, ext = forward_and_external
    rows, bins, cal, coefs = dd.calibrate(ext.preds, 2, EXTERNAL)
    assert sorted(cal["test_year"].unique()) == [2019, EXTERNAL]
    assert set(coefs.loc[coefs["test_year"] == 2019, "fitted_on"]) == {"2017-2018"}
    assert set(coefs.loc[coefs["test_year"] == EXTERNAL, "fitted_on"]) == {"2017-2019"}  # never itself
    for _, g in cal.groupby(["test_year", "scorer"]):
        o = np.argsort(g["p"].to_numpy(), kind="stable")
        assert np.all(np.diff(g["p_platt"].to_numpy()[o]) >= 0)  # monotone: every ranking score is unchanged
    assert {"log_loss", "brier", "expected_over_observed", "cal_slope", "cal_intercept"} <= set(rows["metric"])
    assert {"xgb", "xgb_platt"} <= set(bins["scorer"])


def test_platt_corrects_a_score_that_is_too_high():
    rng = np.random.default_rng(42)
    p_true = 10 ** rng.uniform(-4, -1, 200000)
    y = (rng.random(len(p_true)) < p_true).astype(int)
    w = np.ones(len(y))
    f, (_, b) = dd.platt(np.clip(4 * p_true, 0, 0.99), y, w)  # four times too high
    raw = dd.probability_scores(np.clip(4 * p_true, 0, 0.99), y, w)
    cal = dd.probability_scores(f(np.clip(4 * p_true, 0, 0.99)), y, w)
    assert raw["expected_over_observed"] > 3 and abs(cal["expected_over_observed"] - 1) < 0.05
    assert cal["log_loss"] < raw["log_loss"] and b > 0


def test_external_intervals_reproduce_the_scores_of_the_run(forward_and_external):
    _, ext = forward_and_external
    _, _, cal, _ = dd.calibrate(ext.preds, 2, EXTERNAL)
    iv = dd.external_intervals(ext.external, cal[cal["test_year"] == EXTERNAL], dd.REFERENCES, 200, 42)
    r = ext.rows[(ext.rows["test_year"] == EXTERNAL) & (ext.rows["variant"] == "full")]
    m = iv.merge(r, on=["metric", "scorer"], suffixes=("", "_run"))
    assert set(m["metric"]) == {"roc_auc", "capture_top1", "capture_top5", "when_auc"}
    np.testing.assert_allclose(m["value"], m["value_run"], atol=1e-9)
    assert (m["lo"] <= m["value"] + 1e-12).all() and (m["value"] <= m["hi"] + 1e-12).all()
    assert {"xgb", "additive"} == set(iv.loc[iv["metric"] == "log_loss_platt_minus_raw", "scorer"])


def test_platt_finds_the_right_coefficients_on_rare_weighted_samples():
    """Block-day chances near 1e-5 and non-fire samples weighted 50: unscaled, the solver bent the slope (D-079)."""
    rng = np.random.default_rng(42)
    p_true = 10 ** rng.uniform(-6, -2.5, 4_000_000)
    y = rng.random(len(p_true)) < p_true
    keep = y | (rng.random(len(y)) < 0.02)
    p_true, y = p_true[keep], y[keep].astype(int)
    w = np.where(y == 1, 1.0, 50.0)
    s = 2 * p_true  # twice too high
    _, (a, b) = dd.platt(s, y, w)
    # reference: the exact weighted maximum likelihood by Newton's method on (1, logit s)
    x = np.c_[np.ones(len(s)), np.log(s / (1 - s))]
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        q = 1 / (1 + np.exp(-x @ beta))
        beta += np.linalg.solve(x.T @ (x * (w * q * (1 - q))[:, None]), x.T @ (w * (y - q)))
    np.testing.assert_allclose([a, b], beta, atol=2e-3)
    assert abs(beta[0] + np.log(2)) < 0.5 and abs(beta[1] - 1) < 0.1  # and near the truth, within sampling noise
