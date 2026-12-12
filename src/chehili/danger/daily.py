"""Daily fire danger on 1 km blocks: simple references, a small additive model and XGBoost, in forward chaining.

Question answered: given the weather of the day (ERA5-Land analysis, i.e. a perfect forecast), where and when do
forest fires start? Every test year is scored by models that saw earlier years only.

Scores (population of forest block-days, May-October):
- roc_auc, capture_top1, capture_top5: over all places and days;
- where_auc: places compared within the same day;
- when_auc: the fire day compared with the other days of the same month at the same block. A map that does not
  change from day to day scores 0.5 here, so this is the pure skill of daily weather.
The suffix _big keeps only the fires with many detections.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from chehili.features.extract import cube_path
from chehili.geo.grid import Grid, read_raster
from chehili.models.evaluate import capture_at_top, within_month_auc
from chehili.models.forward import fire_history

log = logging.getLogger(__name__)

WEATHER = ["t2m_c", "rh_pct", "wind_kmh", "wind_max_kmh", "u10", "v10", "rain24_mm", "swvl1",
           "ffmc", "dmc", "dc", "isi", "bui", "fwi", "fwi_7d", "rain_30d", "t2m_7d"]
STATIC = ["elevation", "slope", "northness", "eastness", "tpi", "frac_tree", "frac_shrub", "frac_crop", "frac_built",
          "dist_road_m", "pop_log"]
MONTHLY = ["ndvi", "ndvi_anom", "nbr"]  # of the month before; needs the past-only vegetation of D-028
REFERENCES = ["climatology", "fwi"]
# longer weather memory, only for the model benchmark (D-049): what a sequence model would learn from past weather
WINDOWS = ["t2m_30d", "rh_30d", "fwi_30d", "wind_max_7d", "rain_90d", "days_since_rain"]
HISTORY_FLOOR = 1e-3  # fires per year in the kernel: keeps the logarithm finite where nothing burned yet


def danger_day(start: pd.Series, night_shift_h: int) -> pd.Series:
    """UTC day whose weather a detection belongs to: night overpasses (00-02 UTC) go to the day before."""
    return (pd.to_datetime(start, utc=True) - pd.Timedelta(hours=night_shift_h)).dt.tz_localize(None).dt.normalize()


def rolling(a: np.ndarray, n: int, how: str) -> np.ndarray:
    """Mean or sum over the n days that end on each day (NaN until n days exist)."""
    c = np.cumsum(np.nan_to_num(a), axis=0, dtype="float64")
    out = np.full(a.shape, np.nan)
    out[n - 1 :] = c[n - 1 :] - np.concatenate([np.zeros((1, *a.shape[1:])), c[:-n]])
    out[:, ~np.isfinite(a).all(axis=0)] = np.nan
    return out / n if how == "mean" else out


def days_since(event: np.ndarray) -> np.ndarray:
    """Days since the last True along axis 0, the day itself counting 0 (NaN until a first True)."""
    t = np.arange(len(event), dtype="float64").reshape(-1, *[1] * (event.ndim - 1))
    last = np.maximum.accumulate(np.where(event, t, -1.0), axis=0)
    return np.where(last >= 0, t - last, np.nan)


@dataclass
class Blocks:
    """Forest blocks: id, centre (m), number of forest cells, mean static layers and their ERA5-Land cell."""

    index: np.ndarray  # (block rows, block cols) -> position or -1
    xy: np.ndarray
    cells: np.ndarray
    static: pd.DataFrame
    members: tuple[np.ndarray, np.ndarray, np.ndarray]  # forest cell rows, cols, block position
    size: int

    def mean(self, layer: np.ndarray) -> np.ndarray:
        """Mean of a 250 m layer over the forest cells of each block, ignoring missing cells."""
        r, c, k = self.members
        v = layer[r, c]
        ok = np.isfinite(v)
        n = np.bincount(k[ok], minlength=len(self.cells))
        with np.errstate(invalid="ignore"):
            return np.where(n > 0, np.bincount(k[ok], weights=v[ok], minlength=len(self.cells)) / n, np.nan)


def make_blocks(grid: Grid, mask: np.ndarray, layers: dict[str, np.ndarray], size: int) -> Blocks:
    if grid.height % size or grid.width % size:
        raise ValueError("the grid is not a whole number of blocks")
    r, c = np.nonzero(mask)
    code = (r // size) * (grid.width // size) + c // size
    ids, pos, n = np.unique(code, return_inverse=True, return_counts=True)
    index = np.full(grid.height // size * (grid.width // size), -1)
    index[ids] = np.arange(len(ids))
    br, bc = np.divmod(ids, grid.width // size)
    step = size * grid.cell
    xy = np.c_[grid.x0 + (bc + 0.5) * step, grid.y0 - (br + 0.5) * step]
    b = Blocks(index.reshape(grid.height // size, -1), xy, n, pd.DataFrame(), (r, c, pos), size)
    b.static = pd.DataFrame({k: b.mean(v) for k, v in layers.items()})
    return b


class Daily:
    """Predictor values of any (block, day) pair."""

    def __init__(self, grid: Grid, blocks: Blocks, wx: dict, cube_dir: Path, years: range, season: list[int]):
        self.b, self.days = blocks, wx["days"]
        la, lo = np.nonzero(np.isfinite(wx["fwi"]).all(axis=0))
        # nearest land cell: ERA5-Land has no value over the sea, so a few coastal blocks use their neighbour
        cx = np.c_[grid.to_xy(wx["lon"][lo], wx["lat"][la])]
        dist, near = cKDTree(cx).query(blocks.xy)
        log.info("%d forest blocks on %d weather cells, farthest %.1f km", len(near), len(set(near)), dist.max() / 1000)
        self.max_weather_km, self.cell = float(dist.max() / 1000), near
        v = dict(wx)
        v["fwi_7d"], v["t2m_7d"] = rolling(wx["fwi"], 7, "mean"), rolling(wx["t2m_c"], 7, "mean")
        v["rain_30d"] = rolling(wx["rain24_mm"], 30, "sum")
        for k, n in (("t2m", "t2m_c"), ("rh", "rh_pct"), ("fwi", "fwi")):
            v[f"{k}_30d"] = rolling(wx[n], 30, "mean")
        v["wind_max_7d"], v["rain_90d"] = rolling(wx["wind_max_kmh"], 7, "mean"), rolling(wx["rain24_mm"], 90, "sum")
        v["days_since_rain"] = days_since(wx["rain24_mm"] >= 1.0)  # days since the last day with 1 mm of rain
        self.wx = {k: v[k][:, la, lo].astype("float32") for k in WEATHER + WINDOWS}
        self.monthly = {}
        for y in years:
            for m in season:  # vegetation of the month before
                a, names = read_raster(cube_path(cube_dir, y, m - 1), grid)
                self.monthly[y * 100 + m] = np.c_[tuple(blocks.mean(a[names.index(n)]) for n in MONTHLY)]

    def frame(self, block: np.ndarray, day: np.ndarray) -> pd.DataFrame:
        """`day` is a position in `self.days`."""
        d = self.days[day]
        df = pd.DataFrame({"block": block, "day": day, "year": d.year, "month": d.month, "doy": d.dayofyear,
                           "weekday": d.dayofweek})  # 0 = Monday
        for k, a in self.wx.items():
            df[k] = a[day, self.cell[block]]
        df["forest_cells"] = self.b.cells[block]
        for k in self.b.static:
            df[k] = self.b.static[k].to_numpy()[block]
        ym, out = (df["year"] * 100 + df["month"]).to_numpy(), np.empty((len(df), len(MONTHLY)))
        for k in np.unique(ym):
            out[ym == k] = self.monthly[k][block[ym == k]]
        df[MONTHLY] = out
        return df


def fire_block_days(fires: pd.DataFrame, blocks: Blocks, grid: Grid, days: pd.DatetimeIndex, cfg: dict) -> pd.DataFrame:
    """One row per (block, day) with a forest fire start: n_hotspots = the largest fire that started there."""
    r, c = grid.rowcol_from_id(fires["cell_id"].to_numpy())
    f = pd.DataFrame({
        "block": blocks.index[r // blocks.size, c // blocks.size],
        "day": days.get_indexer(danger_day(fires["start"], cfg["night_shift_h"])),
        "n_hotspots": fires["n_hotspots"].to_numpy(),
    })
    if (f[["block", "day"]] < 0).any().any():
        raise ValueError("fire outside the forest blocks or the weather record")
    return f.groupby(["block", "day"], as_index=False)["n_hotspots"].max()


def when_auc(score: np.ndarray, is_fire: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Per fire: share of the other days of its block-month with a lower score (ties count half).
    `group` numbers the fires; each group holds one fire day and its comparison days."""
    out = []
    for i in pd.Series(np.arange(len(group))).groupby(group).indices.values():
        s, o = score[i][is_fire[i]], score[i][~is_fire[i]]
        out.append(np.mean((o < s) + 0.5 * (o == s)))
    return np.array(out)


def additive_model() -> object:
    """Fire history x forest area x smooth FWI effect x smooth season (the structure of Firelihood, without its
    Bayesian spatial field)."""
    return make_pipeline(
        ColumnTransformer([
            ("log", StandardScaler(), ["log_history", "log_forest"]),
            ("fwi", SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant"), ["fwi"]),
            ("doy", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), ["doy"]),
        ]),
        LogisticRegression(C=1.0, max_iter=2000),
    )


def benchmark_models(cfg: dict) -> dict[str, object]:
    """Candidate models of the benchmark (D-049), parameters fixed in configs/danger.yaml before the run.
    Logistic regression and the neural network need no missing value: medians of the training years fill them."""
    b, seed = cfg["benchmark"], cfg["seed"]
    return {
        "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(**b["logistic"], random_state=seed)),
        "rf": RandomForestClassifier(**b["rf"], random_state=seed, n_jobs=4),
        "hgb": HistGradientBoostingClassifier(**b["hgb"], random_state=seed),
        "mlp": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             MLPClassifier(**{**b["mlp"], "hidden_layer_sizes": tuple(b["mlp"]["hidden_layer_sizes"])},
                                           random_state=seed)),
    }


@dataclass
class DailyRun:
    """Result of `run`."""

    rows: pd.DataFrame  # scores per test year x variant x scorer x metric
    calib: pd.DataFrame  # expected against observed fires per year (raw output)
    preds: pd.DataFrame  # test-year predictions of the scorers to calibrate: test_year, scorer, p, label, w
    external: dict | None  # external year: its samples and every scorer's predictions, for its intervals (D-079)


def _draw_nonfire(rng, nb: int, days: np.ndarray, frac: float, fire_key: np.ndarray, n_fire: int):
    """Uniform sample of block-days without fire among `days`; returns (keys, share really kept)."""
    n = rng.binomial(nb * len(days), frac)
    neg = np.unique(rng.integers(0, nb, n) * 100000 + days[rng.integers(0, len(days), n)])
    neg = neg[~np.isin(neg, fire_key)]
    return neg, len(neg) / (nb * len(days) - n_fire)  # share really kept, after removing duplicates


def run(data: Daily, fires: pd.DataFrame, season: list[int], cfg: dict,
        bench: bool = False, external: int | None = None) -> DailyRun:
    """Forward chaining over the test years. `fires` from fire_block_days.
    With `bench`, the scorers are the references, XGBoost and the candidates of the benchmark (D-049).
    With `external` (a year after `cfg["years"]`), that year is also scored, by models trained on every year of
    `cfg["years"]`; its non-fire block-days are drawn apart, so the samples of the other years do not change (D-079)."""
    from xgboost import XGBClassifier

    rng, frac = np.random.default_rng(cfg["seed"]), cfg["nonfire_fraction"]
    y0, y1 = cfg["years"]
    if external is not None and external <= y1:
        raise ValueError(f"the external year {external} is inside the forward years")
    use = np.flatnonzero((data.days.year >= y0) & (data.days.year <= y1) & data.days.month.isin(season))
    ext_use = (np.flatnonzero((data.days.year == external) & data.days.month.isin(season)) if external is not None
               else np.array([], int))
    nb = len(data.b.cells)
    fires = fires[fires["day"].isin(np.r_[use, ext_use])].reset_index(drop=True)
    fire_year = data.days.year.to_numpy()[fires["day"]]
    fire_key = fires["block"].to_numpy() * 100000 + fires["day"].to_numpy()

    neg, frac = _draw_nonfire(rng, nb, use, frac, fire_key, int((fire_year <= y1).sum()))
    if external is not None:
        neg_x, frac_x = _draw_nonfire(np.random.default_rng([cfg["seed"], external]), nb, ext_use,
                                      cfg["nonfire_fraction"], fire_key, int((fire_year == external).sum()))
    # comparison days: the whole month of every fire at its block
    ym = (data.days.year * 100 + data.days.month).to_numpy()
    cmp_rows = []
    for g, (b, d) in enumerate(zip(fires["block"], fires["day"], strict=True)):
        k = np.flatnonzero(ym == ym[d])
        other = ~np.isin(b * 100000 + k, fire_key) | (k == d)
        cmp_rows.append(pd.DataFrame({"block": b, "day": k[other], "group": g, "is_fire": k[other] == d}))
    cmp_ = pd.concat(cmp_rows, ignore_index=True)

    def prepare(block, day):
        df = data.frame(np.asarray(block), np.asarray(day))
        h = fire_history(data.b.xy[fires["block"]], fire_year, data.b.xy[df["block"]], df["year"].to_numpy(),
                         cfg["density_bandwidth_m"])
        df["log_history"] = np.log(h + HISTORY_FLOOR)
        df["log_forest"] = np.log(df["forest_cells"])
        return df

    allf = pd.concat([prepare(fires["block"], fires["day"]).assign(label=1, w=1.0, big=fires["n_hotspots"].to_numpy()
                                                                   >= cfg["big_fire_hotspots"]),
                      prepare(neg // 100000, neg % 100000).assign(label=0, w=1 / frac, big=False)], ignore_index=True)
    if external is not None:  # appended after the forward samples, so their order and the trained models do not change
        allf = pd.concat([allf, prepare(neg_x // 100000, neg_x % 100000).assign(label=0, w=1 / frac_x, big=False)],
                         ignore_index=True)
    comp = pd.concat([prepare(cmp_["block"], cmp_["day"]), cmp_[["group", "is_fire"]]], axis=1)
    bad = allf[["fwi", "log_forest"]].isna().any(axis=None)
    if bad:
        raise ValueError("missing weather in the samples")
    tree = ["doy", "log_forest", *WEATHER, *STATIC, *MONTHLY]
    rows, calib, preds, ext = [], [], [], None
    keep_p = set(cfg.get("calibration", {}).get("scorers", [])) if not bench else set()
    test_years = [*range(cfg["first_test_year"], y1 + 1), *([external] if external is not None else [])]
    for ty in test_years:
        # the first year has no fire history, so it only serves as history
        tr, te = allf[(allf["year"] < ty) & (allf["year"] > y0)], allf[allf["year"] == ty]
        if tr["year"].max() >= ty or (te["year"] != ty).any():  # guard: training never sees the test year
            raise RuntimeError(f"test year {ty}: training reaches year {tr['year'].max()}")
        co = comp[comp["year"] == ty]
        past = fires[fire_year < ty]
        share = np.bincount(data.days.month.to_numpy()[past["day"]], minlength=13) / len(past)

        def clim(d, share=share):
            return np.exp(d["log_history"] + d["log_forest"]) * share[d["month"]]

        def fitted(model, cols, tr=tr):
            model.fit(tr[cols], tr["label"])

            def predict(d):
                p = model.predict_proba(d[cols])[:, 1].astype(float)
                return p * frac / (p * frac + 1 - p)  # undo the subsampling of non-fire block-days
            return predict

        scorers = {
            "climatology": clim,
            "fwi": lambda d: d["fwi"],
            "climatology_x_fwi": lambda d, clim=clim: clim(d) * d["fwi"],
            "additive": fitted(additive_model(), ["log_history", "log_forest", "fwi", "doy"]),
            "xgb_no_history": fitted(XGBClassifier(**cfg["xgb"], random_state=cfg["seed"], n_jobs=4), tree),
            "xgb": fitted(XGBClassifier(**cfg["xgb"], random_state=cfg["seed"], n_jobs=4), [*tree, "log_history"]),
        }
        if bench:  # same samples and years; the candidates use the predictors of the full XGBoost
            full = [*tree, "log_history"]
            scorers = {k: scorers[k] for k in ("climatology", "fwi", "xgb")}
            scorers |= {k: fitted(m, full) for k, m in benchmark_models(cfg).items()}
            for k, extra in (("xgb_windows", WINDOWS), ("xgb_weekday", ["weekday"])):
                scorers[k] = fitted(XGBClassifier(**cfg["xgb"], random_state=cfg["seed"], n_jobs=4), [*full, *extra])
        runs = [("full", name, fn) for name, fn in scorers.items()]
        # ablation (same parameters): XGBoost without each named group of predictors, compared with the full XGBoost
        runs += [(f"no_{g}", "xgb", fitted(XGBClassifier(**cfg["xgb"], random_state=cfg["seed"], n_jobs=4),
                                           [c for c in [*tree, "log_history"] if c not in gone]))
                 for g, gone in cfg.get("drop_groups", {}).items() if not bench]
        y, w, day = (te[k].to_numpy() for k in ("label", "w", "day"))
        if ty == external:
            ext = {"year": ty, "label": y, "w": w, "is_fire": co["is_fire"].to_numpy(), "group": co["group"].to_numpy(),
                   "p": {}, "pc": {}}
        for variant, name, fn in runs:
            p, pc = np.asarray(fn(te), float), np.asarray(fn(co), float)
            if variant == "full" and name in keep_p:
                preds.append(pd.DataFrame({"test_year": ty, "scorer": name, "p": p, "label": y, "w": w}))
            if variant == "full" and ext is not None:
                ext["p"][name], ext["pc"][name] = p, pc
            per = when_auc(pc, co["is_fire"].to_numpy(), co["group"].to_numpy())
            big = fires["n_hotspots"].to_numpy()[np.sort(co["group"].unique())] >= cfg["big_fire_hotspots"]
            keep = (y == 0) | te["big"].to_numpy()
            ms = {
                "roc_auc": roc_auc_score(y, p, sample_weight=w), "where_auc": within_month_auc(y, p, w, day),
                "when_auc": per.mean(), "capture_top1": capture_at_top(y, p, w, 0.01),
                "capture_top5": capture_at_top(y, p, w, 0.05),
                "roc_auc_big": roc_auc_score(y[keep], p[keep], sample_weight=w[keep]) if big.any() else np.nan,
                "when_auc_big": per[big].mean() if big.any() else np.nan,
            }
            rows += [{"test_year": ty, "n_fire": int(y.sum()), "n_big": int(big.sum()), "variant": variant,
                      "scorer": name, "metric": k, "value": float(v)} for k, v in ms.items()]
            if variant == "full" and name in ("additive", "xgb", "xgb_no_history") and not bench:
                calib.append({"test_year": ty, "scorer": name, "observed": int(y.sum()),
                              "expected": float((p * w).sum())})
        log.info("daily %d (%d fires, %d big): %s", ty, int(y.sum()), int(big.sum()),
                 {f"{r['scorer']}/{r['variant']}": round(r["value"], 3) for r in rows
                  if r["test_year"] == ty and r["metric"] == "roc_auc"})
    preds = (pd.concat(preds, ignore_index=True) if preds
             else pd.DataFrame(columns=["test_year", "scorer", "p", "label", "w"]))
    return DailyRun(pd.DataFrame(rows), pd.DataFrame(calib), preds, ext)


# --- calibrated probability and the external year (D-079) ---
EPS = 1e-12


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _logistic_fit(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """(intercept, slope) of a weighted logistic regression of y on x, no penalty. x is centred and scaled for the
    solver, then the coefficients are mapped back: block-day logits sit near -9, and unscaled the solver stops early,
    bending the slope instead of moving the intercept (found on the forward years, D-079)."""
    mu = np.average(x, weights=w)
    sd = np.sqrt(np.average((x - mu) ** 2, weights=w))
    m = LogisticRegression(penalty=None, max_iter=10000, tol=1e-10).fit(((x - mu) / sd).reshape(-1, 1), y,
                                                                        sample_weight=w / w.mean())
    b = float(m.coef_[0, 0]) / sd
    return float(m.intercept_[0]) - b * mu, b


def platt(p: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Platt scaling: weighted logistic regression of the label on logit(p). Monotone (slope > 0 checked), so every
    ranking score stays the same. Returns the calibrating function and its (intercept, slope)."""
    a, b = _logistic_fit(_logit(p), y, w)
    if b <= 0:
        raise ValueError(f"Platt slope {b:.3f} is not positive: the scores do not rank fires")
    return (lambda q: 1 / (1 + np.exp(-(a + b * _logit(q))))), (a, b)


def probability_scores(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Weighted over the block-days: log loss, Brier score, expected / observed fires, calibration intercept and slope
    (logistic of the label on logit p: a perfect probability gives 0 and 1)."""
    q = np.clip(p, EPS, 1 - EPS)
    ll = -(y * np.log(q) + (1 - y) * np.log(1 - q))
    a, b = _logistic_fit(_logit(p), y, w)
    return {"log_loss": float((w * ll).sum() / w.sum()), "brier": float((w * (p - y) ** 2).sum() / w.sum()),
            "expected_over_observed": float((w * p).sum() / max(y.sum(), 1)), "cal_intercept": a, "cal_slope": b}


BIN_EDGES = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1.0]  # block-day probability, fixed before the run (D-079)


def calibrate(preds: pd.DataFrame, min_years: int, external: int | None = None):
    """Forward Platt scaling: the calibrator of year Y is fitted on the predictions of the earlier forward test years
    only (never the external year), and Y is calibrated if it has at least `min_years` of them.
    Returns (rows for `summarise`: raw scorer and `<scorer>_platt`, reliability bins over the forward calibrated years,
    predictions with `p_platt`, Platt coefficients per year)."""
    rows, out, coefs = [], [], []
    for scorer, g in preds.groupby("scorer"):
        forward = sorted(set(g["test_year"]) - {external})
        for ty in sorted(g["test_year"].unique()):
            past = [y for y in forward if y < ty]
            if len(past) < min_years:
                continue
            fit, cur = g[g["test_year"].isin(past)], g[g["test_year"] == ty]
            f, (a, b) = platt(fit["p"].to_numpy(), fit["label"].to_numpy(), fit["w"].to_numpy())
            cur = cur.assign(p_platt=f(cur["p"].to_numpy()))
            out.append(cur)
            coefs.append({"test_year": ty, "scorer": scorer, "fitted_on": f"{past[0]}-{past[-1]}", "intercept": a,
                          "slope": b})
            y, w = cur["label"].to_numpy(), cur["w"].to_numpy()
            for name, col in ((scorer, "p"), (f"{scorer}_platt", "p_platt")):
                rows += [{"test_year": ty, "n_fire": int(y.sum()), "variant": "full", "scorer": name, "metric": k,
                          "value": v} for k, v in probability_scores(cur[col].to_numpy(), y, w).items()]
    cal = pd.concat(out, ignore_index=True)
    fwd = cal[cal["test_year"] != external]
    bins = []
    for (scorer, col), lab in [((s, c), f"{s}{'_platt' if c == 'p_platt' else ''}")
                               for s in fwd["scorer"].unique() for c in ("p", "p_platt")]:
        d = fwd[fwd["scorer"] == scorer]
        b = pd.cut(d[col], BIN_EDGES, include_lowest=True)
        t = d.assign(bin=b, pw=d[col] * d["w"]).groupby("bin", observed=True).agg(
            block_days=("w", "sum"), observed=("label", "sum"), expected=("pw", "sum"))
        bins.append(t.reset_index().assign(scorer=lab, bin=lambda x: x["bin"].astype(str)))
    return pd.DataFrame(rows), pd.concat(bins, ignore_index=True), cal, pd.DataFrame(coefs)


def _auc_counts(inv: np.ndarray, nval: int, pos: np.ndarray, wt: np.ndarray) -> float:
    """Weighted AUC with ties counting half; `inv` ranks each sample's score among the unique scores."""
    wp = np.bincount(inv[pos], wt[pos], nval)
    wn = np.bincount(inv[~pos], wt[~pos], nval)
    below = np.cumsum(wn) - wn
    return float((wp * (below + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))


def _capture_counts(order: np.ndarray, y: np.ndarray, wt: np.ndarray, share: float) -> float:
    """capture_at_top with the samples weighted by `wt` (the score order is fixed)."""
    cum = np.cumsum(wt[order]) / wt.sum()
    top = order[cum <= share]
    return float((y[top] * wt[top]).sum() / (y * wt).sum())


def external_intervals(ext: dict, cal: pd.DataFrame, references: list[str], n_boot: int, seed: int) -> pd.DataFrame:
    """95 % intervals for one year (D-079): resamples of its fire and non-fire block-days, drawn separately, for
    roc_auc and capture; of its fires (comparison groups) for when_auc; paired differences to each reference.
    `cal`: that year's rows of `calibrate` (log loss raw against Platt)."""
    rng = np.random.default_rng(seed)
    y, w = ext["label"].astype(float), ext["w"]
    pos, ip, ineg = y == 1, np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    names = list(ext["p"])
    prep = {}
    for k in names:
        u, inv = np.unique(ext["p"][k], return_inverse=True)
        prep[k] = (inv, len(u), np.argsort(-ext["p"][k], kind="stable"))
    per = {k: when_auc(ext["pc"][k], ext["is_fire"], ext["group"]) for k in names}
    nf = len(next(iter(per.values())))
    ll = {}
    for s, g in cal.groupby("scorer"):
        q = {c: np.clip(g[c].to_numpy(), EPS, 1 - EPS) for c in ("p", "p_platt")}
        yy = g["label"].to_numpy()
        ll[s] = (g["w"].to_numpy(), {c: -(yy * np.log(v) + (1 - yy) * np.log(1 - v)) for c, v in q.items()},
                 np.flatnonzero(yy == 1), np.flatnonzero(yy == 0))

    def metrics(cnt: np.ndarray, cnt_f: np.ndarray) -> dict:
        wt = w * cnt
        m = {}
        for k in names:
            inv, nval, order = prep[k]
            m[("roc_auc", k)] = _auc_counts(inv, nval, pos, wt)
            m[("capture_top1", k)] = _capture_counts(order, y, wt, 0.01)
            m[("capture_top5", k)] = _capture_counts(order, y, wt, 0.05)
            m[("when_auc", k)] = float((per[k] * cnt_f).sum() / cnt_f.sum())
        return m

    point = metrics(np.ones(len(y)), np.ones(nf))
    draws = []
    for _ in range(n_boot):
        cnt = np.zeros(len(y))
        cnt[ip] = rng.multinomial(len(ip), np.full(len(ip), 1 / len(ip)))
        cnt[ineg] = rng.multinomial(len(ineg), np.full(len(ineg), 1 / len(ineg)))
        d = metrics(cnt, rng.multinomial(nf, np.full(nf, 1 / nf)).astype(float))
        for s, (ww, loss, lp, ln) in ll.items():  # same resampling scheme for the log loss of the calibrated scorers
            c = np.zeros(len(ww))
            c[lp] = rng.multinomial(len(lp), np.full(len(lp), 1 / len(lp)))
            c[ln] = rng.multinomial(len(ln), np.full(len(ln), 1 / len(ln)))
            d[("log_loss_platt_minus_raw", s)] = float((c * ww * (loss["p_platt"] - loss["p"])).sum() / (c * ww).sum())
        draws.append(d)
    b = pd.DataFrame(draws)
    out = []
    for (metric, k), v in point.items():
        r = {"metric": metric, "scorer": k, "value": v, "lo": b[(metric, k)].quantile(.025),
             "hi": b[(metric, k)].quantile(.975)}
        for ref in references:
            if ref != k:
                dd_ = b[(metric, k)] - b[(metric, ref)]
                r |= {f"vs_{ref}": v - point[(metric, ref)], f"vs_{ref}_lo": dd_.quantile(.025),
                      f"vs_{ref}_hi": dd_.quantile(.975)}
        out.append(r)
    for s, (ww, loss, _, _) in ll.items():
        v = float((ww * (loss["p_platt"] - loss["p"])).sum() / ww.sum())
        col = b[("log_loss_platt_minus_raw", s)]
        out.append({"metric": "log_loss_platt_minus_raw", "scorer": s, "value": v, "lo": col.quantile(.025),
                    "hi": col.quantile(.975)})
    return pd.DataFrame(out)
