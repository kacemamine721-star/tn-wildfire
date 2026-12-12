"""ForeFire runs on observed fires (PLAN section 4.5): the reference run with one fuel everywhere.

A fire starts from the area seen at its first satellite pass and is run to each later pass with hourly ERA5-Land wind,
dead fuel moisture hour by hour (hourly FFMC), GEM-15 terrain and the unburnable land of the land-cover map of the year
before the fire. The simulated area is then compared with the area seen up to each pass and with the EFFIS outline.

ForeFire facts that shape this module (checked on 2026-12-09, D-051):
- one ForeFire instance per process: a second instance in the same process keeps the first one's state, so every fire
  runs in a fresh process;
- arrays are given as [1, 1, rows from south to north, columns from west to east];
- model RothermelAndrews2018 (upslope only) has one dead fuel class: published fuel models with live fuel are given
  as an equivalent one-class fuel (`fuel_table`, D-055; the model "Rothermel" ignores its live fuel columns); the
  model reads `windReductionFactor` but does not apply it, so the 10 m wind is reduced to mid-flame height, per fuel
  model, before it is given to ForeFire (D-069);
- moisture is a column of the fuel table, not a layer: the table holds the fuel at moisture steps and the fuel layer is
  replaced every hour (tested: the spread rate follows the new layer);
- layers are interpolated between the centres of their cells and give no value (the front stops) in the outer half
  cell. A front that comes too near the domain edge is lost: until D-069 the half cell of a coarse wind layer kept it
  away. The wind is now a layer on the fuel grid, replaced every hour like the fuel, and a band along the edge does not
  burn (`edge_band`).
Coordinates are metres in EPSG:32632; times are seconds after the first pass.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from chehili.spread.progression import pixel_boxes

log = logging.getLogger(__name__)
FFMC_M = 147.27723  # FFMC moisture scale of the hourly FFMC (Van Wagner 1977)
# ForeFire RothermelAndrews2018 table (Andrews 2018 units: t/ac, ft, %, 1/ft, BTU/lb, lb/ft3)
ANDREWS_HEADER = ("Index;fl1h_tac;fd_ft;Dme_pc;SAVcar_ftinv;H_BTUlb;fuelDens_lbft3;totMineral_r;effectMineral_r;"
                  "mdOnDry1h_r")
HEAT_BTU_LB, FT, T_AC_PER_KG_M2 = 8000.0, 0.3048, 4.4609
PARTICLE_DENSITY = 512.0  # kg/m3 (32 lb/ft3)
SAVR_10H, SAVR_100H = 109 / 30.48, 30 / 30.48  # 1/cm (Scott & Burgan 2005: 109 and 30 /ft)


def ffmc_moisture(ffmc):
    """Fine dead fuel moisture (ratio) from the Fine Fuel Moisture Code."""
    return FFMC_M * (101.0 - np.asarray(ffmc, float)) / (59.5 + np.asarray(ffmc, float)) / 100.0


def hourly_ffmc(ffmc0: float, temp_c, rh_pct, wind_kmh, rain_mm) -> np.ndarray:
    """Hourly Fine Fuel Moisture Code (Van Wagner 1977, as in the cffdrs `hffmc`), one value after each hour.
    `ffmc0` is the code before the first hour; the arrays are the weather of each hour."""
    out, mo = [], FFMC_M * (101.0 - ffmc0) / (59.5 + ffmc0)
    for t, rh, w, r in zip(temp_c, rh_pct, wind_kmh, rain_mm, strict=True):
        h = min(max(float(rh), 0.0), 100.0)
        if r > 0:
            mr = mo + 42.5 * r * np.exp(-100.0 / (251.0 - mo)) * (1.0 - np.exp(-6.93 / r))
            if mo > 150:
                mr += 0.0015 * (mo - 150.0) ** 2 * r**0.5
            mo = min(mr, 250.0)
        ed = 0.942 * h**0.679 + 11.0 * np.exp((h - 100.0) / 10.0) + 0.18 * (21.1 - t) * (1.0 - np.exp(-0.115 * h))
        ew = 0.618 * h**0.753 + 10.0 * np.exp((h - 100.0) / 10.0) + 0.18 * (21.1 - t) * (1.0 - np.exp(-0.115 * h))
        if mo > ed:  # drying
            k = (0.424 * (1 - (h / 100) ** 1.7) + 0.0694 * w**0.5 * (1 - (h / 100) ** 8)) * 0.0579 * np.exp(0.0365 * t)
            m = ed + (mo - ed) * np.exp(-2.303 * k)
        elif mo < ew:  # wetting
            k = (0.424 * (1 - ((100 - h) / 100) ** 1.7) + 0.0694 * w**0.5 * (1 - ((100 - h) / 100) ** 8)) \
                * 0.0579 * np.exp(0.0365 * t)
            m = ew - (ew - mo) * np.exp(-2.303 * k)
        else:
            m = mo
        mo = m
        out.append(59.5 * (250.0 - m) / (FFMC_M + m))
    return np.array(out)


def seen_by_pass(dets: pd.DataFrame, outline) -> list:
    """Cumulative area seen at each pass (union of the detected pixels, clipped to the outline), in pass order."""
    import shapely

    out, seen = [], None
    for _, g in dets.sort_values("acq_datetime").groupby("overpass", sort=True):
        u = shapely.union_all(pixel_boxes(g["x"].to_numpy(), g["y"].to_numpy(), g["scan"].to_numpy(),
                                          g["track"].to_numpy()))
        seen = u if seen is None else seen.union(u)
        out.append(seen.intersection(outline))
    return out


def fuel_table(fuel_code: str, live: tuple[float, float], step: float, min_rate_m_h: float,
               rate_factor: float = 1.0) -> tuple[str, np.ndarray]:
    """One Scott & Burgan (2005) fuel model as ForeFire RothermelAndrews2018 rows, one per dead fuel moisture
    0, step, 2 step, ... up to the model's dead moisture of extinction (index i + 1 = moisture i * step). `live`:
    (herbaceous, woody) live fuel moisture as fractions. Returns (table, moistures).

    ForeFire's table holds a single dead fuel class: its own shrub rows have neither the 10 h nor the live fuel of the
    published models and spread 3.5 to 5 times faster (D-055). Each row is therefore an equivalent one-class fuel: total
    load, depth and characteristic surface-area-to-volume ratio of the full model, so that the packing ratio and the
    Rothermel (1972) wind and slope factors are the same at every wind and slope; the heat content then scales the
    no-wind rate to that of the full model at the row's dead moisture and the given live moisture (pyrothermel, the
    BehavePlus core; dynamic models cure their herbs there). Checked against pyrothermel within 5 % (tests).
    The row's own moisture is 0 and its extinction 100 %: the moisture acts only through the heat content.
    The no-wind rate is never under `min_rate_m_h` (m per hour): a ForeFire front whose rate is zero (at extinction)
    stops for ever, and a node is updated only after it moved `spatialIncrement`, so a slower one misses the hourly
    weather (D-066, D-067).
    `rate_factor` multiplies every rate of the table (D-072): the heat content scales the no-wind rate, and the wind and
    slope factors multiply it. The floor is applied after it.
    """
    import copy

    import pyrothermel as pr

    full = pr.FuelModel.from_existing(fuel_code)
    loads = np.array([full.fuel_load_one_hour, full.fuel_load_ten_hour, full.fuel_load_hundred_hour,
                      full.fuel_load_live_herbaceous, full.fuel_load_live_woody])
    savr = np.array([full.savr_one_hour, SAVR_10H, SAVR_100H, full.savr_live_herbaceous, full.savr_live_woody])
    sigma = float(pr.calculate_characteristic_savr(savr[loads > 0], loads[loads > 0], PARTICLE_DENSITY))
    one = copy.copy(full)
    one.fuel_load_one_hour, one.savr_one_hour = float(loads.sum()), sigma
    one.fuel_load_ten_hour = one.fuel_load_hundred_hour = 0.0
    one.fuel_load_live_herbaceous = one.fuel_load_live_woody = 0.0
    one.is_dynamic = False

    def no_wind_rate(model, dead: float, herb: float, woody: float) -> float:
        ms = pr.MoistureScenario(dead, dead + 0.01, dead + 0.02, herb, woody)
        run = pr.PyrothermelRun(model, ms, 0.0, wind_input_mode="direct_midflame")
        return run.run_surface_fire_in_direction_of_max_spread()["spread_rate"]

    reference = no_wind_rate(one, 0.0, 1.0, 1.0)
    moist = np.arange(0.0, full.moisture_of_extinction_dead + step / 2, step)
    lines = [ANDREWS_HEADER]
    for i, m in enumerate(moist):
        rate = max(rate_factor * no_wind_rate(full, float(m), *live), min_rate_m_h / 1000)  # km/h
        heat = HEAT_BTU_LB * rate / reference
        lines.append(f"{i + 1};{loads.sum() * T_AC_PER_KG_M2:.4f};{full.fuel_bed_depth / FT:.4f};100;"
                     f"{sigma * FT * 100:.2f};{heat:.3f};32;0.0555;0.010;0.0")
    return "\n".join(lines), moist


def fuel_tables(codes: list[str], live: tuple[float, float], step: float, min_rate_m_h: float,
                rate_factor: float = 1.0) -> tuple[str, dict]:
    """Several fuel models in one ForeFire table (D-063): the rows of `fuel_table` of each model one after the other.
    Returns (table, {code: (offset, moistures)}): the row of `code` at moisture step i (0-based) has index
    offset + i + 1. `rate_factor`: see `fuel_table`."""
    lines, where, offset = [ANDREWS_HEADER], {}, 0
    for code in codes:
        text, moist = fuel_table(code, live, step, min_rate_m_h, rate_factor)
        for row in text.splitlines()[1:]:
            i, rest = row.split(";", 1)
            lines.append(f"{int(i) + offset};{rest}")
        where[code] = (offset, moist)
        offset += len(moist)
    return "\n".join(lines), where


def hourly_fuel_index(moisture: np.ndarray, codes: list[str], where: dict) -> np.ndarray:
    """(hours, models) table index of each model at each hour's dead fuel moisture (the nearest step of that model)."""
    return np.array([[where[c][0] + moisture_index(m, where[c][1]) for c in codes] for m in moisture], dtype=int)


def wind_cell(width_m: float, height_m: float, smallest_m: float) -> float:
    """Cell (m) of the wind layer of the runs before D-069. Half of it is still the width of the band along the domain
    edge where fronts stop (`edge_band`), so that the edge shares stay comparable."""
    return max(smallest_m, float(np.ceil(max(width_m, height_m) / 63.0)))


def edge_band(models: np.ndarray, res: float, width_m: float) -> np.ndarray:
    """`models` with -1 (does not burn) on the cells of the band of `width_m` along the domain edge: ForeFire loses a
    front that gets too near the edge (D-069)."""
    n, out = int(np.ceil(width_m / res)), np.array(models)
    out[:n], out[-n:], out[:, :n], out[:, -n:] = -1, -1, -1, -1
    return out


def wind_grid(models: np.ndarray, factors: list[float]) -> np.ndarray:
    """Mid-flame / 10 m wind of each cell (D-069): the factor of its fuel model (column of `factors`). A cell that does
    not burn (-1) takes that of the nearest burnable cell, only so that interpolation makes no calm along its edge."""
    from scipy.ndimage import distance_transform_edt

    models = np.asarray(models)
    if (models < 0).all():
        raise ValueError("nothing burns in the domain")
    r, c = distance_transform_edt(models < 0, return_distances=False, return_indices=True)
    return np.asarray(factors, float)[models[r, c]]


def moisture_index(moisture: float, moistures: np.ndarray) -> int:
    """Fuel index of the nearest moisture step (1-based, as in `fuel_table`)."""
    return int(np.argmin(np.abs(moistures - moisture))) + 1


def front_nodes(polygon, spacing: float) -> np.ndarray:
    """Clockwise nodes (x, y) every `spacing` m along the exterior of a polygon (its convex hull if multipart)."""
    import shapely

    ring = shapely.geometry.polygon.orient(polygon.convex_hull, sign=-1.0).exterior
    d = np.arange(0.0, ring.length, spacing)
    return np.array([[p.x, p.y] for p in (ring.interpolate(x) for x in d)])


def burned(paths) -> object:
    """Area inside the simulated fronts (shapely), from pyforefire.helpers.printToPathe."""
    import shapely

    polys = [shapely.make_valid(shapely.Polygon(p.vertices)) for p in paths if len(p.vertices) >= 3]
    return shapely.union_all(polys) if polys else shapely.Polygon()


def overlap(sim, obs) -> dict:
    """Jaccard and Sørensen indices and the area ratio (simulated / observed)."""
    inter, union = sim.intersection(obs).area, sim.union(obs).area
    return {"jaccard": inter / union if union else np.nan,
            "sorensen": 2 * inter / (sim.area + obs.area) if sim.area + obs.area else np.nan,
            "area_ratio": sim.area / obs.area if obs.area else np.nan}


def scar_scores(fronts, scars, edge: dict) -> pd.DataFrame:
    """D-075: per fire and fuel, the simulated area at the last observed pass against the burn scar (`overlap`); fuel
    `no_spread` is the start area. `fronts`: rows effis_id, fuel, overpass, kind (simulated, start), geometry, as
    `forefire` writes them; `scars`: effis_id, flags, geometry; `edge`: (effis_id, fuel) -> the run reached its edge.
    Fires without a scar are left out; `flagged`: the scar has a warning (D-035)."""
    fronts = fronts.assign(effis_id=fronts["effis_id"].astype(str))
    scar_of = {str(i): (g.buffer(0), bool(f)) for i, g, f in zip(scars["effis_id"], scars.geometry, scars["flags"],
                                                                  strict=True)}
    rows = []
    for fid, f in fronts.groupby("effis_id", sort=False):
        if fid not in scar_of:
            continue
        scar, flagged = scar_of[fid]
        runs = [("no_spread", 0, f.loc[f["kind"] == "start"].geometry.iloc[0])]
        sims = f[f["kind"] == "simulated"].sort_values("overpass")
        runs += [(name, int(g["overpass"].iloc[-1]), g.geometry.iloc[-1]) for name, g in sims.groupby("fuel")]
        for name, k_pass, shape in runs:
            rows.append({"effis_id": fid, "fuel": name, "overpass": k_pass, "scar_ha": scar.area / 1e4,
                         "simulated_ha": shape.area / 1e4, "flagged": flagged,
                         "reached_edge": bool(edge.get((fid, name), False)), **overlap(shape, scar)})
    return pd.DataFrame(rows)


def scar_summary(t: pd.DataFrame) -> pd.DataFrame:
    """D-075: per fuel over the unflagged scars: fires, median area ratio and Jaccard, share at the edge, and the share
    of fires whose Jaccard is higher than the no-spread one (NaN where there is no Jaccard)."""
    t = t[~t["flagged"].astype(bool)]
    ref = t[t["fuel"] == "no_spread"].set_index("effis_id")["jaccard"]
    out = []
    for name, g in t.groupby("fuel", sort=False):
        j = g.set_index("effis_id")["jaccard"]
        both = j.dropna().index.intersection(ref.dropna().index)
        out.append({"fuel": name, "fires": len(g), "area_ratio_median": g["area_ratio"].median(),
                    "jaccard_median": j.median(), "at_edge_share": g["reached_edge"].mean(),
                    "better_than_no_spread_share": (j[both] > ref[both]).mean() if len(both) and name != "no_spread"
                    else np.nan})
    return pd.DataFrame(out)


def drop_excluded(fires: pd.DataFrame, excluded: dict | None) -> tuple[pd.DataFrame, list[dict]]:
    """`fires` without those of `excluded` (EFFIS id -> reason, D-077), and their info rows ({effis_id, skipped})."""
    excluded = {str(k): v for k, v in (excluded or {}).items()}
    out = fires["effis_id"].astype(str).isin(excluded)
    return fires[~out], [{"effis_id": i, "skipped": f"excluded: {excluded[i]}"}
                         for i in fires.loc[out, "effis_id"].astype(str)]


def observed_axis(start, outline) -> np.ndarray:
    """Unit vector from the centroid of the start area to the farthest point of the outline (main run, D-078)."""
    import shapely

    c = np.array(start.centroid.coords[0])
    xy = shapely.get_coordinates(outline)
    far = xy[np.argmax(np.hypot(*(xy - c).T))]
    return (far - c) / np.hypot(*(far - c))


def wind_along(u: np.ndarray, v: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same wind speeds, every hour blowing along `axis` (diagnostic run of D-080, never a model input)."""
    speed = np.hypot(u, v)
    return speed * axis[0], speed * axis[1]


def first_start(seen: list, spacing: float, min_nodes: int) -> int:
    """Index of the first pass whose area seen gives at least `min_nodes` front nodes every `spacing` m (D-077): a start
    clipped to a sliver of the outline is not carried by ForeFire. Raises if no pass does."""
    for k, s in enumerate(seen):
        if not s.is_empty and len(front_nodes(s, spacing)) >= min_nodes:
            return k
    raise ValueError(f"no pass gives {min_nodes} front nodes")


def refuse_test_fires(fires: pd.DataFrame, allowed: bool = False) -> None:
    """Raise if `fires` holds a fire of the test years, kept for the gate (PLAN 4.5, D-067), unless `allowed`."""
    test = sorted(fires.loc[fires["role"] == "test", "effis_id"].astype(str))
    if test and not allowed:
        raise ValueError(f"test fires, kept for the gate: {test}; --test-fires runs them")


def pass_scores(simulated, observed, start, previous_ha: float) -> dict:
    """Scores of one pass (D-067): `overlap`, the Jaccard of the growth alone (`start`, the area both begin with, taken
    out of the simulated and the observed area; NaN if neither grew) and `stalled`: the simulated area grew by less than
    0.1 % since the pass before (`previous_ha`)."""
    return {**overlap(simulated, observed),
            "growth_jaccard": overlap(simulated.difference(start), observed.difference(start))["jaccard"],
            "stalled": bool(simulated.area / 1e4 < previous_ha * 1.001)}


def run_isolated(case: dict) -> list[dict]:
    """`run_fire` in a fresh process of its own (one ForeFire instance per process), its error raised here. A pool
    whose workers run one task each (`max_tasks_per_child=1`) hung with idle workers in Python 3.11 (D-071)."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as one:
        return one.submit(run_fire, case).result()


def arrival_points(west: float, south: float, width_m: float, height_m: float, cell_m: float) -> np.ndarray:
    """(n, 2) centres of the cells of `cell_m` covering the domain: where arrival times are compared (D-073)."""
    xs = west + (np.arange(int(width_m // cell_m)) + 0.5) * cell_m
    ys = south + (np.arange(int(height_m // cell_m)) + 0.5) * cell_m
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def observed_arrival(points: np.ndarray, seen: list, pass_hours: np.ndarray, outline) -> tuple:
    """Observed arrival window of each point (D-073), in hours since the first pass: (first, last, known). `last` is the
    time of the first pass whose area seen holds the point (the fire came at that time or before) and `first` that of
    the pass before (0 for the start area); NaN where never seen. `known` is False inside the EFFIS outline where no
    pass saw fire: its arrival is not known, so it counts nowhere."""
    import shapely

    last = np.full(len(points), np.nan)
    first = np.full(len(points), np.nan)
    for k in range(len(seen) - 1, -1, -1):  # backwards: the earliest pass that holds the point wins
        inside = shapely.contains_xy(seen[k], points[:, 0], points[:, 1])
        last[inside] = pass_hours[k]
        first[inside] = pass_hours[k - 1] if k else 0.0
    known = ~(shapely.contains_xy(outline, points[:, 0], points[:, 1]) & np.isnan(last))
    return first, last, known


def arrival_scores(sim_h: np.ndarray, first: np.ndarray, last: np.ndarray, known: np.ndarray, end_h: float) -> dict:
    """Arrival-time scores of one run (D-073), times in hours since the first pass, `end_h` the last pass.

    `ata`: arrival time agreement of Filippi et al. (2014, NHESS 14:3077, Eq. 24) on the known points, with the observed
    arrival T° = `last`: 1 minus the summed lateness (simulated later than observed, inside both areas), earliness of
    burning outside the observed area and lateness of the observed area never reached, over |union| times `end_h`.
    `arrival_error_h`: on the points seen after the start, the simulated arrival against the observed window
    (`first`, `last`]: 0 inside it, negative if earlier, positive if later; never reached counts as `end_h` - `last` (a
    lower bound, `unreached_share`). Median of the absolute error and shares early, late, in the window."""
    sim_h, first, last = np.asarray(sim_h, float), np.asarray(first, float), np.asarray(last, float)
    s = known & (sim_h <= end_h)
    o = known & np.isfinite(last)
    late_in = np.maximum(sim_h[s & o] - last[s & o], 0.0).sum()
    early_out = np.maximum(end_h - sim_h[s & ~o], 0.0).sum()
    missed = (end_h - last[o & ~s]).sum()
    union = (s | o).sum()
    ata = 1.0 - (late_in + early_out + missed) / (union * end_h) if union and end_h > 0 else np.nan
    new = o & (last > 0)
    t = np.minimum(sim_h[new], end_h)
    err = np.where(t > last[new], t - last[new], np.where(t <= first[new], t - first[new], 0.0))
    if not new.any():
        return {"ata": ata, "arrival_points": 0, "arrival_error_h": np.nan, "early_share": np.nan,
                "late_share": np.nan, "in_window_share": np.nan, "unreached_share": np.nan}
    return {"ata": ata, "arrival_points": int(new.sum()), "arrival_error_h": float(np.median(np.abs(err))),
            "early_share": float((err < 0).mean()), "late_share": float((err > 0).mean()),
            "in_window_share": float((err == 0).mean()), "unreached_share": float((sim_h[new] > end_h).mean())}


def forward_rate(previous, current, hours: float) -> float:
    """Forward rate of spread (m/h) between two areas (D-073): the farthest point of the new part from the previous
    area, over the time. 0 if nothing new."""
    import shapely

    new = current.difference(previous)
    if new.is_empty or hours <= 0:
        return 0.0
    return float(shapely.distance(previous, shapely.points(shapely.get_coordinates(new))).max()) / hours


def fit_rate_factor(table: pd.DataFrame, bands_h: list[list[float]], fires: list[str]) -> tuple[float, pd.Series]:
    """D-072: the rate factor of `table` (rows of one fuel and live moisture, column `rate_factor`) that minimises, over
    `fires`, the median of each fire's mean |log(area ratio)| over the score bands (its first pass in each band). Ties
    go to the largest factor (the smallest correction). Returns (factor, loss of each factor)."""
    t = table[table["effis_id"].astype(str).isin(fires) & (table["overpass"] != "effis_outline")]
    per = []
    for lo, hi in bands_h:
        b = t[(t["hours"] >= lo) & (t["hours"] < hi)].sort_values("hours")
        per.append(b.groupby(["rate_factor", "effis_id"]).first()["area_ratio"])
    err = np.abs(np.log(pd.concat(per, axis=1)))
    loss = err.mean(axis=1).groupby(level="rate_factor").median()
    best = loss[np.isclose(loss, loss.min())].index.max()
    return float(best), loss


def run_fire(case: dict) -> dict:
    """One ForeFire run; call it in a fresh process (see module docstring). Returns {"passes": the simulated area (WKT)
    at each requested time, "arrival_s": the simulated arrival time (s) at each point of `case["arrival_xy"]` (an
    (n, 2) array, optional; inf where the fire never came), checked at every step, so to the hour or better}.
    `case["hours"]`: t (s), u, v (wind, m/s; times `case["wind_factor"]`, a value per cell, rows
    south to north, it is the mid-flame wind; without it u, v are mid-flame) and fuel: table index of the hour, one
    value (one fuel on the burnable cells) or one per model (hours x models) with `case["models"]`, the model of each
    cell (column of `fuel`, -1 where nothing burns; then `burnable` is not used)."""
    import pyforefire
    import shapely
    from pyforefire.helpers import printToPathe

    p = case["params"]
    ff = pyforefire.ForeFire()
    ff["propagationModel"] = p["model"]
    ff["fuelsTable"] = case["fuel_table"]
    for k in ("spatialIncrement", "minimalPropagativeFrontDepth", "perimeterResolution", "relax", "minSpeed"):
        ff[k] = p[k]
    ff["bmapLayer"] = 1
    w, s, dx = case["west"], case["south"], case["res"]
    alt, burnable = case["altitude"], case["burnable"]  # rows south to north
    lx, ly = alt.shape[1] * dx, alt.shape[0] * dx
    ff["SWx"], ff["SWy"], ff["Lx"], ff["Ly"] = w, s, lx, ly
    ff.execute(f"FireDomain[sw=({w},{s},0);ne=({w + lx},{s + ly},0);t=0.]")
    ff.addLayer("propagation", p["model"], "propagationModel")
    hours = case["hours"]

    models = case.get("models")
    models = np.where(burnable, 0, -1) if models is None else np.asarray(models)
    models = edge_band(models, dx, wind_cell(lx, ly, p["wind_cell_m"]) / 2)
    fuel = np.asarray(hours["fuel"], dtype=int)
    fuel = fuel[:, None] if fuel.ndim == 1 else fuel

    def set_fuel(k: int) -> None:  # index 0 is not in the table: does not burn
        layer = np.r_[fuel[k], 0][models].astype(float)  # model -1 takes the appended 0
        ff.addIndexLayer("table", "fuel", w, s, 0, lx, ly, 0, layer[None, None])

    fuel_now = 0
    set_fuel(fuel_now)
    factor = np.asarray(case.get("wind_factor", np.ones(alt.shape)), float)

    def set_wind(k: int) -> None:
        for name, speed in (("windU", hours["u"][k]), ("windV", hours["v"][k])):
            ff.addScalarLayer("data", name, w, s, 0, lx, ly, 0, (factor * speed)[None, None])

    wind_now = 0
    set_wind(wind_now)
    ff.addScalarLayer("data", "altitude", w, s, 0, lx, ly, 0, alt[None, None].astype(float))

    ff.execute("    FireFront[id=2;domain=0;t=0]")  # the indentation tells ForeFire which front a node belongs to
    nodes = case["start_nodes"]
    c = nodes.mean(axis=0)
    for i, (x, y) in enumerate(nodes):
        n = np.array([x, y]) - c
        vx, vy = 0.1 * n / (np.hypot(*n) or 1.0)
        ff.execute(f"        FireNode[domain=0;id={2 * i + 4};fdepth={p['minimalPropagativeFrontDepth']};kappa=0;"
                   f"loc=({x},{y},0);vel=({vx},{vy},0);t=0;state=init;frontId=2]")

    pts = case.get("arrival_xy")
    arrival = None if pts is None else np.full(len(pts), np.inf)

    def mark(t: float, area) -> None:  # first time each point is inside the burned area
        if arrival is None or area.is_empty:
            return
        x0, y0, x1, y1 = area.bounds
        todo = np.flatnonzero(~np.isfinite(arrival) & (pts[:, 0] >= x0) & (pts[:, 0] <= x1)
                              & (pts[:, 1] >= y0) & (pts[:, 1] <= y1))
        if len(todo):
            shapely.prepare(area)
            arrival[todo[shapely.contains_xy(area, pts[todo, 0], pts[todo, 1])]] = t

    if arrival is not None:
        mark(0.0, burned(printToPathe(ff.execute("print[]"))))
    out, now = [], 0.0
    for t in sorted(set(hours["t"][hours["t"] > 0]) | set(case["times"])):
        k = np.searchsorted(hours["t"], now, side="right") - 1  # the hour that holds `now`
        if k != fuel_now and not np.array_equal(fuel[k], fuel[fuel_now]):
            set_fuel(k)
        fuel_now = k
        if k != wind_now:
            set_wind(k)
        wind_now = k
        ff.execute(f"step[dt={t - now}]")
        now = t
        if t in case["times"] or arrival is not None:
            paths = printToPathe(ff.execute("print[]"))
            if not paths:
                raise RuntimeError(f"ForeFire lost the front at t = {t:.0f} s")
            area = burned(paths)
            mark(t, area)
            if t in case["times"]:
                out.append({"t": t, "wkt": shapely.to_wkt(area)})
    return {"passes": out, "arrival_s": arrival}


def fuel_scores(table: pd.DataFrame, early_h: float = 3.0) -> pd.DataFrame:
    """Per fuel and live moisture scenario, on the fires that every fuel ran (D-063): fires, median Jaccard with the
    EFFIS outline at the last pass and with the area seen at the passes, median outline area ratio, share of fires whose
    last area reached the domain edge, and median Jaccard and area ratio of the passes within `early_h` hours of the
    first one (before suppression and the domain edge weigh much; reported, not deciding)."""
    ran = table.groupby("effis_id")["fuel"].nunique()
    t = table[table["effis_id"].isin(ran[ran == table["fuel"].nunique()].index)]
    o, p = t[t["overpass"] == "effis_outline"], t[t["overpass"] != "effis_outline"]
    keys = ["fuel", "live_moisture"]
    out = o.groupby(keys, sort=False).agg(fires=("effis_id", "nunique"), outline_jaccard_median=("jaccard", "median"),
                                          outline_area_ratio_median=("area_ratio", "median"),
                                          reached_edge_share=("reached_edge", "mean"))
    out["pass_jaccard_median"] = p.groupby(keys, sort=False)["jaccard"].median()
    e = p[p["hours"] < early_h].groupby(keys, sort=False)
    out["early_passes"], out["early_jaccard_median"] = e.size(), e["jaccard"].median()
    out["early_area_ratio_median"] = e["area_ratio"].median()
    return out.reset_index()


def band_scores(table: pd.DataFrame, bands_h: list[list[float]]) -> pd.DataFrame:
    """Scores per fuel, live moisture scenario and band of hours since the first pass (D-067), on the fires that every
    fuel ran: one value per fire and band (its first pass in the band), then the median over the fires. Where some runs
    are at the domain edge (`at_edge_share`), the median area ratio is a lower bound and the median Jaccards upper
    bounds. `too_large_share`, `too_small_share`: fires with an area ratio above 1.25 or under 0.8."""
    ran = table.groupby("effis_id")["fuel"].nunique()
    t = table[table["effis_id"].isin(ran[ran == table["fuel"].nunique()].index)]
    t, out = t[t["overpass"] != "effis_outline"], []
    for lo, hi in bands_h:
        b = t[(t["hours"] >= lo) & (t["hours"] < hi)].sort_values("hours")
        one = b.groupby(["fuel", "live_moisture", "effis_id"], sort=False).first().reset_index()
        one["too_large"], one["too_small"] = one["area_ratio"] > 1.25, one["area_ratio"] < 0.8
        g = one.groupby(["fuel", "live_moisture"], sort=False)
        r = g.agg(fires=("effis_id", "nunique"), jaccard_median=("jaccard", "median"),
                  growth_jaccard_median=("growth_jaccard", "median"), area_ratio_median=("area_ratio", "median"),
                  too_large_share=("too_large", "mean"), too_small_share=("too_small", "mean"),
                  at_edge_share=("reached_edge", "mean"), stalled_share=("stalled", "mean")).reset_index()
        out.append(r.assign(from_h=lo, to_h=hi))
    s = pd.concat(out, ignore_index=True)
    keys = ["fuel", "live_moisture", "from_h", "to_h"]
    return s[keys + [c for c in s if c not in keys]]


def band_compare(table: pd.DataFrame, candidate: tuple[str, str], reference: tuple[str, str],
                 bands_h: list[list[float]], max_edge: float) -> list[dict]:
    """`candidate` against `reference`, each a (fuel, live moisture), per band, on the fires both ran (one pass per
    fire): share of fires where the candidate's Jaccard is higher, with and without the start area. A band is
    `comparable` only if at most `max_edge` of the fires of each are at the domain edge (D-067)."""
    out = []
    for lo, hi in bands_h:
        b = table[(table["overpass"] != "effis_outline") & (table["hours"] >= lo) & (table["hours"] < hi)]
        c, r = (b[(b["fuel"] == f) & (b["live_moisture"] == v)].sort_values("hours").groupby("effis_id").first()
                for f, v in (candidate, reference))
        j = c.join(r, lsuffix="_c", rsuffix="_r", how="inner")
        if len(j):
            edge = max(float(j["reached_edge_c"].mean()), float(j["reached_edge_r"].mean()))
            out.append({"from_h": lo, "to_h": hi, "fires": len(j), "comparable": edge <= max_edge,
                        "jaccard_medians": [float(j["jaccard_c"].median()), float(j["jaccard_r"].median())],
                        "better_share": float((j["jaccard_c"] > j["jaccard_r"]).mean()),
                        "growth_better_share": float((j["growth_jaccard_c"] > j["growth_jaccard_r"]).mean())})
    return out


def beats(table: pd.DataFrame, candidate: str, reference: str, live: str) -> dict:
    """D-063 rule: `candidate` beats `reference` if, on the fires both ran, its median outline Jaccard is higher and it
    is higher in more than half of the fires (scenario `live`)."""
    o = table[(table["overpass"] == "effis_outline") & (table["live_moisture"] == live)]
    j = o.pivot_table(index="effis_id", columns="fuel", values="jaccard")[[candidate, reference]].dropna()
    share = float((j[candidate] > j[reference]).mean()) if len(j) else float("nan")
    c, r = float(j[candidate].median()), float(j[reference].median())
    return {"fires": len(j), "live_moisture": live, f"{candidate}_median": c, f"{reference}_median": r,
            "share_of_fires_better": share, "beats": bool(c > r and share > 0.5)}


def gate_scores(table: pd.DataFrame, arrival: pd.DataFrame, min_advance_m: float) -> pd.DataFrame:
    """Gate scores of PLAN 4.5 not given by the overlap (D-073), per fuel, live moisture and rate factor: arrival time
    (median over the fires of `arrival_scores`) and forward rate of spread between successive passes, on the intervals
    where the area seen advanced at least `min_advance_m` (one VIIRS pixel): mean absolute percent error, as in Cruz &
    Alexander (2013, Environ. Model. Softw. 47:16), and the share within 35 %, the standard they propose. The observed
    advance is a lower bound (a pass sees only burning ground)."""
    keys = ["fuel", "live_moisture", "rate_factor"]
    a = arrival.groupby(keys, dropna=False, sort=False).agg(
        fires=("effis_id", "nunique"), ata_median=("ata", "median"),
        arrival_error_h_median=("arrival_error_h", "median"),
        in_window_share_median=("in_window_share", "median"), late_share_median=("late_share", "median"),
        early_share_median=("early_share", "median"), unreached_share_median=("unreached_share", "median"))
    p = table[(table["overpass"] != "effis_outline")
              & (table["ros_observed_m_h"] * table["interval_h"] >= min_advance_m)].copy()
    p["pct"] = 100 * (p["ros_simulated_m_h"] - p["ros_observed_m_h"]) / p["ros_observed_m_h"]
    r = p.groupby(keys, dropna=False, sort=False).agg(
        ros_intervals=("pct", "size"), ros_mean_abs_pct_error=("pct", lambda x: x.abs().mean()),
        ros_median_pct_error=("pct", "median"), ros_within_35_share=("pct", lambda x: (x.abs() <= 35).mean()))
    return a.join(r, how="outer").reset_index()


def calibrate(table: pd.DataFrame, arrival: pd.DataFrame, year: dict, tier: dict, main: tuple[str, str],
              bands_h: list[list[float]], max_edge: float, cal: dict, min_advance_m: float) -> dict:
    """D-072: the rate factor of each year fitted on the tier A fires of the other years (`fit_rate_factor`), the runs
    of that year's fires with it ("calibrated"), and the scores of those held-out runs per tier beside the factor 1 run
    and the no-spread reference, with the fixed answers of D-072."""
    fuel, live = main
    t = table[(table["fuel"] == fuel) & (table["live_moisture"] == live)]
    ran = set(t["effis_id"].astype(str))  # fires with runs: not those skipped or failed, nor their no-spread rows
    tier = {f: v for f, v in tier.items() if f in ran}
    year = {f: year[f] for f in tier}
    table, arrival = table[table["effis_id"].astype(str).isin(ran)], arrival[arrival["effis_id"].astype(str).isin(ran)]
    a_fires = sorted(f for f, v in tier.items() if v == "A")
    by_year = {y: fit_rate_factor(t, bands_h, [f for f in a_fires if year[f] != y])[0]
               for y in sorted(set(year.values()))}
    factor = {f: by_year[year[f]] for f in tier}
    ids = t["effis_id"].astype(str)
    held = t[t["rate_factor"].to_numpy() == ids.map(factor).to_numpy()].assign(fuel="calibrated")
    one = t[np.isclose(t["rate_factor"], 1.0)]
    ref = table[table["fuel"] == "no_spread"]
    h_all = pd.concat([held, one, ref], ignore_index=True)
    ai = arrival[(arrival["fuel"] == fuel) & (arrival["live_moisture"] == live)]
    a_held = ai[ai["rate_factor"].to_numpy() == ai["effis_id"].astype(str).map(factor).to_numpy()]
    a_held = a_held.assign(fuel="calibrated")
    a_all = pd.concat([a_held, ai[np.isclose(ai["rate_factor"], 1.0)], arrival[arrival["fuel"] == "no_spread"]],
                      ignore_index=True)
    lo, hi = cal["ratio_limits"]
    bands, gates, answers, compare = [], [], {}, {}
    for tr in sorted(set(tier.values())):
        fires = [f for f, v in tier.items() if v == tr]
        h = h_all[h_all["effis_id"].astype(str).isin(fires)]
        b = band_scores(h, bands_h).assign(tier=tr)
        bands.append(b)
        gates.append(gate_scores(h, a_all[a_all["effis_id"].astype(str).isin(fires)], min_advance_m).assign(tier=tr))
        vs_ref = band_compare(h, ("calibrated", live), ("no_spread", "none"), bands_h, max_edge)
        vs_one = band_compare(h, ("calibrated", live), (fuel, live), bands_h, max_edge)
        c = b[(b["fuel"] == "calibrated") & (b["at_edge_share"] <= max_edge)]
        comparable = [x for x in vs_ref if x["comparable"]]
        answers[tr] = {
            "fires": len(fires),
            "one_number_enough": bool(c["area_ratio_median"].between(lo, hi).all()) if len(c) else None,
            "area_ratio_median_by_band": {int(h): round(float(r), 3)
                                          for h, r in zip(c["from_h"], c["area_ratio_median"], strict=True)},
            "beats_no_spread": bool(all(x["better_share"] > 0.5 for x in comparable)) if comparable else None,
            "bands_compared": [x["from_h"] for x in comparable]}
        compare[tr] = {"against_no_spread": vs_ref, "against_factor_1": vs_one}
    best, loss = fit_rate_factor(t, bands_h, a_fires)
    return {"factor_by_year": by_year, "factor_all_tier_a": best, "loss_all_tier_a": loss.round(4).to_dict(),
            "answers": answers, "compare": compare, "bands": pd.concat(bands, ignore_index=True),
            "gate": pd.concat(gates, ignore_index=True)}


def hourly_weather(lon: float, lat: float, start: pd.Timestamp, end: pd.Timestamp, dataset: str) -> pd.DataFrame:
    """ERA5-Land every hour at one point from `start` (a whole hour) to the hour after `end`: 10 m wind parts (m/s),
    temperature (degC), relative humidity (%) and the rain of the hour before (mm). ERA5-Land rain accumulates from
    00 UTC; the value stamped 01 UTC is the first hour of the day."""
    import ee

    from chehili.danger.weather import relative_humidity

    t0, t1 = start - pd.Timedelta(hours=1), end.ceil("h") + pd.Timedelta(hours=1)
    bands = ["u_component_of_wind_10m", "v_component_of_wind_10m", "temperature_2m", "dewpoint_temperature_2m",
             "total_precipitation"]
    col = ee.ImageCollection(dataset).filterDate(t0.isoformat(), (t1 + pd.Timedelta(minutes=1)).isoformat())
    rows = col.select(bands).getRegion(ee.Geometry.Point([lon, lat]), 11132).getInfo()
    df = pd.DataFrame(rows[1:], columns=rows[0])
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    df = df.sort_values("time", ignore_index=True)
    expected = int((t1 - t0) / pd.Timedelta(hours=1)) + 1
    if len(df) != expected or df[bands].isna().any(axis=None):
        raise ValueError(f"ERA5-Land hours incomplete at ({lon:.3f}, {lat:.3f}): {len(df)} of {expected}")
    rain = hourly_rain(df["time"], df["total_precipitation"].to_numpy())
    t_c, td_c = df["temperature_2m"] - 273.15, df["dewpoint_temperature_2m"] - 273.15
    out = pd.DataFrame({"time": df["time"], "u10": df["u_component_of_wind_10m"],
                        "v10": df["v_component_of_wind_10m"], "t2m_c": t_c,
                        "rh_pct": relative_humidity(t_c.to_numpy(), td_c.to_numpy()),
                        "rain_mm": rain})
    return out.iloc[1:].reset_index(drop=True)  # the first hour only served the rain difference


def hourly_rain(time: pd.Series, total_precipitation_m: np.ndarray) -> np.ndarray:
    """Rain of the hour before each time (mm) from ERA5-Land `total_precipitation` (m), which accumulates from 00 UTC:
    the value stamped 01 UTC is the first hour of the day, the one stamped 00 UTC the whole previous day. The first
    row has no previous value (NaN) unless it is stamped 01 UTC."""
    tp = np.asarray(total_precipitation_m, float) * 1000
    rain = np.where(pd.DatetimeIndex(time).hour == 1, tp, tp - np.r_[np.nan, tp[:-1]])
    if np.nanmin(rain) < -0.05:
        raise ValueError(f"negative hourly rain {np.nanmin(rain):.3f} mm")
    return np.maximum(rain, 0.0)


def _pixels(img, band: str, west: float, south: float, width: int, height: int, res: float) -> np.ndarray:
    """One band on a north-up EPSG:32632 grid, rows from south to north (ForeFire order)."""
    import ee

    arr = ee.data.computePixels({
        "expression": img, "fileFormat": "NUMPY_NDARRAY",
        "grid": {"dimensions": {"width": width, "height": height},
                 "affineTransform": {"scaleX": res, "shearX": 0, "translateX": west,
                                     "shearY": 0, "scaleY": -res, "translateY": south + height * res},
                 "crsCode": "EPSG:32632"}})
    return np.asarray(arr[band])[::-1]


def terrain(west: float, south: float, width: int, height: int, res: float, collection: str,
            fallback: str) -> tuple[np.ndarray, np.ndarray]:
    """(terrain height in m, from_fallback): GEM-15 `dtm` (mosaic of its tiles), and where GEM-15 has no value (sea,
    some wetlands and land patches) the SRTM `elevation` resampled bilinearly (PLAN 4.3). Fails if both are missing."""
    import ee

    box = ee.Geometry.Rectangle([west, south, west + width * res, south + height * res], "EPSG:32632", False)
    gem = ee.ImageCollection(collection).filterBounds(box).select("dtm").mosaic().toFloat()
    srtm = ee.Image(fallback).select("elevation").toFloat().resample("bilinear")
    img = ee.Image.cat(gem.unmask(-9999).rename("dtm"), srtm.unmask(-9999).rename("srtm"))
    g = _pixels(img.select("dtm"), "dtm", west, south, width, height, res).astype("float64")
    f = _pixels(img.select("srtm"), "srtm", west, south, width, height, res).astype("float64")
    gap = g == -9999
    if (gap & (f == -9999)).any():
        raise ValueError(f"no terrain (GEM-15 nor SRTM) on {(gap & (f == -9999)).sum()} cells")
    return np.where(gap, f, g), gap


def landcover(west: float, south: float, width: int, height: int, res: float, collection: str, year: int):
    """GLC_FCS30D class of `year` (nearest cell; 0 where the map has no value, e.g. open sea)."""
    import ee

    if not 2000 <= year <= 2022:
        raise ValueError(f"GLC_FCS30D annual maps cover 2000-2022, not {year}")
    col = ee.ImageCollection(collection)
    img = col.mosaic().select(f"b{year - 1999}").setDefaultProjection(col.first().projection()).unmask(0).toInt()
    return _pixels(img, f"b{year - 1999}", west, south, width, height, res).astype(int)


class NoClimateError(ValueError):
    """The domain centre has no ERA5-Land value (an island smaller than its land cells, D-074): no fuel regime."""


def fuel_inputs(west: float, south: float, width: int, height: int, res: float, ds: dict, cgls_year: int | None,
                regime: dict, map_years: list[int]) -> dict:
    """Inputs of the fuel models over a ForeFire domain (D-063), rows south to north: `cgls` (CGLS-LC100 class of
    `cgls_year`, None if no year), `map_mm` (CHIRPS mean annual rain over `map_years`) and `p_mm`, `t_c` (ERA5-Land mean
    precipitation and temperature of the regime months over `regime["years"]`, at the domain centre)."""
    import ee

    out = {"cgls": None}
    if cgls_year is not None:
        img = ee.ImageCollection(ds["cgls_lc100"]).filter(ee.Filter.eq("system:index", str(cgls_year))).first()
        out["cgls"] = _pixels(img.select("discrete_classification").unmask(0).toInt(), "discrete_classification",
                              west, south, width, height, res).astype(int)
    a, b = map_years
    chirps = ee.ImageCollection(ds["chirps"]).filterDate(f"{a}-01-01", f"{b + 1}-01-01")
    rain = chirps.select("precipitation").sum().divide(b - a + 1).reproject(chirps.first().projection())  # at 5 km
    out["map_mm"] = _pixels(rain.rename("map_mm").toFloat(), "map_mm", west, south, width, height, res).astype(float)
    y0, y1 = regime["years"]
    era = ee.ImageCollection(ds["era5_monthly"]).filterDate(f"{y0}-01-01", f"{y1 + 1}-01-01")
    centre = ee.Geometry.Point([west + width * res / 2, south + height * res / 2], "EPSG:32632")
    p, t = [], []
    for m in regime["months"]:
        c = era.filter(ee.Filter.calendarRange(m, m, "month"))
        v = ee.Image.cat(c.select("total_precipitation_sum").mean().multiply(1000).rename("p"),
                         c.select("temperature_2m").mean().subtract(273.15).rename("t")) \
            .reduceRegion(ee.Reducer.first(), centre, crs=era.first().projection()).getInfo()
        if v.get("p") is None or v.get("t") is None:
            raise NoClimateError(f"no ERA5-Land climate at the domain centre ({west}, {south})")
        p.append(v["p"])
        t.append(v["t"])
    out["p_mm"], out["t_c"] = np.array(p), np.array(t)
    return out
