"""Command line: `chehili <command>`. Each command reads configs/*.yaml and writes under data/ or outputs/."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import typer

from chehili.settings import get_settings, load_config, setup_logging

app = typer.Typer(add_completion=False, no_args_is_help=True)
log = logging.getLogger("chehili")


def _grid():
    from chehili.geo.grid import Grid

    return Grid.from_config(_region())


def _region() -> dict:
    """Study area and grid (configs/region.yaml)."""
    return load_config("region")


def _mcfg() -> dict:
    """Labels, years, sampling and models (configs/model.yaml)."""
    return load_config("model")


def _data(*parts: str) -> Path:
    return get_settings().data_dir.joinpath(*parts)


def _interim(*parts: str) -> Path:
    """data/interim/...: fires, samples and masks."""
    return _data("interim", *parts)


@app.callback()
def main(verbose: bool = False) -> None:
    setup_logging(logging.DEBUG if verbose else logging.INFO)


# --------------------------------------------------------------------------------------------------------
# Earth Engine layers
# --------------------------------------------------------------------------------------------------------
@app.command()
def static() -> None:
    """Download static predictors to data/cube/static_250m.tif."""
    from chehili.data import gee

    gee.init()
    gee.download(
        gee.static_image(_grid(), _region()),
        _grid(),
        gee.STATIC_BANDS,
        _data("cube", "static_250m.tif"),
        chunk=3,
        tile=96,
        workers=8,
    )


@app.command()
def cube(
    start: str = typer.Option("2012-04", help="first predictor month YYYY-MM"),
    end: str = typer.Option("2026-09", help="last predictor month YYYY-MM"),
    months: str = typer.Option("4,5,6,7,8,9", help="calendar months to export (predictors for May-Oct)"),
    workers: int = 4,
    overwrite: bool = False,
) -> None:
    """Download monthly predictor stacks data/cube/cube_YYYY_MM.tif (incomplete months are refused)."""
    from chehili.data import gee

    gee.init()
    grid = _grid()
    veg = _region().get("vegetation_past_only")
    keep = {int(m) for m in months.split(",")}
    y0, m0 = map(int, start.split("-"))
    y1, m1 = map(int, end.split("-"))
    todo = [
        (y, m)
        for y in range(y0, y1 + 1)
        for m in range(1, 13)
        if (y, m) >= (y0, m0) and (y, m) <= (y1, m1) and m in keep
    ]

    def job(ym):
        y, m = ym
        out = _data("cube", f"cube_{y}_{m:02d}.tif")
        if out.exists() and not overwrite:
            return f"{y}-{m:02d} exists"
        gee.assert_month_complete(y, m)
        gee.download(gee.monthly_image(y, m, veg), grid, gee.MONTHLY_BANDS, out)
        return f"{y}-{m:02d} done"

    failures = []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, ym): ym for ym in todo}
        for f in as_completed(futs):
            try:
                log.info(f.result())
            except Exception as exc:  # report and continue; the month stays missing (never filled)
                failures.append((futs[f], str(exc)[:200]))
                log.error("%s failed: %s", futs[f], exc)
    if failures:
        log.error("%d months failed: %s", len(failures), failures)
        raise typer.Exit(1)


@app.command()
def burned(years: str = ",".join(map(str, range(2012, 2027))), product: str = "modis") -> None:
    """Monthly burned flags (May-Oct) from MCD64A1 (modis) or VNP64A1 (viirs) -> data/cube/burned[_viirs]_YYYY.tif."""
    from chehili.data import gee

    gee.init()
    grid = _grid()
    for y in map(int, years.split(",")):
        ms = gee.burned_months_available(y, [5, 6, 7, 8, 9, 10], product)
        if not ms:
            log.warning("no %s burned-area months for %s", product, y)
            continue
        gee.download(
            gee.burned_image(y, ms, product), grid, [f"ba_{m:02d}" for m in ms], _burned_path(y, product)
        )


def _burned_path(year: int, product: str = "modis"):
    return _data("cube", f"burned_{year}.tif" if product == "modis" else f"burned_{product}_{year}.tif")


# --------------------------------------------------------------------------------------------------------
# FIRMS
# --------------------------------------------------------------------------------------------------------
@app.command()
def firms(workers: int = 2, overwrite: bool = False) -> None:
    """Download FIRMS VIIRS hotspots (SP archive, then NRT for the not-yet-reprocessed period)."""
    import pandas as pd

    from chehili.data import firms as fm

    cfg = load_config("datasets")["firms"]
    bbox = _grid().lonlat_bbox(cfg["bbox_margin_deg"])
    avail = fm.data_availability()
    _data("raw", "firms").mkdir(parents=True, exist_ok=True)
    avail.to_csv(_data("raw", "firms", "data_availability.csv"), index=False)
    av = {
        r.data_id: (pd.Timestamp(r.min_date).date(), pd.Timestamp(r.max_date).date())
        for r in avail.itertuples()
    }
    first, last = date(min(cfg["years"]), 1, 1), date(max(cfg["years"]), 12, 31)
    sp_end: dict[str, date] = {}
    for src in cfg["sources_sp"]:
        if src not in av:
            log.warning("%s not in FIRMS availability table", src)
            continue
        s, e = max(first, av[src][0]), min(last, av[src][1])
        sp_end[src.split("_")[1]] = e
        out = _data("raw", "firms", f"{src}.csv")
        if out.exists() and not overwrite:
            log.info("%s exists, skipped (use --overwrite)", out.name)
            continue
        fm.download_source(src, s, e, bbox, out, workers)
    for src in cfg["sources_nrt"]:
        if src not in av:
            log.warning("%s not in FIRMS availability table", src)
            continue
        sat = src.split("_")[1]
        s = max(first, av[src][0])
        # NRT only after the SP archive ends (for satellites without SP, e.g. NOAA-21: after the latest SP end)
        s = max(s, sp_end.get(sat, max(sp_end.values())) + timedelta(days=1))
        e = min(last, av[src][1])
        out = _data("raw", "firms", f"{src}.csv")
        if out.exists() and not overwrite:
            log.info("%s exists, skipped (use --overwrite)", out.name)
            continue
        if s <= e:
            fm.download_source(src, s, e, bbox, out, workers)


@app.command("firms-archive")
def firms_archive() -> None:
    """FIRMS yearly country archive (VIIRS S-NPP SP, no MAP_KEY) clipped to the grid -> data/raw/firms/archive/."""
    from chehili.data import firms as fm

    cfg = load_config("datasets")
    a = cfg["firms_archive"]
    bbox = _grid().lonlat_bbox(cfg["firms"]["bbox_margin_deg"])
    fm.download_country_archive(
        a["base"], a["sensor"], a["source"], a["years"], a["countries"], bbox, _data("raw", "firms", a["out"])
    )


@app.command("effis-burned")
def effis_burned(download: bool = True) -> None:
    """EFFIS burnt-area polygons (public WFS) -> data/raw/effis/, checked against S-NPP, MCD64A1 and VNP64A1.

    Writes data/interim/effis_burnt_areas.parquet, outputs/metrics/effis_check.json,
    outputs/tables/effis_check_{by_size,by_year,by_source,recall}.csv and outputs/figures/effis_check.png.
    Needs `events`, `burned` rasters and `boundaries`.
    """
    import json

    import pandas as pd
    from shapely.geometry import box

    from chehili.data import effis as ef
    from chehili.geo.regions import load_governorates
    from chehili.viz import figures as fg

    cfg = load_config("datasets")["effis"]
    ck = cfg["check"]
    grid, rep = _grid(), get_settings().outputs_dir
    raw = _data("raw", cfg["out"])
    if download or not raw.exists():
        ef.download_burnt_areas(cfg["wfs"], cfg["layer"], grid.lonlat_bbox(cfg["bbox_margin_deg"]), raw)
    parts = [ef.load_burnt_areas(raw, grid.crs, source="wfs")]
    for req in cfg.get("requests", []):
        p = _data("raw", req["path"])
        if not p.exists():
            raise FileNotFoundError(f"EFFIS delivery listed in configs/datasets.yaml is missing: {p}")
        parts.append(ef.load_burnt_areas(p, grid.crs, source=req["label"]))
    ba = pd.concat(parts, ignore_index=True)
    n_all = {str(k): int(v) for k, v in ba["source"].value_counts().items()}
    ba = ba[ba.geometry.centroid.within(box(*grid.bounds))].reset_index(drop=True)
    n_dup = int(ba.duplicated(["source", "effis_id"]).sum())
    hot = pd.read_parquet(_interim("hotspots.parquet"))
    ev = pd.read_parquet(_interim("events.parquet"))

    ba = ba.join(ef.match_hotspots(ba, hot, ck["hotspot_buffer_m"], ck["date_tolerance_days"]))
    # only polygons inside the S-NPP record can be checked against it (fire date - tolerance >= first detection)
    first_hot = pd.to_datetime(hot["acq_datetime"]).dt.tz_localize(None).min().normalize()
    ba["checkable"] = ba["fire_date"] - pd.Timedelta(days=ck["date_tolerance_days"]) >= first_hot
    ba["matched"] = (ba["n_hotspots"] > 0).where(ba["checkable"])
    for prod in ("modis", "viirs"):
        o = ef.burned_overlap(ba, grid, lambda y, p=prod: _burned_path(y, p), ck["burned_months"])
        ba[f"{prod}_burned_share"] = o["burned_share"]
        ba["burned_cells"] = o["burned_cells"]
    ba["size_class"] = ef.size_class(ba["area_ha"], ck["size_edges_ha"])

    def summary(g):
        c = g[g["checkable"]]
        return pd.Series({
            "n": len(g),
            "n_checkable": len(c),
            "area_ha": float(g["area_ha"].sum()),
            "match_rate": float(c["matched"].astype(bool).mean()) if len(c) else float("nan"),
            "median_offset_days": float(c["offset_days"].median()) if c["matched"].astype(bool).any()
            else float("nan"),
            "modis_any_rate": float((g["modis_burned_share"] > 0).sum() / g["modis_burned_share"].notna().sum())
            if g["modis_burned_share"].notna().any() else float("nan"),
            "viirs_any_rate": float((g["viirs_burned_share"] > 0).sum() / g["viirs_burned_share"].notna().sum())
            if g["viirs_burned_share"].notna().any() else float("nan"),
            "n_with_burned_product": int(g["modis_burned_share"].notna().sum()),
        })

    order = {s: i for i, s in enumerate(ef.size_class(pd.Series([*ck["size_edges_ha"]]), ck["size_edges_ha"]))}
    by_size = ba.groupby("size_class").apply(summary, include_groups=False).reset_index()
    by_size = by_size.sort_values("size_class", key=lambda s: s.map(order)).reset_index(drop=True)
    by_year = ba.groupby(["country", "year"]).apply(summary, include_groups=False).reset_index()
    by_source = ba.groupby(["source", "map_source"]).apply(summary, include_groups=False).reset_index()

    # reverse direction: are VIIRS events of the same years inside an EFFIS polygon?
    years = sorted(ba["year"].unique())
    evy = ev[ev["year"].isin(years)].copy()
    evy["in_effis"] = ef.event_recall(evy, ba, ck["event_match_m"], ck["date_tolerance_days"])
    evy["hotspot_class"] = pd.cut(evy["n_hotspots"], [0, 1, 4, 19, 10**9], labels=["1", "2-4", "5-19", ">=20"])
    recall = evy.groupby("hotspot_class", observed=True).agg(n_events=("in_effis", "size"),
                                                              share_in_effis=("in_effis", "mean")).reset_index()

    ge30 = ba[(ba["area_ha"] >= 30) & ba["checkable"]]
    rate30 = float(ge30["matched"].astype(bool).mean())
    off30 = float(ge30.loc[ge30["matched"].astype(bool), "offset_days"].median())
    credible = rate30 >= ck["min_match_rate_ge30"] and abs(off30) <= ck["max_abs_median_offset_days"]
    res = {
        "source": {"wfs": cfg["wfs"], "layer": cfg["layer"], "downloaded_features": n_all,
                   "in_grid": len(ba), "duplicate_ids": n_dup,
                   "years": [int(years[0]), int(years[-1])],
                   "by_country": ba["country"].value_counts().to_dict()},
        "area_consistency_median_ratio": float((ba["geom_area_ha"] / ba["area_ha"].where(ba["area_ha"] > 0)).median()),
        "rule": {k: ck[k] for k in ("min_match_rate_ge30", "max_abs_median_offset_days", "hotspot_buffer_m",
                                    "date_tolerance_days")},
        "ge30": {"n": len(ge30), "match_rate": rate30, "median_offset_days": off30},
        "credible_as_validation_perimeters": bool(credible),
        "by_size": by_size.to_dict(orient="records"),
        "by_source": by_source.to_dict(orient="records"),
        "viirs_event_recall": recall.astype({"hotspot_class": str}).to_dict(orient="records"),
    }
    (rep / "metrics").mkdir(parents=True, exist_ok=True)
    (rep / "metrics" / "effis_check.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    for name, df in (("by_size", by_size), ("by_year", by_year), ("by_source", by_source), ("recall", recall)):
        df.to_csv(rep / "tables" / f"effis_check_{name}.csv", index=False)
    _interim("effis_burnt_areas.parquet").parent.mkdir(parents=True, exist_ok=True)
    ba.to_parquet(_interim("effis_burnt_areas.parquet"))
    govs = load_governorates(_data("raw", "governorates.geojson"))
    fg.fig_effis_check(ba, govs, grid, by_size, rep / "figures" / "effis_check.png")
    log.info("EFFIS by size class:\n%s", by_size.round(3).to_string(index=False))
    log.info("VIIRS events inside an EFFIS polygon:\n%s", recall.round(3).to_string(index=False))
    log.info("polygons >= 30 ha: n=%d, S-NPP match %.2f, median offset %.1f d -> credible: %s",
             len(ge30), rate30, off30, credible)


def _firms_files(specs: list[dict]) -> list[tuple]:
    """(path, from, to) of every FIRMS file matching the config entries; a pattern without a file is an error."""
    files = []
    for spec in specs:
        found = sorted(_data("raw", "firms").glob(spec["glob"]))
        if not found:
            raise FileNotFoundError(f"no FIRMS file matches {spec['glob']} (run `firms` / `firms-archive`)")
        files += [(p, spec.get("from"), spec.get("to")) for p in found]
    return files


@app.command()
def events() -> None:
    """Filter hotspots and group them into fire events -> data/interim/{hotspots,events}.parquet.

    The FIRMS files (and date windows) come from the model config (`labels.firms_files`).
    """
    import numpy as np

    from chehili.data import firms as fm

    grid = _grid()
    lab = load_config("datasets")["labels"]
    files = _firms_files(_mcfg()["labels"]["firms_files"])
    log.info("FIRMS files: %s", [(p.name, a, b) for p, a, b in files])
    hot = fm.load_hotspots(files)
    years = _mcfg()["labels"]["years"]
    hot = hot[hot["acq_datetime"].dt.year.isin(years)]
    hot = fm.filter_hotspots(hot)
    hot["x"], hot["y"] = grid.to_xy(hot["longitude"].to_numpy(), hot["latitude"].to_numpy())
    hot = fm.drop_heat_sources(hot, _region().get("heat_sources", []), grid.to_xy)
    r, c = grid.rowcol(hot["x"].to_numpy(), hot["y"].to_numpy())
    hot["cell_id"] = grid.cell_id(r, c)
    hot = hot[hot["cell_id"] >= 0].reset_index(drop=True)
    hot["year"] = hot["acq_datetime"].dt.year
    labels = fm.group_events(
        hot["x"].to_numpy(),
        hot["y"].to_numpy(),
        hot["acq_datetime"],
        lab["group_distance_m"],
        lab["group_days"],
    )
    ev = fm.summarise_events(hot, labels, _region().get("strongest_first", False))
    r, c = grid.rowcol(ev["x"].to_numpy(), ev["y"].to_numpy())
    ev["cell_id"] = grid.cell_id(r, c)
    out = _interim()
    out.mkdir(parents=True, exist_ok=True)
    hot.assign(event=labels).to_parquet(out / "hotspots.parquet")
    ev.to_parquet(out / "events.parquet")
    log.info(
        "hotspots %d -> events %d (season events %d)",
        len(hot),
        len(ev),
        int(np.isin(ev["month"], lab["season_months"]).sum()),
    )


# --------------------------------------------------------------------------------------------------------
# local layers
# --------------------------------------------------------------------------------------------------------
def _static():
    """Static layers. With `forest.landcover_year` in the region, every land-cover fraction comes from that year."""
    from chehili.geo.grid import read_raster

    st, names = read_raster(_data("cube", "static_250m.tif"), _grid())
    year = _region()["forest"].get("landcover_year")
    if year:
        lc, bands = read_raster(_data("cube", f"landcover_{year}_250m.tif"), _grid())
        for i, n in enumerate(bands):
            st[names.index(n)] = lc[i]
    return st, names


@app.command()
def landcover() -> None:
    """Land-cover fractions of the region's `forest.landcover_year` -> data/cube/landcover_YYYY_250m.tif."""
    from chehili.data import gee

    year = _region()["forest"].get("landcover_year")
    if not year:
        raise typer.BadParameter("this region uses WorldCover (no forest.landcover_year)")
    gee.init()
    out = _data("cube", f"landcover_{year}_250m.tif")
    gee.download(gee.landcover_image(_grid(), year), _grid(), gee.LANDCOVER_BANDS, out, chunk=3, tile=256, workers=6)


def _extra() -> dict:
    from chehili.geo.grid import read_raster

    arr, names = read_raster(_data("cube", "distances_250m.tif"), _grid())
    return {n: arr[i] for i, n in enumerate(names)}


@app.command()
def distances() -> None:
    """Distance to OSM roads, cropland and built-up (m) -> data/cube/distances_250m.tif."""
    import numpy as np

    from chehili.data import osm
    from chehili.geo.grid import write_raster

    grid = _grid()
    cfg = load_config("datasets")["osm"]
    z = osm.download_geofabrik(cfg["url"], _data("raw", "osm", "tunisia-latest-free.shp.zip"))
    road = osm.road_distance(z, cfg["road_layer"], grid, cfg["raster_cell"])
    st, names = _static()
    crop = osm.class_distance(st[names.index("frac_crop")], grid.cell)
    built = osm.class_distance(st[names.index("frac_built")], grid.cell)
    write_raster(
        _data("cube", "distances_250m.tif"),
        grid,
        np.stack([road, crop, built]),
        band_names=["dist_road_m", "dist_crop_m", "dist_built_m"],
    )


def _split_years(mcfg: dict) -> list[list[int]]:
    sp = mcfg["split"]
    return [sp["train_years"], sp["test_years"], sp["external_years"]]


def _fire_and_hotspots():
    """Forest mask, fire samples and hotspots (x, y, year)."""
    import pandas as pd

    from chehili.features import sampling as fs

    grid = _grid()
    region, lab = _region(), load_config("datasets")["labels"]
    st, names = _static()
    mask = fs.forest_cells(st, names, region["forest"]["min_fraction"])
    ev = pd.read_parquet(_interim("events.parquet"))
    hot = pd.read_parquet(_interim("hotspots.parquet"))
    if "year" not in hot:
        hot["year"] = pd.to_datetime(hot["acq_datetime"], utc=True).dt.year
    fires = fs.fire_samples(ev, mask, grid, lab["season_months"])
    return mask, fires, hot


def _nonfire(fires, mask, hot, ratio, buffer_m, seed, scope=None, month_matching=None, splits=None):
    from chehili.features import sampling as fs

    mcfg, lab = _mcfg(), load_config("datasets")["labels"]
    sc = mcfg["sampling"]
    return fs.nonfire_by_split(
        fires,
        mask,
        hot,
        _grid(),
        lab["season_months"],
        ratio,
        buffer_m,
        seed,
        splits or _split_years(mcfg),
        scope=scope or sc.get("buffer_scope", "all"),
        month_matching=sc.get("month_matching", False) if month_matching is None else month_matching,
    )


def _build_samples(ratio: int, buffer_m: float):
    """Fire samples + non-fire samples (given ratio and buffer) with their predictors extracted."""
    import pandas as pd

    from chehili.features import extract as fx

    mask, fires, hot = _fire_and_hotspots()
    neg = _nonfire(fires, mask, hot, ratio, buffer_m, _mcfg()["seed"])
    s = pd.concat([fires, neg], ignore_index=True)
    st, names = _static()
    df = fx.extract(s, _grid(), st, names, _data("cube"), _extra())
    return fires, neg, s, df, mask


@app.command()
def samples() -> None:
    """Build fire / non-fire samples with predictors -> data/interim/samples.parquet."""
    import numpy as np

    mcfg = _mcfg()
    fires, neg, s, df, mask = _build_samples(mcfg["sampling"]["ratio"], mcfg["sampling"]["buffer_m"])
    out = _interim()
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "samples.parquet")
    log.info(
        "samples: %d fires, %d non-fires; forest cells %d; per year %s",
        len(fires),
        len(neg),
        int(mask.sum()),
        s.groupby(["year", "label"]).size().unstack().to_dict(),
    )
    np.save(out / "forest_mask.npy", mask)


def _panel(mask):
    from chehili.features.panel import ForestPanel

    st, names = _static()
    return ForestPanel(_grid(), mask, st, names, _data("cube"), _extra())


@app.command()
def forward(n_draws: int | None = None) -> None:
    """Forward-chaining validation (D-020): every year 2016-2025 predicted from the earlier years only.

    Writes outputs/metrics/forward.json, tables/forward{,_years}.csv and figures/forward.png.
    """
    import json

    import numpy as np
    import pandas as pd

    from chehili.data.gee import MONTHLY_BANDS
    from chehili.features.extract import predictor_columns
    from chehili.models import forward as fw
    from chehili.viz import figures as fg

    cfg, rep, grid = _mcfg(), get_settings().outputs_dir, _grid()
    f, sc = cfg["forward"], cfg["sampling"]
    season = load_config("datasets")["labels"]["season_months"]
    mask, fires, hot = _fire_and_hotspots()
    panel = _panel(mask)
    _, names = _static()
    cand = predictor_columns(names, MONTHLY_BANDS, list(_extra().keys()))

    def build_train(train_years, _test_year, draw):
        pos = fires[fires["year"].isin(train_years)]
        neg = _nonfire(pos, mask, hot, sc["ratio"], sc["buffer_m"], cfg["seed"] + draw, scope="split",
                       splits=[train_years])
        return with_history(panel.frame(pd.concat([pos, neg], ignore_index=True)))

    def build_population(year):
        frac = cfg["evaluation"]["population_nonfire_fraction"]
        return with_history(panel.population(fires, [year], season, frac, cfg["seed"]))

    def cell_xy(cell_id):
        return np.c_[grid.center_xy(*grid.rowcol_from_id(cell_id))]

    def with_history(df):
        if f.get("fire_history"):
            df["past_fires"] = fw.fire_history(
                cell_xy(fires["cell_id"].to_numpy()), fires["year"].to_numpy(), cell_xy(df["cell_id"].to_numpy()),
                df["year"].to_numpy(), f["density_bandwidth_m"],
            )
        return df

    if f.get("fire_history"):
        cand = [*cand, "past_fires"]

    rows, folds = fw.run(
        fw.make_folds(cfg["labels"]["years"], f["first_test_year"], f["last_test_year"]),
        build_train, build_population, cell_xy, cand, cfg, list(cfg["baseline_models"]),
        n_draws or f["n_draws"], f["drop_groups"], f["density_bandwidth_m"],
    )
    summ = fw.summarise(rows, f["bootstrap"], cfg["seed"])
    for d in ("metrics", "tables", "figures"):
        (rep / d).mkdir(parents=True, exist_ok=True)
    rows.to_csv(rep / "tables" / "forward_years.csv", index=False)
    summ.to_csv(rep / "tables" / "forward.csv", index=False)
    res = {"n_draws": n_draws or f["n_draws"], "folds": folds,
           "n_test_fires": int(sum(m["n_test_fire"] for m in folds)),
           "summary": json.loads(summ.to_json(orient="records"))}
    (rep / "metrics" / "forward.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    fg.fig_forward(rows, summ, rep / "figures" / "forward.png")
    log.info("forward chaining, fire-weighted mean over years:\n%s", summ.round(3).to_string(index=False))


def _governorates_of(geometry) -> list[str | None]:
    """Governorate of one inside point of each polygon (grid CRS); None outside the study governorates."""
    import numpy as np

    grid = _grid()
    st, names = _static()
    c = geometry.representative_point()
    r, k = grid.rowcol(c.x.to_numpy(), c.y.to_numpy())
    gid = np.where(r >= 0, st[names.index("gov_id")][r, k], 0)
    govs = list(_region()["boundaries"]["points"])
    return [govs[int(g) - 1] if np.isfinite(g) and g > 0 else None for g in gid]


@app.command()
def progressions() -> None:
    """Past fires seen often enough by VIIRS to test a spread model (D-021). Needs `effis-burned`.

    Writes data/interim/progression_{fires,steps,detections}.parquet, outputs/tables/progression_{fires,steps}.csv and
    outputs/metrics/progression.json.
    """
    import json

    import geopandas as gpd

    from chehili.data import firms as fm
    from chehili.spread import progression as pg

    cfg, grid, rep = load_config("spread")["progression"], _grid(), get_settings().outputs_dir
    hot = fm.filter_hotspots(fm.load_hotspots(_firms_files(cfg["firms_files"])))
    hot["x"], hot["y"] = grid.to_xy(hot["longitude"].to_numpy(), hot["latitude"].to_numpy())
    ba = gpd.read_parquet(_interim("effis_burnt_areas.parquet"))
    ba = ba[ba["checkable"]]  # inside the S-NPP record
    fires, steps, dets = pg.build(ba, hot, cfg, cfg["test_years"])
    fires["governorate"] = _governorates_of(fires.geometry)
    fires.to_parquet(_data("interim", "progression_fires.parquet"))
    steps.to_parquet(_data("interim", "progression_steps.parquet"))
    dets.to_parquet(_data("interim", "progression_detections.parquet"))
    for d in ("tables", "metrics"):
        (rep / d).mkdir(parents=True, exist_ok=True)
    fires.drop(columns="geometry").round(3).to_csv(rep / "tables" / "progression_fires.csv", index=False)
    steps.round(2).to_csv(rep / "tables" / "progression_steps.csv", index=False)
    counts = fires.groupby(["country", "role", "tier"]).agg(n=("area_ha", "size"), area_ha=("area_ha", "sum"))
    res = {"rule": {k: v for k, v in cfg.items() if k != "firms_files"}, "n_fires": len(fires),
           "n_steps": len(steps), "by_country_role_tier": json.loads(counts.reset_index().to_json(orient="records"))}
    (rep / "metrics" / "progression.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log.info("progressions:\n%s", counts.to_string())


@app.command("forefire")
def forefire_runs(test_fires: bool = False) -> None:
    """ForeFire runs (PLAN 4.5, D-051, D-052, D-055, D-063) with each fuel of `forefire.fuels` (a fuel model per pixel,
    its bounds, and one fuel everywhere as the reference) and its live fuel moisture scenarios, on `forefire.fires` (a
    list of EFFIS ids, or "A" for every tier A calibration fire). Needs `progressions` and `weather`; fetches GEM-15
    terrain, the land cover of the year before, the fuel model inputs and hourly ERA5-Land for each fire domain only.

    The test fires (2026) are refused unless `--test-fires` is given: they are run once, at the gate (PLAN 4.5, D-067).

    Writes outputs/tables/forefire_passes.csv, forefire_fuels.csv, forefire_bands.csv, forefire_arrival.csv,
    forefire_gate.csv, outputs/metrics/forefire.json, data/spread/forefire/fronts.gpkg and
    outputs/figures/forefire_<effis_id>.png (main fuel and scenario).
    """
    import json

    import geopandas as gpd
    import pandas as pd

    from chehili.spread import simulate as sim

    spread_cfg, rep = load_config("spread"), get_settings().outputs_dir
    cfg, fm_cfg = spread_cfg["forefire"], spread_cfg["fuel_models"]
    fires = gpd.read_parquet(_interim("progression_fires.parquet"))
    if cfg["fires"] == "A":
        fires = fires[(fires["tier"] == "A") & (fires["role"] == "calibration")]
    else:
        fires = fires[fires["effis_id"].astype(str).isin(map(str, cfg["fires"]))]
    sim.refuse_test_fires(fires, test_fires)
    fuels = cfg["fuels"]
    main_fuel = next(iter(fuels))
    main_live = fuels[main_fuel][0]
    table, arrival, shapes, info = _forefire_simulate(fires, fuels, [1.0], None, keep_shapes=True)
    for d in ("tables", "metrics", "figures"):
        (rep / d).mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(rep / "tables" / "forefire_passes.csv", index=False)
    arrival.round(4).to_csv(rep / "tables" / "forefire_arrival.csv", index=False)
    summary = sim.fuel_scores(table)
    summary.round(4).to_csv(rep / "tables" / "forefire_fuels.csv", index=False)
    gate = sim.gate_scores(table, arrival, cfg["ros_min_advance_m"])
    gate.round(4).to_csv(rep / "tables" / "forefire_gate.csv", index=False)
    verdict = {f: sim.beats(table, main_fuel, f, main_live)
               for f in fuels if f != main_fuel and f in set(table["fuel"])}
    bands, main = cfg["score_bands_h"], (main_fuel, main_live)
    sim.band_scores(table, bands).round(4).to_csv(rep / "tables" / "forefire_bands.csv", index=False)
    by_band = {f: sim.band_compare(table, main, (f, v), bands, cfg["max_edge_share"])
               for f, v in [("no_spread", "none"), *((f, main_live) for f in verdict)]}
    (rep / "metrics" / "forefire.json").write_text(json.dumps(
        {"config": cfg, "fuel_models": fm_cfg, "main": [main_fuel, main_live], "against": verdict,
         "against_by_band": by_band, "fires": info},
        indent=2, default=str), encoding="utf-8")
    out_dir = _data("spread", "forefire")
    out_dir.mkdir(parents=True, exist_ok=True)
    gdf = gpd.GeoDataFrame(shapes, crs=fires.crs)
    gdf.to_file(out_dir / "fronts.gpkg", driver="GPKG")
    _forefire_figures(table, gdf, fuels, rep / "figures")
    with pd.option_context("display.width", 200):
        log.info("forefire by fuel:\n%s\ngate:\n%s\nmain fuel %s against the others: %s",
                 summary.round(3).to_string(index=False), gate.round(3).to_string(index=False), main_fuel,
                 json.dumps(verdict, indent=1))


@app.command("forefire-axiswind")
def forefire_axiswind() -> None:
    """Diagnostic of D-080 (a test of the engine, never a model input): the tier A calibration fires with the main fuel
    and live moisture, rate factor 1, the wind of every hour turned to blow along the fire's observed axis (start
    centroid to the farthest point of the EFFIS outline), speed unchanged. Each fire is saved in
    data/spread/forefire/axiswind/. Writes outputs/tables/forefire_axiswind_{passes,arrival,gate}.csv,
    outputs/metrics/forefire_axiswind.json and data/spread/forefire/fronts_axiswind.gpkg.
    """
    import json

    import geopandas as gpd

    from chehili.spread import simulate as sim

    cfg, rep = load_config("spread")["forefire"], get_settings().outputs_dir
    fires = gpd.read_parquet(_interim("progression_fires.parquet"))
    fires = fires[(fires["tier"] == "A") & (fires["role"] == "calibration")]
    sim.refuse_test_fires(fires)
    main = next(iter(cfg["fuels"]))
    fuels = {main: [cfg["fuels"][main][0]]}
    table, arrival, shapes, info = _forefire_simulate(fires, fuels, [1.0], _data("spread", "forefire", "axiswind"),
                                                      keep_shapes=True, wind_axis=True)
    for d in ("tables", "metrics"):
        (rep / d).mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(rep / "tables" / "forefire_axiswind_passes.csv", index=False)
    arrival.round(4).to_csv(rep / "tables" / "forefire_axiswind_arrival.csv", index=False)
    gate = sim.gate_scores(table, arrival, cfg["ros_min_advance_m"])
    gate.round(4).to_csv(rep / "tables" / "forefire_axiswind_gate.csv", index=False)
    (rep / "metrics" / "forefire_axiswind.json").write_text(json.dumps(
        {"diagnostic": "D-080: wind along the observed axis, not a model", "fuels": fuels, "fires": info},
        indent=2, default=str), encoding="utf-8")
    if shapes:
        gpd.GeoDataFrame(shapes, crs=fires.crs).to_file(_data("spread", "forefire") / "fronts_axiswind.gpkg",
                                                        driver="GPKG")
    log.info("forefire along the axis, gate:\n%s", gate.round(3).to_string(index=False))


@app.command("forefire-scar")
def forefire_scar() -> None:
    """Area of the ForeFire runs against the Sentinel-2 burn scar (D-075), from files only: `fronts.gpkg` of `forefire`
    (each fuel at its main live moisture, factor 1, and the start area as no spread) with the edge flags of
    `forefire_passes.csv`, and the held-out factor runs of `forefire-calibrate` (area ratio only: their shapes are not
    kept). Tier A calibration fires.

    Writes outputs/tables/forefire_scar.csv (per fire and fuel) and forefire_scar_summary.csv (unflagged scars).
    """
    import json

    import geopandas as gpd
    import numpy as np
    import pandas as pd

    from chehili.spread import simulate as sim

    rep = get_settings().outputs_dir
    fires = gpd.read_parquet(_interim("progression_fires.parquet"))
    keep = set(fires.loc[(fires["tier"] == "A") & (fires["role"] == "calibration"), "effis_id"].astype(str))
    fronts = gpd.read_file(_data("spread", "forefire", "fronts.gpkg"))
    fronts = fronts[fronts["effis_id"].astype(str).isin(keep)]
    scars = gpd.read_file(_data("scars", "scars_s2.gpkg"))
    scars = scars[scars["effis_id"].astype(str).isin(keep)].to_crs(fronts.crs)
    main_live = {f: v[0] for f, v in load_config("spread")["forefire"]["fuels"].items()}

    def edge_of(path, extra=None):
        p = pd.read_csv(path)
        p = p[p["overpass"] == "effis_outline"]
        if extra is not None:
            p = p[extra(p)]
        return p.assign(effis_id=p["effis_id"].astype(str))

    outline = edge_of(rep / "tables" / "forefire_passes.csv",
                      lambda p: p["live_moisture"] == p["fuel"].map(main_live).fillna("none"))
    edge = {(i, f): e for i, f, e in zip(outline["effis_id"], outline["fuel"], outline["reached_edge"], strict=True)}
    table = sim.scar_scores(fronts, scars, edge)
    # the fitted factor (D-072): its held-out runs, area only
    factor = json.loads((rep / "metrics" / "forefire_calibration.json").read_text(encoding="utf-8"))["factor_by_year"]
    year = {str(f["effis_id"]): str(pd.Timestamp(f["first_seen_utc"]).year) for _, f in fires.iterrows()}
    cal = edge_of(rep / "tables" / "forefire_calibration_passes.csv")
    cal = cal[cal["effis_id"].isin(set(table["effis_id"]))]
    cal = cal[np.isclose(cal["rate_factor"], cal["effis_id"].map(year).map(factor).astype(float))]
    scar = table.drop_duplicates("effis_id").set_index("effis_id")
    table = pd.concat([table, pd.DataFrame({
        "effis_id": cal["effis_id"], "fuel": "calibrated", "scar_ha": cal["effis_id"].map(scar["scar_ha"]),
        "simulated_ha": cal["simulated_ha"], "flagged": cal["effis_id"].map(scar["flagged"]),
        "reached_edge": cal["reached_edge"].astype(bool),
        "area_ratio": cal["simulated_ha"] / cal["effis_id"].map(scar["scar_ha"])})], ignore_index=True)
    summary = sim.scar_summary(table)
    (rep / "tables").mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(rep / "tables" / "forefire_scar.csv", index=False)
    summary.round(4).to_csv(rep / "tables" / "forefire_scar_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        log.info("ForeFire against the Sentinel-2 scar (%d fires, %d flagged scars apart):\n%s",
                 table["effis_id"].nunique(), int(scar["flagged"].sum()), summary.round(3).to_string(index=False))


@app.command("forefire-calibrate")
def forefire_calibrate(resume: bool = True) -> None:
    """One rate factor for ForeFire, fitted leaving years out (D-072): the main fuel and live moisture of
    `forefire.fuels` with each factor of `forefire.calibration.rate_factors`, on the calibration fires of
    `forefire.calibration.tiers` (never a test fire). The factor of year Y is fitted on the tier A fires of the other
    years and scored on the fires of Y; every score is on those held-out runs. Saved after every fire under
    data/spread/forefire/calibration/, so a stopped run goes on from there (`--no-resume` starts again).

    Writes outputs/tables/forefire_calibration_passes.csv, forefire_calibration_arrival.csv, forefire_calibration.csv
    (held-out scores per tier and band), forefire_calibration_gate.csv and outputs/metrics/forefire_calibration.json.
    """
    import json
    import shutil

    import geopandas as gpd
    import numpy as np
    import pandas as pd

    from chehili.spread import simulate as sim

    spread_cfg, rep = load_config("spread"), get_settings().outputs_dir
    cfg = spread_cfg["forefire"]
    cal = cfg["calibration"]
    fires = gpd.read_parquet(_interim("progression_fires.parquet"))
    fires = fires[(fires["role"] == "calibration") & fires["tier"].isin(cal["tiers"])]
    sim.refuse_test_fires(fires)
    main_fuel = next(iter(cfg["fuels"]))
    main_live = cfg["fuels"][main_fuel][0]
    parts = _data("spread", "forefire", "calibration")
    if not resume and parts.exists():
        shutil.rmtree(parts)
    table, arrival, _, info = _forefire_simulate(fires, {main_fuel: [main_live]}, cal["rate_factors"], parts,
                                                 keep_shapes=False)
    for d in ("tables", "metrics"):
        (rep / d).mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(rep / "tables" / "forefire_calibration_passes.csv", index=False)
    arrival.round(4).to_csv(rep / "tables" / "forefire_calibration_arrival.csv", index=False)
    year = {str(f["effis_id"]): pd.Timestamp(f["first_seen_utc"]).year for _, f in fires.iterrows()}
    tier = {str(f["effis_id"]): f["tier"] for _, f in fires.iterrows()}
    out = sim.calibrate(table, arrival, year, tier, (main_fuel, main_live), cfg["score_bands_h"],
                        cfg["max_edge_share"], cal, cfg["ros_min_advance_m"])
    out["bands"].round(4).to_csv(rep / "tables" / "forefire_calibration.csv", index=False)
    out["gate"].round(4).to_csv(rep / "tables" / "forefire_calibration_gate.csv", index=False)
    res = {k: v for k, v in out.items() if k not in ("bands", "gate")}
    (rep / "metrics" / "forefire_calibration.json").write_text(json.dumps(
        {"rule": "D-072", "config": cal, "main": [main_fuel, main_live], **res, "fires": info},
        indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)), encoding="utf-8")
    with pd.option_context("display.width", 200):
        log.info("calibration: factor per held-out year %s, all tier A %s\n%s\n%s", res["factor_by_year"],
                 res["factor_all_tier_a"], out["bands"].round(3).to_string(index=False),
                 json.dumps(res["answers"], indent=1, default=str))


def _forefire_simulate(fires, fuels: dict, factors: list[float], parts, keep_shapes: bool,
                       wind_axis: bool = False) -> tuple:
    """Runs of `fires` with every fuel and live moisture of `fuels` and every rate factor of `factors` (D-072), each run
    in a fresh process (`forefire.workers` side by side); the inputs of the next fire are fetched while the runs of the
    one before go on. With `parts` (a folder), each fire is saved there when done and skipped next time.
    Returns (pass table, arrival table, shapes, fire info). The table holds the no-spread reference (D-067).
    With `wind_axis` (diagnostic of D-080, never a model input), every hour's wind blows along the observed axis."""
    import pickle
    from concurrent.futures import ThreadPoolExecutor

    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import shapely

    from chehili.danger import weather as wx
    from chehili.data import gee
    from chehili.spread import fuels as fu
    from chehili.spread import simulate as sim

    spread_cfg = load_config("spread")
    cfg, fm_cfg = spread_cfg["forefire"], spread_cfg["fuel_models"]
    ds, noon_utc = load_config("datasets")["ee"], load_config("danger")["weather"]["noon_utc"]
    dets = pd.read_parquet(_interim("progression_detections.parquet"))
    weather = wx.load(_data("weather"))
    land_cells = np.argwhere(np.isfinite(weather["ffmc"]).all(axis=0))
    gee.init()
    table_cache: dict = {}

    def tables_of(codes: tuple[str, ...], live: str, k: float):
        if (codes, live, k) not in table_cache:
            table_cache[codes, live, k] = sim.fuel_tables(list(codes), tuple(cfg["live_moisture"][live]),
                                                          cfg["moisture_step"], cfg["spatialIncrement"], k)
        return table_cache[codes, live, k]
    params = {k: cfg[k] for k in ("model", "spatialIncrement", "minimalPropagativeFrontDepth", "perimeterResolution",
                                  "relax", "minSpeed", "wind_cell_m")}
    if parts is not None:
        parts.mkdir(parents=True, exist_ok=True)
    rows, arrivals, shapes = [], [], []
    fires, info = sim.drop_excluded(fires, cfg.get("excluded"))  # never run, written in the info (D-077)
    for x in info:
        log.warning("fire %s: %s", x["effis_id"], x["skipped"])

    def finish(p: dict) -> None:
        """Read the runs of one fire, score them and keep (and save) the result."""
        fid, seen, passes, start, inner, t_end = p["fid"], p["seen"], p["passes"], p["start"], p["inner"], p["t_end"]
        f_rows, f_arr, f_shapes, failed = list(p["rows"]), list(p["arrival"]), [], []
        for (name, live, k), job in zip(p["runs"], p["jobs"], strict=True):
            try:
                res = job.result()
            except Exception as e:  # one failed run is reported, not hidden, and does not stop the others
                log.error("fire %s (fuel %s, live moisture %s, rate factor %s) failed: %s", fid, name, live, k, e)
                failed.append({"fuel": name, "live_moisture": live, "rate_factor": k, "error": str(e)})
                continue
            out = res["passes"]
            previous, previous_ha = start, start.area / 1e4
            for k_pass, o in enumerate(out, start=1):
                simulated, observed = shapely.from_wkt(o["wkt"]), seen[k_pass]
                dt = (passes["time"].iloc[k_pass] - passes["time"].iloc[k_pass - 1]).total_seconds() / 3600
                f_rows.append({"effis_id": fid, "fuel": name, "live_moisture": live, "rate_factor": k,
                               "overpass": k_pass, "time_utc": passes["time"].iloc[k_pass], "hours": o["t"] / 3600,
                               "satellite": passes["satellite"].iloc[k_pass], "interval_h": dt,
                               "observed_ha": observed.area / 1e4, "simulated_ha": simulated.area / 1e4,
                               "reached_edge": not inner.contains(simulated),  # then simulated_ha is a lower bound
                               "ros_observed_m_h": sim.forward_rate(seen[k_pass - 1], observed, dt),
                               "ros_simulated_m_h": sim.forward_rate(previous, simulated, dt),
                               **sim.pass_scores(simulated, observed, start, previous_ha)})
                previous, previous_ha = simulated, simulated.area / 1e4
                if keep_shapes and live == fuels[name][0]:
                    f_shapes.append({"effis_id": fid, "fuel": name, "overpass": k_pass, "kind": "simulated",
                                     "geometry": simulated})
            last = shapely.from_wkt(out[-1]["wkt"])
            f_rows.append({"effis_id": fid, "fuel": name, "live_moisture": live, "rate_factor": k,
                           "overpass": "effis_outline", "time_utc": passes["time"].iloc[-1],
                           "hours": out[-1]["t"] / 3600, "observed_ha": p["outline"].area / 1e4,
                           "simulated_ha": last.area / 1e4, "reached_edge": not inner.contains(last),
                           **sim.pass_scores(last, p["outline"], start, start.area / 1e4)})
            f_arr.append({"effis_id": fid, "fuel": name, "live_moisture": live, "rate_factor": k,
                          **sim.arrival_scores(res["arrival_s"] / 3600, *p["window"], t_end)})
        if keep_shapes:
            f_shapes += [{"effis_id": fid, "fuel": None, "overpass": k_pass, "kind": "observed",
                          "geometry": seen[k_pass]} for k_pass in range(1, len(seen))]
            f_shapes += [{"effis_id": fid, "fuel": None, "overpass": 0, "kind": "start", "geometry": start},
                         {"effis_id": fid, "fuel": None, "overpass": -1, "kind": "effis_outline",
                          "geometry": p["outline"]}]
        f_info = {**p["info"], "failed": failed}
        if parts is not None:
            with open(parts / f"{fid}.pkl", "wb") as fh:  # shapes kept only when asked (older parts have 3 items)
                pickle.dump((f_rows, f_arr, f_info, *([f_shapes] if keep_shapes else [])), fh)
        rows.extend(f_rows)
        arrivals.extend(f_arr)
        shapes.extend(f_shapes)
        info.append(f_info)
        log.info("fire %s done (%d runs, %d failed)", fid, len(p["runs"]), len(failed))

    pending = None
    with ThreadPoolExecutor(cfg["workers"]) as ex:  # each thread starts one fresh process per run
        for _, fire in fires.sort_values("first_seen_utc").iterrows():
            fid = str(fire["effis_id"])
            if parts is not None and (parts / f"{fid}.pkl").exists():
                with open(parts / f"{fid}.pkl", "rb") as fh:
                    f_rows, f_arr, f_info, *kept = pickle.load(fh)
                if keep_shapes and kept:
                    shapes.extend(kept[0])
                rows.extend(f_rows)
                arrivals.extend(f_arr)
                info.append(f_info)
                log.info("fire %s: kept from %s", fid, parts)
                continue
            d = dets[dets["effis_id"].astype(str) == fid]
            seen = sim.seen_by_pass(d, fire.geometry)
            passes = d.groupby("overpass").agg(time=("acq_datetime", "min"), satellite=("satellite", "first"))
            k0 = sim.first_start(seen, cfg["perimeterResolution"], cfg["min_start_nodes"])
            if k0:  # the first passes give a sliver ForeFire cannot carry: start later (D-077)
                log.warning("fire %s: starts at pass %d (the area seen before gives fewer than %d front nodes)",
                            fid, k0, cfg["min_start_nodes"])
                seen, passes = seen[k0:], passes.iloc[k0:]
            if len(seen) < 2:
                log.warning("fire %s: no pass after the start: skipped", fid)
                info.append({"effis_id": fid, "skipped": "no pass after the start"})
                continue
            t0, res = passes["time"].iloc[0], cfg["resolution_m"]
            first_cgls, last_cgls = fm_cfg["cgls_years"]
            cgls_year = min(t0.year - 1, last_cgls) if t0.year - 1 >= first_cgls else None
            if cgls_year is None and set(fuels) <= {"map", "map_tall_fields"}:
                log.warning("fire %s: no CGLS map before %d, none of the fuels can run: skipped", fid, t0.year)
                info.append({"effis_id": fid, "skipped": f"no CGLS map before {t0.year}"})
                continue
            b = shapely.union_all([fire.geometry, *seen]).bounds
            w, s = np.floor((b[0] - cfg["margin_m"]) / res) * res, np.floor((b[1] - cfg["margin_m"]) / res) * res
            nx, ny = int(np.ceil((b[2] + cfg["margin_m"] - w) / res)), int(np.ceil((b[3] + cfg["margin_m"] - s) / res))
            alt, from_srtm = sim.terrain(w, s, nx, ny, res, ds[cfg["terrain"]], ds["dem"])
            lc_year = min(t0.year - 1, 2022)  # the map of the year before the fire; GLC_FCS30D ends in 2022
            lc = sim.landcover(w, s, nx, ny, res, ds[cfg["landcover"]], lc_year)
            burnable = (lc > 0) & ~np.isin(lc, cfg["unburnable_classes"])  # 0: no land-cover value (open sea)
            # fuel model per pixel (D-063): GLC_FCS30D of the year before, CGLS openness of the year before (from 2016)
            try:
                fin = sim.fuel_inputs(w, s, nx, ny, res, ds, cgls_year, fm_cfg["regime"],
                                      fm_cfg["shrub_depth"]["map_years"])
            except sim.NoClimateError as e:  # marked unavailable, never given a borrowed climate (D-074)
                log.warning("fire %s: %s: skipped", fid, e)
                info.append({"effis_id": fid, "skipped": str(e)})
                continue
            regime = "A" if fu.dry_summer(fin["p_mm"][None], fin["t_c"][None])[0] else "H"
            fuel_class = np.where(burnable, fu.glc_fuel_class(lc, fm_cfg["glc_classes"]), None)
            no_class = burnable & pd.isna(fuel_class)
            if no_class.any():
                raise ValueError(f"fire {fid}: burnable GLC_FCS30D classes without a fuel class: "
                                 f"{sorted(set(lc[no_class].tolist()))}")
            height = fu.shrub_height(fu.shrub_depth_m(fin["map_mm"]), fm_cfg["shrub_depth"]["edges_m"])
            cgls = None if fin["cgls"] is None else np.isin(fin["cgls"], fm_cfg["closed_forest_classes"])
            closed = {"map": cgls, "map_open": np.zeros_like(burnable), "map_closed": np.ones_like(burnable),
                      "map_tall_fields": cgls}
            cut_class = fu.harvested(fuel_class, t0, fm_cfg["harvest_from"])  # fields after the harvest (D-070)
            fuel_runs = {}  # fuel -> (model codes, model of each cell: column in codes, -1 does not burn)
            for name in fuels:
                if name not in closed:  # one Scott & Burgan model everywhere
                    fuel_runs[name] = ((name,), np.where(burnable, 0, -1))
                elif closed[name] is not None:
                    grid = fu.model_grid(fuel_class if name == "map_tall_fields" else cut_class, closed[name], height,
                                         regime, fm_cfg["crosswalk"])
                    codes = tuple(sorted(set(np.unique(grid)) - {fu.NB}))
                    fuel_runs[name] = (codes, np.where(grid == fu.NB, -1, np.searchsorted(np.array(codes), grid)))
                else:
                    log.warning("fire %s: no CGLS map before %d, no %s run", fid, t0.year, name)
            # nearest land cell of the ERA5-Land grid (no value over the sea), for the hourly weather and the FFMC
            lon, lat = gpd.GeoSeries([fire.geometry.centroid], crs=fires.crs).to_crs(4326).iloc[0].coords[0]
            i, j = land_cells[np.argmin(np.hypot(weather["lat"][land_cells[:, 0]] - lat,
                                                 weather["lon"][land_cells[:, 1]] - lon))]
            wlon, wlat = float(weather["lon"][j]), float(weather["lat"][i])
            # hourly FFMC from the last noon before the first pass, started from that day's daily FFMC
            noon = t0.floor("D") + pd.Timedelta(hours=noon_utc)
            noon = noon if noon <= t0 else noon - pd.Timedelta(days=1)
            ffmc0 = float(weather["ffmc"][weather["days"].get_loc(noon.tz_convert(None).normalize()), i, j])
            hw = sim.hourly_weather(wlon, wlat, noon, passes["time"].iloc[-1], ds[cfg["wind_dataset"]])
            after = hw.iloc[1:]
            ffmc = np.r_[ffmc0, sim.hourly_ffmc(ffmc0, after["t2m_c"], after["rh_pct"],
                                               np.hypot(after["u10"], after["v10"]) * 3.6, after["rain_mm"])]
            moisture = sim.ffmc_moisture(ffmc)
            hours = {"t": (hw["time"] - t0).dt.total_seconds().to_numpy(), "u": hw["u10"].to_numpy(),
                     "v": hw["v10"].to_numpy()}  # 10 m; to mid-flame per fuel model below (D-069)
            axis = sim.observed_axis(seen[0].convex_hull, fire.geometry) if wind_axis else None
            if axis is not None:  # D-080 diagnostic: same speeds, along the observed axis
                hours["u"], hours["v"] = sim.wind_along(hours["u"], hours["v"], axis)
            # share of the EFFIS outline on land the land-cover map calls unburnable (cell centres)
            yy, xx = np.mgrid[0:ny, 0:nx]
            inside = shapely.contains_xy(fire.geometry, w + (xx + 0.5) * res, s + (yy + 0.5) * res)
            during = (hw["time"] >= t0).to_numpy()
            log.info("fire %s: %d x %d cells, %.1f %% burnable cells with SRTM terrain, %.0f %% unburnable (land cover "
                     "%d), weather cell (%.2f, %.2f), dead moisture %.3f-%.3f, wind 10 m mean %.1f m/s", fid, nx, ny,
                     100 * (from_srtm & burnable).sum() / max(burnable.sum(), 1), 100 * (~burnable).mean(), lc_year,
                     wlon, wlat, moisture[during].min(), moisture[during].max(),
                     float(np.hypot(hw["u10"], hw["v10"])[during].mean()))
            # fronts stop in a band along the domain edge (see chehili.spread.simulate)
            cell = sim.wind_cell(nx * res, ny * res, cfg["wind_cell_m"])
            inner = shapely.box(w, s, w + nx * res, s + ny * res).buffer(
                -(cell / 2 + 2 * cfg["perimeterResolution"]), join_style="mitre")
            start = seen[0].convex_hull
            pass_h = ((passes["time"] - t0).dt.total_seconds() / 3600).to_numpy()
            t_end = float(pass_h[-1])
            points = sim.arrival_points(w, s, nx * res, ny * res, cfg["arrival_cell_m"])
            window = sim.observed_arrival(points, seen, pass_h, fire.geometry)
            # the simplest reference (D-067): the start shape kept as it is
            f_rows = []
            for k_pass in range(1, len(seen)):
                dt = pass_h[k_pass] - pass_h[k_pass - 1]
                f_rows.append({"effis_id": fid, "fuel": "no_spread", "live_moisture": "none", "rate_factor": np.nan,
                               "overpass": k_pass, "time_utc": passes["time"].iloc[k_pass], "hours": pass_h[k_pass],
                               "satellite": passes["satellite"].iloc[k_pass], "interval_h": dt,
                               "observed_ha": seen[k_pass].area / 1e4,
                               "simulated_ha": start.area / 1e4, "reached_edge": False,
                               "ros_observed_m_h": sim.forward_rate(seen[k_pass - 1], seen[k_pass], dt),
                               "ros_simulated_m_h": 0.0,
                               **sim.pass_scores(start, seen[k_pass], start, start.area / 1e4)})
            f_rows.append({**f_rows[-1], "overpass": "effis_outline", "satellite": None,
                           "observed_ha": fire.geometry.area / 1e4, "interval_h": np.nan, "ros_observed_m_h": np.nan,
                           "ros_simulated_m_h": np.nan,
                           **sim.pass_scores(start, fire.geometry, start, start.area / 1e4)})
            start_h = np.where(shapely.contains_xy(start, points[:, 0], points[:, 1]), 0.0, np.inf)
            f_arr = [{"effis_id": fid, "fuel": "no_spread", "live_moisture": "none", "rate_factor": np.nan,
                      **sim.arrival_scores(start_h, *window, t_end)}]
            runs = [(name, live, k) for name in fuel_runs for live in fuels[name] for k in factors]
            wind = {name: sim.wind_grid(m, [fu.wind_factor(c, cfg["wind"]) for c in codes])
                    for name, (codes, m) in fuel_runs.items()}
            jobs = []  # the runs of a fire side by side, each in its own process; read in order in `finish`
            for name, live, k in runs:
                codes, models = fuel_runs[name]
                table_text, where = tables_of(codes, live, k)
                case = {"params": params, "fuel_table": table_text, "west": w, "south": s, "res": res,
                        "altitude": alt, "burnable": burnable, "models": models,
                        "wind_factor": wind[name], "start_nodes": sim.front_nodes(seen[0], cfg["perimeterResolution"]),
                        "hours": {**hours, "fuel": sim.hourly_fuel_index(moisture, list(codes), where)},
                        "times": [(t - t0).total_seconds() for t in passes["time"].iloc[1:]],
                        "arrival_xy": points}
                jobs.append(ex.submit(sim.run_isolated, case))
            shares = {name: {c: float((m == k).sum() / max(burnable.sum(), 1)) for k, c in enumerate(codes)}
                      for name, (codes, m) in fuel_runs.items()}
            classes, n = np.unique(cut_class[burnable].astype(str), return_counts=True)
            sparse = float(np.isin(lc, [150, 152, 153]).sum() / max(burnable.sum(), 1))  # part of grass_steppe
            f_info = {"effis_id": fid, "fuel_class_shares_of_burnable": dict(zip(classes, n / n.sum(), strict=True)),
                      "sparse_share_of_burnable": sparse,
                      "first_pass_utc": str(t0), "start_pass": k0, "domain_cells": [nx, ny],
                      "cgls_year": cgls_year, "regime": regime,
                      "rain_mm_range": [float(np.nanmin(fin["map_mm"])), float(np.nanmax(fin["map_mm"]))],
                      "fuel_model_shares_of_burnable": shares,
                      "unburnable_share": float((~burnable).mean()), "landcover_year": lc_year,
                      "outline_unburnable_share": float((inside & ~burnable).sum() / max(inside.sum(), 1)),
                      "burnable_with_srtm_terrain": float((from_srtm & burnable).sum() / max(burnable.sum(), 1)),
                      "weather_cell_lonlat": [wlon, wlat], "ffmc_start": ffmc0,
                      "dead_moisture_min": float(moisture[during].min()),
                      "dead_moisture_max": float(moisture[during].max()),
                      "wind_10m_mean_ms": float(np.hypot(hw["u10"], hw["v10"])[during].mean()),
                      **({"wind_along_axis": axis.tolist()} if axis is not None else {})}
            if pending is not None:
                finish(pending)  # the runs of the fire before, while this fire's runs go on
            pending = {"fid": fid, "seen": seen, "passes": passes, "start": start, "inner": inner, "t_end": t_end,
                       "outline": fire.geometry, "window": window, "rows": f_rows, "arrival": f_arr,
                       "runs": runs, "jobs": jobs, "info": f_info}
        if pending is not None:
            finish(pending)
    return pd.DataFrame(rows), pd.DataFrame(arrivals), shapes, info


FUEL_NAMES = {"map": "fuel model per pixel", "map_open": "fuel map, every forest open",
              "map_closed": "fuel map, every forest closed", "map_tall_fields": "fuel map, fields never harvested"}


def _forefire_figures(table, shapes, fuels: dict, out_dir) -> None:
    """forefire_<effis_id>.png: the first fuel of `fuels` that ran for the fire, at its first live moisture scenario
    (fires of 2012-2015 have no fuel map run: they show the next fuel, named in the figure)."""
    from chehili.viz.figures import plot_fire

    for fid in shapes["effis_id"].unique():
        for fuel, lives in fuels.items():
            t = table[(table["effis_id"].astype(str) == str(fid)) & (table["fuel"] == fuel)
                      & (table["live_moisture"] == lives[0])]
            if len(t):
                g = shapes[(shapes["effis_id"] == fid) & (shapes["fuel"].isna() | (shapes["fuel"] == fuel))]
                name = f"{FUEL_NAMES.get(fuel, f'one fuel ({fuel})')}, live moisture {lives[0]}"
                plot_fire(g, t, out_dir / f"forefire_{fid}.png", name)
                break


@app.command("fire-fronts")
def fire_fronts(fire: str | None = None) -> None:
    """Active fire pixels at 30 m (Landsat 8/9) and 20 m (Sentinel-2) in every scene taken over a tier A fire, from a
    day before its first VIIRS detection to a day after its last (D-057, `chehili.spread.active_fire`).

    Writes outputs/tables/fire_fronts.csv (one row per fire, scene and algorithm) and data/spread/fire_fronts.gpkg
    (fire pixels as polygons, EPSG:32632).
    """
    import ee
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import rasterio.features
    import shapely
    from rasterio.transform import from_origin

    from chehili.data import gee
    from chehili.spread import active_fire as af

    cfg = load_config("spread")["fire_fronts"]
    fires = gpd.read_parquet(_interim("progression_fires.parquet"))
    fires = fires[fires["tier"] == "A"].sort_values("first_seen_utc")
    if fire:  # one EFFIS id, for a quick look
        fires = fires[fires["effis_id"].astype(str) == fire]
    dets = pd.read_parquet(_interim("progression_detections.parquet"))
    last_seen = dets.groupby(dets["effis_id"].astype(str))["acq_datetime"].max()
    gee.init()
    pad = pd.Timedelta(hours=cfg["pad_hours"])

    def fetch(img, bands, west, north, nx, ny, res):
        arr = ee.data.computePixels({
            "expression": img.select(bands), "fileFormat": "NUMPY_NDARRAY",
            "grid": {"dimensions": {"width": nx, "height": ny},
                     "affineTransform": {"scaleX": res, "shearX": 0, "translateX": west, "shearY": 0,
                                         "scaleY": -res, "translateY": north}, "crsCode": "EPSG:32632"}})
        return {b: np.asarray(arr[b]).astype("float64") for b in bands}

    rows, shapes = [], []
    for _, f in fires.iterrows():
        fid = str(f["effis_id"])
        t0, t1 = f["first_seen_utc"] - pad, last_seen[fid] + pad
        x0, y0, x1, y1 = f.geometry.buffer(cfg["margin_m"]).bounds
        region = ee.Geometry.Rectangle([x0, y0, x1, y1], "EPSG:32632", False)
        when = (t0.strftime("%Y-%m-%dT%H:%M"), t1.strftime("%Y-%m-%dT%H:%M"))
        scenes = []
        for cid in cfg["landsat"]:
            col = ee.ImageCollection(cid).filterBounds(region).filterDate(*when)
            scenes += [("landsat", cid, i) for i in col.aggregate_array("system:index").getInfo()]
        for cid in cfg["sentinel2"]:
            col = ee.ImageCollection(cid).filterBounds(region).filterDate(*when)
            # tiles of one pass are joined: same datatake time
            for t in sorted(set(col.aggregate_array("system:time_start").getInfo())):
                scenes.append(("sentinel2", cid, t))
        for sensor, cid, key in scenes:
            res = cfg["resolution_m"][sensor]
            west, north = np.floor(x0 / res) * res, np.ceil(y1 / res) * res
            nx, ny = int(np.ceil((x1 - west) / res)), int(np.ceil((north - y0) / res))
            if sensor == "landsat":
                img = ee.Image(f"{cid}/{key}")
                meta = img.toDictionary().getInfo()
                when_ms = img.get("system:time_start").getInfo()
                dn = fetch(img, [f"B{k}" for k in range(1, 8)] + ["QA_RADSAT"], west, north, nx, ny, res)
                raw, ref = af.landsat_reflectance({str(k): dn[f"B{k}"] for k in range(1, 8)},
                                                  {str(k): meta[f"REFLECTANCE_MULT_BAND_{k}"] for k in range(1, 8)},
                                                  {str(k): meta[f"REFLECTANCE_ADD_BAND_{k}"] for k in range(1, 8)},
                                                  meta["SUN_ELEVATION"])
                qa = dn["QA_RADSAT"].astype(int)
                masks = af.landsat_votes(raw, ref, ((qa >> 5) & 1).astype(bool) | ((qa >> 6) & 1).astype(bool))
                nodata = np.isnan(raw["7"])
                scene_id = meta.get("LANDSAT_PRODUCT_ID", key)
            else:
                col = ee.ImageCollection(cid).filterBounds(region).filter(ee.Filter.eq("system:time_start", key))
                img, when_ms = col.mosaic(), key
                b = fetch(img, ["B4", "B11", "B12"], west, north, nx, ny, res)
                nodata = (b["B12"] == 0) | np.isnan(b["B12"])
                masks = {"hu2021": af.hu_mediterranean(*(np.where(nodata, np.nan, b[k] / 10000.0)
                                                         for k in ("B4", "B11", "B12")))}
                scene_id = ",".join(col.aggregate_array("PRODUCT_ID").getInfo())
            t = pd.Timestamp(when_ms, unit="ms", tz="UTC")
            transform = from_origin(west, north, res, res)
            yy, xx = np.mgrid[0:ny, 0:nx]
            inside = shapely.contains_xy(f.geometry, west + (xx + 0.5) * res, north - (yy + 0.5) * res)
            near = shapely.contains_xy(f.geometry.buffer(1000), west + (xx + 0.5) * res,
                                       north - (yy + 0.5) * res)
            for name, found in masks.items():
                m = found & ~nodata
                hours = (t - f["first_seen_utc"]).total_seconds() / 3600
                rows.append({"effis_id": fid, "role": f["role"], "sensor": sensor, "scene": scene_id,
                             "time_utc": t, "hours_after_first_pass": hours,
                             "algorithm": name, "fire_px": int(m.sum()), "fire_ha": float(m.sum() * res * res / 1e4),
                             "inside_outline_px": int((m & inside).sum()), "within_1km_px": int((m & near).sum()),
                             "nodata_share": float(nodata.mean()), "domain_px": nx * ny})
                if m.any():
                    geoms = [shapely.geometry.shape(g) for g, v in rasterio.features.shapes(
                        m.astype("uint8"), mask=m, transform=transform) if v == 1]
                    shapes.append({"effis_id": fid, "sensor": sensor, "scene": scene_id, "time_utc": str(t),
                                   "algorithm": name, "geometry": shapely.union_all(geoms)})
            log.info("fire %s: %s %s, fire pixels %s", fid, sensor, t.strftime("%Y-%m-%d %H:%M"),
                     {k: int((v & ~nodata).sum()) for k, v in masks.items()})
    rep = get_settings().outputs_dir / "tables"
    rep.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.round(4).to_csv(rep / "fire_fronts.csv", index=False)
    out = _data("spread", "fire_fronts.gpkg")
    out.parent.mkdir(parents=True, exist_ok=True)
    if shapes:
        gpd.GeoDataFrame(shapes, crs="EPSG:32632").to_file(out, driver="GPKG")
    flagged = table[table["algorithm"].isin(["vote2", "hu2021"]) & (table["within_1km_px"] > 0)]
    log.info("%d scenes over %d fires; %d scenes with fire pixels within 1 km of the outline", table["scene"].nunique(),
             table["effis_id"].nunique(), flagged["scene"].nunique())


@app.command("mtg-fires")
def mtg_fires() -> None:
    """MTG FCI fire pixels every 10 minutes (LSA SAF LSA-509 MTFRPPIXEL, CC BY 4.0 by EUMETSAT) for the 2026 test fires
    (D-058), from a day before the first VIIRS detection to a day after the last.

    Keeps the pixels of the region of the tier A fires per day in data/raw/mtg_frp/YYYY-MM-DD.parquet (files missing on
    the server are listed, never filled); writes outputs/tables/mtg_fires.csv (per fire and time step) and
    outputs/metrics/mtg_fires.json (first MTG and first VIIRS detection per fire, missing time steps).
    """
    import gzip
    import io
    import json
    from concurrent.futures import ThreadPoolExecutor

    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import requests
    import shapely

    cfg, st = load_config("spread")["mtg"], get_settings()
    auth = (st.require("lsasaf_user"), st.require("lsasaf_password"))
    fires = gpd.read_parquet(_interim("progression_fires.parquet"))
    tier_a = fires[fires["tier"] == "A"]
    fires = tier_a[tier_a["role"] == "test"].sort_values("first_seen_utc")
    dets = pd.read_parquet(_interim("progression_detections.parquet"))
    last_seen = dets.groupby(dets["effis_id"].astype(str))["acq_datetime"].max()
    lon0, lat0, lon1, lat1 = tier_a.to_crs(4326).total_bounds + np.array([-1, -1, 1, 1]) * cfg["region_margin_deg"]
    pad = pd.Timedelta(hours=cfg["pad_hours"])
    windows = {str(f["effis_id"]): (f["first_seen_utc"] - pad, last_seen[str(f["effis_id"])] + pad)
               for _, f in fires.iterrows()}
    days = sorted({d for a, b in windows.values() for d in pd.date_range(a.floor("D"), b.floor("D"))})
    cache = _data("raw", "mtg_frp")
    cache.mkdir(parents=True, exist_ok=True)

    def one(t):
        url = f"{cfg['url']}{t:%Y/%m/%d}/LSA-509_MTG_MTFRPPIXEL-ListProduct_MTG-FD_{t:%Y%m%d%H%M}.csv.gz"
        for k in range(4):
            try:
                r = requests.get(url, auth=auth, timeout=120)
            except requests.RequestException:
                continue
            if r.status_code == 404:
                return t, None
            if r.ok:
                d = pd.read_csv(io.BytesIO(gzip.decompress(r.content)))
                return t, d[d["LONGITUDE"].between(lon0, lon1) & d["LATITUDE"].between(lat0, lat1)]
            if r.status_code in (401, 403):
                raise RuntimeError(f"LSA SAF refused the login ({r.status_code})")
            log.warning("%s: HTTP %s, try %d", url, r.status_code, k + 1)
        raise RuntimeError(f"could not read {url}")

    missing = []
    for day in days:
        path = cache / f"{day:%Y-%m-%d}.parquet"
        if path.exists():
            continue
        steps = pd.date_range(day, day + pd.Timedelta(hours=23, minutes=50), freq="10min")
        with ThreadPoolExecutor(cfg["workers"]) as ex:
            got = list(ex.map(one, steps))
        lost = [f"{t:%Y-%m-%d %H:%M}" for t, d in got if d is None]
        frame = pd.concat([d.assign(slot_utc=t) for t, d in got if d is not None], ignore_index=True)
        frame.to_parquet(path)
        (cache / f"{day:%Y-%m-%d}.missing.json").write_text(json.dumps(lost), encoding="utf-8")
        log.info("MTG %s: %d time steps, %d missing, %d pixels in the region", f"{day:%Y-%m-%d}", len(steps), len(lost),
                 len(frame))
    for day in days:
        missing += json.loads((cache / f"{day:%Y-%m-%d}.missing.json").read_text(encoding="utf-8"))
    px = pd.concat([pd.read_parquet(cache / f"{d:%Y-%m-%d}.parquet") for d in days], ignore_index=True)
    px["time_utc"] = pd.to_datetime(px["ACQTIME"].astype("int64").astype(str), format="%Y%m%d%H%M%S", utc=True)
    pts = gpd.GeoDataFrame(px, geometry=gpd.points_from_xy(px["LONGITUDE_PARALLAX"], px["LATITUDE_PARALLAX"]),
                           crs=4326).to_crs(fires.crs)
    rows, info = [], []
    for _, f in fires.iterrows():
        fid = str(f["effis_id"])
        a, b = windows[fid]
        near = pts[(pts["time_utc"] >= a) & (pts["time_utc"] <= b)
                   & shapely.contains(f.geometry.buffer(cfg["buffer_m"]), pts.geometry.to_numpy())]
        for t, g in near.groupby("slot_utc"):
            rows.append({"effis_id": fid, "slot_utc": t, "pixels": len(g), "frp_mw": float(g["FRP"].sum()),
                         "confidence_mean": float(g["FIRE_CONFIDENCE"].mean()),
                         "hours_after_first_viirs": (t - f["first_seen_utc"]).total_seconds() / 3600})
        lost = [m for m in missing if a <= pd.Timestamp(m, tz="UTC") <= b]
        info.append({"effis_id": fid, "first_viirs_utc": str(f["first_seen_utc"]),
                     "first_mtg_utc": str(near["time_utc"].min()) if len(near) else None,
                     "mtg_steps_with_fire": int(near["slot_utc"].nunique()),
                     "steps_in_window": int((b - a) / pd.Timedelta(minutes=10)), "steps_missing": len(lost)})
        log.info("fire %s: first VIIRS %s, first MTG %s, %d steps with fire", fid, f["first_seen_utc"],
                 info[-1]["first_mtg_utc"], info[-1]["mtg_steps_with_fire"])
    rep = st.outputs_dir
    (rep / "tables").mkdir(parents=True, exist_ok=True)
    (rep / "metrics").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(rep / "tables" / "mtg_fires.csv", index=False)
    (rep / "metrics" / "mtg_fires.json").write_text(json.dumps({"config": cfg, "fires": info}, indent=2),
                                                    encoding="utf-8")


@app.command("burn-scars")
def burn_scars(sensor: str = "s2", tiers: str = "A,B,C,S", workers: int = 4, limit: int = 0) -> None:
    """Burn scars at 20 m (s2) or 30 m (landsat) of the Tunisian wildland fires of EFFIS >= 30 ha (D-029, D-035).

    Tiers A, B, C come from `progressions`; S = smaller fires. Needs `effis-burned` and `progressions`.
    Writes data/scars/<sensor>/<effis_id>.tif (dNBR, severity), scars_<sensor>.gpkg and
    outputs/tables/scars_<sensor>.csv. Images already downloaded are not downloaded again. When the other
    sensor has been run, both tables get their agreement (`iou_sensors`) and warnings (`flags`).
    """
    import geopandas as gpd
    import numpy as np
    import pandas as pd

    from chehili.data import gee
    from chehili.geo.grid import read_raster, write_raster
    from chehili.spread import scars as sc
    from chehili.spread.progression import WILDLAND

    cfg, crs = load_config("scars"), _grid().crs
    s, rule = cfg["sensors"][sensor], load_config("spread")["progression"]
    every = gpd.read_parquet(_interim("effis_burnt_areas.parquet")).to_crs(crs)
    big = gpd.read_parquet(_interim("progression_fires.parquet"))
    f = every[(every["country"] == "TN") & (every["area_ha"] >= cfg["min_area_ha"]) & every["checkable"]]
    f = f[f[WILDLAND].sum(axis=1, min_count=1) >= rule["min_wildland_pct"]]
    f = f.merge(big[["effis_id", "tier", "first_seen_utc", "observed_hours"]], on="effis_id", how="left")
    f["tier"], f["governorate"] = f["tier"].fillna("S"), _governorates_of(f.geometry)
    f = f[f["tier"].isin(tiers.split(",")) & (f["fire_date"].dt.year >= s["first_year"])].sort_values("fire_date")
    f = f.head(limit) if limit else f
    out = _data("scars", sensor)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "water").mkdir(exist_ok=True)
    gee.init()

    def job(fire):
        grid = sc.fire_grid(fire.geometry, crs, s["cell"], cfg["margin_m"])
        raw, wet = out / "raw" / f"{fire.effis_id}.tif", out / "water" / f"{fire.effis_id}.tif"
        if not raw.exists():
            img = sc.image(grid, *sc.windows(fire, cfg["window_days"]), sensor, cfg)
            gee.download(img, grid, sc.BANDS, raw, chunk=4, tile=512, workers=2)
        if not wet.exists():
            gee.download(sc.water_image(cfg), grid, ["water"], wet, tile=1024, workers=2)
        stack, _ = read_raster(raw, grid)
        water = read_raster(wet, grid)[0][0]
        if not np.isfinite(water).all():
            raise ValueError("water mask incomplete")
        days = (every["fire_date"] - fire.fire_date).dt.days.abs()
        others = every[(days <= cfg["window_days"]) & (every["effis_id"] != fire.effis_id)]
        others = list(others[others.intersects(fire.geometry.buffer(2 * cfg["margin_m"]))].geometry)
        dnbr, sev, row = sc.measure(fire, stack, water > 0.5, others, grid, cfg)
        write_raster(out / f"{fire.effis_id}.tif", grid, np.stack([dnbr, sev.astype("float32")]),
                     band_names=["dnbr", "severity"])
        return row, sc.polygon(sev, grid, fire.effis_id)

    rows, polys, failed = [], [], []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, fire): fire.effis_id for fire in f.itertuples()}
        for k in as_completed(futs):
            try:
                row, poly = k.result()
                rows.append(row)
                polys.append(poly)
            except Exception as e:  # reported below, never replaced by an empty scar
                failed.append(futs[k])
                log.error("scar %s failed: %s", futs[k], e)
    t = pd.DataFrame(rows).sort_values(["fire_date", "effis_id"])
    res = {sensor: gpd.GeoDataFrame(pd.concat(polys), crs=crs).merge(t, on="effis_id", how="right")}
    for k in cfg["sensors"]:
        if k != sensor and _data("scars", f"scars_{k}.gpkg").exists():
            res[k] = gpd.read_file(_data("scars", f"scars_{k}.gpkg"))
    iou = sc.sensor_iou(*res.values()) if len(res) == 2 else pd.Series(dtype=float)
    for k, g in res.items():
        if "near_ring" not in g:  # written before D-035: run that sensor again
            continue
        g["iou_sensors"] = g["effis_id"].map(iou).astype(float)
        g["flags"] = sc.flags(g, cfg)
        g.to_file(_data("scars", f"scars_{k}.gpkg"), driver="GPKG")
        tab = get_settings().outputs_dir / "tables" / f"scars_{k}.csv"
        g.drop(columns="geometry").to_csv(tab, index=False)
    warned = int((res[sensor]["flags"] != "").sum())
    log.info("%d scars, %d with a warning, %d failed %s", len(t), warned, len(failed), failed)


def _fuel_blocks() -> Path:
    """Embedding blocks of the ten governorates; the missing ones are downloaded (about 8 GB for a year)."""
    import urllib.request

    import numpy as np
    import pandas as pd

    from chehili.fuel import embeddings as em

    year, g = load_config("fuel")["year"], _grid()
    st, names = _static()
    r, c = np.nonzero(st[names.index("gov_id")] > 0)
    want = set()
    for dx in (0, g.cell - 1):
        for dy in (1, g.cell):
            i, j = em.block_of(g.x0 + c * g.cell + dx, g.y0 - r * g.cell - dy)
            want |= set(zip(i.tolist(), j.tolist(), strict=True))
    root = _data("fuel", f"embeddings_{year}")
    if any(not em.path_of(root, *b).exists() for b in want):
        root.mkdir(parents=True, exist_ok=True)
        index = root / "index.parquet"
        if not index.exists():
            urllib.request.urlretrieve(em.URL + "aef_index.parquet", index)
        em.download(root, pd.read_parquet(index, filters=[("year", "==", year)]), g.crs, sorted(want), workers=8)
    return root


def _fuel_worldcover():
    from chehili.fuel import cover as cv

    g = _grid()
    box = (g.x0, g.y0 - g.height * g.cell, g.x0 + g.width * g.cell, g.y0)
    return cv.tiles(_data("raw", "worldcover"), box, g.crs)


def _fuel_draw():
    """Training points (well inside stands and crop patches) and test places (random) with their old-map class."""
    import geopandas as gpd
    import numpy as np
    import pandas as pd

    from chehili.fuel import cover as cv
    from chehili.fuel import embeddings as em
    from chehili.fuel import labels as lb
    from chehili.fuel import model as fm

    cfg, g = load_config("fuel"), _grid()
    lab = cfg["labels"]
    govs = [n.lower().replace(" ", "_") for n in _region()["boundaries"]["points"]]
    stands = lb.read_stands(_data(lab["root"]), govs, lab["crs"], g.crs)
    crops = lb.read_crops(_data(lab["root"]), govs, lab["crs"], g.crs)
    log.info("old map (ha):\n%s", (pd.concat([stands.area, crops.area]).groupby(
        pd.concat([stands["veg"], crops["veg"]])).sum() / 1e4).round().to_string())
    burned = gpd.read_parquet(_interim("effis_burnt_areas.parquet")).to_crs(g.crs)[["geometry"]]
    st, names = _static()
    inside, high = st[names.index("gov_id")] > 0, st[names.index("elevation")]
    r, c = np.nonzero(inside)

    def places(n: int, seed: int) -> gpd.GeoDataFrame:
        """Random unburned places, at most one per 250 m cell."""
        rng = np.random.default_rng(seed)
        k = rng.choice(len(r), n, replace=False)
        x, y = g.x0 + (c[k] + rng.random(n)) * g.cell, g.y0 - (r[k] + rng.random(n)) * g.cell
        q = gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs=g.crs)
        return q[~q.index.isin(gpd.sjoin(q, burned, predicate="intersects").index)]

    a = lb.candidates(stands, burned.geometry, lab["inside_m"], lab["spacing_m"], lab["seed"])
    a = a.groupby("veg").head(3 * lab["per_class"])  # spare points for the filter in _fuel_points
    b = places(lab["crop_draws"], lab["seed"] + 1)
    b["veg"] = lb.even(b.geometry, crops, lab["inside_m"])
    b = b[b["veg"].notna() & (lb.label_at(b.geometry, stands, crops) == b["veg"])]
    t = places(cfg["test_points"], lab["seed"])
    t["veg"] = lb.label_at(t.geometry, stands, crops)
    p = pd.concat([a.assign(use="train"), b.assign(use="train"), t.assign(use="test")], ignore_index=True)
    p = p.drop(columns="governorate")
    p["x"], p["y"] = p.geometry.x, p.geometry.y
    row, col = ((g.y0 - p["y"]) // g.cell).astype(int), ((p["x"] - g.x0) // g.cell).astype(int)
    ok = row.between(0, g.height - 1) & col.between(0, g.width - 1)
    p, row, col = p[ok].reset_index(drop=True), row[ok], col[ok]
    p["elevation"] = high[row, col]
    p["worldcover"] = cv.at_points(_fuel_worldcover(), p["x"], p["y"], g.crs)
    e = em.at_points(_fuel_blocks(), p["x"].to_numpy(), p["y"].to_numpy())
    return p.join(pd.DataFrame(e, p.index, fm.EMBEDDING))


def _fuel_points():
    """(training points whose cover is still the same, random test places with a label). Private."""
    import geopandas as gpd
    import pandas as pd

    from chehili.fuel import labels as lb
    from chehili.fuel import model as fm

    cfg = load_config("fuel")
    lab = cfg["labels"]
    p = pd.DataFrame(gpd.read_parquet(_data("fuel", "points.parquet")).drop(columns="geometry"))
    p = p[p["veg"].notna() & p[[*fm.EMBEDDING, "elevation"]].notna().all(axis=1)
          & ~p["worldcover"].isin([0, *cfg["masked"]])]
    t = p[p["use"] == "train"]
    t = t[[w in lab["still"][lb.GROUP[v]] for v, w in zip(t["veg"], t["worldcover"], strict=True)]]
    return t.groupby("veg").head(lab["per_class"]).reset_index(drop=True), p[p["use"] == "test"].reset_index(drop=True)


@app.command("fuel-train")
def fuel_train() -> None:
    """Vegetation classifier, tested on random places in unseen 10 km squares (D-044). Needs the private labels.

    Writes data/fuel/points.parquet (private), outputs/tables/fuel_{scores,classes,confusion}.csv.
    """
    import pandas as pd
    from sklearn import metrics as mt

    from chehili.fuel import labels as lb
    from chehili.fuel import model as fm

    cfg = load_config("fuel")
    val, path = cfg["validation"], _data("fuel", "points.parquet")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _fuel_draw().to_parquet(path)
    train, test = _fuel_points()
    log.info("points:\n%s", pd.DataFrame({"train": train["veg"].value_counts(), "test": test["veg"].value_counts()}))
    pred = fm.cross_validate(train, test, val["folds"], val["block_m"], cfg["area_weight"], cfg["labels"]["seed"])
    tab, broad = get_settings().outputs_dir / "tables", test["veg"].map(lb.BROAD)
    scores, rows = [], []
    for k, v in pred.items():
        v5 = pd.Series(v).map(lb.BROAD)
        scores.append({"model": k, "places": len(test), "agreement": mt.accuracy_score(test["veg"], v),
                       "macro_f1": mt.f1_score(test["veg"], v, average="macro"),
                       "agreement_5_groups": mt.accuracy_score(broad, v5),
                       "macro_f1_5_groups": mt.f1_score(broad, v5, average="macro")})
        a = mt.precision_recall_fscore_support(test["veg"], v, labels=lb.CLASSES, zero_division=0)
        rows.append(pd.DataFrame({"model": k, "veg": lb.CLASSES, "precision": a[0], "recall": a[1], "f1": a[2],
                                  "places": a[3], "mapped": [(v == c).sum() for c in lb.CLASSES]}))
    pd.DataFrame(scores).to_csv(tab / "fuel_scores.csv", index=False)
    pd.concat(rows).to_csv(tab / "fuel_classes.csv", index=False)
    cm = pd.DataFrame(mt.confusion_matrix(test["veg"], pred["embedding_linear"], labels=lb.CLASSES), lb.CLASSES,
                      lb.CLASSES)
    cm.to_csv(tab / "fuel_confusion.csv", index_label="old map (rows), embedding_linear (columns)")
    log.info("scores:\n%s\n\n%s\n\n%s", pd.DataFrame(scores).round(3).to_string(index=False),
             rows[-1].round(2).to_string(index=False), cm.to_string())


@app.command("fuel-map")
def fuel_map() -> None:
    """Vegetation map at 20 m -> data/fuel/vegetation_YYYY_20m.tif (D-044). Needs `fuel-train`. Private.

    Bands: class (1-12 as in fuel/labels.py; 150 built-up, 180 water, 190/195 wetland) and certainty (%).
    """
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    from chehili.fuel import cover as cv
    from chehili.fuel import embeddings as em
    from chehili.fuel import labels as lb
    from chehili.fuel import model as fm
    from chehili.geo.grid import Grid

    cfg, g = load_config("fuel"), _grid()
    root, files, year = _fuel_blocks(), _fuel_worldcover(), cfg["year"]
    n = int(g.cell * 2 / em.CELL)  # 25 fine cells = 2 coarse cells
    fine = Grid(g.crs, float(em.CELL), g.x0, g.y0, g.width * n // 2, g.height * n // 2)
    st, names = _static()
    gov = st[names.index("gov_id")] > 0
    train, test = _fuel_points()
    cols, clf = fm.models(cfg["labels"]["seed"])["embedding_linear"]
    clf.fit(train[cols].to_numpy(), train["veg"])
    w, b = fm.linear_weights(clf)
    b = b + fm.area_shift(clf.classes_, test["veg"], cfg["area_weight"])
    codes = np.array([lb.CLASSES.index(c) + 1 for c in clf.classes_])
    path = _data("fuel", f"vegetation_{year}_20m.tif")
    part = path.with_suffix(".part.tif")
    prof = {"driver": "GTiff", "height": fine.height, "width": fine.width, "count": 2, "dtype": "uint8", "nodata": 0,
            "crs": fine.crs, "transform": fine.transform, "compress": "deflate", "tiled": True}
    out = np.zeros((2, fine.height, fine.width), "uint8")
    blocks = sorted(root.glob("e*_n*.tif"))
    for k, f in enumerate(blocks, 1):
        with rasterio.open(f) as s:
            r, c = round((fine.y0 - s.transform.f) / em.CELL), round((s.transform.c - fine.x0) / em.CELL)
            r0, c0, r1, c1 = max(r, 0), max(c, 0), min(r + em.BLOCK, fine.height), min(c + em.BLOCK, fine.width)
            if r1 <= r0 or c1 <= c0:
                continue
            here = gov[np.ix_(np.arange(r0, r1) * 2 // n, np.arange(c0, c1) * 2 // n)]
            if not here.any():
                continue
            a = s.read(window=Window(c0 - c, r0 - r, c1 - c0, r1 - r0))
        wc = cv.on_grid(files, fine.crs, fine.transform * fine.transform.translation(c0, r0), r1 - r0, c1 - c0)
        other, good = here & np.isin(wc, cfg["masked"]), here & (a[0] != em.NODATA)
        land = good & ~other
        best, sure = fm.classify(em.decode(a[:, land].T), w, b)
        out[0, r0:r1, c0:c1][land], out[1, r0:r1, c0:c1][land] = codes[best], np.round(sure)
        out[0, r0:r1, c0:c1][other] = 100 + wc[other]
        if k % 20 == 0 or k == len(blocks):
            log.info("%d / %d blocks", k, len(blocks))
    with rasterio.open(part, "w", **prof) as dst:
        dst.write(out)
        dst.descriptions = ("vegetation", "certainty_pct")
        dst.build_overviews([2, 4, 8, 16, 32], Resampling.mode)
    part.replace(path)
    log.info("wrote %s", path)


TRAIN_YEARS = range(2018, 2025)  # AlphaEarth years of the model of all years (D-059 step 2)


def _fuel_point_years():
    """Training points and test places of `fuel-train`, one row per year 2018-2024, with the Earth Engine embedding
    (D-059). Cached in data/fuel/points_years.parquet (private); missing years are read again. Rows without a value
    are dropped and counted."""
    import pandas as pd

    from chehili.data import gee
    from chehili.fuel import model as fm

    train, test = _fuel_points()
    both = pd.concat([train[["x", "y", "veg"]].assign(kind="train"), test[["x", "y", "veg"]].assign(kind="test")])
    both["point"] = both.index
    both = both.reset_index(drop=True)
    path = _data("fuel", "points_years.parquet")
    have = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["kind", "point", "year", "x", "y"])
    parts = [have]
    for year in TRAIN_YEARS:
        if (have["year"] == year).any():
            continue
        gee.init()
        e = gee.embeddings_at_points(both["x"].to_numpy(), both["y"].to_numpy(), year, _grid().crs)
        parts.append(pd.concat([both[["kind", "point", "x", "y"]].assign(year=year),
                                pd.DataFrame(e, columns=fm.EMBEDDING)], axis=1))
        pd.concat(parts, ignore_index=True).to_parquet(path)
        log.info("AlphaEarth %d: %d of %d points without a value", year, int(pd.isna(e).any(axis=1).sum()), len(e))
    d = pd.concat(parts, ignore_index=True)
    if not d[["kind", "point"]].drop_duplicates().merge(both[["kind", "point", "x", "y"]], how="left")[
            "x"].notna().all():
        raise ValueError(f"{path} belongs to other points: move it and run again")
    lost = d[fm.EMBEDDING].isna().any(axis=1)
    log.info("point-years without a value, dropped: %s", d[lost].groupby(["kind", "year"]).size().to_dict())
    d = d[~lost].merge(both[["kind", "point", "veg"]], on=["kind", "point"])
    return d[d["kind"] == "train"].reset_index(drop=True), d[d["kind"] == "test"].reset_index(drop=True)


@app.command("fuel-train-years")
def fuel_train_years() -> None:
    """One vegetation model for all years 2018-2024 against the 2024 model, on test places of every year (D-059 step 2).

    Needs `fuel-train` and Earth Engine (point sampling only). Writes outputs/tables/fuel_years_model.csv.
    """
    import pandas as pd
    from sklearn import metrics as mt

    from chehili.fuel import labels as lb
    from chehili.fuel import model as fm

    cfg = load_config("fuel")
    val = cfg["validation"]
    train, test = _fuel_point_years()
    log.info("point-years: train %s, test %s", train.groupby("year").size().to_dict(),
             test.groupby("year").size().to_dict())
    pred = fm.cross_validate_years(train, test, val["folds"], val["block_m"], cfg["area_weight"],
                                   cfg["labels"]["seed"], cfg["year"])
    truth = test[test["year"] == cfg["year"]].set_index("point").sort_index()["veg"]
    rows = []
    for (name, year), v in pred.items():
        ok = pd.notna(v)
        t = truth[ok]
        p = pd.Series(v[ok], index=t.index)
        rows.append({"model": name.replace("base", str(cfg["year"])), "year": year, "places": int(ok.sum()),
                     "agreement": mt.accuracy_score(t, p), "macro_f1": mt.f1_score(t, p, average="macro"),
                     "agreement_5_groups": mt.accuracy_score(t.map(lb.BROAD), p.map(lb.BROAD)),
                     "macro_f1_5_groups": mt.f1_score(t.map(lb.BROAD), p.map(lb.BROAD), average="macro")})
    out = pd.DataFrame(rows).sort_values(["model", "year"])
    out.to_csv(get_settings().outputs_dir / "tables" / "fuel_years_model.csv", index=False)
    log.info("\n%s", out.round(3).to_string(index=False))


@app.command("fuel-years")
def fuel_years() -> None:
    """Vegetation of the year before each tier A fire from 2018 (D-056, D-059), three ways, and 2024 for the checks.

    Variants: `model_2024` (the 2024 model), `model_years` (one model of 2018-2024, needs `fuel-train-years`),
    `model_years_guard` (2024 classes of that model except where GLC_FCS30D changed type or an EFFIS outline lies).
    Writes data/fuel/years/vegetation_<effis_id>_<year>_20m.tif (private; one band per variant and year, see the band
    descriptions; 200 = no vegetation in GLC_FCS30D of the year before) and outputs/tables/fuel_years.csv.
    """
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    import rasterio
    import shapely
    from rasterio.transform import from_origin

    from chehili.data import gee
    from chehili.fuel import compare as cp
    from chehili.fuel import embeddings as em
    from chehili.fuel import labels as lb
    from chehili.fuel import model as fm
    from chehili.spread import simulate as sim

    cfg, scfg, ds = load_config("fuel"), load_config("spread")["forefire"], load_config("datasets")["ee"]
    fires = gpd.read_parquet(_interim("progression_fires.parquet"))
    fires = fires[(fires["tier"] == "A") & (fires["first_seen_utc"].dt.year >= 2018)].sort_values("first_seen_utc")
    dets = pd.read_parquet(_interim("progression_detections.parquet"))
    every = gpd.read_parquet(_interim("effis_burnt_areas.parquet")).to_crs(fires.crs)
    train, test = _fuel_points()
    train_y, _ = _fuel_point_years()
    models = {}
    for name, tr in {"model_2024": train, "model_years": train_y}.items():
        cols, clf = fm.models(cfg["labels"]["seed"])["embedding_linear"]
        clf.fit(tr[cols].to_numpy(), tr["veg"])
        w, b = fm.linear_weights(clf)
        b = b + fm.area_shift(clf.classes_, test["veg"], cfg["area_weight"])
        models[name] = (w, b, np.array([lb.CLASSES.index(c) + 1 for c in clf.classes_]))
    broad_names = sorted(set(lb.BROAD.values()))
    broad = np.zeros(256, int)  # class code -> broad group number (0: none)
    for k, c in enumerate(lb.CLASSES, 1):
        broad[k] = broad_names.index(lb.BROAD[c]) + 1
    index = pd.read_parquet(_data("fuel", "embeddings_2024", "index.parquet"))
    out_dir = _data("fuel", "years")
    out_dir.mkdir(parents=True, exist_ok=True)
    gee.init()
    cell, m = em.CELL, scfg["margin_m"]

    def classes(year, west, north, nx, ny) -> dict[str, np.ndarray]:
        """Class of each pixel in `year` by each model (0 where no embedding)."""
        root = _data("fuel", f"embeddings_{year}")
        i0, j0 = em.block_of(west, north - ny * cell)
        i1, j1 = em.block_of(west + (nx - 1) * cell, north - cell)
        blocks = [(i, j) for i in range(int(i0), int(i1) + 1) for j in range(int(j0), int(j1) + 1)]
        em.download(root, index[index["year"] == year], fires.crs, blocks, workers=6)
        a = em.window(root, west, north, nx, ny)
        good = a[0] != em.NODATA
        x, out = em.decode(a[:, good].T), {}
        for name, (w, b, codes) in models.items():
            cls = np.zeros((ny, nx), "uint8")
            cls[good] = codes[fm.classify(x, w, b)[0]]
            out[name] = cls
        return out

    rows = []
    for _, fire in fires.iterrows():
        fid, year = str(fire["effis_id"]), fire["first_seen_utc"].year
        seen = sim.seen_by_pass(dets[dets["effis_id"].astype(str) == fid], fire.geometry)
        x0, y0, x1, y1 = shapely.union_all([fire.geometry, *seen]).bounds
        west = em.ORIGIN + np.floor((x0 - m - em.ORIGIN) / cell) * cell
        north = np.ceil((y1 + m) / cell) * cell
        nx, ny = int(np.ceil((x1 + m - west) / cell)), int(np.ceil((north - (y0 - m)) / cell))
        before, now = classes(year - 1, west, north, nx, ny), classes(2024, west, north, nx, ny)
        lc_year = min(year - 1, 2022)
        lc = sim.landcover(west, north - ny * cell, nx, ny, cell, ds[scfg["landcover"]], lc_year)[::-1]  # north-up
        lc22 = lc if lc_year == 2022 else sim.landcover(west, north - ny * cell, nx, ny, cell,
                                                        ds[scfg["landcover"]], 2022)[::-1]
        yy, xx = np.mgrid[0:ny, 0:nx]
        cx, cy = west + (xx + 0.5) * cell, north - (yy + 0.5) * cell
        near = every[every.intersects(shapely.box(west, north - ny * cell, west + nx * cell, north))]

        def inside_any(d, cx=cx, cy=cy):
            return shapely.contains_xy(shapely.union_all(d.geometry.to_numpy()), cx, cy) if len(d) else (
                np.zeros_like(cx, bool))

        burned_any, own = inside_any(near), shapely.contains_xy(fire.geometry, cx, cy)
        guarded = cp.guard(lc, lc22, inside_any(near[near["year"] >= year - 1]))
        before["model_years_guard"] = np.where(guarded, before["model_years"], now["model_years"]).astype("uint8")
        now["model_years_guard"] = now["model_years"]
        bare = (lc == 0) | np.isin(lc, scfg["unburnable_classes"])
        for v in before:
            before[v][bare], now[v][bare] = 200, 200
        bands = {f"{v}_{year - 1}": before[v] for v in before} | {f"{v}_2024": now[v] for v in ("model_2024",
                                                                                                "model_years")}
        bands["guarded"] = guarded.astype("uint8")
        with rasterio.open(out_dir / f"vegetation_{fid}_{year - 1}_20m.tif", "w", driver="GTiff", width=nx,
                           height=ny, count=len(bands), dtype="uint8", nodata=0, crs=fires.crs,
                           transform=from_origin(west, north, cell, cell), compress="deflate") as d:
            d.write(np.stack(list(bands.values())))
            d.descriptions = tuple(bands)
        for v in before:
            b4, n4 = before[v], now[v]
            veg = (b4 >= 1) & (b4 <= 12) & (n4 >= 1) & (n4 <= 12)
            same = broad[b4] == broad[n4]
            stable = veg & ~burned_any
            row = {"variant": v, "effis_id": fid, "role": fire["role"], "fire_year": year, "map_year": year - 1,
                   "landcover_year": lc_year, "domain_px": nx * ny, "no_embedding_share": float((b4 == 0).mean()),
                   "guarded_share": float(guarded[veg].mean()) if v == "model_years_guard" else np.nan,
                   "stable_px": int(stable.sum()), "stable_same_group": float(same[stable].mean())}
            if fire["role"] == "calibration" and year <= 2023:  # 2024 map after the fire; test fires are not looked at
                inside = veg & own
                row |= {"inside_px": int(inside.sum()), "inside_changed_group": float((~same[inside]).mean()),
                        "outside_changed_group": float((~same[stable]).mean())}
                for k, g in enumerate(broad_names, 1):
                    row[f"before_{g}_share"] = float((broad[b4[own]] == k).mean())
            rows.append(row)
        log.info("fire %s (%d): map %d, %d x %d px, same group on stable land %s", fid, year, year - 1, nx, ny,
                 {r["variant"]: round(r["stable_same_group"], 2) for r in rows[-len(before):]})
    rep = get_settings().outputs_dir / "tables"
    rep.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame(rows).round(4)
    rows.to_csv(rep / "fuel_years.csv", index=False)
    v = cp.verdict(rows, **cfg["years_check"])
    by_year = rows[rows["inside_px"].notna()].groupby(["variant", "map_year"])["stable_same_group"].median().unstack()
    v = v.merge(by_year.add_prefix("median_stable_").reset_index(), on="variant")
    v.to_csv(rep / "fuel_years_verdict.csv", index=False)
    log.info("wrote %s and fuel_years_verdict.csv:\n%s", rep / "fuel_years.csv", v.round(3).to_string(index=False))


def _fuel_layer():
    import rasterio

    with rasterio.open(_data("fuel", f"vegetation_{load_config('fuel')['year']}_20m.tif")) as s:
        return s.read(1), s.transform


@app.command("fuel-check")
def fuel_check(
    again: int = typer.Option(1, help="2, 3...: same points in a new order, for another round"),
) -> None:
    """One-file page to check the vegetation map without seeing it -> release/map-check-<round>/. Needs `fuel-map`.

    The class of each point stays in data/fuel/check/points.csv; the page only gets the positions.
    """
    import numpy as np
    import pandas as pd
    from rasterio.warp import transform

    from chehili.fuel import check as ck
    from chehili.fuel import page

    cfg, dst = load_config("fuel")["check"], _data("fuel", "check")
    veg, t = _fuel_layer()
    if again > 1:
        d = pd.read_csv(dst / "points.csv")
        if (veg[d["row"], d["col"]] != d["veg"]).any():
            raise ValueError("the points belong to another map")
    else:
        if list(dst.glob("answers*.csv")):
            raise FileExistsError(f"{dst} has answers: move them before drawing new points")
        dst.mkdir(parents=True, exist_ok=True)
        d = ck.draw(veg, cfg["per_class"], cfg["seed"])
        area = np.bincount(veg.ravel(), minlength=256) * abs(t.a * t.e) / 1e4
        d["mapped_ha"] = area[d["veg"]]
        d.to_csv(dst / "points.csv", index=False)
    pts = []
    for q in d.itertuples():
        x, y = t.c + q.col * t.a, t.f + q.row * t.e
        lon, lat = transform(_grid().crs, "EPSG:4326", [x, x + t.a, x + t.a, x], [y, y, y + t.e, y + t.e])
        pts.append([q.id, [[round(b, 6), round(a, 6)] for a, b in zip(lon, lat, strict=True)]])
    key = f"{int(d[['row', 'col']].to_numpy().sum())}"  # new points never mix with old answers
    if again > 1:
        key, pts = f"{key}-{again}", page.reorder(pts, d["veg"].nunique(), again)
    out = get_settings().release_dir / f"map-check-{again}" / "chehili-map-check.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.build(get_settings().outputs_dir.parent / "assets", key, pts), encoding="utf-8")
    log.info("%d points; open %s in a browser", len(d), out)


@app.command("fuel-label")
def fuel_label(rebuild: bool = typer.Option(False, help="build the page again from the points already drawn")) -> None:
    """Page to label new training points on pictures (D-061) -> release/map-label/. Needs `fuel-map`, blind points.

    Same page and answers as the second blind round; the points stay at least `label.away_m` from every blind point.
    Their map class stays in data/fuel/label/points.csv (private); answers go back to data/fuel/label/.
    """
    import numpy as np
    import pandas as pd
    from rasterio.warp import transform

    from chehili.fuel import check as ck
    from chehili.fuel import page

    cfg = load_config("fuel")["label"]
    dst = _data("fuel", "label")
    veg, t = _fuel_layer()
    if rebuild:
        d = pd.read_csv(dst / "points.csv")
    else:
        if list(dst.glob("answers*.csv")):
            raise FileExistsError(f"{dst} has answers: move them before drawing new points")
        blind = pd.read_csv(_data("fuel", "check", "points.csv"))
        want = {c: cfg["per_class"].get(c, cfg["per_class"]["other"]) for c in sorted(ck.GROUP)}
        d = ck.draw(veg, want, cfg["seed"], blind[["row", "col"]].to_numpy(), cfg["away_m"] / abs(t.a))
        dst.mkdir(parents=True, exist_ok=True)
        d.to_csv(dst / "points.csv", index=False)
    pts = []
    for q in d.itertuples():
        x, y = t.c + q.col * t.a, t.f + q.row * t.e
        lon, lat = transform(_grid().crs, "EPSG:4326", [x, x + t.a, x + t.a, x], [y, y, y + t.e, y + t.e])
        pts.append([q.id, [[round(b, 6), round(a, 6)] for a, b in zip(lon, lat, strict=True)]])
    key = f"label-{int(d[['row', 'col']].to_numpy().sum())}"
    out = get_settings().release_dir / "map-label" / "chehili-map-label.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.build(get_settings().outputs_dir.parent / "assets", key, pts), encoding="utf-8")
    log.info("%d points (%s); open %s in a browser", len(d), d["veg"].value_counts().sort_index().to_dict(), out)
    np.testing.assert_array_equal(veg[d["row"], d["col"]], d["veg"])


@app.command("fuel-score")
def fuel_score() -> None:
    """Accuracy of the vegetation map for each data/fuel/check/answers*.csv -> outputs/tables/fuel_check.csv.

    With several files: how often two people (or two rounds) agree -> outputs/tables/fuel_check_people.csv, and the
    answers of each pair side by side (counts, "can't tell" included) -> outputs/tables/fuel_check_pairs.csv.
    """
    from itertools import combinations

    import pandas as pd

    from chehili.fuel import check as ck

    root, tables = _data("fuel", "check"), get_settings().outputs_dir / "tables"
    files = sorted(root.glob("answers*.csv"), key=lambda f: f.stem)
    if not files:
        raise FileNotFoundError(f"no answers*.csv in {root}")
    pts, seen, raw, rows = pd.read_csv(root / "points.csv"), {}, {}, []
    for f in files:
        d = pts.merge(pd.read_csv(f), on="id", validate="1:1")
        raw[f.stem] = d.set_index("id")["answer"]
        if not d["answer"].isin([*ck.ANSWER, "unknown"]).all():
            raise ValueError(f"unexpected answer in {f.name}")
        log.info("%s: %d answers, %d 'can't tell'", f.name, len(d), (d["answer"] == "unknown").sum())
        d = d[d["answer"] != "unknown"]
        seen[f.stem] = d.set_index("id")["answer"].map(ck.ANSWER)
        total, groups = ck.score(d["veg"], d["answer"].map(ck.ANSWER), pts.groupby("veg")["mapped_ha"].first())
        rows.append(groups.assign(answers=f.stem, **total))
        log.info("%s\n%s", total, groups.round(2).to_string(index=False))
    pd.concat(rows).to_csv(tables / "fuel_check.csv", index=False)
    if len(files) > 1:
        people = pd.DataFrame([{"a": a, "b": b, **ck.agreement(seen[a], seen[b])} for a, b in combinations(seen, 2)])
        people.to_csv(tables / "fuel_check_people.csv", index=False)
        pairs = [pd.DataFrame({"answer_a": raw[a], "answer_b": raw[b]}).dropna().value_counts().rename("points")
                 .reset_index().assign(a=a, b=b) for a, b in combinations(raw, 2)]
        pd.concat(pairs)[["a", "b", "answer_a", "answer_b", "points"]].to_csv(tables / "fuel_check_pairs.csv",
                                                                               index=False)
        log.info("\n%s", people.round(2).to_string(index=False))


@app.command("fuel-compare")
def fuel_compare(year: int = typer.Option(2022, help="GLC_FCS30D year (2000-2022)")) -> None:
    """GLC_FCS30D against our vegetation map on the same points (D-059 step 1). Needs `fuel-train`, Earth Engine.

    Blind points (answers*.csv) and the random test places of `fuel-train`. Writes outputs/tables/
    fuel_compare_check.csv, fuel_compare_places.csv, fuel_compare_groups.csv;
    the GLC_FCS30D values in data/fuel/compare/ (private).
    """
    import pandas as pd
    import rasterio
    from rasterio.warp import transform

    from chehili.data import gee
    from chehili.fuel import check as ck
    from chehili.fuel import compare as cp
    from chehili.fuel import labels as lb
    from chehili.fuel import model as fm

    cfg, g, tables = load_config("fuel"), _grid(), get_settings().outputs_dir / "tables"
    root = _data("fuel", "check")
    files = sorted(root.glob("answers*.csv"), key=lambda f: f.stem)
    if not files:
        raise FileNotFoundError(f"no answers*.csv in {root}")
    pts = pd.read_csv(root / "points.csv")
    with rasterio.open(_data("fuel", f"vegetation_{cfg['year']}_20m.tif")) as s:
        t = s.transform
    pts["x"], pts["y"] = t.c + (pts["col"] + 0.5) * t.a, t.f + (pts["row"] + 0.5) * t.e
    train, test = _fuel_points()

    cache = _data("fuel", "compare", f"glc_{year}.parquet")
    where = pd.concat([pts[["x", "y"]].assign(set="check", key=pts["id"]),
                       test[["x", "y"]].assign(set="test", key=test.index)], ignore_index=True)
    old = pd.read_parquet(cache) if cache.exists() else None
    if old is None or not old[["set", "key", "x", "y"]].equals(where[["set", "key", "x", "y"]]):
        gee.init()
        lon, lat = transform(g.crs, "EPSG:4326", where["x"].tolist(), where["y"].tolist())
        where["glc"] = gee.landcover_at_points(lon, lat, year)
        cache.parent.mkdir(parents=True, exist_ok=True)
        where.to_parquet(cache)
    else:
        where = old
    glc = where.set_index(["set", "key"])["glc"]

    # blind points: both maps with the stratified estimator of our map's classes
    area, rows = pts.groupby("veg")["mapped_ha"].first(), []
    for f in files:
        d = pts.merge(pd.read_csv(f), on="id", validate="1:1")
        d = d[d["answer"] != "unknown"]
        truth = d["answer"].map(ck.ANSWER)
        maps = {f"vegetation_{cfg['year']}": d["veg"].map(ck.GROUP),
                f"glc_fcs30d_{year}": cp.groups(glc.loc["check"].loc[d["id"]].to_numpy(), cp.CHECK).set_axis(d.index)}
        for name, mapped in maps.items():
            total, groups = ck.score_map(d["veg"], mapped, truth, area)
            rows.append(groups.assign(map=name, answers=f.stem, **total))
            log.info("%s, %s: accuracy %.3f +- %.3f", f.stem, name, total["accuracy"], total["margin_95"])
    out = pd.concat(rows)
    out[["map", "answers", *[c for c in out if c not in ("map", "answers")]]].to_csv(
        tables / "fuel_compare_check.csv", index=False)

    # random test places: our map from models that never saw the place's 10 km square
    val = cfg["validation"]
    ours = pd.Series(fm.cross_validate(train, test, val["folds"], val["block_m"], cfg["area_weight"],
                                       cfg["labels"]["seed"])["embedding_linear"], index=test.index)
    code = {c: k for k, c in enumerate(lb.CLASSES, 1)}
    theirs = glc.loc["test"].loc[test.index].to_numpy()
    groupings = {
        "check_groups": (test["veg"].map(code).map(ck.GROUP), ours.map(code).map(ck.GROUP), cp.CHECK),
        "broad_groups": (test["veg"].map(lb.BROAD), ours.map(lb.BROAD), cp.BROAD),
    }
    summary, per = [], []
    for grouping, (truth, mine, table) in groupings.items():
        for name, mapped in {f"vegetation_{cfg['year']}": mine,
                             f"glc_fcs30d_{year}": cp.groups(theirs, table).set_axis(test.index)}.items():
            summary.append({"map": name, "grouping": grouping, **cp.agreement(truth, mapped)})
            per.append(cp.per_group(truth, mapped).assign(map=name, grouping=grouping))
    summary = pd.DataFrame(summary)
    summary.to_csv(tables / "fuel_compare_places.csv", index=False)
    per = pd.concat(per)
    per[["map", "grouping", *[c for c in per if c not in ("map", "grouping")]]].to_csv(
        tables / "fuel_compare_groups.csv", index=False)
    log.info("test places:\n%s", summary.round(3).to_string(index=False))


@app.command("fuel-variants")
def fuel_variants() -> None:
    """Fuel classes, canopy height and non-linear models against the present map (D-061). Needs `fuel-train`, Earth
    Engine (points only). Writes outputs/tables/fuel_variants.csv (test places) and fuel_variants_check.csv (blind
    points); canopy values in data/fuel/canopy_points.parquet (private).
    """
    import numpy as np
    import pandas as pd
    import rasterio
    from sklearn import metrics as mt

    from chehili.data import gee
    from chehili.fuel import check as ck
    from chehili.fuel import embeddings as em
    from chehili.fuel import labels as lb
    from chehili.fuel import model as fm

    cfg, g, tables = load_config("fuel"), _grid(), get_settings().outputs_dir / "tables"
    val, seed, weight = cfg["validation"], cfg["labels"]["seed"], cfg["area_weight"]
    root = _data("fuel", "check")
    pts = pd.read_csv(root / "points.csv")
    with rasterio.open(_data("fuel", f"vegetation_{cfg['year']}_20m.tif")) as s:
        t = s.transform
    pts["x"], pts["y"] = t.c + (pts["col"] + 0.5) * t.a, t.f + (pts["row"] + 0.5) * t.e
    pts = pts.join(pd.DataFrame(em.at_points(_fuel_blocks(), pts["x"].to_numpy(), pts["y"].to_numpy()), pts.index,
                                fm.EMBEDDING))
    train, test = _fuel_points()

    cache = _data("fuel", "canopy_points.parquet")
    where = pd.concat([train[["x", "y"]].assign(kind="train"), test[["x", "y"]].assign(kind="test"),
                       pts[["x", "y"]].assign(kind="check")], ignore_index=True)
    old = pd.read_parquet(cache) if cache.exists() else None
    if old is None or not old[["kind", "x", "y"]].equals(where[["kind", "x", "y"]]):
        gee.init()
        where = where.join(gee.canopy_at_points(where["x"].to_numpy(), where["y"].to_numpy(), g.crs))
        where.to_parquet(cache)
    else:
        where = old
    c = {k: d[fm.CANOPY].reset_index(drop=True) for k, d in where.groupby("kind", sort=False)}
    train, test, pts = (d.join(c[k]) for d, k in ((train, "train"), (test, "test"), (pts, "check")))
    full = {k: d[[*fm.EMBEDDING, *fm.CANOPY]].notna().all(axis=1) for k, d in (("train", train), ("test", test),
                                                                                ("check", pts))}
    log.info("points without canopy, left out of every variant: %s", {k: int((~v).sum()) for k, v in full.items()})
    train, test, pts = (train[full["train"]].reset_index(drop=True), test[full["test"]].reset_index(drop=True),
                        pts[full["check"]].reset_index(drop=True))
    train["fuel"], test["fuel"] = train["veg"].map(lb.FUEL), test["veg"].map(lb.FUEL)

    # test places: the present model regrouped, then each variant trained on fuel classes
    pred = {"reference_12_classes": pd.Series(fm.cross_validate(train, test, val["folds"], val["block_m"], weight,
                                                                 seed)["embedding_linear"]).map(lb.FUEL).to_numpy()}
    specs = fm.variants(seed)
    pred |= fm.cross_validate_variants(train, test, specs, "fuel", val["folds"], val["block_m"], weight, seed)
    rows = []
    for name, v in pred.items():
        f1 = mt.f1_score(test["fuel"], v, labels=lb.FUEL_CLASSES, average=None, zero_division=0)
        rows.append({"model": name, "places": len(test), "agreement": mt.accuracy_score(test["fuel"], v),
                     "macro_f1": float(f1.mean()), **{f"f1_{k}": x for k, x in zip(lb.FUEL_CLASSES, f1, strict=True)}})
    out = pd.DataFrame(rows)
    out["chosen"] = out["model"] == fm.choose(out.set_index("model").loc[fm.SIMPLE_FIRST, "macro_f1"])
    out.to_csv(tables / "fuel_variants.csv", index=False)
    log.info("test places:\n%s", out.round(3).to_string(index=False))

    # blind points: each variant fitted on every training point; the reference is the map itself
    answers = sorted(root.glob("answers*.csv"), key=lambda f: f.stem)
    area, shift_from = pts.groupby("veg")["mapped_ha"].first(), test["fuel"]
    mapped = {"reference_12_classes": pts["veg"].map(dict(enumerate(lb.CLASSES, 1))).map(lb.FUEL)}
    for name, (cols, proto) in specs.items():
        clf = fm.fit_balanced(proto, train[cols].to_numpy(), train["fuel"])
        z = np.log(clf.predict_proba(pts[cols].to_numpy()) + 1e-6)
        mapped[name] = pd.Series(clf.classes_[(z + fm.area_shift(clf.classes_, shift_from, weight)).argmax(axis=1)])
    rows = []
    for f in answers:
        d = pts.merge(pd.read_csv(f), on="id", validate="1:1")
        keep = (d["answer"] != "unknown").to_numpy()
        d, truth = d[keep], d.loc[keep, "answer"].map(ck.ANSWER)
        for name, m in mapped.items():
            total, groups = ck.score_map(d["veg"], m[keep].map(ck.FUEL_GROUP).set_axis(d.index), truth, area)
            rows.append(groups.assign(model=name, answers=f.stem, **total))
    chk = pd.concat(rows)
    chk = chk[["model", "answers", *[k for k in chk if k not in ("model", "answers")]]]
    chk.to_csv(tables / "fuel_variants_check.csv", index=False)
    log.info("blind points:\n%s", chk.groupby("model", sort=False)[["accuracy", "margin_95"]].first().round(3))


@app.command("fuel-models")
def fuel_models() -> None:
    """Fuel models of the fuel classes (B4, D-062): FirEUrisk crosswalk to Scott & Burgan. Needs `fuel-map`,
    `fuel-train` and Earth Engine (points only). Writes outputs/tables/fuel_models.csv, fuel_model_shares.csv and
    outputs/metrics/fuel_regime.json; inputs at the test places in data/fuel/fuel_model_points.parquet (private).
    """
    import json

    import numpy as np
    import pandas as pd
    import rasterio

    from chehili.data import gee
    from chehili.fuel import labels as lb
    from chehili.spread import fuels as fu

    cfg = load_config("spread")
    fm_cfg, ff = cfg["fuel_models"], cfg["forefire"]
    _, test = _fuel_points()
    cache = _data("fuel", "fuel_model_points.parquet")
    cgls_year = fm_cfg["cgls_years"][1]  # the 2024 map: the latest CGLS year (2019)
    if cache.exists() and len(pd.read_parquet(cache)) == len(test):
        inp = pd.read_parquet(cache)
    else:
        gee.init()
        inp = gee.fuel_model_inputs(test["x"].to_numpy(), test["y"].to_numpy(), _grid().crs, cgls_year,
                                    fm_cfg["regime"], fm_cfg["shrub_depth"]["map_years"])
        inp.to_parquet(cache)
    with rasterio.open(_data("fuel", f"vegetation_{load_config('fuel')['year']}_20m.tif")) as s:
        code = np.array([v[0] for v in s.sample(zip(test["x"], test["y"], strict=True), indexes=1)])
    d = inp.assign(map_class=code)
    d["fuel"] = pd.Series(code).map(dict(enumerate(lb.CLASSES, 1))).map(lb.FUEL)
    lost = d[["map_mm", "cgls", *[c for c in d if c.startswith(("p_", "t_"))]]].isna().any(axis=1)
    log.info("places without an input value, left out: %d of %d", int(lost.sum()), len(d))
    d = d[~lost].reset_index(drop=True)
    months = fm_cfg["regime"]["months"]
    p_mm, t_c = d[[f"p_{m}" for m in months]].to_numpy(), d[[f"t_{m}" for m in months]].to_numpy()
    dry = fu.dry_summer(p_mm, t_c)
    d["regime"] = np.where(dry, "A", "H")
    d["closed"] = d["cgls"].isin(fm_cfg["closed_forest_classes"])
    d["shrub_depth_m"] = fu.shrub_depth_m(d["map_mm"])
    d["shrub_height"] = fu.shrub_height(d["shrub_depth_m"], fm_cfg["shrub_depth"]["edges_m"])
    cw = fm_cfg["crosswalk"]
    d["model"] = fu.model_of(d["fuel"], d["closed"], d["shrub_height"], d["regime"], cw)
    d["model_other_regime"] = fu.model_of(d["fuel"], d["closed"], d["shrub_height"],
                                          d["regime"].map({"A": "H", "H": "A"}), cw)

    metrics = get_settings().outputs_dir / "metrics"
    regime = {"places": len(d), "share_A": float(dry.mean()), "months": months, "years": fm_cfg["regime"]["years"],
              "rule": "A if a month has P (mm) < 2 T (degC); Aragoneses et al. 2023, Section 3.2",
              "driest_month_margin_mm_median": float(np.median((p_mm - 2 * t_c).min(axis=1))),
              "map_mm_quantiles": {q: float(d["map_mm"].quantile(q)) for q in (0.05, 0.5, 0.95)}}
    (metrics / "fuel_regime.json").write_text(json.dumps(regime, indent=2), encoding="utf-8")
    shares = (d.groupby(["fuel", "model"], dropna=False).size().rename("places").reset_index()
              .assign(share=lambda t: t["places"] / len(d)))
    tables = get_settings().outputs_dir / "tables"
    shares.to_csv(tables / "fuel_model_shares.csv", index=False)

    t = fm_cfg["table"]
    live = tuple(ff["live_moisture"][t["live"]])
    used = {m for e in cw.values() for m in ([e["A"], e["H"]] if "A" in e else
                                             [v for sub in e.values() for v in sub.values()])}
    used = sorted(used | set(fm_cfg["sensitivity"]))
    winds = {m: t["wind_10m_kmh"] * fu.wind_factor(m, ff["wind"]) for m in used}  # mid-flame (D-069)
    rows = [{"model": m, "main_regime_A": m in set(d.loc[d["regime"] == "A", "model"]),
             "share_of_places": float((d["model"] == m).mean()), **fu.behaviour(m, winds[m], t["m1h"], live),
             "wind_midflame_kmh": winds[m]} for m in used]
    pd.DataFrame(rows).assign(wind_10m_kmh=t["wind_10m_kmh"], m1h=t["m1h"], live=t["live"]).to_csv(
        tables / "fuel_models.csv", index=False)
    log.info("regime A at %.3f of %d places\n%s\n%s", regime["share_A"], len(d),
             shares.round(3).to_string(index=False), pd.DataFrame(rows).round(2).to_string(index=False))


@app.command()
def release() -> None:
    """Public data set -> release/chehili-data-<version>/ (D-038). Nothing is uploaded."""
    import shutil
    import tempfile

    import geopandas as gpd
    import numpy as np
    import pandas as pd

    from chehili.danger import weather as wx
    from chehili.data import release as rl
    from chehili.data.gee import MONTHLY_BANDS
    from chehili.geo.grid import read_raster, write_raster

    cfg, grid, tables = load_config("release"), _grid(), get_settings().outputs_dir / "tables"
    out = get_settings().release_dir / f"chehili-data-{cfg['version']}"
    # empty the folder rather than remove it: on Windows a folder open in an explorer or a browser cannot be removed
    out.mkdir(parents=True, exist_ok=True)
    for p in out.iterdir():
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    private, season = cfg["private"], load_config("datasets")["labels"]["season_months"]
    st, names = _static()
    mask, _, hot = _fire_and_hotspots()
    gov = dict(enumerate(_region()["boundaries"]["points"], 1))

    heat = rl.steady_heat(hot, **cfg["steady_heat"])
    ev = rl.fire_events(pd.read_parquet(_interim("events.parquet")), st[names.index("gov_id")], gov, mask, grid, season,
                        heat)
    ev.to_parquet(out / "fire_events.parquet")
    ev.drop(columns="geometry").to_csv(out / "fire_events.csv", index=False)
    rl.detections(hot, ev["event"]).to_parquet(out / "detections.parquet", index=False)

    fires = gpd.read_parquet(_interim("progression_fires.parquet"))
    fires.to_file(out / "progression_fires.gpkg", driver="GPKG")
    pd.read_parquet(_interim("progression_steps.parquet")).to_csv(out / "progression_steps.csv", index=False)
    rl.progression_detections(pd.read_parquet(_interim("progression_detections.parquet"))).to_parquet(
        out / "progression_detections.parquet", index=False)
    scars = {}
    for k in load_config("scars")["sensors"]:
        scars[k] = gpd.read_file(_data("scars", f"scars_{k}.gpkg"))
        scars[k].to_file(out / f"burn_scars_{k}.gpkg", driver="GPKG")
        rl.pack(out / f"burn_severity_{k}.zip",
                {f"{i}.tif": _data("scars", k, f"{i}.tif") for i in scars[k]["effis_id"]}, private)

    data = wx.load(_data("weather"))
    with tempfile.TemporaryDirectory() as t:
        tmp, files = Path(t), {}
        for y in sorted(set(data["days"].year)):
            files[f"fire_weather_{y}.parquet"] = tmp / f"{y}.parquet"
            rl.weather_year(data, y).to_parquet(tmp / f"{y}.parquet", index=False)
        rl.pack(out / "fire_weather_daily.zip", files, private)
        dist, dn = read_raster(_data("cube", "distances_250m.tif"), grid)
        keep = [n for n in names if n in rl.STATIC]  # lc_major comes from 2021: left out
        layers = [mask.astype("float32"), *(st[names.index(n)] for n in keep)]
        layers += [dist[dn.index(n)] for n in ("dist_crop_m", "dist_built_m")]
        write_raster(out / "static_250m.tif", grid, np.stack(layers).astype("float32"),
                     ["forest_mask", *keep, "dist_crop_m", "dist_built_m"])
        write_raster(tmp / "road.tif", grid, dist[dn.index("dist_road_m")], ["dist_road_m"])
        (tmp / "licence.txt").write_text(rl.ODBL, encoding="utf-8")
        rl.pack(out / "openstreetmap_odbl.zip",
                {"dist_road_250m.tif": tmp / "road.tif", "LICENCE.txt": tmp / "licence.txt"}, private)
    cubes = {p.name: p for p in _data("cube").glob("cube_[0-9]*.tif")}
    rl.pack(out / "monthly_predictors_250m.zip", cubes, private)
    pd.read_parquet(_interim("samples.parquet")).drop(columns=["dist_road_m", "lc_major"]).to_parquet(
        out / "monthly_samples.parquet", index=False)
    rl.pack(out / "reference_scores.zip", {f"{n}.csv": tables / f"{n}.csv" for n in
            ("daily", "daily_years", "forward", "forward_years")}, private, compress=True)

    rl.dictionary({"fire_events": rl.EVENTS, "detections": rl.DETECTIONS, "progression_fires": rl.PROGRESSION_FIRES,
                   "progression_steps": rl.PROGRESSION_STEPS, "progression_detections": rl.PROGRESSION_DETECTIONS,
                   "burn_scars": rl.SCARS, "fire_weather_daily": rl.WEATHER,
                   "static_250m": rl.STATIC, "monthly_predictors_250m": rl.MONTHLY, "monthly_samples": rl.SAMPLES}
                  ).to_csv(out / "DICTIONARY.csv", index=False)
    missing = [set(fires.columns) - set(rl.PROGRESSION_FIRES) - {"geometry"},
               set(scars["s2"].columns) - set(rl.SCARS) - {"geometry"}, set(MONTHLY_BANDS) - set(rl.MONTHLY)]
    if any(missing):
        raise ValueError(f"columns without a description: {missing}")
    (out / "README.md").write_text(rl.card(cfg, ev, fires, scars, data["days"], sorted(cubes)), encoding="utf-8")
    (out / "LICENSE.txt").write_text(rl.LICENCE.format(doi=cfg["doi"]), encoding="utf-8")
    (out / "SHA256SUMS.txt").write_text(rl.checksums(out), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    log.info("%d files, %.0f MB in %s", len(list(out.iterdir())), size, out)


@app.command()
def review(data: bool = True) -> None:
    """Page to look at the packed data set before publishing -> release/review-<version>/index.html.

    Reads only the release folder. `--no-data` copies the page again without rebuilding the pictures.
    """
    import shutil

    from chehili.viz import review as rv

    version = load_config("release")["version"]
    root, assets = get_settings().release_dir, get_settings().outputs_dir.parent / "assets"
    out = root / f"review-{version}"
    out.mkdir(parents=True, exist_ok=True)
    if data:
        for c in rv.build(root / f"chehili-data-{version}", out):
            log.info("%-6s %s: %s %s", "ok" if c["ok"] else "LOOK", c["part"], c["text"], c["detail"])
    copies = {"ui/review.html": "index.html", "ui/review.js": "review.js", "brand/favicon.svg": "ui/favicon.svg",
              "vendor/leaflet/leaflet.js": "ui/leaflet.js", "vendor/leaflet/leaflet.css": "ui/leaflet.css"}
    same = ("ui/tokens.css", "ui/chehili.css", "ui/icons.js", "fonts/handjet.woff2", "fonts/rubik.woff2")
    for src, name in (copies | {n: n for n in same}).items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(assets / src, out / name)
    log.info("open %s in a browser", out / "index.html")


@app.command()
def boundaries() -> None:
    """Governorate polygons (geoBoundaries ADM1 via Earth Engine) -> data/raw/governorates.geojson."""
    import json

    from chehili.data import gee

    gee.init(get_settings().require("ee_project"))
    fc = gee.governorates(_region()).map(lambda f: f.simplify(50))
    out = _data("raw", "governorates.geojson")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fc.getInfo()), encoding="utf-8")
    log.info("wrote %s", out)


# --------------------------------------------------------------------------------------------------------
# fire behaviour (Phase B/C): weather of the fire days, Rothermel global sensitivity analysis
# --------------------------------------------------------------------------------------------------------
@app.command()
def weather(workers: int = 6) -> None:
    """Daily ERA5-Land weather for the Fire Weather Index -> data/weather/era5land_YYYY.npz."""
    from chehili.danger import weather as wx
    from chehili.data import gee

    gee.init()
    wx.download(_grid().lonlat_bbox(0), load_config("danger")["weather"], _data("weather"), workers)


def _daily_run(bench: bool, external: int | None = None):
    """Samples and forward run of the daily danger (shared by `daily-danger`, `daily-benchmark`, `daily-external`)."""
    import pandas as pd

    from chehili.danger import daily as dd
    from chehili.danger import weather as wx

    cfg, grid = load_config("danger")["daily"], _grid()
    season = load_config("datasets")["labels"]["season_months"]
    last = external if external is not None else cfg["years"][1]
    mask, _, _ = _fire_and_hotspots()
    ev = pd.read_parquet(_interim("events.parquet"))
    ev = ev[(ev["cell_id"] >= 0) & ev["year"].between(cfg["years"][0], last)]
    r, c = grid.rowcol_from_id(ev["cell_id"].to_numpy())
    ev = ev[mask[r, c]]  # every forest fire start, not one per cell-month
    st, names = _static()
    layers = {**{n: st[i] for i, n in enumerate(names)}, **_extra()}
    layers = {n: layers[n] for n in dd.STATIC}
    blocks = dd.make_blocks(grid, mask, layers, cfg["block"])
    data = dd.Daily(grid, blocks, wx.load(_data("weather")), _data("cube"), range(cfg["years"][0], last + 1), season)
    after = dd.danger_day(ev["start"], cfg["night_shift_h"]) > data.days[-1]
    if after.any():  # the fire list runs past the weather record (2026: to 2 November); outside the season anyway
        log.info("%d fire starts after the last weather day %s left out (outside the season)", int(after.sum()),
                 data.days[-1].date())
        if dd.danger_day(ev.loc[after, "start"], cfg["night_shift_h"]).dt.month.isin(season).any():
            raise ValueError("fire starts in the season after the end of the weather record")
        ev = ev[~after.to_numpy()]
    fires = dd.fire_block_days(ev, blocks, grid, data.days, cfg)
    return cfg, blocks, data, dd.run(data, fires, season, cfg, bench, external)


def _calibration_summary(cal_rows, scorers: list[str], cfg: dict):
    """Per calibrated scorer: summary over years of raw against Platt, and the D-079 rule on the log loss."""
    import pandas as pd

    from chehili.models.forward import summarise

    parts, verdict = [], {}
    for s in scorers:
        sm = summarise(cal_rows[cal_rows["scorer"].isin([s, f"{s}_platt"])], cfg["bootstrap"], cfg["seed"], [s])
        parts.append(sm)
        r = sm[(sm["metric"] == "log_loss") & (sm["scorer"] == f"{s}_platt")].iloc[0]
        verdict[s] = {"log_loss_platt_minus_raw": r[f"vs_{s}"], "lo": r[f"vs_{s}_lo"], "hi": r[f"vs_{s}_hi"],
                      "platt_replaces_raw": bool(r[f"vs_{s}_hi"] < 0)}
    return pd.concat(parts, ignore_index=True), verdict


def _daily_scores(bench: bool) -> None:
    """Shared body of `daily-danger` and `daily-benchmark`."""
    import json

    import pandas as pd

    from chehili.danger import daily as dd
    from chehili.models.forward import summarise

    rep = get_settings().outputs_dir
    name, refs = ("daily_benchmark", [*dd.REFERENCES, "xgb"]) if bench else ("daily", dd.REFERENCES)
    cfg, blocks, data, run = _daily_run(bench)
    rows, calib = run.rows, run.calib
    big = rows["metric"].str.endswith("_big")
    summ = pd.concat([
        summarise(rows[~big], cfg["bootstrap"], cfg["seed"], refs),
        summarise(rows[big & (rows["n_big"] > 0)], cfg["bootstrap"], cfg["seed"], refs, "n_big"),
    ], ignore_index=True)
    for d in ("metrics", "tables"):
        (rep / d).mkdir(parents=True, exist_ok=True)
    rows.to_csv(rep / "tables" / f"{name}_years.csv", index=False)
    summ.to_csv(rep / "tables" / f"{name}.csv", index=False)
    n = rows.groupby("test_year")[["n_fire", "n_big"]].first()
    res = {"blocks": len(blocks.cells), "farthest_weather_cell_km": data.max_weather_km,
           "fires_per_year": n.to_dict(), "summary": json.loads(summ.to_json(orient="records")),
           "expected_vs_observed": calib.to_dict(orient="records")}
    if not bench and len(run.preds):  # calibrated probability (D-079), forward years only
        c = cfg["calibration"]
        cal_rows, bins, _, coefs = dd.calibrate(run.preds, c["min_years"])
        cal_summ, verdict = _calibration_summary(cal_rows, c["scorers"], cfg)
        cal_rows.to_csv(rep / "tables" / "daily_calibration_years.csv", index=False)
        cal_summ.to_csv(rep / "tables" / "daily_calibration.csv", index=False)
        bins.to_csv(rep / "tables" / "daily_calibration_bins.csv", index=False)
        res["calibration"] = {"method": "Platt scaling on earlier forward test years (D-079)",
                              "calibrated_years": sorted(int(y) for y in cal_rows["test_year"].unique()),
                              "rule": "Platt replaces raw if the 95 % interval of (Platt - raw) log loss is below 0",
                              "verdict": verdict, "coefficients": coefs.to_dict(orient="records")}
        log.info("daily calibration (D-079): %s", verdict)
    (rep / "metrics" / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    cols = ["metric", "scorer", "mean", "lo", "hi", *[c for c in summ if c.startswith("vs_")]]
    log.info("%s:\n%s", name, summ[cols].round(3).to_string(index=False))


@app.command("daily-danger")
def daily_danger() -> None:
    """Daily danger baselines on 1 km blocks in forward chaining (D-027). Needs `weather`, `events`, `cube`.

    Writes outputs/metrics/daily.json and tables/daily{,_years}.csv.
    """
    _daily_scores(bench=False)


@app.command("daily-benchmark")
def daily_benchmark() -> None:
    """Model benchmark of the daily danger (D-049): other model families and longer weather memory against XGBoost,
    same samples and forward chaining. Writes outputs/metrics/daily_benchmark.json, tables/daily_benchmark{,_years}.csv.
    """
    _daily_scores(bench=True)


@app.command("daily-external")
def daily_external() -> None:
    """The external year (2026) of the daily danger, scored once (D-079). Models trained on every forward year, the
    calibrator on the forward predictions; stops if the forward scores differ from `daily_years.csv` (leak control).
    Run after `daily-danger`. Writes outputs/metrics/daily_external.json and tables/daily_external.csv.
    """
    import json

    import numpy as np
    import pandas as pd

    from chehili.danger import daily as dd

    rep = get_settings().outputs_dir
    ext = load_config("danger")["daily"]["external_year"]
    cfg, _, _, run = _daily_run(False, ext)
    rows = run.rows
    fwd, old = rows[rows["test_year"] != ext], pd.read_csv(rep / "tables" / "daily_years.csv")
    key = ["test_year", "variant", "scorer", "metric"]
    m = old.merge(fwd, on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
    same = (m["_merge"] == "both").all() and np.allclose(m["value_old"], m["value_new"], rtol=0, atol=1e-12,
                                                          equal_nan=True)
    if not same:
        raise RuntimeError("the forward scores differ from daily_years.csv: the external year changed the samples")
    log.info("control: the %d forward scores equal daily_years.csv", len(m))
    c = cfg["calibration"]
    cal_rows, _, cal, coefs = dd.calibrate(run.preds, c["min_years"], ext)
    iv = dd.external_intervals(run.external, cal[cal["test_year"] == ext], dd.REFERENCES, cfg["bootstrap"], cfg["seed"])
    year = rows[rows["test_year"] == ext]
    full = fwd[fwd["variant"] == "full"]
    rng_ = full.groupby(["scorer", "metric"])["value"].agg(forward_min="min", forward_max="max")
    table = year.merge(rng_.reset_index(), on=["scorer", "metric"], how="left")
    table.to_csv(rep / "tables" / "daily_external.csv", index=False)
    iv.to_csv(rep / "tables" / "daily_external_intervals.csv", index=False)

    def get(metric, scorer, col="value"):
        return float(iv[(iv["metric"] == metric) & (iv["scorer"] == scorer)][col].iloc[0])

    holds = all(get("capture_top5", "xgb", f"vs_{r}_lo") > 0 for r in ("climatology", "fwi"))
    day_best = not any(get("when_auc", s, "vs_fwi_lo") > 0 for s in run.external["p"] if s != "fwi")
    cal_y = cal_rows[cal_rows["test_year"] == ext]
    res = {"year": ext, "fires": int(year["n_fire"].iloc[0]), "big_fires": int(year["n_big"].iloc[0]),
           "control_forward_scores_unchanged": True,
           "answers": {"xgb_holds": holds, "fwi_still_best_at_the_day": day_best,
                       "rule": "D-079: xgb holds if both capture_top5 differences (vs climatology, fwi) have lo > 0; "
                               "FWI still best at the day if no when_auc difference to FWI has lo > 0"},
           "calibration": {"coefficients": coefs[coefs["test_year"] == ext].to_dict(orient="records"),
                           "scores": cal_y.to_dict(orient="records"),
                           "log_loss_platt_minus_raw": iv[iv["metric"] == "log_loss_platt_minus_raw"]
                           .to_dict(orient="records")},
           "expected_vs_observed_raw": run.calib[run.calib["test_year"] == ext].to_dict(orient="records"),
           "intervals": json.loads(iv.to_json(orient="records"))}
    (rep / "metrics" / "daily_external.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log.info("daily %d: xgb holds %s, FWI still best at the day %s", ext, holds, day_best)
    log.info("\n%s", iv.round(3).to_string(index=False))


@app.command("fire-weather")
def fire_weather() -> None:
    """ERA5-Land hourly weather at forest fire starts (training years) and at random forest cell-days.

    -> data/interim/fire_weather.parquet with kind = fire | background, t2m_c, rh_pct,
    wind_10m_kmh, m1h_pct (Simard EMC).
    """
    import numpy as np
    import pandas as pd

    from chehili.data import gee
    from chehili.spread import moisture as mo

    cfg = load_config("spread")["fire_weather"]
    season = load_config("datasets")["labels"]["season_months"]
    grid = _grid()
    mask, fires, _ = _fire_and_hotspots()
    ev = pd.read_parquet(_interim("events.parquet")).set_index("event")
    f = fires[fires["year"].isin(cfg["years"])].copy()
    pts = pd.DataFrame(
        {
            "id": f["event"].to_numpy(),
            "lon": ev.loc[f["event"], "longitude"].to_numpy(),
            "lat": ev.loc[f["event"], "latitude"].to_numpy(),
            "time": pd.to_datetime(f["start"], utc=True).dt.normalize() + pd.Timedelta(hours=cfg["hour_utc"]),
            "kind": "fire",
        }
    )
    rng = np.random.default_rng(load_config("spread")["gsa"]["seed"])
    rows, cols = np.nonzero(mask)
    k = rng.integers(0, len(rows), cfg["background_samples"])
    lon, lat = grid.to_lonlat(*grid.center_xy(rows[k], cols[k]))
    days = pd.date_range(f"{min(cfg['years'])}-01-01", f"{max(cfg['years'])}-12-31", freq="D", tz="UTC")
    days = days[days.month.isin(season)]
    bg = pd.DataFrame(
        {
            "id": np.arange(len(k)) + 10_000_000,
            "lon": lon,
            "lat": lat,
            "time": days[rng.integers(0, len(days), len(k))] + pd.Timedelta(hours=cfg["hour_utc"]),
            "kind": "background",
        }
    )
    pts = pd.concat([pts, bg], ignore_index=True)
    gee.init()
    w = gee.point_weather(pts[["id", "lon", "lat", "time"]], cfg["dataset"], cfg["scale_m"])
    out = pts.merge(w, on="id", how="left")
    out["rh_pct"] = mo.relative_humidity(out["t2m_c"].to_numpy(), out["td2m_c"].to_numpy())
    out["m1h_pct"] = mo.dead_fuel_moisture(out["t2m_c"].to_numpy(), out["rh_pct"].to_numpy())["m1h"]
    missing = out["wind_10m_kmh"].isna().groupby(out["kind"]).sum().to_dict()
    log.info("no ERA5-Land value (kept as NaN): %s", missing)
    out.to_parquet(_interim("fire_weather.parquet"))
    log.info(
        "fire weather medians: %s",
        out.groupby("kind")[["t2m_c", "rh_pct", "wind_10m_kmh", "m1h_pct"]].median().round(1).to_dict(),
    )


def _gsa_one(code: str, spec: dict, empirical: dict, wx_fire, slope) -> dict:
    """One fuel model: Morris, Sobol, observed-condition percentiles (runs in a worker process)."""
    from chehili.spread import gsa

    factors = gsa.build_factors(spec["factors"], empirical)
    m = gsa.SurfaceFire(code)
    return {
        "morris": gsa.morris(m, factors, spec["morris_trajectories"], spec["morris_levels"], spec["outputs"],
                             spec["seed"]),
        "sobol": gsa.sobol(m, factors, spec["sobol_n"], spec["outputs"], spec["seed"]),
        "observed": gsa.observed_conditions(m, wx_fire, slope, factors, spec["seed"]),
    }


@app.command("spread-gsa")
def spread_gsa(workers: int = 4, sobol_n: int | None = None) -> None:
    """Morris + Sobol sensitivity of Rothermel spread rate and flame length (D-015).

    -> outputs/metrics/spread_gsa.json, outputs/tables/spread_gsa_{sobol,morris}.csv,
    outputs/figures/spread_gsa_sobol.png. Needs `fire-weather` first.
    """
    import json
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np
    import pandas as pd

    from chehili.viz import figures as fg

    spec = dict(load_config("spread")["gsa"])
    if sobol_n:
        spec["sobol_n"] = sobol_n
    wx = pd.read_parquet(_interim("fire_weather.parquet"))
    wx_fire = wx[(wx["kind"] == "fire")].dropna(subset=["wind_10m_kmh", "m1h_pct"])
    mask = np.load(_interim("forest_mask.npy")) if _interim("forest_mask.npy").exists() else None
    if mask is None:
        mask, _, _ = _fire_and_hotspots()
    st, names = _static()
    slope = st[names.index("slope")][mask]
    slope = slope[np.isfinite(slope)]
    empirical = {
        "wind_10m_kmh": wx_fire["wind_10m_kmh"].to_numpy(),
        "m1h_pct": wx_fire["m1h_pct"].to_numpy(),
        "slope_deg": slope,
    }
    log.info("fire-day sample: %d fire starts; forest cells: %d", len(wx_fire), len(slope))
    res: dict = {}
    with ProcessPoolExecutor(workers) as ex:
        futs = {c: ex.submit(_gsa_one, c, spec, empirical, wx_fire, slope) for c in spec["fuel_models"]}
        for c, fut in futs.items():
            res[c] = fut.result()
            log.info("GSA %s done", c)
    sob = pd.concat([r["sobol"] for r in res.values()], ignore_index=True)
    mor = pd.concat([r["morris"] for r in res.values()], ignore_index=True)
    rep = get_settings().outputs_dir
    sob.to_csv(rep / "tables" / "spread_gsa_sobol.csv", index=False)
    mor.to_csv(rep / "tables" / "spread_gsa_morris.csv", index=False)
    q = [5, 25, 50, 75, 95]
    meta = {
        "spec": spec,
        "fire_weather": {
            kind: {c: dict(zip([f"p{v}" for v in q], np.nanpercentile(g[c], q).round(2).tolist(), strict=True))
                   for c in ["t2m_c", "rh_pct", "wind_10m_kmh", "m1h_pct"]}
            for kind, g in wx.groupby("kind")
        },
        "n_fire_starts": int(len(wx_fire)),
        "observed_conditions": {c: r["observed"] for c, r in res.items()},
        "sobol": sob.to_dict(orient="records"),
        "morris": mor.to_dict(orient="records"),
    }
    (rep / "metrics" / "spread_gsa.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    fg.fig_spread_gsa(sob, rep / "figures" / "spread_gsa_sobol.png")
    top = sob[sob["output"] == "spread_rate_m_min"].sort_values("ST", ascending=False)
    top = top.groupby("fuel_model").head(3)[["fuel_model", "factor", "S1", "ST"]]
    log.info("top total-order factors (spread rate):\n%s", top.to_string(index=False))


if __name__ == "__main__":
    app()
