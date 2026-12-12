<div align="center">

<img src="assets/brand/banner-github.png" alt="Chehili شهيلي: open fire data and models for Tunisian forests, with a map of the forests of ten governorates" width="100%" />

<p><strong>Chehili (شهيلي) is the hot Saharan wind that dries the forests of Tunisia and fans their fires.<br />This project records those fires, rates the danger of each day, and is building a model of how fire spreads.</strong></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11-14211C?style=flat-square&logo=python&logoColor=EDBE45" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/Runtime-Docker-14211C?style=flat-square&logo=docker&logoColor=EDBE45" alt="Docker" />
  <a href="https://github.com/kacemamine721-star/chehili/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/kacemamine721-star/chehili/tests.yml?branch=main&style=flat-square&label=Tests&labelColor=14211C" alt="Tests" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-14211C?style=flat-square" alt="Code licence: MIT" /></a>
  <a href="LICENSE-CC-BY-4.0"><img src="https://img.shields.io/badge/Data-CC_BY_4.0-14211C?style=flat-square" alt="Data licence: CC BY 4.0" /></a>
  <a href="https://doi.org/10.5281/zenodo.25020849"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25020849-14211C?style=flat-square" alt="DOI 10.5281/zenodo.25020849" /></a>
  <img src="https://img.shields.io/badge/Status-Research-EDBE45?style=flat-square" alt="Status: research" />
</p>

<p><a href="#the-data">Data</a> · <a href="#daily-danger">Daily danger</a> · <a href="#roadmap">Roadmap</a> · <a href="#quick-start">Quick start</a> · <a href="#limits">Limits</a></p>

</div>

> [!IMPORTANT]
> Chehili is research. It is not an official warning service: in case of fire, follow Civil Protection (Protection civile, الحماية المدنية).

**Summer 2026 burnt more land in the north of Tunisia than any year since 2004.** That is the whole record of EFFIS, the European fire service, for this area ([table](outputs/tables/effis_check_by_year.csv)). A count of fires would have missed it: our satellite list gives 2026 an ordinary number of forest fires. Could such a season be seen coming, and how far would its fires run? Answering needs open data and models tested honestly against simple references. 2026 is that test: no model in Chehili has been tuned on it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/readme-fires-dark.png" />
  <img src="assets/brand/readme-fires-light.png" alt="Map of every forest fire detected by satellite from May to October, 2012 to 2026, in ten governorates, with a bar chart of fires per year" width="100%" />
</picture>

The goal is an open fire data set and an honest baseline that researchers, students, forest services and developers can use to protect Tunisian forests. A model is kept only if it beats two simple references: fire history and the Fire Weather Index. Fire spread comes next: the ForeFire simulator is first tested on well-observed Tunisian fires, and our own engine, simulations and a platform are built only after that test.

## The data

**Download:** data set 0.1 on Zenodo, [doi.org/10.5281/zenodo.25020849](https://doi.org/10.5281/zenodo.25020849), built by the code of tag [`data-v0.1`](https://github.com/kacemamine721-star/chehili/tree/data-v0.1).
Cite as: Kacem, A. (2026). *Chehili: open wildfire data for Tunisian forests* (Version 0.1) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25020849 (also in [`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository" button uses it).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/readme-scars-dark.png" />
  <img src="assets/brand/readme-scars-light.png" alt="Burn severity of four fires drawn at the same scale: Le Kef 2021, Kasserine 2021, Siliana 2026 and Jendouba 2023" width="100%" />
</picture>

| | Layer | Detail | Source | Status |
|:-:|---|---|---|---|
| <img src="assets/brand/tiles/fire.svg" width="40" height="40" alt="" /> | **Forest fires** | One point per fire, since 2012 | VIIRS Suomi-NPP | Built |
| <img src="assets/brand/tiles/burned.svg" width="40" height="40" alt="" /> | **Burn scars** | 20 m since 2016, 30 m since 2013, with severity | Sentinel-2, Landsat 8/9 | First version, fires of 30 ha and more |
| <img src="assets/brand/tiles/spread.svg" width="40" height="40" alt="" /> | **Fire progressions** | Burning area and detections at each satellite pass | VIIRS (Suomi-NPP, NOAA-20, NOAA-21), EFFIS outlines | First version, large fires |
| <img src="assets/brand/tiles/temperature.svg" width="40" height="40" alt="" /> | **Daily fire weather** | About 9 km, since 2011, with the Fire Weather Index | ERA5-Land | Built |
| <img src="assets/brand/tiles/satellite.svg" width="40" height="40" alt="" /> | **Monthly predictors** | 250 m: vegetation, drought, heat, terrain, roads | ERA5-Land, CHIRPS, MODIS Terra (ended December 2026), SRTM, OpenStreetMap | Built, 2012–2026 |
| <img src="assets/brand/tiles/fire.svg" width="40" height="40" alt="" /> | **Active fire pixels during large fires** | 30 m and 20 m, in every Landsat or Sentinel-2 scene taken during a large fire | Landsat 8/9, Sentinel-2 (published detection rules) | First version, not in the data set yet |
| <img src="assets/brand/tiles/satellite.svg" width="40" height="40" alt="" /> | **Fire pixels every 10 minutes** | 1 km, from 2025 | MTG FCI (LSA SAF, EUMETSAT) | 2026 test fires |
| <img src="assets/brand/tiles/forest.svg" width="40" height="40" alt="" /> | **Vegetation and fuel map** | 20 m | AlphaEarth satellite embeddings | 2024 map built, not published; maps of past years being corrected; fuel map next |

Version 0.1 of the data set is published on Zenodo (link above). The code below rebuilds the layers marked as built or first version from open sources.

**Ten governorates:** Jendouba, Béja, Le Kef, Siliana, Bizerte, Kasserine, Zaghouan, Kairouan, Nabeul and Ben Arous.

## Daily danger

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/readme-danger-dark.png" />
  <img src="assets/brand/readme-danger-light.png" alt="Bar charts comparing the Fire Weather Index, fire history, a simple model and XGBoost. XGBoost finds the most fires among the places and days rated highest; the Fire Weather Index is best at choosing the day" width="100%" />
</picture>

Each forest square of 1 km gets a danger score for each day of the fire season.

- **Where and in which season:** XGBoost finds more fires than both references.
- **Which day of the month:** the plain Fire Weather Index is still the best.
- **Simple model:** fire history, forest area, Fire Weather Index and season.
- **2026, never used for tuning:** scored once, after everything was fixed ([scores](outputs/metrics/daily_external.json)). XGBoost still ranks the squares and days better than both references overall; for the share of fires in the top 5 %, its lead over fire history is not certain.
- **A relative danger, not a probability.** A calibration fitted on earlier years only corrects the highest scores but not the level of each year, so it did not pass its rule ([table](outputs/tables/daily_calibration_years.csv)).

The result numbers in the pictures are read from files written by the pipeline (`outputs/metrics/`, `outputs/tables/`), never typed by hand.

## Roadmap

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/pipeline-roadmap-dark.png" />
  <img src="assets/brand/pipeline-roadmap-light.png" alt="Five steps: open fire data (first layers), daily danger (first baseline), fire spread (in progress), own engine (research), platform (planned)" width="100%" />
</picture>

In this order: the data set and the daily danger baseline are built; the ForeFire test on Tunisian fires is in progress; our own engine, simulations and the platform come only after that test.

Where the fire spread test stands: ForeFire runs on the well-observed fires before 2026, with a fuel model per pixel and the hourly weather. Its simulated fires come out round and far too large. Two causes are now separated:
1. **The wind direction.** The 9 km wind does not blow the way the fires ran. None of the other winds tested does either: ERA5, ECMWF IFS 9 km, CERRA, the nearest stations, the slope or WindNinja. When the wind is turned along each fire's real direction, the simulated fires take the right, elongated shape.
2. **The spread rate.** Even then they grow too fast. The likeliest cause is the fuel, which has no Tunisian measurements yet.

The next step is a set of runs over many wind directions, judged as a burn probability rather than as one fire.

A preview of the platform replays a real fire of July 2026 in English, French and Arabic: open `assets/ui/replay.html` in a browser. The interface kit is `assets/ui/kit.html`.

## Quick start

You need Docker, an Earth Engine project (run `earthengine authenticate` once on your computer) and a free [FIRMS MAP_KEY](https://firms.modaps.eosdis.nasa.gov/api/map_key/).

```bash
cp .env.example .env          # fill in EE_PROJECT and FIRMS_MAP_KEY (never commit .env)
docker compose build
docker compose run --rm chehili --help
```

<details>
<summary><strong>Build the data and the baselines</strong></summary>

```bash
run="docker compose run --rm chehili"
years=2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025,2026

$run boundaries
$run static                                   # terrain, population
$run landcover                                # forest and land cover of 2011, before the first fire season
$run distances                                # roads, cropland, built-up
$run cube --start 2012-04 --end 2026-09       # monthly predictors
$run burned --years $years --product modis
$run burned --years $years --product viirs
$run firms-archive                            # fire detections 2012-2025, no key
$run firms                                    # fire detections 2026
$run events                                   # detections grouped into fires
$run samples
$run weather                                  # daily ERA5-Land weather
$run forward                                  # monthly models, each year predicted from the years before
$run daily-danger                             # references, simple model, XGBoost, calibration on earlier years
$run daily-external                           # the untouched year 2026, scored once
$run effis-burned                             # EFFIS outlines, checked against VIIRS and MODIS
$run progressions
$run burn-scars                               # Sentinel-2, 20 m
$run burn-scars --sensor landsat              # Landsat 8/9, 30 m
$run release                                  # public data set with data card and checksums
$run review                                   # checks the packed files and builds a local page to look at them
```

</details>

<details>
<summary><strong>Fire spread (in progress)</strong></summary>

```bash
$run fire-weather                             # hourly ERA5-Land weather at fire starts
$run spread-gsa                               # sensitivity of the Rothermel spread rate
$run forefire                                 # ForeFire on the well-observed fires: fuel map per pixel against one fuel (SH5)
$run forefire-calibrate                       # one spread-rate factor, fitted leaving years out
$run forefire-scar                            # simulated areas against the Sentinel-2 burn scars
$run forefire-axiswind                        # diagnostic: the wind turned along each fire's observed direction
$run fire-fronts                              # active fire pixels at 30 m (Landsat 8/9) and 20 m (Sentinel-2)
$run mtg-fires                                # MTG fire pixels every 10 minutes (needs a free LSA SAF login in .env)
$run fuel-train-years                         # one vegetation model for 2018-2024 (Earth Engine, points only)
$run fuel-years                               # vegetation of the year before each fire
$run fuel-variants                            # fuel classes, canopy height and other models against the present map
$run fuel-label                               # page to label new training points on pictures
$run fuel-models                              # Scott & Burgan fuel models of the fuel classes (FirEUrisk crosswalk)
$run fuel-compare                             # GLC_FCS30D and our vegetation map on the same check points
```

</details>

Tests:

```bash
docker compose run --rm --entrypoint pytest chehili -q
```

The same tests and the linter run on GitHub at every push, in the same Docker image, without data or keys (`.github/workflows/tests.yml`).

Dependencies are pinned in `uv.lock` and random seeds are fixed (42).

## Limits

- **Small fires are missed.** VIIRS sees a place a few times a day, so short or small fires can go unseen.
- **Some detections may not be forest fires.** One industrial site beside Menzel Bourguiba has been removed. Many small fires rest on a single detection and cannot be confirmed.
- **Danger scores use the weather of the day itself,** not a forecast. A real forecast will score lower.
- **Fire spread is not ready.** The hourly wind of a 9 km cell does not give the direction the fires ran, and the fuels come from European and US tables, not from Tunisian measurements. The simulated fires are far too large after the first hours. Firefighting is not modelled (the aim is the free fire), but the real fires were fought.
- **Burn severity uses international classes,** not yet checked on the ground in cork oak or Aleppo pine. Scars with a known problem (clouds, few images, sensors that disagree) say so in the column `flags`.

## Course version

The project began as a course project (Advanced Geomatics, Project 6) on five governorates, under the name `tn-wildfire`. It adapts Choi, Yun & Chae (2025, *Land* 14:1155). Its code and figures are in the tag `v0.1-project6`; its scores can look better than they should, because its forest map and some of its satellite images are later than the fires they help to predict.

## Repository

| Path | Content |
|---|---|
| `src/chehili/` | Python package: `data`, `features`, `models`, `danger`, `spread`, `fuel`, `viz`, `cli.py` |
| `configs/` | Study area and grid, dataset IDs, models, daily danger, burn scars, vegetation, spread, release |
| `release/` | The packed data set and its review page (not in git) |
| `data/` | Downloads and working files (not in git) |
| `outputs/` | Generated metrics, tables and figures |
| `assets/` | Logo, icons, map sprites, fonts, interface kit ([rules](assets/README.md)) |
| `tests/` | Tests on synthetic data |

## Help and contributions

- **Questions, bugs, errors in the data:** open an [issue](https://github.com/kacemamine721-star/chehili/issues). Please say which file or command, and what you expected.
- **Pull requests are not accepted yet.** A contribution guide (`CONTRIBUTING.md`) will come when the first part, the data set, is finished. Issues are welcome now.
- Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md). Report a problem privately to kacem.amine@mse.u-manouba.tn.

## Licence and sources

© 2026 Amine Kacem. Chehili is free to use, study, change and share, also commercially.

| What | Licence |
|---|---|
| **Code:** `src/`, `tests/`, `configs/`, `assets/build/` and the interface code in `assets/ui/` | [MIT](LICENSE) |
| **Everything else:** data, maps, figures, results, texts, logo and icons | [CC BY 4.0](LICENSE-CC-BY-4.0): credit **“Chehili, Amine Kacem”**, link to the licence and say what you changed |

Not covered, because they belong to others:

- **Fonts:** Handjet and Rubik, SIL Open Font License 1.1.
- **Layers made from OpenStreetMap** (distance to roads): ODbL, © OpenStreetMap contributors.
- **Source data:** each provider's terms apply.

Sources: NASA FIRMS (VIIRS), EFFIS, ERA5-Land, CHIRPS v3, MODIS (MOD11A1, MOD13Q1, MCD64A1), VIIRS VNP64A1, Copernicus Sentinel-2, Cloud Score+, Landsat 8/9, GLC_FCS30D, ESA WorldCover, SRTM, GEM-15, WorldPop, geoBoundaries, OpenStreetMap, MTG FCI fire radiative power (LSA SAF, CC BY 4.0 by EUMETSAT), AlphaEarth Foundations ("The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind"). Dataset IDs are in `configs/`.
Fire spread uses [ForeFire](https://github.com/forefireAPI/forefire), with Scott & Burgan fuel models from the FirEUrisk crosswalk (Aragoneses et al. 2023, ESSD 15:1287). The Landsat fire rules (Schroeder et al. 2016, Murphy et al. 2016, Kumar & Roy 2018) are ported from the code of Pereira et al. (2021, [activefire](https://github.com/pereira-gha/activefire), CC BY 4.0); the Sentinel-2 rule is from Hu, Ban & Nascetti (2021).
