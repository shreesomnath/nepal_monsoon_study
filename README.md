<div align="center">

# nepal_monsoon_study

### Nepal's declared monsoon withdrawal compared with rainfall and circulation, 1981–2023

Code and derived data for a test of the monsoon withdrawal dates declared by Nepal's Department of Hydrology and Meteorology (DHM) against 268 quality-controlled rain gauges, ERA5 rainfall and circulation, and NOAA outgoing longwave radiation.

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Code License](https://img.shields.io/badge/code%20license-MIT-yellow.svg)](LICENSE)
[![Raw DHM data](https://img.shields.io/badge/raw%20DHM%20data-restricted-lightgrey)](https://www.dhm.gov.np)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23599719-blue)](https://doi.org/10.5281/zenodo.23599719)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--8669--4245-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0009-8669-4245)

**Somnath Luitel**, Department of Earth, Environmental, and Atmospheric Sciences, Western Kentucky University, Bowling Green, KY, USA
`somnathluitel360@gmail.com` · GitHub [@shreesomnath](https://github.com/shreesomnath)

</div>

---

## What the study asks

DHM declares the end of the summer monsoon each year from synoptic analysis. Over 1981–2017 the declared withdrawal for eastern Nepal moved later by 6.3 days per decade, with a later mean from 1997. The study tests three related hypotheses for eastern Nepal over 1981–2017:

- **H1.** Rainfall withdrawal has moved later.
- **H2.** The regional or large-scale circulation has reversed later.
- **H3.** The declared withdrawal has moved later relative to both the rainfall and the circulation dates.

H1 uses objective withdrawal dates from the DHM gauges (two change-point methods, tested on synthetic seasons) combined over fixed sets of eastern stations, with ERA5 rainfall and OLR as independent checks. H2 uses the reversal of the tropospheric temperature gradient (TTG) and the end of moisture-flux convergence (MFC) over eastern Nepal from ERA5. H3 uses the declared date minus each of these dates. The late seasons of 2018–2023 are examined separately.

This release (v1.1.0) accompanies the first revision of the manuscript submitted to *Theoretical and Applied Climatology*.

## Main results

Withdrawal trends for 1981–2017, with moving-block bootstrap 95% intervals (4-year blocks for slopes, 3-year blocks for steps). Dates are on a common 365-day calendar.

| Series | Slope (days per decade) | Step after 1997 (days) | Declared minus series (days per decade) |
|---|---|---|---|
| DHM declared, eastern Nepal | +6.3 (+2.2 to +10.0) | +12.6 (+6.1 to +16.3) | – |
| Gauge WiKS, East province group (109 stations) | −0.9 (−5.9 to +1.0) | −3.7 (−8.2 to +0.5) | +5.9 (+1.4 to +12.9) |
| Gauge WiKS, east of 86°E (52 stations) | −0.6 (−5.1 to +2.5) | −3.1 (−8.1 to +2.3) | +5.4 (0.0 to +14.6) |
| Gauge two-knot, East province group | −0.8 (−5.3 to +2.9) | −2.2 (−7.8 to +1.9) | +6.8 (+4.2 to +11.4) |
| Gauge two-knot, east of 86°E | 0.0 (−6.2 to +3.8) | −1.0 (−9.8 to +3.1) | +6.2 (+3.6 to +12.1) |
| TTG reversal | 0.0 (−4.0 to +1.0) | +0.8 (−4.5 to +4.4) | +6.4 (+3.1 to +10.4) |
| MFC, eastern Nepal | 0.0 (−5.5 to +4.7) | −0.2 (−6.0 to +4.0) | +5.3 (+2.4 to +11.5) |

- **H1 and H2.** The eastern rainfall composites and both circulation measures show no statistically significant trend or step in withdrawal. Every interval excludes the declared trend.
- **H3.** The declared date moved later against the rainfall by 5.4 to 6.8 days per decade and against the circulation by 5.3 and 6.4 days per decade. Three of the four eastern rainfall intervals exclude zero, and the fourth reaches it.
- **Position of the declared date.** Over 1981–1996 the declaration came on average 7.5 days before the rainfall-based withdrawal east of 86°E and 18.3 days before the TTG reversal. Over 1997–2017 it came 8.1 days after the rainfall-based date and 6.5 days before the TTG reversal.
- **2018–2023.** Several seasons ended late in rainfall and, less clearly, in the circulation. The fixed set of 98 gauges is 9.8 days later than 1981–2017 (Welch interval −0.3 to +19.9), and the size of the anomaly depends on which stations report. Six seasons are too few to establish a trend.

The results suggest a change in how the date is declared. DHM's operational records would be needed to establish the cause.

## Repository layout

```
nepal_monsoon_study/
├── code/        analysis pipeline, steps 50–99 (see below)
├── inputs/      public inputs: NOAA OLR subsets for Nepal, ONI and DMI climate indices
├── outputs/     derived tables: station-year dates, composites, trends, tests, circulation dates
│   └── figure_data/   tables behind the figures
├── docs/        workflow diagram and the figures of the revised manuscript (PNG, 600 dpi)
├── CHANGELOG.md
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

## Pipeline

| Steps | What they do | Main outputs |
|---|---|---|
| `50`, `50b`, `50c` | WiKS on parametric synthetic seasons; missing-data rule; p-value aggregation | `wiks_synthetic.csv`, `wiks_missing_rule.csv` |
| `51`, `51b`, `52`, `54` | Station dates 1981–2017 and 2018–2023; declared dates; ERA5 rainfall dates | `wiks_station_dates*.csv`, `dhm_declared_dates.csv`, `wiks_era5_dates*.csv` |
| `53`, `56`, `57` | Block-shuffled null test and its diagnostics | `wiks_null.csv`, `wiks_station_dates_qc.csv` |
| `55`, `58`, `59`, `61`, `62` | Trends, fixed-network robustness, synthetic trend recovery, two-knot fit, power with real noise | `trend_timing.csv`, `cb_station_dates.csv`, `power_real_noise.csv` |
| `63`–`68` | NOAA OLR fetch, OLR dates, replication of Adhikari et al. (2022), sensitivity over 868 combinations | `olr_dates.csv`, `olr_onset_sensitivity.csv` |
| `69`, `74`, `75`, `79` | Recent seasons, Welch intervals, anomaly composites, homogeneous-station subset | `recent_years_summary.csv`, `anomaly_composites.csv` |
| `71`, `72`, `73`, `76`, `77` | Difference-series tests, block bootstrap, Table 2 | `diff_series_tests.csv`, `table3_lengthening_test.csv` (Table 2 of the revised paper; Table 3 in the submitted version) |
| `90`, `91` | Extract ERA5 circulation fields (WeatherBench 2) and moisture-flux divergence (ARCO-ERA5) | `era5_circ/` (not included, see below) |
| `92`, `93` | Circulation withdrawal dates, tests and composites around each kind of date | `circ_dates.csv`, `circ_tests.csv`, `circ_event_changes.csv` |
| `94`–`97` | Block-length, elevation and FDR checks; ENSO and IOD; quality-control sensitivity; synthetic seasons resampled from station rainfall | `rev_*.csv` |
| `99` | Supplementary tables | `supplement_tables_R1.md` |
| `60`, `66`, `70`, `78`, `82b`, `85`, `86` | Figures | `figures/` |

`config.py` holds the frozen settings, `wiks.py` the WiKS detector and `cb.py` the two-knot fit.

## Reproducing the results

```bash
git clone https://github.com/shreesomnath/nepal_monsoon_study.git
cd nepal_monsoon_study
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- **Without restricted data.** The synthetic tests (`50`, `50b`, `50c`, `72`), the declared dates (`52`), the OLR steps `63`, `63b`, `65`, `66` and `68`, the steps that work from the derived tables (`70`, `74`, `95`, `99`), the workflow figure (`82b`) and the circulation steps `90`, `91` and `93` run from public data.
- **All other steps** read the restricted DHM files `daily_qc.npz` and `station_province.csv`. Put them in a folder and point `NEPAL_INPUTS` to it:
  ```bash
  export NEPAL_INPUTS=/path/to/dhm_inputs
  ```
- **Circulation fields.** Steps `90` and `91` read ERA5 from the public Google Cloud archives (`gs://weatherbench2`, `gs://gcp-public-data-arco-era5`) and write yearly NetCDF files (about 780 MB) to `era5_circ/`, or to the folder named by `ERA5_CIRC`. Steps `92` and `93` read them from there.
- **Maps.** Steps `60`, `78`, `85` and `86` also need the Nepal local-unit boundary shapefile (`Local Unit/local_unit.*`, from the Government of Nepal survey data) in a folder named by `NEPAL_GIS`.

All dates use a 365-day calendar: 29 February is removed, so dates after February in leap years are one day lower than the ordinary day of the year.

## Data availability

| Dataset | Use | Access |
|---|---|---|
| DHM daily gauge records | Rainfall-based withdrawal | Held by DHM, Government of Nepal ([dhm.gov.np](https://www.dhm.gov.np)); available on request and not redistributed here |
| Quality-control flags | Suspect station-months and runs | `outputs/qc_suspect_station_months_and_runs.csv` (144 zero-coded months, 38 repeated runs, 3 isolated large values; station, date, flag and rule only, no rainfall values) |
| DHM declared dates | Series under test | Transcribed from the DHM bulletins in `outputs/dhm_declared_dates.csv` |
| ERA5 hourly precipitation | Rainfall check | Copernicus Climate Data Store, [doi:10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47) |
| ERA5 circulation fields | Circulation-based withdrawal | WeatherBench 2 and ARCO-ERA5 public archives |
| NOAA interpolated OLR | Gauge-independent check | NOAA Physical Sciences Laboratory; Nepal subset in `inputs/` |
| ONI and DMI | Climate modes | NOAA Climate Prediction Center and Physical Sciences Laboratory; copies in `inputs/` |
| Derived tables | Results | `outputs/` and `outputs/figure_data/`; no daily or seasonal station rainfall amounts are included |

## License

- **Code** (`code/`): MIT License, see [LICENSE](LICENSE). Copyright (c) 2026 Somnath Luitel.
- **Derived tables** (`outputs/`): shared for research use with credit to the author. They are derived from DHM records and remain subject to DHM's data terms.
- **DHM observations**: property of the Department of Hydrology and Meteorology, Government of Nepal.

## Citation

Please cite the archived release:

> Luitel S (2026) nepal_monsoon_study: code and derived data for the test of Nepal's declared monsoon dates against rainfall. Zenodo. https://doi.org/10.5281/zenodo.23599719

The DOI above always resolves to the latest version. Machine-readable metadata are in [CITATION.cff](CITATION.cff).

## Acknowledgements

The Department of Hydrology and Meteorology of Nepal provided the station records and publishes the declared monsoon dates. Interpolated OLR data were provided by the NOAA Physical Sciences Laboratory, Boulder, Colorado, USA. ERA5 data were generated using Copernicus Climate Change Service information; the circulation fields were read from the WeatherBench 2 and ARCO-ERA5 copies of ERA5 hosted by Google Research.
