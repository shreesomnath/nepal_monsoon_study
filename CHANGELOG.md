# Changelog

## v1.1.0 (2026-12): first revision of the manuscript

Accompanies the revised manuscript "Nepal's declared monsoon withdrawal has moved later, but rainfall shows no such delay before 2018" (Theoretical and Applied Climatology, first revision).

### Analysis added
- Circulation-based withdrawal from ERA5: reversal of the tropospheric temperature gradient and end of moisture-flux convergence over eastern Nepal, with composites of five circulation indices around the declared, rainfall-based and TTG dates (steps `90`–`93`).
- Quality-control sensitivity, block-length sensitivity, removal of high stations, Benjamini-Hochberg adjustment of the regional tests, ENSO and IOD comparison, and synthetic seasons resampled from each station's own rainfall (steps `94`–`97`).
- Supplementary tables (step `99`) and the revised workflow figure (step `82b`).
- Quality-control list of suspect station-months and runs (`outputs/qc_suspect_station_months_and_runs.csv`; station, date, flag, rule and run length, without DHM rainfall values) and the tables behind the figures (`outputs/figure_data/`).

### Corrections that change reported numbers
- **Calendar.** Declared, OLR and Adhikari et al. dates are now on the same 365-day calendar as the gauge, ERA5 and circulation dates (`config.noleap_doy`). The declared withdrawal trend changes from +6.2 to +6.3 days per decade and the step after 1997 from +12.5 to +12.6 days. The OLR onset sensitivity now has 868 combinations instead of 900, because 32 combinations give the same date every year.
- **Two-knot gap filling.** Long gaps are now filled with the station's own mean for that time of year instead of zero (`cb.py`, step `61`). The East province group two-knot slope changes from −0.6 to −0.8 days per decade and its difference slope from +6.9 to +6.8. With both fixes together, other Table 2 values moved by 0.1: two-knot east of 86°E difference slope +6.1 to +6.2 and step −1.1 to −1.0; two-knot all-station difference slope +7.9 to +8.0 and step −4.2 to −4.3; WiKS east of 86°E difference slope +5.5 to +5.4; and the OLR slope interval.
- **Recent-season intervals.** The 2018–2023 anomalies now have two-sided Welch intervals on the yearly values (steps `74`, `77`). For the 98-gauge set the estimate stays at +9.8 days, with an interval of −0.3 to +19.9 days.
- **Power test.** Run at the revised declared trend of 6.3 days per decade (step `62`).

### Code
- Paths are relative to the repository; restricted DHM inputs are read from `NEPAL_INPUTS` and ERA5 circulation fields from `ERA5_CIRC`.
- Figure legend of the composite figure shortened; OLR figure labels the number of combinations.
- The figures folder is created when needed, and map boundaries are read from `NEPAL_GIS`.
- Unused code removed from steps `74` and `86`.

## v1.0.1 (2026-11-12)
Code and derived data for the submitted manuscript.
