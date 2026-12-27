# Changelog

## 0.2.0

**Default results change.** ZTD is about 3 mm smaller on average for ERA5 (37 levels), and can change by more than 1 cm at individual sites for data with 13 or 14 pressure levels, such as ECMWF open data. Results of 0.1.0 on pressure levels cannot be reproduced with options of this version; install 0.1.0 if they are needed:

```bash
pip install git+https://github.com/akiko-keyio/trop-nwm@f4133a865a368302a3bb60ea11148b0a698708a3
```

### Changed

- On pressure levels, ZTD is integrated over pressure instead of height, with the wet part exponential between levels.
- Humidity between pressure levels is corrected with surface pressure (`sp`) and total column water vapor (`tcwv`), if the data contain them (`correct_humidity`, `surface_path`).
- The default refractivity formula is Aparicio (2026) instead of Rueger (2002). ZTD is about 3 mm smaller.
- `refractive_index_constants="rueger2002"` selects Rueger (2002), with `k1` corrected for the compressibility of dry air. ZTD is about 1.3 mm smaller than with the uncorrected constants `(77.689, 71.2952, 375463.0)`.
- GRIB files that mix pressure levels, surface fields and ensemble members can be read directly.
- ZTD is interpolated to the station height with a cubic Hermite polynomial.
- `location=None` returns profiles on the NWM grid without further options.

### Parameters

| 0.1.0 | 0.2.0 |
|-------|-------|
| `vertical_level="pressure_level"` | `vertical_coordinate="pressure"` (default) |
| `vertical_level="h"` | `vertical_coordinate="height"` |
| `n_jobs`, `batch_size` | removed; the computation is vectorized |

All parameters except `nwm_path` and `location` must be passed by name. Removed names raise a `TypeError`.

### Fixed

- Stations east of a regional grid were silently interpolated between its last and first meridian. They now raise an error, like all other stations outside the grid.
- Incomplete profiles raise an error that explains the cause.
