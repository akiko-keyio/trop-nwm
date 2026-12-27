# Changelog

## 0.3.0

**Default results change slightly**, by 0.5 mm RMS for ECMWF open data (13 or 14 pressure levels) and 0.1 mm RMS for ERA5 (37 levels). The agreement with GNSS is the same as with 0.2.0.

### Fixed

- With integration over height (`vertical_coordinate="height"` in 0.2.0), the `time` and `number` columns contained 0, 1, 2, … instead of the actual times and ensemble members. ZTD values were not affected.
- A height grid that reaches above the highest level with data raises an error. Before, meteorological parameters were kept constant above that level, which made ZTD too large.

### Changed

- The humidity correction multiplies the specific humidity at all pressure levels by the same factor, `tcwv` divided by the column computed from the pressure levels. No levels are inserted, and the variational adjustment and the limit at saturation are removed.
- ZTD is interpolated to the station height with ln(ZTD) linear in height, as in 0.1.0, instead of a cubic Hermite polynomial.
- The hydrostatic part of the integration over pressure uses the trapezoidal rule.
- Pressure levels with missing values below the surface (e.g., MERRA-2) are extrapolated from the lowest valid level, with a warning. Before, they raised an error with integration over pressure, and the humidity was not corrected with integration over height.
- Missing values at other levels raise an error also with integration over height. Before, they were interpolated.

### Parameters

| 0.2.0 | 0.3.0 |
|-------|-------|
| `nwm_path` | `nwm_pressure_level_path` |
| `surface_path` | `nwm_single_level_path` |
| `interp_to_site=True` (default) | `output_mode="point"` (default) |
| `interp_to_site=False` | `output_mode="vertical_profile"` |
| `vertical_coordinate` | `integration_level`, with the same values `"pressure"` (default) and `"height"` |

The old names raise a `TypeError`.

## 0.2.0

**Default results change.** ZTD is about 3 mm smaller on average for ERA5 (37 levels), and can change by more than 1 cm at individual sites for data with 13 or 14 pressure levels, such as ECMWF open data. Results of 0.1.0 on pressure levels cannot be reproduced with options of this version; install 0.1.0 if they are needed:

```bash
pip install git+https://github.com/akiko-keyio/trop-nwm@f4133a865a368302a3bb60ea11148b0a698708a3
```

### Changed

- On pressure levels, ZTD is integrated over pressure instead of height, with the wet part exponential between levels.
- Humidity between pressure levels is corrected with total column water vapor (`tcwv`), if the data contain `sp` and `tcwv` (`tcwv_humidity_correction`, `surface_path`).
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
| `batch_size` | removed; set automatically |

All parameters except `nwm_path` and `location` must be passed by name. Removed names raise a `TypeError`.

### Fixed

- Stations east of a regional grid were silently interpolated between its last and first meridian. They now raise an error, like all other stations outside the grid.
- Incomplete profiles raise an error that explains the cause.
