# Changelog

## 0.2.0

**Default results change.** ZTD is about 3 mm smaller on average for ERA5 (37 levels), and can change by more than 1 cm at individual sites for data with 13 or 14 pressure levels, such as ECMWF open data. To reproduce the results of 0.1.0:

```python
zg = ZTDNWMGenerator(
    nwm_path="era5_pl.nc",
    location=location,
    integration_method="simpson",
    resample_p=None,
    refractive_index_constants=(77.689, 71.2952, 375463.0),
)
```

### Changed

- ZTD is integrated over pressure, with the wet part exponential between levels (`integration_method="auto"`). `"simpson"` selects the previous integration over height.
- The default refractivity formula is Aparicio (2026) instead of Rueger (2002). ZTD is about 3 mm smaller. The previous constants `(77.689, 71.2952, 375463.0)` can still be passed.
- Incomplete profiles raise an error that explains the cause.

### Added

- Surface pressure (`sp`) and total column water vapor (`tcwv`) are used, where available, to correct the humidity between pressure levels (`constrain_tcwv`, `surface_path`, `resample_p`).
- `refractive_index_constants="rueger2002"` selects Rueger (2002) with `k1` corrected for the compressibility of dry air. ZTD is about 1.3 mm smaller than with the uncorrected constants.
- GRIB files that mix pressure levels, surface fields and ensemble members can be read directly.

`vertical_level="h"` with `resample_h` is available as before; only its default refractivity formula has changed.
