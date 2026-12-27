# Changelog

## 0.2.0

**Default results change.** ZTD is about 3 mm smaller on average for ERA5 (37 levels), and can change by more than 1 cm at individual sites for data with 13 or 14 pressure levels, such as ECMWF open data. To reproduce the results of 0.1.0:

```python
zg = ZTDNWMGenerator(
    nwm_path="era5_pl.nc",
    location=location,
    integration_method="simpson",
    resample_p=None,
    refractive_index_constants="rueger2002",
)
```

### Changed

- ZTD is integrated over pressure, with the wet part exponential between levels (`integration_method="auto"`). `"simpson"` selects the previous integration over height.
- The default refractivity formula is Aparicio (2026) instead of Rueger (2002). ZTD is about 3 mm smaller. `refractive_index_constants="rueger2002"` selects the previous constants.
- Incomplete profiles raise an error that explains the cause.

### Added

- Surface pressure (`sp`) and total column water vapor (`tcwv`) are used, where available, to correct the humidity between pressure levels (`constrain_tcwv`, `surface_path`, `resample_p`).
- GRIB files that mix pressure levels, surface fields and ensemble members can be read directly.

`vertical_level="h"` with `resample_h` is available as before; only its default refractivity formula has changed.
