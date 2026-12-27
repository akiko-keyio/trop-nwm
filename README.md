# TROP-NWM

Python framework for computing Zenith Tropospheric Delay (ZTD) from various Numerical Weather Model (NWM) data.

## Features

- **Multi-product & multi-format**
  - Supports deterministic (ERA5, HRES, …) and ensemble (EDA, EPS) ECMWF products
  - Reads both GRIB and NetCDF via xarray IO backends, including GRIB files that mix pressure levels, surface fields and ensemble members

- **Multiple computation modes**
  - Integrate over pressure or over ellipsoidal height
  - Configurable refractivity constants and geoid models
  - Correct the humidity between pressure levels with total column water vapor, if available

- **Flexible output**
  - Compute ZTD on the native NWM grid or at any given location via physically meaningful interpolation/extrapolation
  - Optionally output full vertical ZTD profiles for in-depth analysis

- **Optimized for performance**
  - Fully vectorized NumPy computation
  - Parallel processing in threads
  - Optional time batches to reduce peak memory

## Installation

```bash
# Using uv (recommended)
uv sync

# Using pip
pip install -e .

# Only for GRIB files
pip install cfgrib
```

## Quick Start

```python
from trop_nwm import ZTDNWMGenerator
import pandas as pd

# Station coordinates
location = pd.DataFrame({
    "site": ["BJFS", "WUHN"],
    "lat": [39.6, 30.5],       # latitude (deg)
    "lon": [115.9, 114.4],     # longitude (deg)
    "alt": [87.4, 25.8],       # WGS84 ellipsoidal height (m)
})

zg = ZTDNWMGenerator(
    nwm_pressure_level_path="era5_pl_native_2023010100.nc",  # NWM file with t (K), z (m2/s2), q (kg/kg)
    location=location,
)
df = zg.run()
print(df)
```

| time | site | ztd (mm) |
|:-----|:-----|:---------|
| 2023-01-01 00:00:00 | BJFS | 2312.456 |
| 2023-01-01 00:00:00 | WUHN | 2398.123 |

Surface pressure (`sp`) and total column water vapor (`tcwv`) improve accuracy, above all for data with few pressure levels (e.g., ECMWF open data). They are used automatically if the pressure-level file contains them. If they are in a separate file:

```python
zg = ZTDNWMGenerator(
    nwm_pressure_level_path="ens_pl.nc",
    nwm_single_level_path="ens_sfc.nc",
    location=location,
)
```

For ensemble products (e.g., EDA), the output includes an additional `number` column identifying each ensemble member.

## Documentation

- [TROP-NWM Documents](docs/TROP-NWM%20Documents.md)
- [TROP-NWM 文档](docs/TROP-NWM%20文档.md)
