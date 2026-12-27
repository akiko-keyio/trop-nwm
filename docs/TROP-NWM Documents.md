# TROP-NWM Documents

## Overview

TROP-NWM computes Zenith Tropospheric Delay (ZTD) from three-dimensional numerical weather model (NWM) data. Input meteorological data can be obtained from the [ECMWF Climate Data Store](https://cds.climate.copernicus.eu/). The input file must contain:

- **Temperature** (`t`, K)
- **Geopotential** (`z`, m^2/s^2)
- **Specific humidity** (`q`, kg/kg)

on pressure levels with latitude, longitude, and time dimensions.

Two optional surface variables improve the accuracy by correcting the humidity between pressure levels (see [Humidity Correction Between Pressure Levels](#humidity-correction-between-pressure-levels)):

- **Surface pressure** (`sp`, Pa)
- **Total column water vapor** (`tcwv`, kg/m^2; `pwat` in GFS)

They are single-level fields. Full files of ECMWF open data and GFS already contain them. For ERA5, download them separately from the "ERA5 hourly data on single levels" dataset and pass them with `surface_path`.

NetCDF and GRIB files are supported. Reading GRIB requires `cfgrib`.

---

## ZTDNWMGenerator

### Constructor

```python
ZTDNWMGenerator(
    nwm_path,
    location=None,
    egm_type="egm96-5",
    vertical_level="pressure_level",
    n_jobs=-1,
    batch_size=100_000,
    horizontal_interpolation_method="linear",
    resample_h=(None, None, 50),
    interp_to_site=True,
    refractive_index_constants="aparicio2026",
    progress_mode="rich",
    time_batch_size=None,
    resample_p="auto",
    integration_method="auto",
    surface_path=None,
    constrain_tcwv="auto",
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `nwm_path` | str / Path | required | Path to the NWM meteorological data file |
| `location` | DataFrame | `None` | Station coordinates with `lat`, `lon`, `alt`, `site` columns. If `None`, computes ZTD on the original NWM grid |
| `egm_type` | str | `"egm96-5"` | Geoid model: `"egm96-5"` or `"egm2008-1"` |
| `vertical_level` | str | `"pressure_level"` | Vertical coordinate type (see [Numerical Integration](#numerical-integration-and-boundary-conditions)) |
| `n_jobs` | int | `-1` | Number of parallel workers. `-1` uses all CPUs |
| `batch_size` | int | `100_000` | Threshold for switching between vectorized and parallel processing |
| `horizontal_interpolation_method` | str | `"linear"` | Method passed to `scipy.interpolate.RegularGridInterpolator` |
| `resample_h` | tuple | `(None, None, 50)` | Height resampling parameters `(h_min, h_max, interval)` in meters. `None` values are auto-determined |
| `interp_to_site` | bool | `True` | `True`: output station ZTD. `False`: output full vertical profile |
| `refractive_index_constants` | tuple / str | `"aparicio2026"` | Refractivity formula: `"aparicio2026"`, `"rueger2002"`, or custom constants `(k1, k2, k3)` (see [Atmospheric Refractivity](#atmospheric-refractivity)) |
| `progress_mode` | str | `"rich"` | Progress display: `"rich"` (spinners/bars) or `"simple"` (logger.info) |
| `time_batch_size` | int / None | `None` | If set, splits the time dimension into batches of this size to reduce peak memory |
| `resample_p` | float / str / None | `"auto"` | Maximum spacing in $\ln p$ when inserting levels between the pressure levels. `None`: no levels are inserted |
| `integration_method` | str | `"auto"` | `"simpson"`: integrate over height. `"pressure"`: integrate over pressure (see [Numerical Integration](#numerical-integration-and-boundary-conditions)) |
| `surface_path` | str / Path | `None` | Path to a file with `sp` and `tcwv`. Not needed if `nwm_path` contains both |
| `constrain_tcwv` | bool / str | `"auto"` | Whether to correct the humidity between pressure levels with `tcwv` (see [Humidity Correction Between Pressure Levels](#humidity-correction-between-pressure-levels)) |

### Automatic Options

`integration_method`, `constrain_tcwv` and `resample_p` default to `"auto"` and are resolved from the data. The options in effect are written to the log:

- With `sp` and `tcwv`: integrate over pressure and correct the humidity between pressure levels.
- Without either of them: integrate over pressure only.

ECMWF open data (HRES and ENS) have only 13 or 14 levels, so `sp` and `tcwv` are recommended. The levels of ERA5 (37) and GFS are denser, and the two variables change ZTD by only about 1 mm.

With `vertical_level="h"`, Simpson's rule is always used and these three parameters have no effect.

```python
# Example: surface variables in a separate file
zg = ZTDNWMGenerator(nwm_path="ens_pl.nc", location=loc, surface_path="ens_sfc.nc")

# Example: same results as version 0.1.0
zg = ZTDNWMGenerator(
    nwm_path="era5_pl.nc",
    location=loc,
    integration_method="simpson",
    resample_p=None,
    refractive_index_constants=(77.689, 71.2952, 375463.0),
)
```

### run()

Execute the ZTD computation pipeline.

**Returns** a `DataFrame` with columns:

| Column | Type | Description |
|--------|------|-------------|
| `time` | datetime64 | Timestamp |
| `site` | str | Station identifier |
| `ztd` | float | Zenith tropospheric delay (mm) |

When `interp_to_site=False`, an additional `h` column (height in meters) is included. Levels inserted by `resample_p="auto"` are not part of the output.

For ensemble products (e.g., EDA with multiple members), the output includes an additional `number` column identifying each ensemble member. 

**Raises** `ValueError` if the final result contains NaN values.

---

## Computational Methodology

### Height System Conversion

NWM data provides geopotential, which must be converted to ellipsoidal height. The conversion path is:

$$
\Phi \text{ (geopotential)} \to H_{gp} \text{ (geopotential height)} \to H \text{ (orthometric height)} \to h \text{ (ellipsoidal height)}
$$

| Symbol | Name | Unit | Description |
|--------|------|------|-------------|
| $\Phi$ | Geopotential | m^2/s^2 | NWM raw variable `z` |
| $H_{gp}$ | Geopotential height | m | IFS definition: $H_{gp} = \Phi / g_0$ |
| $H$ | Orthometric height | m | Height above the geoid |
| $h$ | Ellipsoidal height | m | Height above the WGS84 ellipsoid |

**Step 1**: Geopotential to geopotential height (ECMWF, 2021):

$$
H_{gp} = \frac{\Phi}{g_0}
$$

**Step 2**: Geopotential height to orthometric height (Mahoney, 2001):

$$
H = \frac{R(\varphi) \cdot H_{gp}}{\dfrac{g(\varphi)}{g_0} \cdot R(\varphi) - H_{gp}}
$$

where:

$$
g(\varphi) = g_e \cdot \frac{1 + k \sin^2\varphi}{\sqrt{1 - e^2 \sin^2\varphi}}, \quad R(\varphi) = \frac{a}{1 + f + m - 2f \sin^2\varphi}
$$

| Constant | Value | Description | Source |
|----------|-------|-------------|--------|
| $g_0$ | 9.80665 m/s^2 | WMO standard gravity | ECMWF (2021) |
| $g_e$ | 9.7803253359 m/s^2 | WGS84 equatorial gravity | Mahoney (2001) |
| $k$ | 1.931853 x 10^-3 | Somigliana constant | Mahoney (2001) |
| $e$ | 0.081819 | WGS84 first eccentricity | Mahoney (2001) |
| $a$ | 6378137.0 m | WGS84 semi-major axis | Mahoney (2001) |
| $f$ | 0.003352811 | WGS84 flattening | Mahoney (2001) |
| $m$ | 0.003449787 | WGS84 gravity ratio | Mahoney (2001) |

**Step 3**: Orthometric to ellipsoidal height:

$$
h = H + N
$$

where $N$ is the geoid undulation from the EGM96 model, consistent with the ECMWF IFS model definition.

### Water Vapor Pressure

Water vapor pressure $e$ is computed from specific humidity $q$ and pressure $p$:

$$
e = \frac{q \cdot p}{\epsilon + (1 - \epsilon) \cdot q}
$$

where $\epsilon = R_d / R_v \approx 0.622$ is the ratio of dry air to water vapor gas constants.

### Humidity Correction Between Pressure Levels

Pressure-level data give the specific humidity only at the levels. Adjacent levels can be more than 1 km apart. A moist or dry layer between them is not recorded, and humidity there can only be interpolated. With 14 levels, the resulting ZTD error is about 6 mm in summer.

Total column water vapor `tcwv` is integrated by the NWM over all model levels and therefore includes the water vapor between the pressure levels. If the data contain `sp` and `tcwv`, they are used to correct the humidity between the levels, which reduces the error to about 1 mm. Without them this step is skipped.

**Step 1**: Insert levels between the original pressure levels to obtain a first estimate $q_b$ of the specific humidity.

- The levels are equally spaced in $\ln p$, by no more than `resample_p`. $\ln p$ is approximately linear in height; the default of 0.05 is about 400 m. A smaller spacing changes ZTD by less than 0.1 mm.
- Temperature $T$ is interpolated linearly in $\ln p$. Specific humidity decreases approximately exponentially with height, so $\ln q$ is interpolated linearly.

**Step 2**: Correct the humidity at the inserted levels so that the column equals `tcwv`:

$$
q = q_b \exp(\lambda \phi), \quad \frac{1}{g_0} \int_0^{p_s} q \thinspace dp = \text{tcwv}
$$

The exponential form keeps $q$ positive. $\phi$ sets how the correction is distributed vertically, and $\lambda$ sets its size. Infinitely many distributions match `tcwv`. Following constrained variational analysis (Zhang and Lin, 1997), the one that varies most smoothly with $x = \ln p$ is used, so that no structure is introduced that the data do not contain. To first order it satisfies:

$$
\frac{d^2 \phi}{dx^2} = -\frac{q_b \thinspace p}{g_0}, \quad \phi = 0 \text{ at the original levels}
$$

- Humidity at the original levels is model output and is kept, so $\phi$ is 0 there.
- $\phi$ is larger in thick and moist layers, which is also where the interpolation error is largest.
- `tcwv` only includes water vapor above the surface, so layers below the surface are not corrected.

Each profile has a single unknown $\lambda$, solved iteratively from the integral above. The corrected humidity is limited to saturation, with the saturation vapor pressure (Buck, 1981; ECMWF, 2021):

$$
e_{sat} = 6.1121 \exp\left(17.502 \thinspace \frac{T - 273.16}{T - 32.19}\right)
$$

**Step 3**: Compute the heights of the inserted levels from the hydrostatic equation, scaled to the original layer thickness so that the heights of the original levels are kept.

`sp` and `tcwv` must come from the same product, time and grid as the pressure-level data.

### Atmospheric Refractivity

Total refractivity is the sum of hydrostatic and non-hydrostatic (wet) components:

$$
N = N_h + N_w
$$

The formula is selected by the `refractive_index_constants` parameter.

**`"aparicio2026"`** (default; Aparicio, 2026): computed from the densities of dry air $\rho_d$ and water vapor $\rho_w$, with coefficients from laboratory measurements.

$$
\rho_d = \frac{p - e}{R_d T}, \quad \rho_w = \frac{e}{R_v T}, \quad \rho_m = \rho_d + \rho_w
$$

$$
N_h = c A_d \rho_m, \quad N_w = c (A_w - A_d) \rho_w, \quad c = 1 + \frac{10^{-6}}{6} (A_d \rho_d + A_w \rho_w)
$$

$$
A_d = 222.662 + 0.097 \tau, \quad A_w = 6703.5 + 6393.5 \tau, \quad \tau = \frac{273.15}{T} - 1
$$

where $\rho_m$ is the moist air density. Densities are in kg/m^3, $e$ and $p$ in Pa.

**`"rueger2002"`** (Rueger, 2002): computed from pressure and temperature.

$$
N_h = k_1 Z_d R_d \rho_m, \quad N_w = k_2' \frac{e}{T} + k_3 \frac{e}{T^2}, \quad k_2' = k_2 - k_1 Z_d \frac{R_d}{R_v}
$$

where $Z_d$ is the compressibility factor of dry air, i.e. the density of an ideal gas divided by the density of real air at the same temperature and pressure (Owens, 1967; Kleijer, 2004):

$$
Z_d^{-1} = 1 + p_d \left(57.90 \times 10^{-8} - \frac{9.4581 \times 10^{-4}}{T} + \frac{0.25844}{T^2}\right)
$$

where $p_d$ is in hPa and $T$ in K.

$k_1$ refers to the density of real air, whereas the integration uses the ideal gas density, so $k_1$ is multiplied by $Z_d$ to be consistent with it. $Z_d$ is evaluated at the standard state to which $k_1$ refers (273.15 K, 1013.25 hPa), which gives $Z_d = 1 / 1.000588$ (Healy, 2009). Without this correction ZTD would be about 1.3 mm too large.

| Constant | Value | Unit | Source |
|----------|-------|------|--------|
| $k_1$ | 77.689 | K/hPa | Rueger (2002) |
| $k_2$ | 71.2952 | K/hPa | Rueger (2002) |
| $k_3$ | 375463 | K^2/hPa | Rueger (2002) |
| $R_d$ | 287.0597 | J/(kg K) | ECMWF (2021) |
| $R_v$ | 461.5250 | J/(kg K) | ECMWF (2021) |

With this correction, ZTD from Rueger (2002) is still about 1.5 mm larger than with the default formula, because the two are based on different laboratory data.

**Custom constants `(k1, k2, k3)`**: same formula as `"rueger2002"`, but without the correction for compressibility, i.e. $Z_d = 1$.

```python
# Example: Bevis et al. (1994) constants (k1, k2, k3)
custom = (77.60, 70.40, 373900.0)
zg = ZTDNWMGenerator(nwm_path="data.nc", location=loc, refractive_index_constants=custom)
```

### Numerical Integration and Boundary Conditions

ZTD is the sum of numerical integration through model layers and a top-level boundary condition:

$$
\text{ZTD}(h) = 10^{-6} \int_h^{h_{top}} N \thinspace dh + \text{ZTD}_{top}
$$

The integration grid depends on the `vertical_level` setting:

- `"pressure_level"`: Uses the pressure levels as integration nodes, including those inserted in the step above.
- `"h"`: Resamples meteorological parameters to a uniform ellipsoidal height grid (with `resample_h` spacing) before integration. This mode requires vertical interpolation and extrapolation of meteorological parameters.

The method is set by `integration_method`:

**`"simpson"`**: integrates over height with Simpson's rule. The rule assumes that $N$ varies as a parabola between nodes, while $N$ decreases approximately exponentially with height. The error is significant for widely spaced nodes and can exceed 1 cm with 14 levels.

**`"pressure"`** (default on pressure levels): the hydrostatic equation $dh = -dp / (\rho_m g)$ turns the integral over height into an integral over pressure:

$$
\text{ZTD} = 10^{-6} \int_{p_{top}}^{p} \frac{N_h + N_w}{\rho_m \thinspace g} \thinspace dp + \text{ZTD}_{top}
$$

The two components vary differently within a layer and are integrated separately:

- Hydrostatic: $N_h$ is proportional to $\rho_m$, so their ratio is almost constant and only the slow change of gravity $g$ with height remains. The integrand is taken as linear in $\ln p$, which is accurate even for thick layers.
- Wet: water vapor decreases approximately exponentially with height, so $y = 10^{-6} N_w \thinspace p / (\rho_m g)$ is assumed to vary exponentially with $\ln p$ within a layer, which gives

$$
\Delta \text{ZWD} = \frac{y_{i+1} - y_i}{\ln y_{i+1} - \ln y_i} \cdot \ln \frac{p_{i+1}}{p_i}
$$

Gravity at orthometric height $H$ follows from $g(\varphi)$ and $R(\varphi)$ of the height conversion:

$$
g = g(\varphi) \cdot \left(\frac{R(\varphi)}{R(\varphi) + H}\right)^2
$$

Data with missing values below the surface cannot be used with `"pressure"`; set `vertical_level="h"` instead.

The top-level ZTD uses the Davis-modified Saastamoinen model for hydrostatic delay:

$$
\text{ZTD}_{top} = \text{ZHD} = \frac{0.0022768 \cdot p}{1 - 0.00266 \cos(2\varphi) - 0.00028 \cdot h \times 10^{-3}}
$$

where $p$ is pressure (hPa), $\varphi$ is latitude (rad), and $h$ is ellipsoidal height (m).

### Meteorological Parameter Extrapolation

When `vertical_level="h"`, meteorological parameters $(T, p, e)$ are resampled from the original pressure levels to a uniform height grid $h_k$.

**Interpolation** ($h_k \ge h_{bottom}$):

- Pressure $p$ and water vapor pressure $e$: log-linear interpolation (exponential height dependence)
- Temperature $T$: linear interpolation

**Extrapolation** ($h_k < h_{bottom}$, below model bottom):

- Water vapor pressure: held constant at bottom-level value

$$
e = e_{bottom}
$$

- Temperature: standard lapse rate of 6.5 K/km (WMO, 2024)

$$
T = T_{bottom} + 0.0065 \cdot (h_{bottom} - h_k)
$$

- Pressure: barometric formula with virtual temperature (WMO, 2024)

$$
p = p_{bottom} \cdot \exp\left(\frac{g_0 \cdot (h_{bottom} - h_k)}{R_d \cdot T_{mv}}\right)
$$

where the mean virtual temperature is:

$$
T_{mv} = 0.5(T_{bottom} + T) + 0.12 \cdot e_{bottom}
$$

### ZTD Vertical Interpolation and Extrapolation

After numerical integration, a three-dimensional ZTD field is available at all station coordinates and height levels. When `interp_to_site=True`, ZTD is interpolated or extrapolated to exact station altitudes.

**Interpolation** (station within model grid, $h_{site} \ge h_{bottom}$):

Let $h_i$ and $h_{i+1}$ be the height levels that bound the station, and $w = (h_{site} - h_i) / (h_{i+1} - h_i)$.

- With `"simpson"`, log-linear interpolation is used:

$$
\ln \text{ZTD}(h_{site}) = \ln \text{ZTD}_i + w \cdot \left( \ln \text{ZTD}_{i+1} - \ln \text{ZTD}_i \right)
$$

- With `"pressure"`, cubic Hermite interpolation is used. The rate of change of ZTD with height is $-10^{-6} N$ and is known at both levels. Using it together with ZTD at both levels is more accurate for thick layers:

$$
\text{ZTD}(h_{site}) = (1 + 2w)(1 - w)^2 \text{ZTD}_i + w^2 (3 - 2w) \text{ZTD}_{i+1} - 10^{-6} (h_{i+1} - h_i) \left[ w (1 - w)^2 N_i - w^2 (1 - w) N_{i+1} \right]
$$

**Extrapolation** (station below model bottom, $h_{site} < h_{bottom}$):

1. Extrapolate bottom-level meteorological parameters to site height using WMO guidelines (see above).
2. Compute site-level refractivity $N_{site}$.
3. Add trapezoidal delay increment:

$$
\Delta \text{ZTD} = 10^{-6} \cdot \frac{N_{bottom} + N_{site}}{2} \cdot (h_{bottom} - h_{site})
$$

$$
\text{ZTD}_{site} = \text{ZTD}_{bottom} + \Delta \text{ZTD}
$$

---

## References

- Aparicio, J. M. (2026). An update to the expression of atmospheric refractivity for GNSS signals. *Atmospheric Measurement Techniques*, 19, 5135-5155. https://doi.org/10.5194/amt-19-5135-2026
- ECMWF (2021). *IFS documentation CY47R3 -- Part IV: Physical processes*. Chapter 12.
- Mahoney, M. J. (2001). A discussion of various measures of altitude. *NASA Jet Propulsion Laboratory*.
- Rueger, J. M. (2002). Refractive index formulae for radio waves. *Proceedings of the FIG XXII International Congress*.
- Buck, A. L. (1981). New equations for computing vapor pressure and enhancement factor. *Journal of Applied Meteorology*, 20, 1527-1532.
- Zhang, M. H., & Lin, J. L. (1997). Constrained variational analysis of sounding data based on column-integrated budgets of mass, heat, moisture, and momentum: Approach and application to ARM measurements. *Journal of the Atmospheric Sciences*, 54(11), 1503-1524.
- Davis, J. L., et al. (1985). Geodesy by radio interferometry: Effects of atmospheric modeling errors on estimates of baseline length. *Radio Science*, 20(6).
- Owens, J. C. (1967). Optical refractive index of air: Dependence on pressure, temperature and composition. *Applied Optics*, 6(1), 51-59.
- Kleijer, F. (2004). *Troposphere modeling and filtering for precise GPS leveling*. Publications on Geodesy 56, Netherlands Geodetic Commission. https://doi.org/10.54419/qz77xn
- Healy, S. (2009). *Refractivity coefficients used in the assimilation of GPS radio occultation measurements*. GRAS SAF Report 09.
- World Meteorological Organization. (2024). *Guide to Instruments and Methods of Observation: Volume I -- Measurement of Meteorological Variables* (WMO-No. 8, 2024 ed.). Geneva, Switzerland: WMO.
