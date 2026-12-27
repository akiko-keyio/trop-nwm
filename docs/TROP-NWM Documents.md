# TROP-NWM Documents

## Overview

TROP-NWM computes Zenith Tropospheric Delay (ZTD) from three-dimensional numerical weather model (NWM) data. Input meteorological data can be obtained from the [ECMWF Climate Data Store](https://cds.climate.copernicus.eu/). The input file must contain:

- **Temperature** (`t`, K)
- **Geopotential** (`z`, m^2/s^2)
- **Specific humidity** (`q`, kg/kg)

on pressure levels with latitude, longitude, and time dimensions.

Two optional surface variables improve the accuracy, above all for data with few pressure levels (see [Column Water Vapor Constraint](#column-water-vapor-constraint)):

- **Surface pressure** (`sp`, Pa)
- **Total column water vapor** (`tcwv`, kg/m^2; `pwat` in NCEP products)

These are single-level fields, not pressure-level fields. Full files of ECMWF open data and GFS already contain them. For ERA5 they are part of the "ERA5 hourly data on single levels" dataset and are passed with `surface_path`.

NetCDF and GRIB files are supported. A GRIB file may contain all variables, pressure levels and ensemble members together; other variables are ignored. Reading GRIB requires `cfgrib`.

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
| `resample_p` | float / str / None | `"auto"` | Maximum spacing in $\ln p$ after inserting levels between the original pressure levels; 0.05 is about 5% in pressure or 400 m in height. `None`: original levels only |
| `integration_method` | str | `"auto"` | `"simpson"`: integrate over height. `"pressure"`: integrate over pressure (see [Numerical Integration](#numerical-integration-and-boundary-conditions)) |
| `surface_path` | str / Path | `None` | Path to a file with `sp` and `tcwv` on the same grid, times and members. Not needed if `nwm_path` contains both |
| `constrain_tcwv` | bool / str | `"auto"` | `True`: adjust humidity between the original levels to match `tcwv` |

### Automatic Options

Options set to `"auto"` are resolved from the vertical levels and variables of the dataset. The options in effect are written to the log.

| Dataset | `integration_method` | `constrain_tcwv` | `resample_p` |
|---------|----------------------|------------------|--------------|
| With `sp` and `tcwv` | `"pressure"` | `True` | `0.05` |
| Without `sp` or `tcwv` | `"pressure"` | `False` | `None` |
| Any, with `vertical_level="h"` | `"simpson"` | `False` | `None` |

For ERA5 (37 levels) and GFS, `sp` and `tcwv` change ZTD by about 1 mm. For ECMWF open data (HRES and ENS, 13 or 14 levels) they are needed for the best accuracy; a warning is logged if they are missing.

Any option can be set explicitly:

```python
# Example: ECMWF open data with surface variables in a separate file
zg = ZTDNWMGenerator(nwm_path="ens_pl.nc", location=loc, surface_path="ens_sfc.nc")

# Example: settings that reproduce the results before the automatic options
zg = ZTDNWMGenerator(
    nwm_path="era5_pl.nc",
    location=loc,
    integration_method="simpson",
    resample_p=None,
    refractive_index_constants="rueger2002",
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

### Atmospheric Refractivity

Total refractivity is the sum of hydrostatic and non-hydrostatic (wet) components:

$$
N = N_h + N_w
$$

The hydrostatic component is proportional to the moist air density $\rho_m$. The formula is selected by the `refractive_index_constants` parameter.

**`"aparicio2026"`** (default): refractivity is computed from the densities of dry air $\rho_d$ and water vapor $\rho_w$ in kg/m^3 (Aparicio, 2026):

$$
N = N_0 \left(1 + \frac{10^{-6}}{6} N_0\right), \quad N_0 = A_d \thinspace \rho_d + A_w \thinspace \rho_w
$$

$$
A_d = 222.662 + 0.097 \tau, \quad A_w = 6703.5 + 6393.5 \tau, \quad \tau = \frac{273.15}{T} - 1
$$

with $N_h \propto A_d (\rho_d + \rho_w)$ and $N_w \propto (A_w - A_d) \rho_w$. The dry air coefficient follows from the laboratory polarizabilities of N2, O2, Ar and CO2 (Schmidt and Moldover, 2003) and the atmospheric composition of 2026. It depends slightly on the composition: with that of 2000, ZTD differs by less than 0.1 mm.

**`"rueger2002"` or custom constants** $(k_1, k_2, k_3)$:

$$
N_h = k_1 R_d \rho_m, \quad N_w = k_2' \frac{e}{T} + k_3 \frac{e}{T^2}, \quad k_2' = k_2 - k_1 \frac{R_d}{R_v}
$$

| Constant | `"rueger2002"` | Unit | Source |
|----------|----------------|------|--------|
| $k_1$ | 77.689 | K/hPa | Rueger (2002) |
| $k_2$ | 71.2952 | K/hPa | Rueger (2002) |
| $k_3$ | 375463 | K^2/hPa | Rueger (2002) |
| $R_d$ | 287.0597 | J/(kg K) | ECMWF (2021) |
| $R_v$ | 461.5250 | J/(kg K) | ECMWF (2021) |

```python
# Example: Bevis et al. (1994) constants (k1, k2, k3)
custom = (77.60, 70.40, 373900.0)
zg = ZTDNWMGenerator(nwm_path="data.nc", location=loc, refractive_index_constants=custom)
```

With the constants of Rueger (2002), ZTD is about 3 mm larger than with the default formula, because the dry air refractivity per unit density is 0.16% higher. There are two reasons:

- About 0.06%: $k_1$ was measured in real air, while the density here follows from the ideal gas law. At the same temperature and pressure, real air is about 0.06% denser than an ideal gas.
- About 0.10%: the two formulas are based on different laboratory data.

### Numerical Integration and Boundary Conditions

ZTD is the sum of numerical integration through model layers and a top-level boundary condition:

$$
\text{ZTD}(h) = 10^{-6} \int_h^{h_{top}} N \thinspace dh + \text{ZTD}_{top}
$$

The integration grid depends on the `vertical_level` setting:

- `"pressure_level"`: Uses the original model pressure levels as integration nodes directly.
- `"h"`: Resamples meteorological parameters to a uniform ellipsoidal height grid (with `resample_h` spacing) before integration. This mode requires vertical interpolation and extrapolation of meteorological parameters.

The integration method depends on the `integration_method` setting:

- `"simpson"`: Integrates $N$ over height using Simpson's rule. The error grows with level spacing, since $N$ decreases exponentially rather than parabolically with height.
- `"pressure"`: Integrates over pressure using the hydrostatic equation $dp = -\rho_m g \thinspace dh$:

$$
\text{ZTD} = 10^{-6} \int_{p_{top}}^{p} \frac{N_h + N_w}{\rho_m \thinspace g(\varphi, H)} \thinspace dp + \text{ZTD}_{top}
$$

For the `"pressure"` method, the two components are integrated separately in each layer:

- Hydrostatic: $N_h / \rho_m$ is nearly constant, so the delay depends on the air mass and gravity only, not on the temperature between levels. The integrand is linear in $\ln p$ within a layer, because gravity is nearly linear in height.
- Wet: the integrand $y = 10^{-6} N_w \thinspace p / (\rho_m g)$ is assumed to vary exponentially with $\ln p$, which gives the layer delay

$$
\Delta \text{ZWD} = \frac{y_{i+1} - y_i}{\ln y_{i+1} - \ln y_i} \cdot \ln \frac{p_{i+1}}{p_i}
$$

Gravity at orthometric height $H$ is $g(\varphi, H) = g(\varphi) \cdot \left(\dfrac{R(\varphi)}{R(\varphi) + H}\right)^2$, consistent with the height conversion above.

This method requires complete profiles. For data with masked levels below the surface, use `vertical_level="h"`.

The top-level ZTD uses the Davis-modified Saastamoinen model for hydrostatic delay:

$$
\text{ZTD}_{top} = \text{ZHD} = \frac{0.0022768 \cdot p}{1 - 0.00266 \cos(2\varphi) - 0.00028 \cdot h \times 10^{-3}}
$$

where $p$ is pressure (hPa), $\varphi$ is latitude (rad), and $h$ is ellipsoidal height (m).

### Column Water Vapor Constraint

Products with few pressure levels do not contain the humidity variation between adjacent levels. The total column water vapor `tcwv` is integrated by the NWM over all model levels and therefore includes it. With `constrain_tcwv=True`, humidity between the original levels is adjusted to match `tcwv`.

**Known quantities**: the humidity $q_i$ at the original levels, and by definition of `tcwv`, with surface pressure $p_s$ (`sp`):

$$
\frac{1}{g_0} \int_0^{p_s} q \thinspace dp = \text{tcwv}
$$

**Step 1**: Insert levels between the original levels so that the spacing in $x = \ln p$ does not exceed `resample_p`. The first guess $q_b$ and the temperature $T$ are obtained by interpolating $\ln q$ and $T$ linearly in $x$.

**Step 2**: These conditions do not determine the profile uniquely. Following the principle of constrained variational analysis (Zhang and Lin, 1997), the smallest adjustment that satisfies them is used. With $\delta(x) = \ln(q / q_b)$:

$$
\min_\delta \int \left(\frac{d\delta}{dx}\right)^2 dx \quad \text{subject to} \quad \delta(x_i) = 0, \quad \frac{1}{g_0} \int_0^{p_s} q_b \thinspace e^{\delta} \thinspace dp = \text{tcwv}
$$

The Euler-Lagrange equation with Lagrange multiplier $\lambda$, to first order in $\delta$, is:

$$
\frac{d^2 \delta}{dx^2} = -\lambda \frac{q_b \thinspace p}{g_0} \quad (p \le p_s), \qquad \frac{d^2 \delta}{dx^2} = 0 \quad (p > p_s)
$$

The solution is $\delta = \lambda \phi(x)$, where $\phi$ follows from integrating $q_b \thinspace p / g_0$ twice within each layer. It has these properties:

- Humidity at the original levels is unchanged.
- In a layer with constant $q_b \thinspace p$, $\phi \propto s(1 - s)$, where $s$ is the relative position in the layer. The adjustment is larger in thick and moist layers.
- Layers below the surface are not adjusted.
- $q$ is always positive.

**Step 3**: Solve $\lambda$ from the column condition with Newton's method. Humidity is limited to saturation over liquid water (Buck, 1981; ECMWF, 2021):

$$
e_{sat} = 6.1121 \exp\left(17.502 \thinspace \frac{T - 273.16}{T - 32.19}\right)
$$

**Step 4**: Compute heights of the inserted levels from the hydrostatic equation, scaled to the original layer thickness.

The constraint recovers the column, not the exact vertical distribution, to which ZTD is less sensitive. For dense levels the effect on ZTD is small. `sp` and `tcwv` must come from the same product, time and grid as the pressure-level data. A warning is logged if `tcwv` cannot be matched.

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

Log-linear interpolation between bounding height levels $h_i$ and $h_{i+1}$:

$$
\ln \text{ZTD}(h_{site}) = \ln \text{ZTD}_i + \frac{h_{site} - h_i}{h_{i+1} - h_i} \cdot \left( \ln \text{ZTD}_{i+1} - \ln \text{ZTD}_i \right)
$$

With `integration_method="pressure"`, cubic Hermite interpolation is used instead, with the slope given by refractivity: $d\text{ZTD}/dh = -10^{-6} N$.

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
- Schmidt, J. W., & Moldover, M. R. (2003). Dielectric permittivity of eight gases measured with cross capacitors. *International Journal of Thermophysics*, 24, 375-403.
- Buck, A. L. (1981). New equations for computing vapor pressure and enhancement factor. *Journal of Applied Meteorology*, 20, 1527-1532.
- Zhang, M. H., & Lin, J. L. (1997). Constrained variational analysis of sounding data based on column-integrated budgets of mass, heat, moisture, and momentum: Approach and application to ARM measurements. *Journal of the Atmospheric Sciences*, 54(11), 1503-1524.
- Davis, J. L., et al. (1985). Geodesy by radio interferometry: Effects of atmospheric modeling errors on estimates of baseline length. *Radio Science*, 20(6).
- World Meteorological Organization. (2024). *Guide to Instruments and Methods of Observation: Volume I -- Measurement of Meteorological Variables* (WMO-No. 8, 2024 ed.). Geneva, Switzerland: WMO.
