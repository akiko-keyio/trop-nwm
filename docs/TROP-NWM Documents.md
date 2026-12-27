# TROP-NWM Documents

## Overview

TROP-NWM computes Zenith Tropospheric Delay (ZTD) from three-dimensional numerical weather model (NWM) data.

### Input Data

| Data | Variable | Unit | ERA5 | HRES / ENS | GFS |
|------|----------|------|------|------------|-----|
| **Pressure-level data** (required) | Temperature | K | `t` | `t` | `t` |
| | Specific humidity | kg/kg | `q` | `q` | `q` |
| | Geopotential / geopotential height | m^2/s^2 / m | `z` | `gh` | `gh` |
| **Single-level data** (optional) | Surface pressure | Pa | `sp` | `sp` | `sp` |
| | Total column water vapor | kg/m^2 | `tcwv` | `tcwv` | `pwat` |
| **Number of pressure levels** | | | 37 | 14 | 33 |
| **Download** | | | [pressure levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels), [single levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) | [ECMWF open data](https://www.ecmwf.int/en/forecasts/datasets/open-data) | [NOMADS](https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl) |

The variable names in the table are recognized automatically. Single-level data are used to [correct the humidity between pressure levels](#humidity-correction-between-pressure-levels). The fewer the pressure levels, the larger the effect, so they are recommended for HRES and ENS.

If the single-level data are not in the same file as the pressure-level data (e.g. ERA5), pass them with `surface_path`.

---

## ZTDNWMGenerator

### Constructor

```python
ZTDNWMGenerator(
    nwm_path,
    location=None,
    surface_path=None,
    vertical_coordinate="pressure",
    resample_h=(None, None, 50),
    correct_humidity=True,
    horizontal_interpolation_method="linear",
    refractive_index_constants="aparicio2026",
    egm_type="egm96-5",
    interp_to_site=True,
    time_batch_size=None,
    progress_mode="rich",
)
```

All parameters except `nwm_path` and `location` must be passed by name.

### Parameters

**Input data**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `nwm_path` | str / Path | required | Path to the NWM meteorological data file |
| `location` | DataFrame | `None` | Station coordinates with `lat`, `lon`, `alt`, `site` columns. If `None`, vertical profiles on the original NWM grid are returned |
| `surface_path` | str / Path | `None` | Path to a file with `sp` and `tcwv`. Not needed if `nwm_path` contains both |

**Computation**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `vertical_coordinate` | str | `"pressure"` | `"pressure"`: integrate over pressure on the pressure levels. `"height"`: resample to equally spaced ellipsoidal heights and integrate over height (see [Numerical Integration](#numerical-integration-and-boundary-conditions)) |
| `resample_h` | tuple | `(None, None, 50)` | Only for `"height"`: ellipsoidal height grid `(lowest, highest, interval)` in meters. `None` values are auto-determined |
| `correct_humidity` | bool | `True` | Correct the humidity between pressure levels with `sp` and `tcwv` (see [Humidity Correction](#humidity-correction-between-pressure-levels)). No correction is made if the data do not contain both |
| `horizontal_interpolation_method` | str | `"linear"` | Method passed to `scipy.interpolate.RegularGridInterpolator` |
| `refractive_index_constants` | str / tuple | `"aparicio2026"` | Refractivity formula: `"aparicio2026"`, `"rueger2002"`, or custom constants `(k1, k2, k3)` (see [Atmospheric Refractivity](#atmospheric-refractivity)) |
| `egm_type` | str | `"egm96-5"` | Geoid model: `"egm96-5"` or `"egm2008-1"` |

**Output and execution**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `interp_to_site` | bool | `True` | `True`: output station ZTD. `False`: output full vertical profile |
| `time_batch_size` | int / None | `None` | If set, splits the time dimension into batches of this size to reduce peak memory |
| `progress_mode` | str | `"rich"` | Progress display: `"rich"` (spinners) or `"simple"` (log messages) |

```python
# Example: surface variables in a separate file
zg = ZTDNWMGenerator("ens_pl.nc", location, surface_path="ens_sfc.nc")

# Example: compute on ellipsoidal heights with a spacing of 50 m
zg = ZTDNWMGenerator("era5_pl.nc", location, vertical_coordinate="height", resample_h=(None, None, 50))
```

### run()

Execute the ZTD computation pipeline.

**Returns** a `DataFrame` with columns:

| Column | Type | Description |
|--------|------|-------------|
| `time` | datetime64 | Timestamp |
| `site` | str | Station identifier |
| `ztd` | float | Zenith tropospheric delay (mm) |

When `interp_to_site=False`, an additional `h` column (height in meters) is included. Levels inserted by the humidity correction are not part of the output.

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

**Problem**: pressure-level data give the specific humidity only at the levels, and adjacent levels can be more than 1 km apart. A moist or dry layer between two levels is not recorded. Humidity there can only be interpolated, so the integrated amount of water vapor is in error.

The figure shows an example (ERA5, Józefosław, Poland, 3 July 2026, 00 UTC, using only the 14 pressure levels of ECMWF open data). Between 700 and 850 hPa the actual humidity (black) is higher than the interpolated humidity (orange). Total water vapor is underestimated by 1.6 kg/m^2 and ZTD by 10.2 mm.

![Humidity between pressure levels](images/humidity_correction.png)

**Idea**: the NWM also provides total column water vapor `tcwv`, integrated over all model levels, which includes the water vapor between the pressure levels. The wet delay is approximately proportional to total water vapor, with about 6.4 mm per kg/m^2 (Bevis et al., 1994). ZTD is therefore nearly correct once the humidity between the levels is adjusted so that total water vapor equals `tcwv`.

After the correction (blue), total water vapor agrees with `tcwv` and the ZTD error is 0.2 mm. `tcwv` constrains only the total and cannot restore the actual vertical distribution, so the blue and black lines do not coincide.

For about 3000 stations in Europe in July 2026, compared with integration over all 137 model levels of ERA5, the RMS error of ZTD is:

| Pressure levels used | Not corrected | Corrected |
|------|------|------|
| 14 (ECMWF open data) | 5.6 mm | 1.1 mm |
| 37 (ERA5) | 1.3 mm | 1.0 mm |

**Computation**:

**Step 1**: Insert levels between the original pressure levels to obtain a first estimate $q_b$ of the specific humidity. Temperature $T$ is interpolated linearly in $\ln p$. Specific humidity decreases approximately exponentially with height, so $\ln q$ is interpolated linearly in $\ln p$. The spacing in $\ln p$ is at most 0.05, about 400 m in height; with a smaller spacing, ZTD changes by less than 0.1 mm (standard deviation).

**Step 2**: Adjust the humidity at the inserted levels so that total water vapor equals `tcwv`:

$$
q = q_b \exp(\lambda \phi), \quad \frac{1}{g_0} \int_0^{p_s} q \thinspace dp = \text{tcwv}
$$

where $p_s$ is the surface pressure `sp`. The exponential form keeps $q$ positive. $\phi$ determines how the adjustment is distributed vertically, and $\lambda$ determines its size.

Infinitely many distributions match `tcwv`. The principle of constrained variational analysis (Zhang and Lin, 1997) is followed: satisfy the column constraint with the smallest change to the original profile. Specifically, the adjustment that varies most smoothly with $x = \ln p$ is used, i.e. the one that minimizes $\int (\lambda \thinspace d\phi / dx)^2 dx$. The calculus of variations gives, to first order:

$$
\frac{d^2 \phi}{dx^2} = -\frac{q_b \thinspace p}{g_0}, \quad \phi = 0 \text{ at the original levels}
$$

- Humidity at the original levels is model output and is kept, so $\phi = 0$ there.
- $\phi$ is larger in thick and moist layers, which is also where most of the interpolation error occurs.
- `tcwv` includes only water vapor above the surface, so layers below the surface are not adjusted.

Each profile has a single unknown $\lambda$, solved iteratively from the integral constraint. The adjusted humidity is limited to saturation, with the saturation vapor pressure (Buck, 1981; ECMWF, 2021):

$$
e_{sat} = 6.1121 \exp\left(17.502 \thinspace \frac{T - 273.16}{T - 32.19}\right)
$$

where $e_{sat}$ is in hPa and $T$ in K.

**Step 3**: Compute the heights of the inserted levels from the hydrostatic equation, scaled to the original layer thickness so that the heights of the original levels are kept.

`sp` and `tcwv` must come from the same product, time and grid as the pressure-level data.

### Atmospheric Refractivity

Refractivity $N = 10^6 (n - 1)$, where $n$ is the refractive index, is the sum of a hydrostatic component $N_h$ and a non-hydrostatic (wet) component $N_w$ (Davis et al., 1985):

$$
N = N_h + N_w
$$

$N_h$ is proportional to the density of moist air $\rho_m$, so its integral depends only on pressure. The remaining part, due to water vapor, is $N_w$. Densities follow from the ideal gas law, as assumed by the NWM when it computes geopotential height:

$$
\rho_d = \frac{p - e}{R_d T}, \quad \rho_w = \frac{e}{R_v T}, \quad \rho_m = \rho_d + \rho_w
$$

where $\rho_d$ and $\rho_w$ are the densities of dry air and water vapor, and $R_d = 287.0597$ and $R_v = 461.5250$ J/(kg K) are the gas constants (ECMWF, 2021).

The formula is selected by `refractive_index_constants`:

| Option | Basis of the formula | ZTD relative to the default |
|------|------|------|
| `"aparicio2026"` (default) | Laboratory measurements of the gas molecules, computed directly from density | - |
| `"rueger2002"` | Average of several sets of measured refractivity, computed from pressure and temperature | about 1.5 mm larger |
| `(k1, k2, k3)` | Set by the user, same formula as `"rueger2002"` | depends on the constants |

#### `"aparicio2026"`

$$
N_h = c A_d \rho_m, \quad N_w = c (A_w - A_d) \rho_w
$$

$$
A_d = 222.662 + 0.097 \tau, \quad A_w = 6703.5 + 6393.5 \tau, \quad \tau = \frac{273.15}{T} - 1
$$

$$
c = 1 + \frac{10^{-6}}{6} (A_d \rho_d + A_w \rho_w)
$$

$A_d$ and $A_w$ are the refractivities per unit density of dry air and water vapor (m^3/kg). The water molecule has a permanent dipole moment, which makes its refractivity strongly temperature dependent, hence the large temperature term in $A_w$. $c$ is a second-order correction in density, about 1.00006 near the surface. The formula and the coefficients are from Aparicio (2026).

#### `"rueger2002"`

Rueger (2002) gives:

$$
N = k_1 \frac{p_d}{T} + k_2 \frac{e}{T} + k_3 \frac{e}{T^2}
$$

where $p_d = p - e$, $k_1 = 77.689$ K/hPa, $k_2 = 71.2952$ K/hPa, $k_3 = 375463$ K^2/hPa, and pressures are in hPa.

**Correction for compressibility**: the integration requires refractivity per unit density. $k_1$ was derived from the refractivity of real air, which is slightly denser than an ideal gas at the same temperature and pressure. $\rho_d$ above is the density of an ideal gas. To be consistent with it, $k_1$ is multiplied by the compressibility factor of dry air $Z_d$, the ratio of ideal gas density to real air density:

$$
k_1' = k_1 Z_d, \quad Z_d^{-1} = 1 + p_d \left(57.90 \times 10^{-8} - \frac{9.4581 \times 10^{-4}}{T} + \frac{0.25844}{T^2}\right)
$$

The formula for $Z_d$ is from Owens (1967), given as Eq. 4.31 in Kleijer (2004). As in Healy (2009), $Z_d$ is evaluated at the standard state (273.15 K, 1013.25 hPa), which gives 1 / 1.000588. The refractivity per unit density of dry air hardly varies with pressure and temperature, so correcting this one constant is sufficient. The correction reduces ZTD by about 1.3 mm.

**Separation into two components** (Davis et al., 1985):

$$
N_h = k_1' R_d \rho_m, \quad N_w = k_2' \frac{e}{T} + k_3 \frac{e}{T^2}, \quad k_2' = k_2 - k_1' \frac{R_d}{R_v}
$$

where $R_d \rho_m$ is in hPa/K.

#### Custom constants `(k1, k2, k3)`

Same formula as `"rueger2002"`, but without the correction for compressibility ($k_1' = k_1$), because some published constants already account for it, e.g. Thayer (1974).

```python
# Example: Bevis et al. (1994) constants (k1, k2, k3)
custom = (77.60, 70.40, 373900.0)
zg = ZTDNWMGenerator("data.nc", location, refractive_index_constants=custom)
```

### Numerical Integration and Boundary Conditions

ZTD is the sum of numerical integration through model layers and a top-level boundary condition:

$$
\text{ZTD}(h) = 10^{-6} \int_h^{h_{top}} N \thinspace dh + \text{ZTD}_{top}
$$

The vertical coordinate is selected by `vertical_coordinate`.

**`"pressure"`** (default): the pressure levels are the integration nodes, including those inserted by the humidity correction. The hydrostatic equation $dh = -dp / (\rho_m g)$ turns the integral over height into an integral over pressure:

$$
\text{ZTD} = 10^{-6} \int_{p_{top}}^{p} \frac{N_h + N_w}{\rho_m \thinspace g} \thinspace dp + \text{ZTD}_{top}
$$

Adjacent levels can be more than 1 km apart, so the accuracy depends on the variation assumed within a layer. The two components vary differently and are integrated separately:

- Hydrostatic: $N_h$ is proportional to $\rho_m$, so their ratio is almost constant and only the slow change of gravity $g$ with height remains. The integrand is taken as linear in $\ln p$, which is accurate even for thick layers.
- Wet: water vapor decreases approximately exponentially with height, so $y = 10^{-6} N_w \thinspace p / (\rho_m g)$ is assumed to vary exponentially with $\ln p$ within a layer, which gives

$$
\Delta \text{ZWD} = \frac{y_{i+1} - y_i}{\ln y_{i+1} - \ln y_i} \cdot \ln \frac{p_{i+1}}{p_i}
$$

Gravity at orthometric height $H$ follows from $g(\varphi)$ and $R(\varphi)$ of the height conversion:

$$
g = g(\varphi) \cdot \left(\frac{R(\varphi)}{R(\varphi) + H}\right)^2
$$

**`"height"`**: the meteorological parameters are resampled to the ellipsoidal height grid given by `resample_h` (see [Meteorological Parameter Extrapolation](#meteorological-parameter-extrapolation)) and integrated over height with Simpson's rule. Use it if:

- pressure levels below the surface have missing values, in which case `"pressure"` cannot be used, or
- ZTD profiles at the same ellipsoidal heights are needed for all stations.

Otherwise `"pressure"` is recommended, since it needs no resampling. On average, ZTD differs by less than 1 mm between the two coordinates.

The top-level ZTD uses the Davis-modified Saastamoinen model for hydrostatic delay:

$$
\text{ZTD}_{top} = \text{ZHD} = \frac{0.0022768 \cdot p}{1 - 0.00266 \cos(2\varphi) - 0.00028 \cdot h \times 10^{-3}}
$$

where $p$ is pressure (hPa), $\varphi$ is latitude (rad), and $h$ is ellipsoidal height (m).

### Meteorological Parameter Extrapolation

When `vertical_coordinate="height"`, meteorological parameters $(T, p, e)$ are resampled from the original pressure levels to a uniform height grid $h_k$.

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

Cubic Hermite interpolation is used. The rate of change of ZTD with height is $-10^{-6} N$ and is known at both levels. Using it together with ZTD at both levels is accurate also for thick layers:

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
- Bevis, M., et al. (1994). GPS meteorology: Mapping zenith wet delays onto precipitable water. *Journal of Applied Meteorology*, 33(3), 379-386.
- Buck, A. L. (1981). New equations for computing vapor pressure and enhancement factor. *Journal of Applied Meteorology*, 20, 1527-1532.
- Davis, J. L., et al. (1985). Geodesy by radio interferometry: Effects of atmospheric modeling errors on estimates of baseline length. *Radio Science*, 20(6), 1593-1607. https://doi.org/10.1029/RS020i006p01593
- ECMWF (2021). *IFS documentation CY47R3 -- Part IV: Physical processes*. Chapter 12.
- Healy, S. (2009). *Refractivity coefficients used in the assimilation of GPS radio occultation measurements*. GRAS SAF Report 09. https://rom-saf.eumetsat.int/general-documents/gsr/gsr_09.pdf
- Kleijer, F. (2004). *Troposphere modeling and filtering for precise GPS leveling*. Publications on Geodesy 56, Netherlands Geodetic Commission. https://doi.org/10.54419/qz77xn
- Mahoney, M. J. (2001). A discussion of various measures of altitude. *NASA Jet Propulsion Laboratory*.
- Owens, J. C. (1967). Optical refractive index of air: Dependence on pressure, temperature and composition. *Applied Optics*, 6(1), 51-59.
- Rueger, J. M. (2002). Refractive index formulae for radio waves. *Proceedings of the FIG XXII International Congress*. https://www.fig.net/resources/proceedings/fig_proceedings/fig_2002/Js28/JS28_rueger.pdf
- Thayer, G. D. (1974). An improved equation for the radio refractive index of air. *Radio Science*, 9(10), 803-807.
- World Meteorological Organization. (2024). *Guide to Instruments and Methods of Observation: Volume I -- Measurement of Meteorological Variables* (WMO-No. 8, 2024 ed.). Geneva, Switzerland: WMO.
- Zhang, M. H., & Lin, J. L. (1997). Constrained variational analysis of sounding data based on column-integrated budgets of mass, heat, moisture, and momentum: Approach and application to ARM measurements. *Journal of the Atmospheric Sciences*, 54(11), 1503-1524.
