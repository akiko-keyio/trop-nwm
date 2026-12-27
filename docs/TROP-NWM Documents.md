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

Single-level data are used for the [humidity correction](#humidity-correction) and are recommended for HRES and ENS, which have few pressure levels. If they are in a separate file, pass it with `nwm_single_level_path`.

---

## ZTDNWMGenerator

### Constructor

```python
ZTDNWMGenerator(
    nwm_pressure_level_path,
    location=None,
    *,
    nwm_single_level_path=None,
    output_mode="point",
    horizontal_interpolation_method="linear",
    egm_type="egm96-5",
    tcwv_humidity_correction=True,
    resample_p=0.05,
    refractive_index_constants="aparicio2026",
    integration_level="pressure",
    resample_h=(None, None, 50),
    n_jobs=-1,
    time_batch_size=None,
    progress_mode="rich",
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `nwm_pressure_level_path` | str / Path | required | Path to the NWM pressure-level data file |
| `nwm_single_level_path` | str / Path | `None` | Path to the NWM single-level data file, used for the humidity correction. Not needed if the file of `nwm_pressure_level_path` contains these variables |
| `location` | DataFrame | `None` | Locations at which ZTD is computed, with the columns `site` (name), `lat` (latitude, deg), `lon` (longitude, deg) and `alt` (ellipsoidal height, m). If `None`, computes the vertical ZTD profile at each NWM grid point |
| `output_mode` | str | `"point"` | Output: `"point"` gives ZTD at the given height, `"vertical_profile"` gives the vertical ZTD profile (see [run()](#run)) |
| `horizontal_interpolation_method` | str | `"linear"` | Method passed to `scipy.interpolate.RegularGridInterpolator` |
| `egm_type` | str | `"egm96-5"` | Geoid model: `"egm96-5"` or `"egm2008-1"` |
| `tcwv_humidity_correction` | bool | `True` | Correct the humidity between pressure levels with `tcwv` (see [Humidity Correction](#humidity-correction)). Not applied without single-level data |
| `resample_p` | float | `0.05` | Maximum spacing in $\ln p$ of the levels inserted between the pressure levels to correct the humidity. 0.05 is about 400 m (see [Humidity Correction](#humidity-correction)) |
| `refractive_index_constants` | str / tuple | `"aparicio2026"` | Refractivity formula: `"aparicio2026"`, `"rueger2002"`, or custom constants `(k1, k2, k3)` (see [Atmospheric Refractivity](#atmospheric-refractivity)) |
| `integration_level` | str | `"pressure"` | Vertical levels of the numerical integration: `"pressure"` for pressure levels, `"height"` for equally spaced heights (see [Numerical Integration](#numerical-integration-and-boundary-conditions)) |
| `resample_h` | tuple | `(None, None, 50)` | Height grid used with `integration_level="height"`: lowest height, highest height and interval (m). If the lowest or highest height is `None`, it is determined from the data (see [Meteorological Parameter Extrapolation](#meteorological-parameter-extrapolation)) |
| `n_jobs` | int | `-1` | Number of parallel threads. `-1` uses all CPUs |
| `time_batch_size` | int / None | `None` | If set, splits the time dimension into batches of this size to reduce peak memory |
| `progress_mode` | str | `"rich"` | Progress display: `"rich"` (spinners) or `"simple"` (logger.info) |

### run()

Execute the ZTD computation pipeline. Returns a `DataFrame`, whose content depends on the parameter `output_mode`. Raises `ValueError` if the result contains NaN values.

#### ZTD at given locations

With `output_mode="point"` (default), returns ZTD at the given latitude, longitude and height:

| Column | Type | Description |
|--------|------|-------------|
| `time` | datetime64 | Timestamp |
| `site` | str | Name of the location |
| `ztd` | float | Zenith tropospheric delay (mm) |

#### Vertical ZTD profile

With `output_mode="vertical_profile"`, returns ZTD at all height levels at the given latitude and longitude:

| Column | Type | Description |
|--------|------|-------------|
| `time` | datetime64 | Timestamp |
| `site` | str | Name of the location |
| `h` | float | Ellipsoidal height of the level (m) |
| `ztd` | float | Zenith tropospheric delay at this level (mm) |

#### Ensemble products

For data with several ensemble members (e.g., ENS, EDA), an additional `number` column gives the number of the ensemble member.

---

## Computational Methodology

The computation steps and the corresponding parameters, with their default settings:

| Step | Computation | Parameter |
|------|-------------|-----------|
| 1 | Horizontal interpolation of pressure-level data to the station coordinates | `horizontal_interpolation_method="linear"` |
| 2 | [Height system conversion](#height-system-conversion): geopotential to ellipsoidal height | `egm_type="egm96-5"` |
| 3 | [Water vapor pressure](#water-vapor-pressure) | - |
| 4 | [Humidity correction](#humidity-correction) between the pressure levels with total column water vapor | `tcwv_humidity_correction=True` |
| 5 | [Meteorological parameter extrapolation](#meteorological-parameter-extrapolation): resampling to a uniform height grid | `resample_h=(None, None, 50)`, only for `integration_level="height"` |
| 6 | [Atmospheric refractivity](#atmospheric-refractivity) | `refractive_index_constants="aparicio2026"` |
| 7 | [Numerical integration and boundary conditions](#numerical-integration-and-boundary-conditions): ZTD at all levels from refractivity | `integration_level="pressure"` |
| 8 | [ZTD vertical interpolation and extrapolation](#ztd-vertical-interpolation-and-extrapolation) to the given height | `output_mode="point"` |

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

where $N$ is the geoid undulation from the model set by the parameter `egm_type`. The default `egm_type="egm96-5"` (EGM96) is consistent with the ECMWF IFS model definition.

### Water Vapor Pressure

Water vapor pressure $e$ is computed from specific humidity $q$ and pressure $p$:

$$
e = \frac{q \cdot p}{\epsilon + (1 - \epsilon) \cdot q}
$$

where $\epsilon = R_d / R_v \approx 0.622$ is the ratio of dry air to water vapor gas constants.

### Humidity Correction

ZTD is most accurate when computed from model-level data. These data are large, and most public products provide only pressure-level data interpolated from the model levels: 37 levels for ERA5, 33 for GFS, and only 14 for HRES and ENS. With few levels, pressure-level data do not resolve the vertical variation of humidity, and the error of the wet delay increases.

`tcwv` is integrated by the model over all model levels and does not depend on the number of pressure levels. The wet delay is approximately proportional to total water vapor (Bevis et al., 1994). The humidity between the pressure levels is therefore corrected with `tcwv` as the constraint.

This step is applied with `tcwv_humidity_correction=True` (default) if `sp` and `tcwv` are provided.

**Step 1**: Insert levels between the pressure levels to represent the humidity between them. The spacing in $\ln p$ is at most `resample_p` (default 0.05, about 400 m). $T$ and $\ln q$ are interpolated linearly in $\ln p$, which gives the first estimate $q_b$.

**Step 2**: Adjust the humidity at the inserted levels so that total water vapor equals `tcwv`. The humidity at the original levels is given by the model and is kept. The adjusted humidity is:

$$
q = q_b \exp(\lambda \phi)
$$

The exponential form keeps humidity positive. $\phi$ determines how the adjustment is distributed over height, and the coefficient $\lambda$ determines its size.

$\lambda$ is solved from the definition of total water vapor, where $p_s$ is the surface pressure `sp`:

$$
\frac{1}{g_0} \int_0^{p_s} q \thinspace dp = \text{tcwv}
$$

Total water vapor alone does not determine $\phi$ uniquely. Constrained variational analysis (Zhang and Lin, 1997) is used: among all adjustments that give the required total, the one that varies most smoothly with height is taken, so that no vertical structure absent from the data is introduced. This gives the equation of $\phi$ (to first order), with the boundary condition that $\phi$ is 0 at the original levels:

$$
\frac{d^2 \phi}{dx^2} = -\frac{q_b \thinspace p}{g_0}, \quad x = \ln p
$$

The adjusted humidity is limited to saturation, computed from the saturation vapor pressure $e_{sat}$ in hPa (Buck, 1981):

$$
e_{sat} = 6.1121 \exp\left(17.502 \thinspace \frac{T - 273.16}{T - 32.19}\right)
$$

Layers below the surface do not contribute to total water vapor and are not adjusted.

**Step 3**: Compute the heights of the inserted levels. These levels have no geopotential data, so their heights are computed from the hydrostatic equation. The heights of the original levels are kept.

The figure shows an example with 14 pressure levels (ERA5, Józefosław, Poland, 2026-07-03 00 UTC). Before the correction, total water vapor is 1.6 kg/m^2 and ZTD 10.2 mm too small. After the correction, the ZTD error is 0.2 mm.

![Humidity correction](images/humidity_correction.png)

The table gives the RMS error of ZTD at about 3000 stations in Europe for 7 epochs in July 2026, relative to ZTD computed from ERA5 model-level data. The reference is integrated layer by layer from temperature, humidity and geopotential on the 137 model levels, with the pressure of each level computed from surface pressure and the hydrostatic equation. The 14 levels are selected from the 37 pressure levels of ERA5 and are the same as those of HRES and ENS.

| Pressure levels | Before correction | After correction |
|------|------|------|
| 14 | 5.6 mm | 1.1 mm |
| 37 | 1.3 mm | 1.0 mm |

### Meteorological Parameter Extrapolation

When `integration_level="height"`, meteorological parameters $(T, p, e)$ are resampled from the original pressure levels to a uniform height grid $h_k$. The lowest height, highest height and spacing of the grid are set by `resample_h=(h_min, h_max, interval)`.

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

### Atmospheric Refractivity

Atmospheric refractivity $N$ is caused by dry air and water vapor. For the computation of ZTD, it is separated into hydrostatic and non-hydrostatic (wet) components (Davis et al., 1985):

$$
N = N_h + N_w
$$

The hydrostatic component $N_h$ is proportional to the density of moist air $\rho_m$. The atmosphere is in hydrostatic equilibrium, so the integral of density over height is determined by pressure, and the hydrostatic delay can be computed accurately from pressure. The wet component $N_w$ is the remaining contribution of water vapor and depends on water vapor pressure and temperature.

The densities of dry air, water vapor and moist air are computed with the ideal gas law:

$$
\rho_d = \frac{p - e}{R_d T}, \quad \rho_w = \frac{e}{R_v T}, \quad \rho_m = \rho_d + \rho_w
$$

where $R_d = 287.0597$ J/(kg K) and $R_v = 461.5250$ J/(kg K) are the gas constants of dry air and water vapor (ECMWF, 2021).

The formula for $N_h$ and $N_w$ is selected by the parameter `refractive_index_constants`:

| Setting | Formula |
|---------|---------|
| `refractive_index_constants="aparicio2026"` (default) | [Aparicio (2026)](#aparicio-2026) |
| `refractive_index_constants="rueger2002"` | [Rueger (2002)](#rueger-2002) |
| `refractive_index_constants=(k1, k2, k3)` | [Custom constants](#custom-constants) |

The first two formulas are based on different laboratory measurements. ZTD with Rueger (2002) is about 1.5 mm larger.

#### Aparicio (2026)

Used with `refractive_index_constants="aparicio2026"` (default).

The refractivity of a gas is caused by the polarization of its molecules in the electromagnetic field and is approximately proportional to density. The formula therefore computes refractivity directly from the densities of dry air and water vapor:

$$
N = c \thinspace (A_d \rho_d + A_w \rho_w)
$$

where $A_d$ and $A_w$ are the refractivities per unit density of dry air and water vapor (m^3/kg). They are determined from laboratory measurements and depend on temperature:

$$
A_d = 222.662 + 0.097 \tau, \quad A_w = 6703.5 + 6393.5 \tau, \quad \tau = \frac{273.15}{T} - 1
$$

$c$ corrects the departure from proportionality at higher density and is about 1.00005 near the surface:

$$
c = 1 + \frac{10^{-6}}{6} (A_d \rho_d + A_w \rho_w)
$$

Substituting $\rho_d = \rho_m - \rho_w$ gives the hydrostatic and wet components:

$$
N_h = c A_d \rho_m, \quad N_w = c (A_w - A_d) \rho_w
$$

#### Rueger (2002)

Used with `refractive_index_constants="rueger2002"`.

The formula computes refractivity from pressure, water vapor pressure and temperature:

$$
N = k_1 \frac{p - e}{T} + k_2 \frac{e}{T} + k_3 \frac{e}{T^2}
$$

The three terms are the contributions of dry air, of the induced dipole moment of water vapor and of the permanent dipole moment of water vapor. The constants are determined from measurements:

| Constant | Value | Unit | Source |
|----------|-------|------|--------|
| $k_1$ | 77.689 | K/hPa | Rueger (2002) |
| $k_2$ | 71.2952 | K/hPa | Rueger (2002) |
| $k_3$ | 375463 | K^2/hPa | Rueger (2002) |

**Step 1**: Correct $k_1$. $k_1$ was measured in real air, whereas densities are computed here for an ideal gas. At the standard state to which $k_1$ refers (1013.25 hPa, 273.15 K), real air is 0.0588% denser than an ideal gas. Without a correction, the refractivity per unit density is too large by the same proportion, and ZTD is about 1.3 mm too large. $k_1$ is therefore multiplied by the compressibility factor of dry air $Z_d$, the ratio of ideal-gas density to real density (Healy, 2009):

$$
\tilde{k}_1 = k_1 Z_d
$$

$Z_d$ is computed with the formula of Owens (1967) (Kleijer, 2004, Eq. 4.31), with $p$ in hPa:

$$
Z_d^{-1} = 1 + p \left(57.90 \times 10^{-8} - \frac{9.4581 \times 10^{-4}}{T} + \frac{0.25844}{T^2}\right)
$$

At the standard state, $Z_d = 1 / 1.000588$. The refractivity per unit density of dry air is almost independent of pressure and temperature, so the same $\tilde{k}_1$ is used at all heights.

**Step 2**: Separate refractivity into hydrostatic and wet components. Substituting $(p - e) / T = R_d (\rho_m - \rho_w)$ in the dry air term, the part proportional to $\rho_m$ is $N_h$ and the rest is $N_w$:

$$
N_h = \tilde{k}_1 R_d \rho_m
$$

$$
N_w = k_2' \frac{e}{T} + k_3 \frac{e}{T^2}, \quad k_2' = k_2 - \tilde{k}_1 \frac{R_d}{R_v}
$$

#### Custom constants

Used with `refractive_index_constants=(k1, k2, k3)`. The formula is that of Rueger (2002) without the correction of $k_1$, i.e. $Z_d = 1$:

```python
# Example: Bevis et al. (1994) constants (k1, k2, k3)
custom = (77.60, 70.40, 373900.0)
zg = ZTDNWMGenerator(nwm_pressure_level_path="data.nc", location=loc, refractive_index_constants=custom)
```

### Numerical Integration and Boundary Conditions

ZTD is the sum of numerical integration through model layers and a top-level boundary condition:

$$
\text{ZTD}(h) = 10^{-6} \int_h^{h_{top}} N \thinspace dh + \text{ZTD}_{top}
$$

The parameter `integration_level` sets the vertical levels on which ZTD is integrated:

| Setting | Integration |
|---------|-------------|
| `integration_level="pressure"` (default) | [Integration over pressure](#integration-over-pressure) |
| `integration_level="height"` | [Integration over height](#integration-over-height) |

Some products (e.g., MERRA-2) have missing values (NaN) at pressure levels below the surface. In this case a warning is given, and these levels are extrapolated from the lowest valid pressure level as described in [Meteorological Parameter Extrapolation](#meteorological-parameter-extrapolation).

#### Integration over pressure

Used with `integration_level="pressure"` (default). The hydrostatic equation $dh = -dp / (\rho_m g)$ converts the integral over height to an integral over pressure:

$$
\text{ZTD} = 10^{-6} \int_{p_{top}}^{p} \frac{N_h + N_w}{\rho_m \thinspace g} \thinspace dp + \text{ZTD}_{top}
$$

The integral is computed layer by layer with the pressure levels as nodes. Because $N_h$ is proportional to $\rho_m$, the hydrostatic integrand $f$ varies little with height and is integrated accurately even for widely spaced levels. With $f$ linear in $\ln p$ within a layer, the hydrostatic delay between levels $i$ and $i+1$ is:

$$
\Delta \text{ZHD} = f_{i+1} \thinspace p_{i+1} - f_i \thinspace p_i - \frac{f_{i+1} - f_i}{\ln (p_{i+1} / p_i)} (p_{i+1} - p_i), \quad f = \frac{10^{-6} N_h}{\rho_m \thinspace g}
$$

Water vapor decreases approximately exponentially with height. With the wet component $y$ exponential in $\ln p$ within a layer, the wet delay is:

$$
\Delta \text{ZWD} = \frac{y_{i+1} - y_i}{\ln (y_{i+1} / y_i)} \ln \frac{p_{i+1}}{p_i}, \quad y = \frac{10^{-6} N_w \thinspace p}{\rho_m \thinspace g}
$$

where gravity at orthometric height $H$ is:

$$
g = g(\varphi) \cdot \left(\frac{R(\varphi)}{R(\varphi) + H}\right)^2
$$

#### Integration over height

Used with `integration_level="height"`. Meteorological parameters are [resampled to a uniform ellipsoidal height grid](#meteorological-parameter-extrapolation), and then integrated over height with Simpson's rule.

#### Delay above the top level

The top-level ZTD uses the Davis-modified Saastamoinen model for hydrostatic delay:

$$
\text{ZTD}_{top} = \text{ZHD} = \frac{0.0022768 \cdot p}{1 - 0.00266 \cos(2\varphi) - 0.00028 \cdot h \times 10^{-3}}
$$

where $p$ is pressure (hPa), $\varphi$ is latitude (rad), and $h$ is ellipsoidal height (m).

### ZTD Vertical Interpolation and Extrapolation

Numerical integration gives ZTD at all height levels for the given latitude and longitude, i.e. the vertical ZTD profile. With `output_mode="point"` (default), ZTD is then interpolated or extrapolated to the given height.

**Interpolation** (station within model grid, $h_{site} \ge h_{bottom}$):

Let $h_i$ and $h_{i+1}$ be the height levels that bound the station, and $w = (h_{site} - h_i) / (h_{i+1} - h_i)$.

Cubic Hermite interpolation is used, with the derivative $-10^{-6} N$ at both ends:

$$
\text{ZTD}(h_{site}) = (1 + 2w)(1 - w)^2 \text{ZTD}_i + w^2 (3 - 2w) \text{ZTD}_{i+1} - 10^{-6} (h_{i+1} - h_i) \left[ w (1 - w)^2 N_i - w^2 (1 - w) N_{i+1} \right]
$$

**Extrapolation** (station below model bottom, $h_{site} < h_{bottom}$):

1. Extrapolate bottom-level meteorological parameters to site height using WMO guidelines (see [Meteorological Parameter Extrapolation](#meteorological-parameter-extrapolation)).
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
- World Meteorological Organization. (2024). *Guide to Instruments and Methods of Observation: Volume I -- Measurement of Meteorological Variables* (WMO-No. 8, 2024 ed.). Geneva, Switzerland: WMO.
- Zhang, M. H., & Lin, J. L. (1997). Constrained variational analysis of sounding data based on column-integrated budgets of mass, heat, moisture, and momentum: Approach and application to ARM measurements. *Journal of the Atmospheric Sciences*, 54(11), 1503-1524.
