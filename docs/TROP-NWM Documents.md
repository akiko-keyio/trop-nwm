# TROP-NWM Documents

## Overview

TROP-NWM computes Zenith Tropospheric Delay (ZTD) from three-dimensional numerical weather model (NWM) data.

### Input Data

<table>
  <tr><th>Category</th><th>Variable</th><th>Name in ERA5</th><th>Name in HRES / ENS</th><th>Name in GFS</th><th>Requirement</th></tr>
  <tr><td rowspan="3">Pressure level</td><td>Temperature (K)</td><td><code>t</code></td><td><code>t</code></td><td><code>t</code></td><td rowspan="3">Required</td></tr>
  <tr><td>Specific humidity (kg/kg)</td><td><code>q</code></td><td><code>q</code></td><td><code>q</code></td></tr>
  <tr><td>Geopotential (m²/s²) or geopotential height (m)</td><td><code>z</code></td><td><code>gh</code></td><td><code>gh</code></td></tr>
  <tr><td rowspan="2">Single level</td><td>Surface pressure (Pa)</td><td><code>sp</code></td><td><code>sp</code></td><td><code>sp</code></td><td rowspan="2">Optional, for the <a href="#humidity-correction">humidity correction</a></td></tr>
  <tr><td>Total column water vapor (kg/m²)</td><td><code>tcwv</code></td><td><code>tcwv</code></td><td><code>pwat</code></td></tr>
</table>

Number of pressure levels and download links of each data source:

| Data source | Pressure levels | Download |
|------|------|------|
| ERA5 | 37 | [Pressure level](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels), [Single level](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) |
| HRES / ENS | 14 | [ECMWF open data](https://www.ecmwf.int/en/forecasts/datasets/open-data) |
| GFS | 33 | [NOMADS](https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl) |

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
| `horizontal_interpolation_method` | str | `"linear"` | Horizontal interpolation method (see [Horizontal Interpolation](#horizontal-interpolation)), passed to `scipy.interpolate.RegularGridInterpolator` |
| `egm_type` | str | `"egm96-5"` | Geoid model (see [Height System Conversion](#height-system-conversion)): `"egm96-5"` or `"egm2008-1"` |
| `tcwv_humidity_correction` | bool | `True` | Correct the humidity with `tcwv` (see [Humidity Correction](#humidity-correction)). Not applied if surface pressure or total column water vapor is missing |
| `refractive_index_constants` | str / tuple | `"aparicio2026"` | Refractivity constants and the corresponding formula: `"aparicio2026"`, `"rueger2002"`, or custom constants `(k1, k2, k3)` (see [Atmospheric Refractivity](#atmospheric-refractivity)) |
| `integration_level` | str | `"pressure"` | Vertical levels of the numerical integration: `"pressure"` for pressure levels, `"height"` for equally spaced heights (see [Numerical Integration and Boundary Conditions](#numerical-integration-and-boundary-conditions)) |
| `resample_h` | tuple | `(None, None, 50)` | Height grid used with `integration_level="height"`: lowest height, highest height and interval (m). If the lowest or highest height is `None`, it is determined from the data (see [Vertical Interpolation and Extrapolation of Meteorological Parameters](#vertical-interpolation-and-extrapolation-of-meteorological-parameters)) |
| `n_jobs` | int | `-1` | Number of parallel threads. `-1` uses all CPUs |
| `time_batch_size` | int / None | `None` | If set, splits the time dimension into batches of this size to reduce peak memory |
| `progress_mode` | str | `"rich"` | Progress display: `"rich"` (spinners) or `"simple"` (logger.info) |

### run()

Execute the ZTD computation pipeline.

Returns a `DataFrame`. Its content depends on the parameter `output_mode`:

- `output_mode="point"`: ZTD at the latitudes, longitudes and heights in `location`:

| Column | Type | Description |
|--------|------|-------------|
| `time` | datetime64 | Timestamp |
| `site` | str | Name of the location |
| `ztd` | float | Zenith tropospheric delay (mm) |

- `output_mode="vertical_profile"`: vertical ZTD profile at the latitudes and longitudes in `location`:

| Column | Type | Description |
|--------|------|-------------|
| `time` | datetime64 | Timestamp |
| `site` | str | Name of the location |
| `h` | float | Ellipsoidal height of the level set by `integration_level` (m) |
| `ztd` | float | Zenith tropospheric delay (mm) |

If the NWM data contain several ensemble members, the `DataFrame` has an additional `number` column with the number of the ensemble member.

---

## Computational Methodology

ZTD is computed in the following steps.

### Horizontal Interpolation

Meteorological variables on the NWM grid are interpolated horizontally to the latitudes and longitudes in `location`. The method is set by the parameter `horizontal_interpolation_method`. The default `"linear"` is bilinear interpolation. For other methods (e.g., `"cubic"`), see `scipy.interpolate.RegularGridInterpolator`.

### Height System Conversion

NWM geopotential is converted to ellipsoidal height. The conversion path is:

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

`tcwv` is integrated by the model over all model levels and does not depend on the number of pressure levels. The wet delay is approximately proportional to total water vapor (Bevis et al., 1994). The humidity at the pressure levels is therefore corrected with `tcwv`.

With `tcwv_humidity_correction=True` (default), and if `sp` and `tcwv` are provided, the specific humidity $q$ at all pressure levels is multiplied by the same factor, so that total water vapor equals `tcwv` (Turner et al., 2003):

$$
q' = q \cdot \frac{\text{tcwv}}{\text{PWV}}, \quad \text{PWV} = \frac{1}{g_0} \int_0^{p_s} q \thinspace dp
$$

where $q'$ is the corrected humidity, PWV is total water vapor integrated from the humidity at the pressure levels, and $p_s$ is the surface pressure `sp`.

The table gives the RMS error of ZTD at about 3000 stations in Europe for 7 epochs in July 2026, relative to ZTD computed from ERA5 model-level data. The reference is integrated layer by layer from temperature, humidity and geopotential on the 137 model levels, with the pressure of each level computed from surface pressure and the hydrostatic equation. The 14 levels are selected from the 37 pressure levels of ERA5 and are the same as those of HRES and ENS. The humidity correction improves the accuracy when the pressure levels are too few to resolve the humidity.

| Pressure levels | Before correction | After correction |
|------|------|------|
| 14 | 5.6 mm | 1.1 mm |
| 37 | 1.2 mm | 0.8 mm |

The next table gives the RMSE (mm) of ZTD from the ENS control forecast at analysis time (00 and 12 UTC every day), relative to GNSS ZTD of the Nevada Geodetic Laboratory (NGL). The humidity correction reduces the RMSE by 7%–24%, except for Japan in January, where it does not change. The mean reduction of the eight groups is 12%.

| Region | Month | Stations | RMSE before correction | RMSE after correction | Change of RMSE |
|------|------|------|------|------|------|
| Europe | January | 2967 | 5.9 | 5.5 | −8% |
| Europe | July | 2910 | 10.1 | 8.8 | −14% |
| United States | January | 3216 | 6.6 | 5.7 | −15% |
| United States | July | 3288 | 15.9 | 14.6 | −8% |
| Japan | January | 1300 | 6.9 | 6.9 | 0% |
| Japan | July | 1295 | 13.7 | 12.7 | −7% |
| Australia | January | 650 | 12.8 | 10.7 | −17% |
| Australia | July | 647 | 8.5 | 6.4 | −24% |

### Vertical Interpolation and Extrapolation of Meteorological Parameters

Meteorological parameters $(T, p, e)$ can be interpolated or extrapolated from the pressure levels to any height $h_k$.

**Interpolation** ( $h_k \ge h_{bottom}$):

- Pressure $p$ and water vapor pressure $e$ vary exponentially with height: log-linear interpolation
- Temperature $T$ varies approximately linearly with height: linear interpolation

**Extrapolation** ( $h_k$ below the height of the model bottom level $h_{bottom}$):

Water vapor pressure is held constant:

$$
e = e_{bottom}
$$

Temperature uses the standard lapse rate of 6.5 K/km (WMO, 2024):

$$
T = T_{bottom} + 0.0065 \cdot (h_{bottom} - h_k)
$$

Pressure uses the barometric formula with virtual temperature (WMO, 2024):

$$
p = p_{bottom} \cdot \exp\left(\frac{g_0 \cdot (h_{bottom} - h_k)}{R_d \cdot T_{mv}}\right)
$$

where the mean virtual temperature is:

$$
T_{mv} = 0.5(T_{bottom} + T) + 0.12 \cdot e_{bottom}
$$

### Atmospheric Refractivity

For the computation of ZTD, atmospheric refractivity $N$ is separated into a hydrostatic component $N_h$ and a non-hydrostatic (wet) component $N_w$ (Davis et al., 1985):

$$
N = N_h + N_w
$$

The hydrostatic component $N_h$ is defined as the total density of moist air $\rho_m$ times the refractivity per unit density of dry air, i.e. water vapor is treated as dry air of the same density. In hydrostatic equilibrium, the integral of $\rho_m$ over height is determined by pressure, so the delay caused by $N_h$ can be computed accurately from pressure. The wet component $N_w$ is defined as the difference between $N$ and $N_h$, i.e. the refractivity of water vapor minus that of dry air of the same density. It is computed from water vapor pressure $e$ and temperature $T$.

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

The hydrostatic and wet components are:

$$
N_h = \tilde{k}_1 \left( \frac{p - e}{T} + \frac{R_d}{R_v} \frac{e}{T} \right) = \tilde{k}_1 R_d \thinspace \rho_m
$$

$$
N_w = k_2' \frac{e}{T} + k_3 \frac{e}{T^2}, \quad k_2' = k_2 - \tilde{k}_1 \frac{R_d}{R_v}
$$

where $\tilde{k}_1 = k_1 Z_d$. $k_1$ was measured in real air, whereas densities are computed here for an ideal gas, so $k_1$ is multiplied by the compressibility factor of dry air $Z_d$ (Healy, 2009). $Z_d = 1 / 1.000588$ follows from the formula of Owens (1967) at the standard state (1013.25 hPa, 273.15 K) (Kleijer, 2004, Eq. 4.31).

#### Custom constants

Used with `refractive_index_constants=(k1, k2, k3)`. The formula is that of Rueger (2002) without the correction of $k_1$, i.e. $\tilde{k}_1 = k_1$.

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

Some products (e.g., MERRA-2) have missing values (NaN) at pressure levels below the surface. In this case a warning is given, and these levels are extrapolated from the lowest valid pressure level as described in [Vertical Interpolation and Extrapolation of Meteorological Parameters](#vertical-interpolation-and-extrapolation-of-meteorological-parameters).

#### Integration over pressure

Used with `integration_level="pressure"` (default). From the hydrostatic equation:

$$
dp = -\rho_m \thinspace g \thinspace dh \quad \Rightarrow \quad dh = -\frac{dp}{\rho_m \thinspace g}
$$

Substituting it in the ZTD integral changes the integration variable from height $h$ to pressure $p$:

$$
\text{ZTD} = 10^{-6} \int_h^{h_{top}} N \thinspace dh + \text{ZTD}_{top} = 10^{-6} \int_{p_{top}}^{p} \frac{N_h + N_w}{\rho_m \thinspace g} \thinspace dp + \text{ZTD}_{top}
$$

Meteorological parameters are known only at the pressure levels. The delay between each two adjacent pressure levels is therefore computed first and then summed downward from the top level, which gives ZTD at level $j$. $N_h$ and $N_w$ vary differently with height, so the two parts of the delay between levels are computed separately:

$$
\text{ZTD}_j = \sum_{i=1}^{j-1} \left( \Delta \text{ZHD}_i + \Delta \text{ZWD}_i \right) + \text{ZTD}_{top}
$$

**Hydrostatic part**: $N_h$ is proportional to $\rho_m$, so the integrand $f$ varies only slowly with gravity $g$. The trapezoidal rule is used between levels $i$ and $i+1$:

$$
\Delta \text{ZHD}_i = \frac{f_i + f_{i+1}}{2} (p_{i+1} - p_i), \quad f = \frac{10^{-6} N_h}{\rho_m \thinspace g}
$$

**Wet part**: Water vapor pressure varies approximately as a power of pressure (Askne and Nordius, 1987). $y$ between two levels is therefore also taken as a power of pressure $p$, i.e. $\ln y$ is linear in $\ln p$, and integration gives:

$$
\Delta \text{ZWD}_i = \frac{y_{i+1} - y_i}{\ln (y_{i+1} / y_i)} \ln \frac{p_{i+1}}{p_i}, \quad y = \frac{10^{-6} N_w \thinspace p}{\rho_m \thinspace g}
$$

where gravity at orthometric height $H$ is:

$$
g = g(\varphi) \cdot \left(\frac{R(\varphi)}{R(\varphi) + H}\right)^2
$$

#### Integration over height

Used with `integration_level="height"`. Meteorological parameters are [resampled to a uniform ellipsoidal height grid](#vertical-interpolation-and-extrapolation-of-meteorological-parameters), and then integrated over height with Simpson's rule.

#### Delay above the top level

The top-level ZTD uses the Davis-modified Saastamoinen model for hydrostatic delay:

$$
\text{ZTD}_{top} = \text{ZHD} = \frac{0.0022768 \cdot p}{1 - 0.00266 \cos(2\varphi) - 0.00028 \cdot h \times 10^{-3}}
$$

where $p$ is pressure (hPa), $\varphi$ is latitude (rad), and $h$ is ellipsoidal height (m).

### ZTD Vertical Interpolation and Extrapolation

With `output_mode="point"` (default), the vertical ZTD profile is interpolated or extrapolated to the given height.

**Interpolation** (given height $h_{site}$ between adjacent height levels, $h_{site} \ge h_{bottom}$):

Let $h_i$ and $h_{i+1}$ be the height levels below and above $h_{site}$, and $w = (h_{site} - h_i) / (h_{i+1} - h_i)$.

ZTD varies approximately exponentially with height, so log-linear interpolation is used:

$$
\text{ZTD}(h_{site}) = \exp\left[ (1 - w) \ln \text{ZTD}_i + w \ln \text{ZTD}_{i+1} \right]
$$

**Extrapolation** (given height below the lowest height level $h_{bottom}$):

1. Extrapolate the bottom-level meteorological parameters to the given height as described in [Vertical Interpolation and Extrapolation of Meteorological Parameters](#vertical-interpolation-and-extrapolation-of-meteorological-parameters), and compute the refractivity $N_{site}$ there.
2. Compute the delay increment of the extrapolated layer with the trapezoidal rule:

$$
\Delta \text{ZTD} = 10^{-6} \cdot \frac{N_{bottom} + N_{site}}{2} \cdot (h_{bottom} - h_{site})
$$

$$
\text{ZTD}_{site} = \text{ZTD}_{bottom} + \Delta \text{ZTD}
$$

---

## References

- Aparicio, J. M. (2026). An update to the expression of atmospheric refractivity for GNSS signals. *Atmospheric Measurement Techniques*, 19, 5135-5155. https://doi.org/10.5194/amt-19-5135-2026
- Askne, J., & Nordius, H. (1987). Estimation of tropospheric delay for microwaves from surface weather data. *Radio Science*, 22(3), 379-386.
- Bevis, M., et al. (1994). GPS meteorology: Mapping zenith wet delays onto precipitable water. *Journal of Applied Meteorology*, 33(3), 379-386.
- Davis, J. L., et al. (1985). Geodesy by radio interferometry: Effects of atmospheric modeling errors on estimates of baseline length. *Radio Science*, 20(6), 1593-1607. https://doi.org/10.1029/RS020i006p01593
- ECMWF (2021). *IFS documentation CY47R3 -- Part IV: Physical processes*. Chapter 12.
- Healy, S. (2009). *Refractivity coefficients used in the assimilation of GPS radio occultation measurements*. GRAS SAF Report 09. https://rom-saf.eumetsat.int/general-documents/gsr/gsr_09.pdf
- Kleijer, F. (2004). *Troposphere modeling and filtering for precise GPS leveling*. Publications on Geodesy 56, Netherlands Geodetic Commission. https://doi.org/10.54419/qz77xn
- Mahoney, M. J. (2001). A discussion of various measures of altitude. *NASA Jet Propulsion Laboratory*.
- Owens, J. C. (1967). Optical refractive index of air: Dependence on pressure, temperature and composition. *Applied Optics*, 6(1), 51-59.
- Rueger, J. M. (2002). Refractive index formulae for radio waves. *Proceedings of the FIG XXII International Congress*. https://www.fig.net/resources/proceedings/fig_proceedings/fig_2002/Js28/JS28_rueger.pdf
- Turner, D. D., et al. (2003). Dry bias and variability in Vaisala RS80-H radiosondes: The ARM experience. *Journal of Atmospheric and Oceanic Technology*, 20(1), 117-132.
- World Meteorological Organization. (2024). *Guide to Instruments and Methods of Observation: Volume I -- Measurement of Meteorological Variables* (WMO-No. 8, 2024 ed.). Geneva, Switzerland: WMO.
