from __future__ import annotations

import copy
import gc
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Tuple

import numpy as np
import pandas as pd
import xarray as xr
from scipy.integrate import cumulative_simpson
from scipy.interpolate import RegularGridInterpolator

from trop_nwm.geoid import GeoidHeight
from trop_nwm.log_utils import logger, set_progress_mode, track_step


# ============================================================================
# Physical Constants
# ============================================================================
# References:
#   ECMWF (2021). IFS documentation CY47R3 – Part IV: Physical processes. Chapter 12.
#   Mahoney, M. J. (2001). A discussion of various measures of altitude. NASA JPL.

# WGS84 / ECMWF constants for height conversion
_G0 = 9.80665  # m/s², WMO standard gravity
_GE = 9.7803253359  # m/s², WGS84 equatorial gravity
_K = 1.931853e-3  # Somigliana constant
_E = 0.081819  # WGS84 first eccentricity
_A = 6378137.0  # m, WGS84 semi-major axis
_F = 0.003352811  # WGS84 flattening
_M = 0.003449787  # WGS84 gravity ratio

# Gas constants for moist air thermodynamics
_RD = 287.0597  # J/(kg·K), dry air gas constant
_RV = 461.5250  # J/(kg·K), water vapor gas constant

# Named refractivity formulas, selected by refractive_index_constants
#   Aparicio, J. M. (2026). Atmospheric Measurement Techniques, 19, 5135.
#   Rueger, J. M. (2002). Proceedings of the FIG XXII International Congress.
_APARICIO2026 = "aparicio2026"
_RUEGER2002 = "rueger2002"
_K1, _K2, _K3 = 77.689, 71.2952, 375463.0  # K/hPa, K/hPa, K²/hPa, Rueger (2002)

# Standard state, to which k1 refers
_T0 = 273.15  # K
_P0 = 1013.25  # hPa

# Scalar level coordinates added by cfgrib
_GRIB_LEVEL_TYPES = (
    "surface",
    "entireAtmosphere",
    "atmosphereSingleLayer",
)

# Steps between pressure levels (hPa) below the 100 hPa level, above which tcwv is recommended
_COARSE_STEP = 75.0

# Profiles (members x times x sites) computed together in one thread
_BLOCK_SIZE = 5_000

# Integration levels and the corresponding vertical dimension of the dataset
_VERTICAL_DIMENSIONS = {"pressure": "pressure_level", "height": "h"}


# ============================================================================
# Height Conversion Functions
# ============================================================================
def geopotential_to_orthometric(latitude, geopotential_height):
    """Convert geopotential height to orthometric height.

    Implements the conversion formula from ECMWF IFS documentation:
        H = (R(φ) · H_gp) / ((g(φ)/g₀) · R(φ) - H_gp)

    Parameters
    ----------
    latitude : array_like
        Latitude in degrees.
    geopotential_height : array_like
        Geopotential height in meters (H_gp = Φ / g₀).

    Returns
    -------
    H : array_like
        Geometric (orthometric) height in meters.
    """
    lat_rad = np.deg2rad(latitude)
    sin2_lat = np.sin(lat_rad) ** 2
    e2 = _E**2

    # Gravity at latitude: g(φ) = g_e · (1 + k·sin²φ) / √(1 - e²·sin²φ)
    g_phi = _GE * (1 + _K * sin2_lat) / np.sqrt(1 - e2 * sin2_lat)

    # Effective Earth radius: R(φ) = a / (1 + f + m - 2f·sin²φ)
    r_phi = _A / (1 + _F + _M - 2 * _F * sin2_lat)

    # Convert: H = (R·H_gp) / ((g/g₀)·R - H_gp)
    g_ratio = g_phi / _G0
    H = (r_phi * geopotential_height) / (g_ratio * r_phi - geopotential_height)

    return H


def normal_gravity(latitude, height):
    """Gravity g(φ, h) in m/s², consistent with geopotential_to_orthometric.

    Parameters
    ----------
    latitude : array_like
        Latitude in degrees.
    height : array_like
        Geometric (orthometric) height in meters.
    """
    sin2_lat = np.sin(np.deg2rad(latitude)) ** 2
    g_phi = _GE * (1 + _K * sin2_lat) / np.sqrt(1 - _E**2 * sin2_lat)
    r_phi = _A / (1 + _F + _M - 2 * _F * sin2_lat)
    return g_phi * (r_phi / (r_phi + height)) ** 2


# ============================================================================
# Humidity Conversion Functions
# ============================================================================
def specific_humidity_to_vapor_pressure(q, p):
    """Convert specific humidity (kg/kg) to water vapor pressure, in the unit of p.

    Uses the physical relationship: e = q * p / (0.622 + 0.378 * q)
    """
    epsilon = _RD / _RV
    return (q * p) / (epsilon + (1 - epsilon) * q)


def vapor_pressure_to_specific_humidity(e, p):
    """Convert water vapor pressure, in the unit of p, to specific humidity (kg/kg)."""
    epsilon = _RD / _RV
    return epsilon * e / (p - (1 - epsilon) * e)


def saturation_specific_humidity(t, p):
    """Saturation specific humidity (kg/kg) over liquid water, for t in K and p in hPa.

    Saturation vapor pressure follows the IFS formulation (Buck, 1981).
    """
    e_sat = 6.1121 * np.exp(17.502 * (t - 273.16) / (t - 32.19))  # hPa
    e_sat = np.minimum(e_sat, 0.99 * p)
    return vapor_pressure_to_specific_humidity(e_sat, p)


# ============================================================================
# Integration Functions
# ============================================================================
def integrate_exponential_layers(y, dx, fraction=1.0):
    """Integral of each layer for a positive y varying exponentially along the last axis.

    Parameters
    ----------
    y : np.ndarray
        Values at the levels, last axis of size n.
    dx : np.ndarray
        Layer thickness, size n - 1.
    fraction : np.ndarray or float, default 1.0
        Part of each layer to integrate, counted from its first level.
    """
    ratio = np.log(y[..., 1:] / y[..., :-1])
    ratio = np.where(np.abs(ratio) < 1e-6, 1e-6, ratio)
    return y[..., :-1] * np.expm1(ratio * fraction) / ratio * dx


# ============================================================================
# Meteorological Extrapolation Functions
# ============================================================================
def extrapolate_met_parameters(
    p_bottom: np.ndarray | float,
    t_bottom: np.ndarray | float,
    e_bottom: np.ndarray | float,
    h_bottom: np.ndarray | float,
    h_site: np.ndarray | float,
) -> Tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
    """Extrapolate met parameters below model grid using WMO No.8 guidelines."""
    dh = h_bottom - h_site

    e_site = e_bottom  # Constant assumption
    t_site = t_bottom + 0.0065 * dh  # Standard lapse rate

    # Barometric formula with virtual temperature
    t_mean = 0.5 * (t_bottom + t_site)
    t_mv = t_mean + 0.12 * e_bottom
    p_site = p_bottom * np.exp((_G0 * dh) / (_RD * t_mv))

    return p_site, t_site, e_site


def extrapolate_to_pressure(p_bottom, t_bottom, e_bottom, p):
    """Extrapolate below the model grid to the pressure p, inverse of extrapolate_met_parameters.

    The barometric formula ln(p / p_bottom) = g₀ dh / (R_d T_mv), with
    T_mv = t_bottom + 0.5 * 0.0065 dh + 0.12 e_bottom, is solved for dh.

    Returns
    -------
    dh : np.ndarray
        Depth below the bottom level (m).
    t : np.ndarray
        Temperature (K).
    """
    scale = _RD / _G0 * np.log(p / p_bottom)  # m/K
    dh = scale * (t_bottom + 0.12 * e_bottom) / (1 - 0.5 * 0.0065 * scale)
    return dh, t_bottom + 0.0065 * dh


def dry_air_compressibility(p_d, t):
    """Compressibility factor Z_d of dry air, for p_d in hPa and t in K.

    Z_d is the density of an ideal gas divided by the density of real air.
    Owens (1967), as given by Kleijer (2004), Eq. 4.31.
    """
    return 1.0 / (1.0 + p_d * (57.90e-8 - 9.4581e-4 / t + 0.25844 / t**2))


def calculate_refractivity(
    p: np.ndarray | float,
    e: np.ndarray | float,
    t: np.ndarray | float,
    refractive_index_constants: tuple[float, float, float] | str = _APARICIO2026,
) -> Tuple[np.ndarray | float, np.ndarray | float]:
    """Calculate atmospheric refractivity components N_h and N_w.

    Uses hydrostatic/wet separation with density formulation.
    Total N = N_h + N_w equals the Smith-Weintraub formula.

    Parameters
    ----------
    p : array or float
        Total pressure (hPa)
    e : array or float
        Water vapor pressure (hPa)
    t : array or float
        Temperature (K)
    refractive_index_constants : tuple or str, default "aparicio2026"
        "aparicio2026" (density formulation), "rueger2002" (k1 corrected for the
        compressibility of dry air), or refractive index constants (k1, k2, k3) with
        units (K/hPa, K/hPa, K²/hPa), which are used without correction.

    Returns
    -------
    n_h : array or float
        Hydrostatic refractivity (dimensionless N-units)
    n_w : array or float
        Non-hydrostatic (Wet) refractivity (dimensionless N-units)
    """
    if isinstance(refractive_index_constants, str) and refractive_index_constants not in (
        _APARICIO2026,
        _RUEGER2002,
    ):
        raise ValueError(
            f"Unknown refractivity formula '{refractive_index_constants}', expected "
            f"'{_APARICIO2026}', '{_RUEGER2002}' or a tuple (k1, k2, k3)"
        )

    if refractive_index_constants == _APARICIO2026:
        rho_d = 100.0 * (p - e) / (_RD * t)  # Dry air density (kg/m³)
        rho_w = 100.0 * e / (_RV * t)  # Water vapor density (kg/m³)
        # Coefficients A_d and A_w (m³/kg) of Aparicio (2026)
        tau = _T0 / t - 1.0
        a_d = 222.662 + 0.097 * tau
        a_w = 6703.5 + 6393.5 * tau
        n_0 = a_d * rho_d + a_w * rho_w
        second_order = 1.0 + 1e-6 * n_0 / 6.0
        # Same separation as below: N_h is proportional to total density
        n_h = a_d * (rho_d + rho_w) * second_order
        n_w = (a_w - a_d) * rho_w * second_order
        return n_h, n_w

    if refractive_index_constants == _RUEGER2002:
        # k1 refers to real air, with density p_d / (Z_d R_d T). The density used in the
        # integration is that of an ideal gas, p_d / (R_d T). The refractivity per unit
        # density is therefore k1 Z_d R_d, with Z_d at the standard state.
        k1, k2, k3 = _K1 * dry_air_compressibility(_P0, _T0), _K2, _K3
    else:
        k1, k2, k3 = refractive_index_constants
    p_d = p - e  # Dry air pressure
    k2_prime = k2 - k1 * _RD / _RV

    # Hydrostatic refractivity: N_h = k1*p_d/T + k1*(R_d/R_v)*e/T
    n_h = k1 * p_d / t + k1 * (_RD / _RV) * e / t

    # Non-hydrostatic (Wet) refractivity: N_w = k2'*e/T + k3*e/T²
    n_w = k2_prime * e / t + k3 * e / (t**2)

    return n_h, n_w


def calc_wmo_ztd_extrapolation(
    h_bottom: np.ndarray | float,
    ztd_bottom: np.ndarray | float,
    p_bottom: np.ndarray | float,
    t_bottom: np.ndarray | float,
    e_bottom: np.ndarray | float,
    h_site: np.ndarray | float,
    refractive_index_constants: tuple[float, float, float] | str = _APARICIO2026,
) -> np.ndarray | float:
    """Compute ZTD at site below model grid using WMO physical extrapolation.

    Parameters
    ----------
    h_bottom : array or float
        Height at model bottom level (m)
    ztd_bottom : array or float
        ZTD at model bottom level (m)
    p_bottom : array or float
        Pressure at model bottom level (hPa)
    t_bottom : array or float
        Temperature at model bottom level (K)
    e_bottom : array or float
        Water vapor pressure at model bottom level (hPa)
    h_site : array or float
        Site height (m)
    refractive_index_constants : tuple or str, default "aparicio2026"
        See calculate_refractivity.

    Returns
    -------
    ztd_site : array or float
        ZTD at site height (m)
    """
    p_site, t_site, e_site = extrapolate_met_parameters(
        p_bottom, t_bottom, e_bottom, h_bottom, h_site
    )

    n_h_bottom, n_w_bottom = calculate_refractivity(
        p_bottom, e_bottom, t_bottom, refractive_index_constants
    )
    n_h_site, n_w_site = calculate_refractivity(
        p_site, e_site, t_site, refractive_index_constants
    )

    n_bottom = n_h_bottom + n_w_bottom
    n_site = n_h_site + n_w_site

    # Trapezoidal integration of layer delay
    dh = h_bottom - h_site
    delta_ztd = 1e-6 * 0.5 * (n_bottom + n_site) * dh
    return ztd_bottom + delta_ztd


class ZTDNWMGenerator:
    """Generator for Zenith Tropospheric Delay from Numerical Weather Model data."""

    def __init__(
        self,
        nwm_pressure_level_path: str | Path,
        location: pd.DataFrame | xr.Dataset | None = None,
        *,
        nwm_single_level_path: str | Path | None = None,
        output_mode: Literal["point", "vertical_profile"] = "point",
        horizontal_interpolation_method: str = "linear",
        egm_type: str = "egm96-5",
        tcwv_humidity_correction: bool = True,
        resample_p: float = 0.05,
        refractive_index_constants: tuple[float, float, float] | str = _APARICIO2026,
        integration_level: Literal["pressure", "height"] = "pressure",
        resample_h: tuple = (None, None, 50),
        n_jobs: int = -1,
        time_batch_size: int | None = None,
        progress_mode: str = "rich",
    ):
        """Initialize the ZTD generator.

        Parameters
        ----------
        nwm_pressure_level_path : str or Path
            Path to the NetCDF or GRIB file with the NWM pressure-level data
            (temperature, specific humidity, and geopotential or geopotential height).
            Missing values (NaN) are allowed only below the surface, where they are extrapolated.
        location : pd.DataFrame or xr.Dataset, optional
            Locations at which ZTD is computed, with the variables 'site' (name), 'lat' and
            'lon' (deg) and 'alt' (ellipsoidal height, m). If None, computes ZTD profiles at
            the NWM grid points.
        nwm_single_level_path : str or Path, optional
            Path to the file with the NWM single-level data: surface pressure (sp, Pa) and
            total column water vapor (tcwv, kg/m²), on the same grid. Not needed if the file
            of nwm_pressure_level_path contains both variables.
        output_mode : str, default "point"
            "point" returns ZTD at the given heights ('alt'). "vertical_profile" returns
            ZTD at all height levels. Without location, the vertical profile is always returned.
        horizontal_interpolation_method : str, default "linear"
            Interpolation method for horizontal fields passed to scipy.interpolate.RegularGridInterpolator.
            e.g. "linear", "nearest", "slinear", "cubic", "quintic", "pchip".
        egm_type : str, default "egm96-5"
            Geoid model for orthometric to ellipsoidal height conversion.
            Options: "egm96-5", "egm2008-1".
        tcwv_humidity_correction : bool, default True
            Correct the humidity between the pressure levels with sp and tcwv. No correction
            is made if the data do not contain both variables.
        resample_p : float, default 0.05
            Maximum spacing in ln(p) of the levels inserted between the pressure levels to
            correct the humidity. 0.05 is about 400 m.
        refractive_index_constants : tuple or str, default "aparicio2026"
            Refractivity formula: "aparicio2026" (density formulation of Aparicio, 2026),
            "rueger2002" (Rüeger, 2002, corrected for the compressibility of dry air),
            or custom constants (k1, k2, k3).
        integration_level : str, default "pressure"
            Vertical levels of the numerical integration. "pressure" integrates over pressure on
            the pressure levels. "height" interpolates the meteorological parameters to equally
            spaced ellipsoidal heights and integrates over height.
        resample_h : tuple, default (None, None, 50)
            Heights (h_min, h_max, interval) in meters for integration_level="height".
            None values are auto-determined from data.
        n_jobs : int, default -1
            Number of threads. -1 uses all CPUs.
        time_batch_size : int or None, default None
            If None, all time steps are processed at once.
            If set to a positive integer (e.g. 24), the time dimension is split into
            batches of this size, each batch runs the full pipeline independently,
            and results are concatenated. This dramatically reduces peak memory for
            large grids (e.g. ~30x reduction with batch size 24 on 744 time steps).
        progress_mode : str, default "rich"
            Progress display mode. Options: "rich" (fancy progress bars) or "simple" (logger.info).
            Use "simple" to avoid conflicts with other frameworks that use rich.
        """
        if integration_level not in _VERTICAL_DIMENSIONS:
            raise ValueError("integration_level must be 'pressure' or 'height'")
        if output_mode not in ("point", "vertical_profile"):
            raise ValueError("output_mode must be 'point' or 'vertical_profile'")
        if not isinstance(tcwv_humidity_correction, bool):
            raise ValueError("tcwv_humidity_correction must be True or False")
        if not isinstance(resample_p, (int, float)) or not 0 < resample_p < np.inf:
            raise ValueError("resample_p must be a positive number")
        if len(resample_h) != 3 or not resample_h[2] or resample_h[2] <= 0:
            raise ValueError("resample_h must be (h_min, h_max, interval) with interval > 0")
        if n_jobs != -1 and n_jobs < 1:
            raise ValueError("n_jobs must be -1 or a positive integer")

        set_progress_mode(progress_mode)

        self.nwm_pressure_level_path = Path(nwm_pressure_level_path)
        self.location = location.copy() if location is not None else None
        self.nwm_single_level_path = (
            Path(nwm_single_level_path) if nwm_single_level_path is not None else None
        )
        self.output_mode = output_mode if location is not None else "vertical_profile"
        self.horizontal_interpolation_method = horizontal_interpolation_method
        self.egm_type = egm_type
        self.tcwv_humidity_correction = tcwv_humidity_correction
        self.resample_p = resample_p
        self.refractive_index_constants = refractive_index_constants
        self.integration_level = integration_level
        self.vertical_dimension = _VERTICAL_DIMENSIONS[integration_level]
        self.resample_h = resample_h
        self.n_jobs = os.cpu_count() or 1 if n_jobs == -1 else n_jobs
        self.time_batch_size = time_batch_size

        self.ds: xr.Dataset | None = None
        self.top_level: xr.Dataset | None = None

    @track_step("1/6: Load and Format dataset")
    def read_met_file(self) -> None:
        """Load NWM file, verify variables, and adjust dimensions."""
        try:
            self.ds = self._load_file(self.nwm_pressure_level_path)
        except Exception as e:
            logger.error(f"Error Loading {self.nwm_pressure_level_path} For {e}")
            raise

        if "z" not in self.ds and "gh" in self.ds:
            self.ds = self.ds.rename({"gh": "z"})
            self.ds["z"] = self.ds["z"] * _G0
            self.ds["z"].attrs = {
                "long_name": "Geopotential",
                "standard_name": "geopotential",
                "units": "m**2 s**-2",
            }

        required = ["z", "t", "q"]
        for var in required:
            if var not in self.ds:
                raise ValueError(f"Required variable '{var}' not found in dataset")

        self.ds = self._standardize_dimensions(self.ds)
        if "pressure_level" in self.ds.dims:
            self.ds["p"] = self.ds.pressure_level
        if self.nwm_single_level_path is not None:
            self._read_single_level_file()
        self._check_surface_variables()
        self._fill_levels_below_surface()

    @staticmethod
    def _load_file(path: Path) -> xr.Dataset:
        """Load a NetCDF or GRIB file.

        GRIB files may mix pressure levels, surface fields and ensemble members, which
        cannot be opened as one dataset. The variables used here are therefore read
        one by one.
        """
        is_grib = False
        if path.is_file():
            with open(path, "rb") as f:
                is_grib = f.read(4) == b"GRIB"
        if not is_grib:
            return xr.load_dataset(path)

        def read(**keys):
            """Load the messages matching keys, None if there are none."""
            ds = xr.load_dataset(
                path, engine="cfgrib", backend_kwargs={"filter_by_keys": keys, "errors": "raise"}
            )
            return ds if ds.data_vars else None

        arrays = {}
        for var in ("t", "q", "z", "gh", "sp", "tcwv", "pwat"):
            if (var == "gh" and "z" in arrays) or (var == "pwat" and "tcwv" in arrays):
                continue  # same quantity already read
            keys = {"cfVarName": var}
            if var in ("t", "q", "z", "gh"):
                keys["typeOfLevel"] = "isobaricInhPa"
            try:
                ds = read(**keys)
            except ValueError:
                # Control (cf) and perturbed (pf) members are separate in GRIB
                parts = [read(**keys, dataType=kind) for kind in ("cf", "pf")]
                parts = [p if "number" in p.dims else p.expand_dims("number") for p in parts if p]
                if not parts:
                    raise
                ds = xr.concat(parts, dim="number")
            if ds is not None:
                drop = [c for c in ds.coords if c not in ds[var].dims and c in _GRIB_LEVEL_TYPES]
                arrays[var] = ds[var].drop_vars(drop)
        return xr.Dataset(arrays)

    @staticmethod
    def _standardize_dimensions(ds: xr.Dataset) -> xr.Dataset:
        """Unify dimension names and make sure time and number are dimensions."""
        if "time" in ds.coords and "valid_time" in ds.coords:
            # GRIB: time is the start of the forecast, valid_time = time + step
            dims = ds["valid_time"].dims
            if len(dims) > 1:
                raise ValueError("Files with several start times and steps are not supported")
            if dims and dims[0] != "time":
                ds = ds.swap_dims({dims[0]: "valid_time"})
            elif dims:
                ds = ds.assign_coords(time=ds["valid_time"].values).drop_vars("valid_time")
            if "valid_time" in ds.coords:
                ds = ds.drop_vars("time")
        if "pwat" in ds and "tcwv" not in ds:
            ds = ds.rename({"pwat": "tcwv"})  # name in NCEP products
        rename_map = {
            "level": "pressure_level",
            "isobaricInhPa": "pressure_level",
            "valid_time": "time",
            "longitude": "lon",
            "latitude": "lat",
        }
        exist = {k: v for k, v in rename_map.items() if k in ds}
        if exist:
            ds = ds.rename(exist)
        if "time" not in ds.dims:
            ds = ds.expand_dims("time")
        if "number" not in ds.dims:
            ds = ds.expand_dims("number")
        if "lon" in ds.data_vars:
            ds = ds.drop_vars("lon")
        return ds

    def _read_single_level_file(self) -> None:
        """Add sp and tcwv from nwm_single_level_path to the dataset."""
        surface = self._standardize_dimensions(self._load_file(self.nwm_single_level_path))
        for var in ("sp", "tcwv"):
            if var not in surface:
                raise ValueError(f"Required variable '{var}' not found in nwm_single_level_path")
        surface = surface[["sp", "tcwv"]]
        surface = surface.reset_coords(drop=True)

        if surface.sizes["number"] != self.ds.sizes["number"]:
            raise ValueError(
                "nwm_single_level_path and nwm_pressure_level_path have different members"
            )
        try:
            surface = surface.sel(
                lat=self.ds.lat, lon=self.ds.lon, method="nearest", tolerance=1e-3
            ).sel(time=self.ds.time)
            if "number" in surface.coords and "number" in self.ds.coords:
                surface = surface.sel(number=self.ds.number)
        except KeyError as e:
            raise ValueError(
                "nwm_single_level_path does not cover the grid, times and members of "
                "nwm_pressure_level_path"
            ) from e

        dims = ("number", "time", "lat", "lon")
        for var in ("sp", "tcwv"):
            self.ds[var] = (dims, surface[var].transpose(*dims).values)

    def _fill_levels_below_surface(self) -> None:
        """Extrapolate t, q and z to missing levels below the lowest valid level.

        Some products (e.g., MERRA-2) have missing values at pressure levels below the
        surface. Missing values at other levels are not filled.
        """
        names = ("t", "q", "z")
        if not any(self.ds[v].isnull().any().item() for v in names):
            return

        dims = ("number", "time", "lat", "lon", "pressure_level")
        ds = self.ds.sortby("pressure_level")
        t, q, z = (ds[v].transpose(*dims).values.astype(float) for v in names)
        p = ds.pressure_level.values.astype(float)

        valid = np.isfinite(t) & np.isfinite(q) & np.isfinite(z)
        # True at the lowest valid level and all levels above it
        above = np.logical_or.accumulate(valid[..., ::-1], axis=-1)[..., ::-1]
        columns = above[..., 0] & ~above[..., -1]
        if not columns.any():
            return

        fill = ~above[columns]
        low = above[columns].sum(axis=-1, keepdims=True) - 1  # lowest valid level
        t_c, q_c, z_c = t[columns], q[columns], z[columns]
        t_low, q_low, z_low = (np.take_along_axis(v, low, axis=-1) for v in (t_c, q_c, z_c))
        p_low = p[low]
        e_low = specific_humidity_to_vapor_pressure(q_low, p_low)
        p_fill = np.maximum(p, p_low)
        dh, t_fill = extrapolate_to_pressure(p_low, t_low, e_low, p_fill)
        t[columns] = np.where(fill, t_fill, t_c)
        q[columns] = np.where(fill, vapor_pressure_to_specific_humidity(e_low, p_fill), q_c)
        z[columns] = np.where(fill, z_low - _G0 * dh, z_c)

        for v, values in zip(names, (t, q, z)):
            ds[v] = xr.DataArray(values, dims=dims).transpose(*ds[v].dims)
        self.ds = ds
        logger.warning(
            f"Missing values at the lowest pressure levels of {columns.mean():.0%} of the grid "
            "columns are taken as below the surface and extrapolated from the lowest valid "
            f"level ({p_low.min():g} to {p_low.max():g} hPa)"
        )

    def _check_surface_variables(self) -> None:
        """Check the variables needed for the humidity correction."""
        if not self.tcwv_humidity_correction:
            return

        if "sp" in self.ds and "tcwv" in self.ds:
            sp_max, tcwv_max = float(self.ds.sp.max()), float(self.ds.tcwv.max())
            if not 3e4 < sp_max < 1.2e5 or not 0 < tcwv_max < 150:
                raise ValueError(
                    "sp must be in Pa and tcwv in kg/m², "
                    f"got maximum values {sp_max:g} and {tcwv_max:g}"
                )
            return

        p = np.sort(self.ds.pressure_level.values.astype(float))
        steps = np.diff(p[p >= 100.0])
        if steps.size > 0 and steps.max() > _COARSE_STEP:
            logger.warning(
                f"Only {len(p)} pressure levels: provide sp and tcwv (nwm_single_level_path) "
                "to account for the humidity between levels"
            )

    @track_step("2/6: Interpolate horizontally")
    def horizontal_interpolate(self) -> None:
        """Interpolate NWM fields to station coordinates."""
        method = self.horizontal_interpolation_method

        # No target sites: stack original grid
        if self.location is None:
            ds = self.ds.stack(site_index=("lat", "lon"))
            site = ds.site_index.values  # (lat, lon)
            self.ds = ds.reset_index("site_index")
            self.ds["site"] = ("site_index", site)
            return

        ds, loc = self.ds.sortby("lon"), self.location
        lat_grid = ds.lat.values
        lon_grid = ds.lon.values
        pts_lat = loc["lat"].values
        # Longitude in the range that starts at the western edge of the grid
        pts_lon = lon_grid[0] + (loc["lon"].values - lon_grid[0]) % 360

        # Global grid: repeat the first meridian after the last one
        gap = lon_grid[0] + 360 - lon_grid[-1]
        is_global = 0 < gap <= 1.5 * np.diff(lon_grid).max()
        if is_global:
            lon_grid = np.append(lon_grid, lon_grid[0] + 360)

        query_pts = np.column_stack((pts_lat, pts_lon))

        new_vars = {}

        for vn, da in ds.data_vars.items():
            dims = da.dims

            if {"lat", "lon"} <= set(dims):
                lat_ax, lon_ax = dims.index("lat"), dims.index("lon")
                other_axes = [i for i in range(da.ndim) if i not in (lat_ax, lon_ax)]

                # Move lat/lon to front for RegularGridInterpolator
                arr2 = np.moveaxis(
                    da.values,
                    (lat_ax, lon_ax) + tuple(other_axes),
                    (0, 1) + tuple(2 + np.arange(len(other_axes))),
                )
                if is_global:
                    arr2 = np.concatenate([arr2, arr2[:, :1]], axis=1)
                other_shape = arr2.shape[2:]

                interp = RegularGridInterpolator(
                    (lat_grid, lon_grid),
                    arr2,
                    method=method,
                    bounds_error=False,
                    fill_value=np.nan,
                )
                res = interp(query_pts)

                if res.ndim > 1:
                    res2 = res.reshape(len(pts_lat), *other_shape)
                    res2 = np.moveaxis(res2, range(1, 1 + len(other_axes)), other_axes)
                else:
                    res2 = res[:, None]

                new_dims = tuple(d for d in dims if d not in ("lat", "lon")) + (
                    "site_index",
                )
                coords = {d: ds.coords[d] for d in new_dims if d != "site_index"}
                coords["site_index"] = loc.index
                new_vars[vn] = xr.DataArray(res2, dims=new_dims, coords=coords, name=vn)
            else:
                new_vars[vn] = da

        ds2 = xr.Dataset(new_vars)
        ds2["lat"] = ("site_index", pts_lat)
        ds2["lon"] = ("site_index", loc["lon"].values)
        ds2["alt"] = ("site_index", loc["alt"].values)
        ds2["site"] = ("site_index", loc["site"].values)
        ds2.coords["alt"] = ds2.alt

        self.ds = ds2

    @track_step("3/6: Convert Geopotential -> Orthometric")
    def geopotential_to_orthometric(self) -> None:
        """Convert geopotential (m^2/s^2) to orthometric height (m)."""
        geop_height = self.ds.z / _G0  # m^2/s^2 / (m/s^2) = m
        lat_vals = self.ds.lat.values
        if lat_vals.ndim == 1:
            lat_vals = np.expand_dims(lat_vals, axis=(0, 1))

        self.ds["h"] = geopotential_to_orthometric(
            latitude=lat_vals, geopotential_height=geop_height
        )  # h in meters

    @track_step("4/6: Convert Orthometric -> Ellipsoidal")
    def orthometric_to_ellipsoidal(self) -> None:
        """Add geoid undulation to convert orthometric to ellipsoidal height (m)."""
        geoid = GeoidHeight(egm_type=self.egm_type)
        anomaly = np.array(
            [
                geoid.get(float(la), float(lo))
                for la, lo in zip(self.ds.lat.values, self.ds.lon.values)
            ]
        )  # meters
        anom_da = xr.DataArray(
            anomaly, dims=("site_index",), coords={"site_index": self.ds.site_index}
        )
        self.ds["h"] = self.ds["h"] + anom_da  # still in meters
        self.ds["geoid"] = anom_da  # undulation, h - geoid is orthometric height

    @track_step("5/6: Compute water-vapor pressure")
    def compute_e(self) -> None:
        """Compute water vapor pressure (e) from specific humidity (q) and pressure (p)."""
        self.ds["e"] = specific_humidity_to_vapor_pressure(self.ds.q, self.ds.p)

    def correct_humidity_between_levels(self) -> None:
        """Insert levels between the pressure levels and match total column water vapor.

        T and ln(q) are linear in ln(p). Heights of the inserted levels follow the
        hydrostatic equation, scaled to the original layer thickness, so all values
        at the original levels are kept. Humidity at the inserted levels is adjusted
        so that the column equals tcwv.
        """
        dims = ("number", "time", "site_index", "pressure_level")
        ds = self.ds.sel(pressure_level=self.ds.pressure_level > 0)
        ds = ds.sortby("pressure_level")
        p_src = ds.pressure_level.values.astype(float)
        t_src, q_src, h_src = (ds[v].transpose(*dims).values for v in ("t", "q", "h"))

        # Node positions: layer index k and fraction w within the layer, in ln(p)
        x_src = np.log(p_src)
        n_sub = np.ceil(np.diff(x_src) / self.resample_p - 1e-9).astype(int)
        k = np.append(np.repeat(np.arange(len(n_sub)), n_sub), len(n_sub) - 1)
        w = np.append(np.concatenate([np.arange(n) / n for n in n_sub]), 1.0)
        x = x_src[k] + w * (x_src[k + 1] - x_src[k])
        p = np.exp(x)

        t = t_src[..., k] * (1 - w) + t_src[..., k + 1] * w
        log_q = np.log(np.maximum(q_src, 1e-9))
        q = np.exp(log_q[..., k] * (1 - w) + log_q[..., k + 1] * w)

        node = np.append(0, np.cumsum(n_sub))  # position of the original levels
        sp, tcwv = (ds[v].transpose(*dims[:-1]).values for v in ("sp", "tcwv"))
        q, residual = self._match_column_water_vapor(p, t, q, node, sp / 100.0, tcwv)
        # Tolerance in kg/m², only used for the warning
        self._unmatched.append(np.mean(np.abs(residual) > 0.5 + 0.05 * tcwv))

        # Hydrostatic thickness, integrated downward from the top level
        tv = t * (1 + (_RV / _RD - 1) * q)
        depth = np.zeros_like(tv)
        depth[..., 1:] = np.cumsum(0.5 * (tv[..., 1:] + tv[..., :-1]) * np.diff(x), -1)
        d_src = depth[..., node]
        frac = (depth - d_src[..., k]) / (d_src[..., k + 1] - d_src[..., k])
        h = h_src[..., k] + frac * (h_src[..., k + 1] - h_src[..., k])

        keep = [v for v in ds.data_vars if "pressure_level" not in ds[v].dims]
        ds_new = ds[keep].drop_vars("pressure_level", errors="ignore")
        ds_new = ds_new.assign_coords(pressure_level=p)
        ds_new["p"] = ds_new.pressure_level
        ds_new["t"], ds_new["q"], ds_new["h"] = (dims, t), (dims, q), (dims, h)
        ds_new["e"] = (dims, specific_humidity_to_vapor_pressure(q, p))
        self.ds = ds_new

    @staticmethod
    def _match_column_water_vapor(
        p, t, q, node, p_s, tcwv
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Adjust humidity between the original levels so that the column equals tcwv.

        With x = ln(p) and δ(x) = ln(q'/q), the adjustment minimizes ∫ (dδ/dx)² dx
        subject to
            δ = 0 at the original levels, and
            (1/g₀) ∫ q' dp = tcwv above the surface pressure p_s.
        The Euler-Lagrange equation is δ'' = -λ q p / g₀ above the surface and δ'' = 0
        below it, so that layers below the surface are not adjusted.

        Parameters
        ----------
        p : np.ndarray
            Pressure (hPa), ascending, size n.
        t, q : np.ndarray
            Temperature (K) and specific humidity (kg/kg), last axis of size n.
        node : np.ndarray
            Positions of the original levels in p.
        p_s, tcwv : np.ndarray
            Surface pressure (hPa) and total column water vapor (kg/m²).

        Returns
        -------
        q_new : np.ndarray
            Adjusted specific humidity (kg/kg).
        residual : np.ndarray
            tcwv minus the column of q_new (kg/m²), nonzero only where saturation or
            the original levels do not allow a match.
        """
        x = np.log(p)
        dx = np.diff(x)
        p_s = p_s[..., np.newaxis]
        above = np.clip((np.log(p_s) - x[:-1]) / dx, 0, 1)  # part of layer above surface
        # Constant q between the lowest level and a surface below it
        extra = np.maximum(p_s[..., 0] - p[-1], 0) * 100.0 / _G0

        def layers(f):
            """Integral of f dp / g₀ in each layer above the surface (kg/m²)."""
            return integrate_exponential_layers(f * p * 100.0 / _G0, dx, above)

        # Solve φ'' = -q p / g₀ with φ = 0 at the original levels
        zero = np.zeros_like(q[..., :1])
        slope = np.concatenate([zero, np.cumsum(layers(q), axis=-1)], axis=-1)
        value = np.concatenate(
            [zero, np.cumsum(0.5 * (slope[..., 1:] + slope[..., :-1]) * dx, axis=-1)], axis=-1
        )
        k = np.clip(np.searchsorted(node, np.arange(len(p)), side="right") - 1, 0, len(node) - 2)
        i, j = node[k], node[k + 1]
        s = (x - x[i]) / (x[j] - x[i])
        phi = value[..., i] + s * (value[..., j] - value[..., i]) - value
        phi = np.maximum(phi, 0) / np.maximum(phi.max(axis=-1, keepdims=True), 1e-30)

        # δ = λ φ, with λ from Newton's method. Water vapor cannot exceed saturation.
        q_max = np.maximum(saturation_specific_humidity(t, p), q)
        lam = np.zeros(tcwv.shape)

        def adjusted(lam):
            q_new = np.minimum(q * np.exp(lam[..., np.newaxis] * phi), q_max)
            return q_new, tcwv - layers(q_new).sum(-1) - q_new[..., -1] * extra

        q_new, residual = adjusted(lam)
        for _ in range(6):
            # d(column)/dλ, zero at the original levels and where saturated
            y = q_new * phi * (q_new < q_max) * p * 100.0 / _G0
            slope = (0.5 * (y[..., 1:] + y[..., :-1]) * dx * above).sum(-1)
            lam = np.clip(lam + np.clip(residual / np.maximum(slope, 1e-3), -1, 1), -5, 5)
            q_new, residual = adjusted(lam)
        return q_new, residual

    def _height_grid(self) -> np.ndarray:
        """Heights given by resample_h, common to all sites."""
        ds = self.ds.sel(pressure_level=self.ds.pressure_level > 0)
        h_min, h_max, interval = self.resample_h
        if h_min is None:
            h_min = float(ds.alt.min() if "alt" in ds else ds.h.min())
        if h_max is None:
            h_max = float(ds.h.sel(pressure_level=ds.pressure_level.min()).min())
        return np.arange(h_min, h_max, interval)

    def resample_to_ellipsoidal(self) -> None:
        """Resample T, p and e to equally spaced ellipsoidal heights.

        T is linear, p and e are exponential in height. Values below the lowest level
        are extrapolated with extrapolate_met_parameters.
        """
        ds = self.ds.sel(pressure_level=self.ds.pressure_level > 0)
        ds = ds.sortby("pressure_level", ascending=False)  # ascending height
        dims = ("number", "time", "site_index", "pressure_level")
        h_src, t_src, e_src = (ds[v].transpose(*dims).values for v in ("h", "t", "e"))
        p_src = ds.pressure_level.values.astype(float)

        h_new = self._h_grid
        t_new, p_new, e_new = (np.empty(h_src.shape[:-1] + h_new.shape) for _ in range(3))
        for i in np.ndindex(h_src.shape[:-1]):
            h, t, e, p = h_src[i], t_src[i], e_src[i], p_src
            if h_new[-1] > h[-1]:
                raise ValueError(
                    f"The height grid reaches {h_new[-1]:.0f} m, above the top pressure level "
                    f"({h[-1]:.0f} m). Reduce h_max in resample_h"
                )
            t_new[i] = np.interp(h_new, h, t)
            p_new[i] = np.exp(np.interp(h_new, h, np.log(p)))
            e_new[i] = np.exp(np.interp(h_new, h, np.log(np.maximum(e, 1e-10))))
            below = h_new < h[0]
            p_new[i][below], t_new[i][below], e_new[i][below] = extrapolate_met_parameters(
                p[0], t[0], e[0], h[0], h_new[below]
            )

        dims = dims[:-1] + ("h",)
        site = [v for v in ("lat", "lon", "alt", "site") if v in ds.variables]
        coords = {d: ds[d] for d in dims[:-1] if d in ds.coords}
        self.ds = (
            ds[site]
            .drop_vars("pressure_level", errors="ignore")
            .assign_coords(h=h_new, **coords)
            .assign(p=(dims, p_new), t=(dims, t_new), e=(dims, e_new))
            .sortby("h", ascending=False)
        )

    def compute_refractive_index(self) -> None:
        """Compute refractive indices N = N_h + N_w.

        Calls the module-level calculate_refractivity function.
        Input units: p in hPa, t in K, e in hPa
        Output: n, n_h, n_w (dimensionless refractivity N)
        """
        ds = self.ds
        t = ds.t  # K
        e = ds.e  # hPa
        p = ds.p  # hPa

        # Broadcast p to match t shape if needed
        if p.dims != t.dims:
            p, _ = xr.broadcast(p, t)

        n_h, n_w = calculate_refractivity(p, e, t, self.refractive_index_constants)

        self.ds["n"] = n_h + n_w
        self.ds["n_h"] = n_h
        self.ds["n_w"] = n_w

    def compute_top_level_delay(self) -> None:
        """Compute ZHD at top model level using Saastamoinen model (boundary condition).

        Constants of Davis et al. (1985).

        Input: p (hPa), lat (deg), h (m)
        Output: zhd, zwd, ztd (m)
        """

        def zhd_saastamoinen(p, lat, h):
            """Saastamoinen-Davis model: p (hPa), lat (deg), h (m) -> zhd (m)"""
            dlat = np.radians(lat)
            return (
                0.0022768
                * p
                / (1.0 - 0.00266 * np.cos(2 * dlat) - 0.00028 * h * 1.0e-03)
            )

        ds = self.ds
        top = (
            ds.sel(pressure_level=ds.pressure_level[ds.pressure_level > 0].min())
            if self.vertical_dimension == "pressure_level"
            else ds.sel(h=ds.h.max())
        )
        top = top.transpose("number", "time", "site_index")

        # ZTD_top = ZHD (no wet delay at top boundary)
        zhd_values = zhd_saastamoinen(
            p=top.p.values,
            lat=top.lat.values,
            h=top.h.values,
        )  # meters
        top["zhd"] = (("number", "time", "site_index"), zhd_values)
        top["zwd"] = xr.zeros_like(top["zhd"])
        top["ztd"] = top.zhd
        self.top_level = top

    def height_numerical_integration(self) -> None:
        """Integrate refractivity from top to each height using Simpson's rule.

        Output: ztd, zhd, zwd (m)
        """
        ds = self.ds  # descending height
        dim_order = ("number", "time", "site_index", "h")
        x = -ds.h.values  # Negative for downward integration

        for zxd, n in [("ztd", "n"), ("zwd", "n_w"), ("zhd", "n_h")]:
            y = (
                ds[n].transpose(*dim_order).values * 1e-6
            )  # refractivity -> delay factor
            val = cumulative_simpson(y=y, x=x, axis=-1, initial=0)
            # Add top-level delay (broadcast from [n,t,s] to [n,t,s,level])
            top_val = self.top_level[zxd].values[..., np.newaxis]
            ds[zxd] = (dim_order, val + top_val)

        self.ds = ds

    def pressure_numerical_integration(self) -> None:
        """Integrate refractivity over pressure, using dh = -dp / (ρ g).

        The hydrostatic part depends on the air mass only. The wet part is integrated
        exactly for an exponential variation between levels.

        Output: ztd, zhd, zwd (m)
        """
        ds = self.ds.sortby("pressure_level")
        dim_order = ("number", "time", "site_index", "pressure_level")
        p = ds.pressure_level.values.astype(float)  # hPa
        t, e, h, n_h, n_w = (
            ds[v].transpose(*dim_order).values for v in ("t", "e", "h", "n_h", "n_w")
        )

        rho = 100.0 * ((p - e) / _RD + e / _RV) / t  # Moist air density (kg/m³)
        h_ortho = h - ds.geoid.values[:, np.newaxis]
        rho_g = rho * normal_gravity(ds.lat.values[:, np.newaxis], h_ortho)

        # Hydrostatic: n_h / (ρ g) varies with g only, linear in height and thus in ln(p)
        f_h = 1e-6 * n_h / rho_g * 100.0  # m/hPa
        d_ln_p = np.diff(np.log(p))
        layer_h = np.diff(f_h * p) - np.diff(f_h) / d_ln_p * np.diff(p)

        # Wet: exponential in ln(p)
        f_w = np.maximum(1e-6 * n_w / rho_g * 100.0 * p, 1e-15)
        layer_w = integrate_exponential_layers(f_w, d_ln_p)

        for zxd, layer in [("zhd", layer_h), ("zwd", layer_w)]:
            val = np.zeros_like(rho_g)
            val[..., 1:] = np.cumsum(layer, axis=-1)
            # Add top-level delay (broadcast from [n,t,s] to [n,t,s,level])
            ds[zxd] = (dim_order, val + self.top_level[zxd].values[..., np.newaxis])
        ds["ztd"] = ds["zhd"] + ds["zwd"]

        self.ds = ds

    def vertical_interpolate_to_site(self) -> xr.Dataset:
        """Interpolate ZTD to the station altitudes, or extrapolate below the lowest level.

        Between levels, a cubic Hermite polynomial matches ZTD and its derivative
        dZTD/dh = -1e-6 N at both levels.
        """
        ds = self.ds
        dims = ("number", "time", "site_index", self.vertical_dimension)
        h, ztd, n, p, t, e = (
            ds[v].broadcast_like(ds.n).transpose(*dims).values
            for v in ("h", "ztd", "n", "p", "t", "e")
        )
        alt = np.broadcast_to(ds.alt.values, h.shape[:-1])

        # Levels are in descending height: index of the level below the station
        low = np.clip((h >= alt[..., np.newaxis]).sum(axis=-1), 1, h.shape[-1] - 1)

        def at(values, level):
            return np.take_along_axis(values, level[..., np.newaxis], axis=-1)[..., 0]

        dh = at(h, low - 1) - at(h, low)
        w = (alt - at(h, low)) / dh
        out = (
            (1 + 2 * w) * (1 - w) ** 2 * at(ztd, low)
            + w**2 * (3 - 2 * w) * at(ztd, low - 1)
            - 1e-6 * dh * (w * (1 - w) ** 2 * at(n, low) - w**2 * (1 - w) * at(n, low - 1))
        )

        below = alt < h[..., -1]
        if below.any():
            out[below] = calc_wmo_ztd_extrapolation(
                h_bottom=h[..., -1][below],
                ztd_bottom=ztd[..., -1][below],
                p_bottom=p[..., -1][below],
                t_bottom=t[..., -1][below],
                e_bottom=e[..., -1][below],
                h_site=alt[below],
                refractive_index_constants=self.refractive_index_constants,
            )

        ds_site = xr.Dataset(
            {"ztd": (dims[:-1], out)},
            coords={d: ds[d] for d in dims[:-1] if d in ds.coords},
        ).transpose("number", "site_index", "time")
        ds_site["site"] = ds.site
        return ds_site

    def _prepare_profiles(self) -> None:
        """Steps 2-5: profiles of h, t, q and e at all sites."""
        self.horizontal_interpolate()
        self.geopotential_to_orthometric()
        self.orthometric_to_ellipsoidal()
        self.compute_e()

        if any(self.ds[v].isnull().any().item() for v in ("t", "q", "h")):
            raise ValueError(
                "NaN values found in the interpolated profiles. Check that all stations are "
                "inside the grid and that values are missing only below the surface"
            )
        if self.integration_level == "height":
            self._h_grid = self._height_grid()
        self._use_tcwv = self.tcwv_humidity_correction and "sp" in self.ds and "tcwv" in self.ds
        self._unmatched = []

    def _integrate_profiles(self) -> None:
        """Compute ZTD at all levels of the profiles in ``self.ds``."""
        if self._use_tcwv:
            self.correct_humidity_between_levels()
        if self.integration_level == "height":
            self.resample_to_ellipsoidal()
        self.compute_refractive_index()
        self.compute_top_level_delay()
        if self.integration_level == "pressure":
            self.pressure_numerical_integration()
        else:
            self.height_numerical_integration()

    def _compute_block(self, sites: slice) -> xr.Dataset:
        """Compute the output for a block of sites, without changing self."""
        block = copy.copy(self)
        block.ds = self.ds.isel(site_index=sites)
        block._integrate_profiles()
        if self.output_mode == "point":
            return block.vertical_interpolate_to_site()
        ds = block.ds[["ztd", "site", "h"]]
        if self.integration_level == "pressure":
            # Inserted levels are not part of the output
            levels = self.ds.pressure_level
            ds = ds.sel(pressure_level=levels[levels > 0].values, method="nearest")
        return ds

    @track_step("6/6: Compute ZTD")
    def _compute_blocks(self) -> xr.Dataset:
        """Compute blocks of sites in parallel threads."""
        n_sites = self.ds.sizes["site_index"]
        per_site = self.ds.sizes["number"] * self.ds.sizes["time"]
        size = max(1, _BLOCK_SIZE // per_site)
        blocks = [slice(i, i + size) for i in range(0, n_sites, size)]
        with ThreadPoolExecutor(self.n_jobs) as executor:
            results = list(executor.map(self._compute_block, blocks))

        if self._unmatched and np.mean(self._unmatched) > 0.01:
            logger.warning(
                f"tcwv cannot be matched for {np.mean(self._unmatched):.0%} of the profiles, "
                "check that sp and tcwv belong to the same product, time and grid"
            )
        return results[0] if len(results) == 1 else xr.concat(results, dim="site_index")

    def _run_pipeline_dataset(self) -> xr.Dataset:
        """Run steps 2-6 on the currently loaded ``self.ds``."""
        self._prepare_profiles()
        return self._compute_blocks()

    def _dataset_to_long_dataframe(self, ds_result: xr.Dataset) -> pd.DataFrame:
        """Convert pipeline Dataset result to long-format DataFrame."""
        ds_result = ds_result.assign(ztd=ds_result["ztd"] * 1000.0)  # m -> mm

        single_number = "number" in ds_result.dims and ds_result.sizes["number"] == 1
        if single_number:
            ds_result = ds_result.isel(number=0, drop=True)

        if self.output_mode == "vertical_profile":
            cols = (
                ["time", "site", "h", "ztd"]
                if single_number
                else ["time", "site", "h", "number", "ztd"]
            )
        else:
            cols = ["time", "site", "ztd"] if single_number else ["time", "site", "number", "ztd"]
        return ds_result.to_dataframe().reset_index()[cols]

    def _run_pipeline_matrix(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run pipeline and return matrix-format results."""
        if self.output_mode == "vertical_profile":
            raise ValueError(
                "output='matrix' requires location and output_mode='point' "
                "to produce site x time matrix"
            )

        ds_site = self._run_pipeline_dataset()

        if ds_site.sizes["number"] != 1:
            raise ValueError(
                "output='matrix' requires a single ensemble member "
                "(dimension 'number' size must be 1)"
            )

        ztd = (
            ds_site["ztd"]
            .isel(number=0)
            .transpose("site_index", "time")
            .values
            * 1000.0
        )  # m -> mm
        site_index = ds_site["site"].values
        time_index = ds_site["time"].values
        return ztd, site_index, time_index

    def run(
        self, output: Literal["long", "matrix"] = "long"
    ) -> pd.DataFrame | tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Execute the ZTD computation pipeline and return results.

        Parameters
        ----------
        output : {"long", "matrix"}, default "long"
            Output format. "long" returns the original long-format DataFrame.
            "matrix" returns a tuple: (ztd, site_index, time_index), where
            ztd has shape (n_site, n_time).

        Returns:
            If output="long": DataFrame with columns time, site, [h], [number], ztd (mm).
                h is the ellipsoidal height (m) of the level, for output_mode="vertical_profile".
                number is the ensemble member, if there are several.
            If output="matrix": tuple (ztd, site_index, time_index), with ztd in mm
        """
        if output not in ("long", "matrix"):
            raise ValueError("output must be either 'long' or 'matrix'")

        logger.debug(f"Start ZTD computation (integration_level='{self.integration_level}')")
        self.read_met_file()

        all_times = self.ds.time.values

        if self.time_batch_size is None or len(all_times) <= self.time_batch_size:
            if output == "long":
                ds_long = self._run_pipeline_dataset()
            else:
                ztd, site_index, time_index = self._run_pipeline_matrix()
        else:
            ds_full = self.ds
            batches = [
                all_times[i : i + self.time_batch_size]
                for i in range(0, len(all_times), self.time_batch_size)
            ]
            results_long: list[xr.Dataset] = []
            results_matrix: list[np.ndarray] = []
            site_index = None
            time_chunks: list[np.ndarray] = []
            for idx, batch_times in enumerate(batches, 1):
                logger.info(
                    f"Time batch {idx}/{len(batches)} "
                    f"({len(batch_times)} steps)"
                )
                self.ds = ds_full.sel(time=batch_times).copy()
                if output == "long":
                    results_long.append(self._run_pipeline_dataset())
                else:
                    ztd_batch, site_batch, time_batch = self._run_pipeline_matrix()
                    if site_index is None:
                        site_index = site_batch
                    elif not np.array_equal(site_index, site_batch):
                        raise ValueError("Inconsistent site ordering across time batches")
                    results_matrix.append(ztd_batch)
                    time_chunks.append(time_batch)
                self.ds = None
                gc.collect()
            self.ds = ds_full
            if output == "long":
                ds_long = xr.concat(
                    results_long,
                    dim="time",
                    coords="minimal",
                    data_vars="minimal",
                    compat="override",
                )
            else:
                ztd = np.concatenate(results_matrix, axis=1)
                time_index = np.concatenate(time_chunks)

        if output == "long":
            if ds_long["ztd"].isnull().any().item():
                raise ValueError("NaN values found in final ZTD results")

            df = self._dataset_to_long_dataframe(ds_long)

        else:
            if np.isnan(ztd).any():
                raise ValueError("NaN values found in final ZTD results")

        logger.debug("ZTD computation finished")
        if output == "long":
            return df
        return ztd, site_index, time_index
