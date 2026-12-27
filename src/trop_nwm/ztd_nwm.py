from __future__ import annotations

import gc
from pathlib import Path
from typing import Literal, Tuple

import numpy as np
import pandas as pd
import xarray as xr
from joblib import Parallel, delayed
from scipy.integrate import cumulative_simpson
from scipy.interpolate import (
    RegularGridInterpolator,
    interp1d,
)

from trop_nwm.geoid import GeoidHeight
from trop_nwm.log_utils import logger, track_step, joblib_rich_progress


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

# Automatic options
_COARSE_STEP = 75.0  # hPa, larger steps below the 100 hPa level only cause a hint to provide tcwv
_AUTO_RESAMPLE_P = 0.05  # maximum spacing in ln(p) of the inserted levels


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


def saturation_specific_humidity(t, p):
    """Saturation specific humidity (kg/kg) over liquid water, for t in K and p in hPa.

    Saturation vapor pressure follows the IFS formulation (Buck, 1981).
    """
    e_sat = 6.1121 * np.exp(17.502 * (t - 273.16) / (t - 32.19))  # hPa
    e_sat = np.minimum(e_sat, 0.99 * p)
    epsilon = _RD / _RV
    return epsilon * e_sat / (p - (1 - epsilon) * e_sat)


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
        nwm_path: str | Path,
        location: pd.DataFrame | xr.Dataset | None = None,
        egm_type: str = "egm96-5",
        vertical_level: str = "pressure_level",
        n_jobs: int = -1,
        batch_size: int = 100_000,
        horizontal_interpolation_method: str = "linear",
        resample_h: tuple = (None, None, 50),
        interp_to_site=True,
        refractive_index_constants: tuple[float, float, float] | str = _APARICIO2026,
        progress_mode: str = "rich",
        time_batch_size: int | None = None,
        resample_p: float | Literal["auto"] | None = "auto",
        integration_method: Literal["auto", "simpson", "pressure"] = "auto",
        surface_path: str | Path | None = None,
        constrain_tcwv: bool | Literal["auto"] = "auto",
    ):
        """Initialize the ZTD generator.

        Parameters
        ----------
        nwm_path : str or Path
            Path to the NWM/ERA5 NetCDF or GRIB file containing meteorological data
            (temperature, geopotential, specific humidity).
        location : pd.DataFrame or xr.Dataset, optional
            DataFrame or Dataset containing station coordinates with variables 'lat', 'lon', 'alt',
            and 'site'. If None, computes ZTD on the original NWM grid.
        egm_type : str, default "egm96-5"
            Geoid model for orthometric to ellipsoidal height conversion.
            Options: "egm96-5", "egm2008-1".
        vertical_level : str, default "pressure_level"
            Vertical coordinate type. Use "pressure_level" for pressure-level data
            or "h" for height-resampled data.
        n_jobs : int, default -1
            Number of parallel jobs for heavy computations. -1 uses all CPUs.
        batch_size : int, default 100_000
            Threshold for switching between vectorized and parallel processing.
            Tasks with fewer elements use vectorized operations.
        horizontal_interpolation_method : str, default "linear"
            Interpolation method for horizontal fields passed to scipy.interpolate.RegularGridInterpolator.
            e.g. "linear", "nearest", "slinear", "cubic", "quintic", "pchip".
        resample_h : tuple, default (None, None, 50)
            Height resampling parameters (h_min, h_max, interval) in meters.
            None values are auto-determined from data.
        interp_to_site : bool, default True
            If True, interpolate ZTD to exact station altitudes.
            If False, return ZTD on the vertical grid.
        refractive_index_constants : tuple or str, default "aparicio2026"
            Refractivity formula: "aparicio2026" (density formulation of Aparicio, 2026),
            "rueger2002" (Rüeger, 2002, corrected for the compressibility of dry air),
            or custom constants (k1, k2, k3).
        progress_mode : str, default "rich"
            Progress display mode. Options: "rich" (fancy progress bars) or "simple" (logger.info).
            Use "simple" to avoid conflicts with other frameworks that use rich.
        time_batch_size : int or None, default None
            If None, all time steps are processed at once (original behavior).
            If set to a positive integer (e.g. 24), the time dimension is split into
            batches of this size, each batch runs the full pipeline independently,
            and results are concatenated. This dramatically reduces peak memory for
            large grids (e.g. ~30x reduction with batch size 24 on 744 time steps).
        resample_p : float, "auto" or None, default "auto"
            Maximum spacing in ln(p) after inserting levels between the original pressure levels.
            None uses the original levels. "auto" inserts levels only if tcwv is used.
            Only applies to vertical_level="pressure_level".
        integration_method : str, default "auto"
            "simpson" integrates refractivity over height with Simpson's rule.
            "pressure" integrates over pressure, with the wet part exponential between levels.
            "auto" uses "pressure" for vertical_level="pressure_level" and "simpson" for "h".
        surface_path : str or Path, optional
            Path to a file with surface pressure (sp, Pa) and total column water vapor
            (tcwv, kg/m²) on the same grid. Not needed if nwm_path already contains both variables.
        constrain_tcwv : bool or "auto", default "auto"
            If True, adjust humidity between the original levels so that the column matches tcwv.
            "auto" does so if sp and tcwv are available.
        """
        if vertical_level not in ("pressure_level", "h"):
            raise ValueError("vertical_level must be either 'pressure_level' or 'h'")
        if integration_method not in ("auto", "simpson", "pressure"):
            raise ValueError("integration_method must be 'auto', 'simpson' or 'pressure'")
        if resample_p not in ("auto", None) and not (
            isinstance(resample_p, (int, float)) and resample_p > 0
        ):
            raise ValueError("resample_p must be 'auto', None or a positive number")
        if constrain_tcwv not in ("auto", True, False):
            raise ValueError("constrain_tcwv must be 'auto', True or False")
        if vertical_level == "h" and (
            integration_method == "pressure"
            or resample_p not in ("auto", None)
            or constrain_tcwv is True
        ):
            raise ValueError(
                "integration_method='pressure', resample_p and constrain_tcwv "
                "require vertical_level='pressure_level'"
            )
        if constrain_tcwv is True and resample_p is None:
            raise ValueError("constrain_tcwv=True requires resample_p")

        # Set progress mode
        from trop_nwm.log_utils import set_progress_mode
        set_progress_mode(progress_mode)
        
        self.nwm_path = Path(nwm_path)
        self.location = location.copy() if location is not None else None
        self.egm_type = egm_type
        self.vertical_dimension = vertical_level
        self.n_jobs = n_jobs
        self.batch_size = batch_size
        self.horizontal_interpolation_method = horizontal_interpolation_method
        self.resample_h = resample_h
        self.interp_to_site = interp_to_site
        self.refractive_index_constants = refractive_index_constants
        self.time_batch_size = time_batch_size
        self.resample_p = resample_p
        self.integration_method = integration_method
        self.surface_path = Path(surface_path) if surface_path is not None else None
        self.constrain_tcwv = constrain_tcwv

        # Options in effect, resolved from the dataset by _resolve_auto_options
        self._resample_p: float | None = None
        self._integration_method = "simpson"
        self._constrain_tcwv = False

        self.ds: xr.Dataset | None = None
        self.top_level: xr.Dataset | None = None

    @track_step("1/10: Load and Format dataset")
    def read_met_file(self) -> None:
        """Load NWM file, verify variables, and adjust dimensions."""
        try:
            self.ds = self._load_file(self.nwm_path)
        except Exception as e:
            logger.error(f"Error Loading {self.nwm_path} For {e}")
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
        if self.surface_path is not None:
            self._read_surface_file()
        self._resolve_auto_options()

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

    def _read_surface_file(self) -> None:
        """Add sp and tcwv from surface_path to the dataset."""
        surface = self._standardize_dimensions(self._load_file(self.surface_path))
        for var in ("sp", "tcwv"):
            if var not in surface:
                raise ValueError(f"Required variable '{var}' not found in surface_path")
        surface = surface[["sp", "tcwv"]]
        surface = surface.reset_coords(drop=True)

        if surface.sizes["number"] != self.ds.sizes["number"]:
            raise ValueError("surface_path and nwm_path have different members")
        try:
            surface = surface.sel(
                lat=self.ds.lat, lon=self.ds.lon, method="nearest", tolerance=1e-3
            ).sel(time=self.ds.time)
            if "number" in surface.coords and "number" in self.ds.coords:
                surface = surface.sel(number=self.ds.number)
        except KeyError as e:
            raise ValueError(
                "surface_path does not cover the grid, times and members of nwm_path"
            ) from e

        dims = ("number", "time", "lat", "lon")
        for var in ("sp", "tcwv"):
            self.ds[var] = (dims, surface[var].transpose(*dims).values)

    def _resolve_auto_options(self) -> None:
        """Resolve "auto" options from the vertical levels and variables of the dataset."""
        if self.vertical_dimension != "pressure_level":
            self._resample_p = None
            self._integration_method = "simpson"
            self._constrain_tcwv = False
            return

        p = np.sort(self.ds.pressure_level.values.astype(float))
        steps = np.diff(p[p >= 100.0])
        coarse = steps.size > 0 and steps.max() > _COARSE_STEP
        has_column = "sp" in self.ds and "tcwv" in self.ds

        if self.constrain_tcwv == "auto":
            self._constrain_tcwv = has_column and self.resample_p is not None
        else:
            self._constrain_tcwv = self.constrain_tcwv
        if self._constrain_tcwv and not has_column:
            raise ValueError("constrain_tcwv=True requires variables 'sp' and 'tcwv'")
        if self._constrain_tcwv:
            sp_max, tcwv_max = float(self.ds.sp.max()), float(self.ds.tcwv.max())
            if not 3e4 < sp_max < 1.2e5 or not 0 < tcwv_max < 150:
                raise ValueError(
                    "sp must be in Pa and tcwv in kg/m², "
                    f"got maximum values {sp_max:g} and {tcwv_max:g}"
                )

        if self.resample_p == "auto":
            self._resample_p = _AUTO_RESAMPLE_P if self._constrain_tcwv else None
        else:
            self._resample_p = self.resample_p

        if self.integration_method == "auto":
            self._integration_method = "pressure"
        else:
            self._integration_method = self.integration_method

        logger.info(
            f"{len(p)} pressure levels: integration_method='{self._integration_method}', "
            f"constrain_tcwv={self._constrain_tcwv}, resample_p={self._resample_p}"
        )
        if coarse and not has_column and self.constrain_tcwv == "auto":
            logger.warning(
                f"Only {len(p)} pressure levels: provide sp and tcwv (surface_path) "
                "to account for the humidity between levels"
            )

    @track_step("2/10: Interpolate horizontally")
    def horizontal_interpolate(self) -> None:
        """Interpolate NWM fields to station coordinates."""
        method = self.horizontal_interpolation_method

        # No target sites: stack original grid
        if self.location is None:
            self.ds = self.ds.stack(site_index=("lat", "lon"))
            self.ds["site"] = self.ds.site_index
            return

        ds, loc = self.ds, self.location
        lat_grid = ds.lat.values
        lon_grid = ds.lon.values
        pts_lat = loc["lat"].values
        pts_lon_orig = loc["lon"].values

        # Convert location longitude to match data range [0, 360) if needed
        if lon_grid.max() > 180:
            pts_lon = pts_lon_orig % 360
        else:
            pts_lon = pts_lon_orig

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
                other_shape = arr2.shape[2:]

                # Main interpolation on the grid
                interp = RegularGridInterpolator(
                    (lat_grid, lon_grid),
                    arr2,
                    method=method,
                    bounds_error=False,
                    fill_value=np.nan,
                )
                res = interp(query_pts)

                # Patch boundary values (e.g. crossing 360/0 degree line)
                # If points are outside the grid longitude range, interpolate using wrap-around
                gap_mask = pts_lon > lon_grid[-1]
                if np.any(gap_mask):
                    b_lons = np.array([lon_grid[-1], lon_grid[0] + 360])
                    b_data = np.stack([arr2[:, -1, ...], arr2[:, 0, ...]], axis=1)

                    b_interp = RegularGridInterpolator(
                        (lat_grid, b_lons),
                        b_data,
                        method="linear",
                        bounds_error=False,
                        fill_value=np.nan,
                    )
                    res[gap_mask] = b_interp(query_pts[gap_mask])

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
        ds2["lon"] = ("site_index", pts_lon_orig)
        ds2["alt"] = ("site_index", loc["alt"].values)
        ds2["site"] = ("site_index", loc["site"].values)
        ds2.coords["alt"] = ds2.alt

        self.ds = ds2

    @track_step("3/10: Convert Geopotential -> Orthometric")
    def geopotential_to_orthometric(self) -> None:
        """Convert geopotential (m^2/s^2) to orthometric height (m)."""
        geop_height = self.ds.z / _G0  # m^2/s^2 / (m/s^2) = m
        lat_vals = self.ds.lat.values
        if lat_vals.ndim == 1:
            lat_vals = np.expand_dims(lat_vals, axis=(0, 1))

        self.ds["h"] = geopotential_to_orthometric(
            latitude=lat_vals, geopotential_height=geop_height
        )  # h in meters

    @track_step("4/10: Convert Orthometric -> Ellipsoidal")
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

    @track_step("5/10: Compute water-vapor pressure")
    def compute_e(self) -> None:
        """Compute water vapor pressure (e) from specific humidity (q) and pressure (p)."""
        self.ds["e"] = specific_humidity_to_vapor_pressure(self.ds.q, self.ds.p)

    @track_step("6/10: Resample pressure levels")
    def resample_to_pressure(self) -> None:
        """Insert levels between the original pressure levels.

        T and ln(q) are linear in ln(p). Heights of the inserted levels follow the
        hydrostatic equation, scaled to the original layer thickness, so all values
        at the original levels are kept. If total column water vapor is used,
        humidity between the original levels is adjusted to match it.
        """
        dims = ("number", "time", "site_index", "pressure_level")
        ds = self.ds.sel(pressure_level=self.ds.pressure_level > 0)
        ds = ds.sortby("pressure_level")
        p_src = ds.pressure_level.values.astype(float)
        t_src, q_src, h_src = (ds[v].transpose(*dims).values for v in ("t", "q", "h"))

        # Node positions: layer index k and fraction w within the layer, in ln(p)
        x_src = np.log(p_src)
        n_sub = np.ceil(np.diff(x_src) / self._resample_p - 1e-9).astype(int)
        k = np.append(np.repeat(np.arange(len(n_sub)), n_sub), len(n_sub) - 1)
        w = np.append(np.concatenate([np.arange(n) / n for n in n_sub]), 1.0)
        x = x_src[k] + w * (x_src[k + 1] - x_src[k])
        p = np.exp(x)

        t = t_src[..., k] * (1 - w) + t_src[..., k + 1] * w
        log_q = np.log(np.maximum(q_src, 1e-9))
        q = np.exp(log_q[..., k] * (1 - w) + log_q[..., k + 1] * w)

        node = np.append(0, np.cumsum(n_sub))  # position of the original levels
        if self._constrain_tcwv:
            sp, tcwv = (ds[v].transpose(*dims[:-1]).values for v in ("sp", "tcwv"))
            q, residual = self._match_column_water_vapor(p, t, q, node, sp / 100.0, tcwv)
            # Tolerance in kg/m², only used for the warning
            unmatched = np.mean(np.abs(residual) > 0.5 + 0.05 * tcwv)
            if unmatched > 0.01:
                logger.warning(
                    f"tcwv cannot be matched for {unmatched:.0%} of the profiles, "
                    "check that sp and tcwv belong to the same product, time and grid"
                )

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

    def resample_to_ellipsoidal(self) -> None:
        if self.vertical_dimension == "pressure_level":
            return

        ds, loc = self.ds, self.location
        h_min_cfg, h_max_cfg, interval_cfg = self.resample_h

        if h_min_cfg is None:
            h_min = float(self.ds.alt.min())
        elif isinstance(h_min_cfg, (int, float)):
            h_min = h_min_cfg
        else:
            raise ValueError("resample_h_min (resample_h[0]) must be float or None")

        if h_max_cfg is None:
            h_max = float(
                ds.sel(
                    pressure_level=(ds.pressure_level[ds.pressure_level > 0]).min()
                ).h.min()
            )
        elif isinstance(h_max_cfg, (int, float)):
            h_max = h_max_cfg
        else:
            raise ValueError("resample_h_max (resample_h[1]) must be float or None")

        if isinstance(interval_cfg, (int, float)):
            interval = interval_cfg
        else:
            raise ValueError("resample_h_interval (resample_h[2]) must be int or float")

        target_h_vals = np.arange(h_min, h_max, interval)  # meters

        # Create output dataset with number, site_index, time and h
        ds_new = xr.Dataset(
            coords={
                "number": ds.number,
                "site_index": ds.site_index,
                "time": ds.time,
                "h": target_h_vals,
            }
        )

        def _interp_profile(n_idx, site_idx, time0):
            # Select profile (retains vertical dimension 'pressure_level')
            profile = ds.sel(number=n_idx, site_index=site_idx, time=time0)

            h_src = np.squeeze(profile["h"].data)
            p_src = np.squeeze(profile["p"].data)  # hPa
            t_src = np.squeeze(profile["t"].data)  # K
            e_src = np.squeeze(profile["e"].data)  # hPa

            # Helper to remove NaNs
            valid_mask = np.isfinite(h_src) & np.isfinite(p_src)
            if not np.any(valid_mask):
                nan_arr = np.full_like(target_h_vals, np.nan)
                return (n_idx, site_idx, time0, nan_arr, nan_arr, nan_arr)

            h_src = h_src[valid_mask]
            p_src = p_src[valid_mask]
            t_src = t_src[valid_mask]
            e_src = e_src[valid_mask]

            # Sort by height for interpolation (ascending)
            sort_idx = np.argsort(h_src)
            h_s = h_src[sort_idx]
            p_s = p_src[sort_idx]
            t_s = t_src[sort_idx]
            e_s = e_src[sort_idx]

            # Determine interpolation zones (below vs inside/above model grid)
            h1 = h_s[0]
            mask_extrap = target_h_vals < h1
            mask_interp = ~mask_extrap

            # Prepare Result Arrays
            p_res = np.empty_like(target_h_vals)
            t_res = np.empty_like(target_h_vals)
            e_res = np.empty_like(target_h_vals)

            # Interpolation (within model bounds)
            if np.any(mask_interp):
                h_in = target_h_vals[mask_interp]

                # T: Linear
                fn_t = interp1d(h_s, t_s, kind="linear", fill_value="extrapolate")
                t_res[mask_interp] = fn_t(h_in)

                # P: Log-Linear
                log_p_s = np.log(np.maximum(p_s, 1e-10))
                fn_p = interp1d(h_s, log_p_s, kind="linear", fill_value="extrapolate")
                p_res[mask_interp] = np.exp(fn_p(h_in))

                # e: Log-Linear
                log_e_s = np.log(np.maximum(e_s, 1e-10))
                fn_e = interp1d(h_s, log_e_s, kind="linear", fill_value="extrapolate")
                e_res[mask_interp] = np.exp(fn_e(h_in))

            # Extrapolation (below bottom level)
            if np.any(mask_extrap):
                h_ex = target_h_vals[mask_extrap]

                # Use values at lowest model level as base
                p1 = p_s[0]
                t1 = t_s[0]
                e1 = e_s[0]

                # Call helper function for consistent physics
                p2, t2, e2 = extrapolate_met_parameters(p1, t1, e1, h1, h_ex)

                # Store results
                e_res[mask_extrap] = e2
                t_res[mask_extrap] = t2
                p_res[mask_extrap] = p2

            return (n_idx, site_idx, time0, p_res, t_res, e_res)

        # Resample all profiles in parallel using joblib
        # We iterate over profiles, not parameters, and compute all 3 params at once
        n_tasks = len(ds.number) * len(ds.site_index) * len(ds.time)
        with joblib_rich_progress("6/10: Resample to Ellipsoidal (WMO)", total=n_tasks):
            results = Parallel(n_jobs=self.n_jobs, batch_size=self.batch_size)(
                delayed(_interp_profile)(n, s, t)
                for n in ds.number.values
                for s in ds.site_index.values
                for t in ds.time.values
            )

        # Unpack results into buffers
        shape = (len(ds.number), len(ds.site_index), len(ds.time), len(target_h_vals))
        buf_p = np.full(shape, np.nan)
        buf_t = np.full(shape, np.nan)
        buf_e = np.full(shape, np.nan)

        n_map = {n: i for i, n in enumerate(ds.number.values)}
        s_map = {s: i for i, s in enumerate(ds.site_index.values)}
        t_map = {t: i for i, t in enumerate(ds.time.values)}

        for n_idx, s_idx, t_idx, p_arr, t_arr, e_arr in results:
            ni, si, ti = n_map[n_idx], s_map[s_idx], t_map[t_idx]
            buf_p[ni, si, ti, :] = p_arr
            buf_t[ni, si, ti, :] = t_arr
            buf_e[ni, si, ti, :] = e_arr

        # Create DataArrays
        dims = ("number", "site_index", "time", "h")
        coords = {
            "number": ds.number,
            "site_index": ds.site_index,
            "time": ds.time,
            "h": target_h_vals,
        }

        ds_new["p"] = xr.DataArray(buf_p, dims=dims, coords=coords)
        ds_new["p"].attrs["units"] = "hPa"

        ds_new["t"] = xr.DataArray(buf_t, dims=dims, coords=coords)
        ds_new["t"].attrs["units"] = "K"

        ds_new["e"] = xr.DataArray(buf_e, dims=dims, coords=coords)
        ds_new["e"].attrs["units"] = "hPa"

        # Copy site information and sort by height for consistency
        ds_new["lon"], ds_new["lat"], ds_new["site"] = ds.lon, ds.lat, ds.site
        self.ds = ds_new.sortby("h", ascending=False)

    @track_step("7/10: Compute refractive index")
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

    @track_step("8/10: Compute top-level delays")
    def compute_top_level_delay(self) -> None:
        """Compute ZHD at top model level using Saastamoinen model (boundary condition).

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

    @track_step("9/10: Perform Simpson integration")
    def simpson_numerical_integration(self) -> None:
        """Integrate refractivity from top to each level using Simpson's rule.

        Output: ztd, zhd, zwd (m)
        """
        ds = (
            self.ds.sortby("pressure_level")
            if self.vertical_dimension == "pressure_level"
            else self.ds
        )

        # Reorder dimensions for integration
        dim_order = ("number", "time", "site_index", self.vertical_dimension)

        # Handle h: when vertical_level="h", h is a 1D coordinate; otherwise it's a variable
        if self.vertical_dimension == "h":
            # h is a 1D coordinate, broadcast to match other variables
            h_vals = ds.h.values  # 1D array
            # Get shape from a variable that has full dims
            ref_var = ds["n"].transpose(*dim_order)
            h = np.broadcast_to(h_vals, ref_var.shape)
        else:
            h = ds.h.transpose(*dim_order).values

        x = -h  # Negative for downward integration

        for zxd, n in [("ztd", "n"), ("zwd", "n_w"), ("zhd", "n_h")]:
            y = (
                ds[n].transpose(*dim_order).values * 1e-6
            )  # refractivity -> delay factor
            val = cumulative_simpson(y=y, x=x, axis=-1, initial=0)
            # Add top-level delay (broadcast from [n,t,s] to [n,t,s,level])
            top_val = self.top_level[zxd].values[..., np.newaxis]
            ds[zxd] = (dim_order, val + top_val)

        self.ds = ds

    @track_step("9/10: Integrate over pressure")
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

    def _vertical_interp_vectorized(self, ds, alt_da, log_cubic_interp) -> xr.Dataset:
        """Vectorized vertical interpolation for small workloads."""
        result = xr.apply_ufunc(
            log_cubic_interp,
            ds.h,
            ds.ztd,
            alt_da,
            input_core_dims=[
                [self.vertical_dimension],
                [self.vertical_dimension],
                [],
            ],
            output_core_dims=[[]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
        )
        da = result.expand_dims(h=[0]).transpose("number", "site_index", "time", "h")
        return xr.Dataset({"ztd": da})

    def _vertical_interp_parallel(
        self,
        ds,
        h_all,
        ztd_all,
        alt,
        log_cubic_interp,
        num_dim,
        time_dim,
        site_dim,
        total_tasks,
    ) -> xr.Dataset:
        """Parallel vertical interpolation for heavy workloads."""
        out = np.empty((num_dim, time_dim, site_dim), dtype=float)

        def _interp_one(n, t, s):
            return log_cubic_interp(h_all[n, t, s], ztd_all[n, t, s], alt[s])

        with joblib_rich_progress("10/10: Vertical Interpolation", total=total_tasks):
            flat = Parallel(n_jobs=self.n_jobs, batch_size=self.batch_size)(
                delayed(_interp_one)(n, t, s)
                for n in range(num_dim)
                for t in range(time_dim)
                for s in range(site_dim)
            )
        out[:] = np.array(flat).reshape(num_dim, time_dim, site_dim)
        da = xr.DataArray(
            out,
            dims=("number", "time", "site_index"),
            coords={
                "number": ds.number,
                "time": ds.time,
                "site_index": ds.site_index,
            },
        ).transpose("number", "site_index", "time")
        return xr.Dataset({"ztd": da})

    @track_step("10/10: Interpolate to site height")
    def vertical_interpolate_to_site(self) -> xr.Dataset:
        ds = self.ds

        def log_linear_interp(
            x: np.ndarray, y: np.ndarray, xnew: np.ndarray
        ) -> np.ndarray:
            """Log-linear interpolation assuming the input is sorted."""
            if x[0] > x[-1]:
                x, y = x[::-1], y[::-1]
            mask = np.isfinite(y)
            x_filt, y_filt = x[mask], y[mask]
            if x_filt.size < 2:
                raise ValueError(
                    f"Not enough valid points: only {x_filt.size} available"
                )
            log_y = np.log(np.maximum(y_filt, 1e-12))
            return np.exp(np.interp(xnew, x_filt, log_y))

        # Broadcast h and ztd when vertical_dimension is h
        if self.vertical_dimension == "h":
            h_da, ztd_da = xr.broadcast(ds.h, ds.ztd)
        else:
            h_da = ds.h
            ztd_da = ds.ztd

        h_all = h_da.transpose(
            "number", "time", "site_index", self.vertical_dimension
        ).values
        ztd_all = ztd_da.transpose(
            "number", "time", "site_index", self.vertical_dimension
        ).values
        alt = ds.alt.values
        num_dim, time_dim, site_dim, _ = ztd_all.shape
        total_tasks = num_dim * time_dim * site_dim

        # Pressure Level Mode: Hybrid Vectorized Scheme
        # Uses Log-Linear Interpolation for sites within grid and WMO Physics Extrapolation for sites below grid
        if self.vertical_dimension == "pressure_level":
            p_values = ds.pressure_level.values
            t_all = ds.t.transpose(
                "number", "time", "site_index", "pressure_level"
            ).values
            e_all = ds.e.transpose(
                "number", "time", "site_index", "pressure_level"
            ).values

            # Refractivity gives the exact slope dZTD/dh = -N, used with "pressure" integration
            use_slope = self._integration_method == "pressure"
            n_all = (
                ds.n.transpose("number", "time", "site_index", "pressure_level").values
                if use_slope
                else ztd_all
            )

            # Compute Bottom Heights (vectorized)
            h_bottom_all = np.nanmin(h_all, axis=-1)

            # Identify sites needing extrapolation (below model bottom)
            alt_broadcast = alt[np.newaxis, np.newaxis, :]
            mask_extrap = alt_broadcast < h_bottom_all
            n_extrap = np.sum(mask_extrap)
            n_interp = total_tasks - n_extrap
            logger.debug(f"Interpolation: {n_interp}, Extrapolation: {n_extrap}")

            # Initialize output buffer
            out = np.empty((num_dim, time_dim, site_dim), dtype=float)

            # A. Vectorized Interpolation Path
            if n_interp > 0:
                interp_indices = np.where(~mask_extrap)
                n_idx, t_idx, s_idx = interp_indices

                h_in = h_all[n_idx, t_idx, s_idx, :]
                ztd_in = ztd_all[n_idx, t_idx, s_idx, :]
                n_in = n_all[n_idx, t_idx, s_idx, :]
                h_out = alt[s_idx]

                def _vectorized_interp_kernel(h_batch, z_batch, n_batch, h_target_batch):
                    """Vectorized Log-Linear (or cubic Hermite) Interpolation."""
                    if h_batch[0, 0] > h_batch[0, -1]:
                        h_batch = np.flip(h_batch, axis=1)
                        z_batch = np.flip(z_batch, axis=1)
                        n_batch = np.flip(n_batch, axis=1)

                    log_z = np.log(np.maximum(z_batch, 1e-12))

                    # Find bounding indices
                    mask_ge = h_batch >= h_target_batch[:, None]
                    idx = np.clip(np.argmax(mask_ge, axis=1), 1, h_batch.shape[1] - 1)

                    rows = np.arange(len(idx))
                    x1, x2 = h_batch[rows, idx - 1], h_batch[rows, idx]
                    y1, y2 = log_z[rows, idx - 1], log_z[rows, idx]

                    denom = x2 - x1
                    denom[denom == 0] = 1e-12
                    w = (h_target_batch - x1) / denom

                    if use_slope:
                        z1, z2 = z_batch[rows, idx - 1], z_batch[rows, idx]
                        m1 = -1e-6 * n_batch[rows, idx - 1] * denom
                        m2 = -1e-6 * n_batch[rows, idx] * denom
                        return (
                            (1 + 2 * w) * (1 - w) ** 2 * z1
                            + w * (1 - w) ** 2 * m1
                            + w**2 * (3 - 2 * w) * z2
                            - w**2 * (1 - w) * m2
                        )

                    return np.exp(y1 + w * (y2 - y1))

                # Execute based on batch size
                if n_interp <= self.batch_size:
                    res_interp = _vectorized_interp_kernel(h_in, ztd_in, n_in, h_out)
                else:
                    n_chunks = int(np.ceil(n_interp / self.batch_size))
                    h_chunks = np.array_split(h_in, n_chunks)
                    z_chunks = np.array_split(ztd_in, n_chunks)
                    n_in_chunks = np.array_split(n_in, n_chunks)
                    t_chunks = np.array_split(h_out, n_chunks)

                    results_chunks = Parallel(n_jobs=self.n_jobs)(
                        delayed(_vectorized_interp_kernel)(hc, zc, nc, tc)
                        for hc, zc, nc, tc in zip(
                            h_chunks, z_chunks, n_in_chunks, t_chunks
                        )
                    )
                    res_interp = np.concatenate(results_chunks)

                out[n_idx, t_idx, s_idx] = res_interp
                logger.debug(
                    f"Vectorized interpolation completed for {n_interp} points"
                )

            # B. Vectorized Extrapolation Path (WMO Physics)
            if n_extrap > 0:
                extrap_indices = np.where(mask_extrap)

                # Bottom level index (highest pressure = lowest height)
                bottom_level_idx = np.nanargmin(h_all, axis=-1)

                n_idx, t_idx, s_idx = extrap_indices
                bottom_idx_flat = bottom_level_idx[n_idx, t_idx, s_idx]

                h_bottom_ext = h_bottom_all[n_idx, t_idx, s_idx]
                ztd_bottom_ext = ztd_all[n_idx, t_idx, s_idx, bottom_idx_flat]
                p_bottom_ext = p_values[bottom_idx_flat]
                t_bottom_ext = t_all[n_idx, t_idx, s_idx, bottom_idx_flat]
                e_bottom_ext = e_all[n_idx, t_idx, s_idx, bottom_idx_flat]
                h_site_ext = alt[s_idx]

                ztd_site = calc_wmo_ztd_extrapolation(
                    h_bottom=h_bottom_ext,
                    ztd_bottom=ztd_bottom_ext,
                    p_bottom=p_bottom_ext,
                    t_bottom=t_bottom_ext,
                    e_bottom=e_bottom_ext,
                    h_site=h_site_ext,
                    refractive_index_constants=self.refractive_index_constants,
                )

                out[n_idx, t_idx, s_idx] = ztd_site
                logger.debug(f"WMO extrapolation completed for {n_extrap} points")

            da = xr.DataArray(
                out,
                dims=("number", "time", "site_index"),
                coords={
                    "number": ds.number,
                    "time": ds.time,
                    "site_index": ds.site_index,
                },
            ).transpose("number", "site_index", "time")
            ds_site = xr.Dataset({"ztd": da})

        # Height Mode (No extrapolation needed usually as resampling handles it)
        else:
            if total_tasks <= self.batch_size:
                alt_da = (
                    xr.DataArray(
                        alt, dims="site_index", coords={"site_index": ds.site_index}
                    )
                    .expand_dims(number=ds.number, time=ds.time)
                    .transpose("number", "site_index", "time")
                )
                ds_site = self._vertical_interp_vectorized(
                    ds, alt_da, log_linear_interp
                )

            else:
                ds_site = self._vertical_interp_parallel(
                    ds,
                    h_all,
                    ztd_all,
                    alt,
                    log_linear_interp,
                    num_dim,
                    time_dim,
                    site_dim,
                    total_tasks,
                )

        ds_site["site"] = ds.site
        return ds_site

    def _require_complete_profiles(self) -> None:
        """Raise an error if profiles contain NaN, e.g. masked levels below the surface."""
        if any(self.ds[v].isnull().any().item() for v in ("t", "q", "h")):
            raise ValueError(
                "NaN values found in the interpolated profiles. Check that all stations are "
                "inside the grid. For data with masked levels use vertical_level='h'"
            )

    def _run_core_pipeline(self) -> None:
        """Run core steps 2-9 on the currently loaded ``self.ds``."""
        self.top_level = None

        self.horizontal_interpolate()
        self.geopotential_to_orthometric()
        self.orthometric_to_ellipsoidal()
        self.compute_e()
        if self._integration_method == "pressure" or self._resample_p is not None:
            self._require_complete_profiles()
        if self.vertical_dimension != "pressure_level":
            self.resample_to_ellipsoidal()
        elif self._resample_p is not None:
            self.resample_to_pressure()
        self.compute_refractive_index()
        self.compute_top_level_delay()
        if self._integration_method == "pressure":
            self.pressure_numerical_integration()
        else:
            self.simpson_numerical_integration()

    def _run_pipeline_long_dataset(self) -> xr.Dataset:
        """Run pipeline and return Dataset for long-format conversion."""
        if self.interp_to_site:
            return self._run_pipeline_site_dataset()

        levels = self.ds.get("pressure_level")
        self._run_core_pipeline()
        if self._resample_p is not None and self.resample_p == "auto":
            # Levels inserted automatically are not part of the output
            self.ds = self.ds.sel(pressure_level=levels[levels > 0].values, method="nearest")
        return self.ds[["ztd", "site", "h"]]

    def _run_pipeline_site_dataset(self) -> xr.Dataset:
        """Run pipeline and return site-level Dataset."""
        if not self.interp_to_site:
            raise ValueError("site-level output requires interp_to_site=True")

        self._run_core_pipeline()
        return self.vertical_interpolate_to_site()[["ztd", "site"]]

    def _dataset_to_long_dataframe(self, ds_result: xr.Dataset) -> pd.DataFrame:
        """Convert pipeline Dataset result to long-format DataFrame."""
        ds_result = ds_result.assign(ztd=ds_result["ztd"] * 1000.0)  # m -> mm

        single_number = "number" in ds_result.dims and ds_result.sizes["number"] == 1
        if single_number:
            ds_result = ds_result.isel(number=0, drop=True)

        if self.interp_to_site:
            cols = ["time", "site", "ztd"] if single_number else ["time", "site", "number", "ztd"]
        else:
            cols = (
                ["time", "site", "h", "ztd"]
                if single_number
                else ["time", "site", "h", "number", "ztd"]
            )
        return ds_result.to_dataframe().reset_index()[cols]

    def _run_pipeline_matrix(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run pipeline and return matrix-format results."""
        if not self.interp_to_site:
            raise ValueError(
                "output='matrix' requires interp_to_site=True to produce site x time matrix"
            )

        ds_site = self._run_pipeline_site_dataset()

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
            If output="long": DataFrame with columns time, site, [number], ztd (mm)
            If output="matrix": tuple (ztd, site_index, time_index), with ztd in mm
        """
        if output not in ("long", "matrix"):
            raise ValueError("output must be either 'long' or 'matrix'")

        logger.debug(f"Start ZTD computation (vertical='{self.vertical_dimension}')")
        self.read_met_file()

        all_times = self.ds.time.values

        if self.time_batch_size is None or len(all_times) <= self.time_batch_size:
            if output == "long":
                ds_long = self._run_pipeline_long_dataset()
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
                    results_long.append(self._run_pipeline_long_dataset())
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
