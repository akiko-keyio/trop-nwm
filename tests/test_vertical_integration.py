import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr

from scipy.integrate import quad, simpson, trapezoid

from trop_nwm.ztd_nwm import (
    _G0,
    _RD,
    _RV,
    ZTDNWMGenerator,
    calculate_refractivity,
    dry_air_compressibility,
    extrapolate_met_parameters,
    geopotential_to_orthometric,
    normal_gravity,
    saturation_specific_humidity,
    specific_humidity_to_vapor_pressure,
)

# Levels of ECMWF open data, and a dense set covering the same range
COARSE = np.array([10, 50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000.0])
DENSE = np.unique(np.round(np.concatenate([np.geomspace(10, 1000, 200), COARSE]), 3))
SP = 101000.0  # Pa


def moist_column(p, moist_layer=0.0):
    """T, q and geopotential of an analytic column, optionally with a moist layer at 775 hPa."""
    fine = np.exp(np.linspace(np.log(1020.0), np.log(5.0), 8000))
    t = np.maximum(288.0 * (fine / 1020.0) ** 0.19, 215.0)
    q = 0.005 * (fine / 1020.0) ** 3
    q = q * (1 + moist_layer * np.exp(-(((np.log(fine / 775.0)) / 0.03) ** 2)))
    tv = t * (1 + (_RV / _RD - 1) * q)
    layers = 0.5 * (tv[1:] + tv[:-1]) * _RD * np.log(fine[:-1] / fine[1:])
    z = np.concatenate([[0.0], np.cumsum(layers)])
    above = fine <= SP / 100
    tcwv = -trapezoid(q[above], fine[above]) * 100 / _G0

    def pick(v):
        return np.interp(-np.log(p), -np.log(fine), v)

    return pick(t), np.exp(pick(np.log(q))), pick(z), tcwv


class VerticalIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.location = pd.DataFrame(
            {"site": ["A", "B"], "lat": [50.1, 50.4], "lon": [10.1, 10.3], "alt": [300.0, 1500.0]}
        )
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def write(self, p, moist_layer=0.0, members=2):
        """Write pressure-level and single-level files, return their paths."""
        t, q, z, tcwv = moist_column(p, moist_layer)
        shape = (members, 1, len(p), 3, 3)
        coords = {
            "number": np.arange(members),
            "time": [np.datetime64("2026-01-01")],
            "latitude": [50.5, 50.25, 50.0],
            "longitude": [10.0, 10.25, 10.5],
        }
        dims = ("number", "time", "level", "latitude", "longitude")
        levels = {
            k: (dims, np.broadcast_to(v[:, None, None], shape).copy())
            for k, v in (("t", t), ("q", q), ("z", z))
        }
        surface = {
            k: (dims[:2] + dims[3:], np.full(shape[:2] + shape[3:], v))
            for k, v in (("sp", SP), ("tcwv", tcwv))
        }
        folder = Path(self.folder.name)
        xr.Dataset(levels, coords={**coords, "level": p}).to_netcdf(folder / "pl.nc")
        xr.Dataset(surface, coords=coords).to_netcdf(folder / "sfc.nc")
        return folder / "pl.nc", folder / "sfc.nc"

    def generator(self, path, **kwargs):
        return ZTDNWMGenerator(path, self.location, progress_mode="simple", **kwargs)

    def test_pressure_and_height_coordinates_agree_on_dense_levels(self):
        path, _ = self.write(DENSE)
        pressure = self.generator(path).run()
        height = self.generator(path, integration_level="height").run()
        np.testing.assert_allclose(pressure.ztd, height.ztd, atol=0.3)

    def test_pressure_integration_is_accurate_on_coarse_levels(self):
        reference = self.generator(self.write(DENSE)[0]).run().ztd
        path, _ = self.write(COARSE)
        zg = self.generator(path)
        self.assertLess(np.abs(zg.run().ztd - reference).max(), 1.0)
        zg._integrate_profiles()

        # Simpson's rule on the same levels has a much larger error
        profile = zg.ds.isel(number=0, time=0, site_index=0)
        by_height = simpson(profile.n.values, x=-profile.h.values) * 1e-3
        by_pressure = float(profile.ztd[-1] - profile.ztd[0]) * 1e3
        self.assertGreater(abs(by_height - by_pressure), 5.0)

    def test_tcwv_recovers_moist_layer_between_levels(self):
        reference = self.generator(self.write(DENSE, moist_layer=1.0)[0]).run().ztd
        path, surface = self.write(COARSE, moist_layer=1.0)
        without = self.generator(path).run().ztd
        with_tcwv = self.generator(path, nwm_single_level_path=surface).run().ztd
        station_a = with_tcwv.index[::4]
        self.assertGreater(np.abs(without - reference)[station_a].max(), 4.0)
        self.assertLess(np.abs(with_tcwv - reference)[station_a].max(), 1.5)

    def test_constraint_keeps_original_levels_and_matches_column(self):
        path, surface = self.write(COARSE, moist_layer=1.0)
        zg = self.generator(path, nwm_single_level_path=surface)
        zg.read_met_file()
        q_before = zg.ds.q.isel(number=0, time=0, lat=0, lon=0).sortby("pressure_level").values
        zg._prepare_profiles()
        zg._integrate_profiles()
        profile = zg.ds.isel(number=0, time=0, site_index=0)
        kept = profile.q.sel(pressure_level=COARSE, method="nearest").values
        np.testing.assert_allclose(kept, q_before, rtol=1e-6)

        p = profile.pressure_level.values
        fine = np.linspace(p[0], SP / 100, 200_000)
        q = np.exp(np.interp(np.log(fine), np.log(p), np.log(profile.q.values)))
        column = trapezoid(q, fine) * 100 / _G0
        self.assertAlmostEqual(column, moist_column(COARSE, 1.0)[3], delta=0.02)

    def test_humidity_is_corrected_only_with_sp_and_tcwv(self):
        for coordinate in ("pressure", "height"):
            with self.subTest(integration_level=coordinate):
                path, surface = self.write(COARSE, moist_layer=1.0)
                options = {"integration_level": coordinate}
                without = self.generator(path, **options).run().ztd
                corrected = self.generator(path, nwm_single_level_path=surface, **options).run().ztd
                off = self.generator(
                    path, nwm_single_level_path=surface, tcwv_humidity_correction=False, **options
                ).run().ztd
                np.testing.assert_array_equal(off, without)
                self.assertGreater((corrected - without).max(), 3.0)

    def test_resample_p(self):
        path, surface = self.write(COARSE, moist_layer=1.0)
        ztd = {
            spacing: self.generator(
                path, nwm_single_level_path=surface, resample_p=spacing
            ).run().ztd
            for spacing in (0.005, 0.05, 0.3, 10.0)
        }
        default = self.generator(path, nwm_single_level_path=surface).run().ztd
        np.testing.assert_array_equal(ztd[0.05], default)
        error = {s: np.abs(ztd[s] - ztd[0.005]).max() for s in (0.05, 0.3, 10.0)}
        self.assertLess(error[0.05], error[0.3])
        self.assertLess(error[0.3], error[10.0])
        # No level is inserted for a spacing above that of the pressure levels
        without = self.generator(path).run().ztd
        np.testing.assert_allclose(ztd[10.0], without, atol=0.2)

    def test_threads_and_blocks_do_not_change_the_result(self):
        path, surface = self.write(COARSE, moist_layer=1.0)
        location = pd.concat([self.location.assign(alt=100.0 * i) for i in range(6)])
        location = location.assign(site=[f"S{i}" for i in range(12)]).reset_index(drop=True)
        for options in ({}, {"integration_level": "height"}, {"output_mode": "vertical_profile"}):
            with self.subTest(**options):
                arguments = dict(nwm_single_level_path=surface, progress_mode="simple", **options)
                expected = ZTDNWMGenerator(path, location, n_jobs=1, **arguments).run()
                with patch("trop_nwm.ztd_nwm._BLOCK_SIZE", 6):
                    actual = ZTDNWMGenerator(path, location, n_jobs=4, **arguments).run()
                pd.testing.assert_frame_equal(actual, expected)

    def test_grid_output_without_location(self):
        path, _ = self.write(COARSE, members=1)
        df = ZTDNWMGenerator(path, progress_mode="simple").run()
        self.assertEqual(list(df.columns), ["time", "site", "h", "ztd"])
        self.assertEqual(len(df), 9 * len(COARSE))

    def test_station_between_last_and_first_meridian_of_a_global_grid(self):
        path, _ = self.write(COARSE, members=1)
        ds = xr.load_dataset(path)
        lon = np.arange(0.0, 360.0, 90.0)
        ds = ds.isel(longitude=0, drop=True).expand_dims(longitude=lon, axis=-1).copy()
        ds["t"] = ds.t + ds.longitude / 90.0  # 0 K at 0 deg, 3 K at 270 deg
        ds.to_netcdf(Path(self.folder.name) / "global.nc")
        for lon_station, expected in ((315.0, 1.5), (-45.0, 1.5), (-90.0, 3.0), (45.0, 0.5)):
            with self.subTest(lon=lon_station):
                station = self.location.iloc[:1].assign(lon=lon_station)
                zg = ZTDNWMGenerator(
                    Path(self.folder.name) / "global.nc", station, progress_mode="simple"
                )
                zg.read_met_file()
                zg.horizontal_interpolate()
                increment = zg.ds.t.values.ravel() - ds.t.isel(longitude=0, latitude=0).values.ravel()
                np.testing.assert_allclose(increment, expected, atol=1e-9)

    def test_station_outside_a_regional_grid_raises_an_error(self):
        path, _ = self.write(COARSE)
        for lon in (9.0, 11.0):
            for coordinate in ("pressure", "height"):
                with self.subTest(lon=lon, coordinate=coordinate), self.assertRaises(ValueError):
                    ZTDNWMGenerator(
                        path,
                        self.location.assign(lon=lon),
                        integration_level=coordinate,
                        progress_mode="simple",
                    ).run()

    def test_station_below_the_height_grid_is_extrapolated(self):
        path, _ = self.write(DENSE, members=1)
        default = self.generator(path, integration_level="height").run().ztd
        raised = self.generator(
            path, integration_level="height", resample_h=(500, None, 50)
        ).run().ztd
        np.testing.assert_allclose(raised, default, atol=1.0)

    def test_inserted_levels_are_not_in_profile_output(self):
        path, surface = self.write(COARSE, members=1)
        df = self.generator(path, nwm_single_level_path=surface, output_mode="vertical_profile").run()
        self.assertEqual(len(df), len(self.location) * len(COARSE))

    def test_invalid_options(self):
        path, _ = self.write(COARSE)
        for options in (
            {"integration_level": "h"},
            {"resample_p": 0},
            {"resample_p": None},
            {"resample_p": "auto"},
            {"resample_p": np.inf},
            {"output_mode": "station"},
            {"output_mode": "profile"},
            {"output_mode": False},
            {"tcwv_humidity_correction": "yes"},
            {"resample_h": (None, None, 0)},
            {"n_jobs": 0},
        ):
            with self.subTest(**options), self.assertRaises(ValueError):
                self.generator(path, **options)
        with self.assertRaises(ValueError):  # sp and tcwv are missing
            self.generator(path, nwm_single_level_path=path).run()
        with self.assertRaises(TypeError):  # removed in 0.2.0
            self.generator(path, vertical_level="h")
        for name in ("interp_to_site", "surface_path", "vertical_coordinate"):  # renamed in 0.3.0
            with self.subTest(name=name), self.assertRaises(TypeError):
                self.generator(path, **{name: None})

    def test_time_and_number_are_kept(self):
        path, _ = self.write(COARSE, members=2)
        ds = xr.load_dataset(path)
        ds = xr.concat([ds, ds.assign_coords(time=ds.time + np.timedelta64(6, "h"))], "time")
        ds = ds.assign_coords(number=[7, 9])
        path = Path(self.folder.name) / "times.nc"
        ds.to_netcdf(path)
        for method in ("pressure", "height"):
            for mode in ("point", "vertical_profile"):
                for batch in (None, 1):
                    options = dict(
                        integration_level=method, output_mode=mode, time_batch_size=batch
                    )
                    with self.subTest(**options):
                        df = self.generator(path, **options).run()
                        self.assertEqual(sorted(df.number.unique()), [7, 9])
                        np.testing.assert_array_equal(np.sort(df.time.unique()), ds.time.values)

    def test_height_grid_above_the_data_raises_an_error(self):
        path, _ = self.write(DENSE, members=1)
        for mode in ("point", "vertical_profile"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "resample_h"):
                self.generator(
                    path,
                    integration_level="height",
                    resample_h=(None, 90000, 50),
                    output_mode=mode,
                ).run()

    def test_output_mode(self):
        path, _ = self.write(COARSE, members=1)
        location = self.location.iloc[:1]
        profile = ZTDNWMGenerator(
            path, location, output_mode="vertical_profile", progress_mode="simple"
        ).run()
        self.assertEqual(list(profile.columns), ["time", "site", "h", "ztd"])
        # h is ellipsoidal, like alt: ZTD at the height of a level is the profile value
        for level in (1, 5):
            for time, expected in profile.groupby("time"):
                expected = expected.sort_values("h").iloc[level]
                at_level = ZTDNWMGenerator(
                    path, location.assign(alt=expected.h), progress_mode="simple"
                ).run()
                self.assertEqual(list(at_level.columns), ["time", "site", "ztd"])
                actual = at_level.ztd[at_level.time == time].item()
                self.assertAlmostEqual(actual, expected.ztd, places=6)
        for options in ({"output_mode": "vertical_profile"}, {"location": None}):
            arguments = {"location": location, "progress_mode": "simple", **options}
            with self.subTest(**options), self.assertRaisesRegex(ValueError, "output_mode"):
                ZTDNWMGenerator(path, **arguments).run(output="matrix")

    def test_surface_file_must_cover_the_grid(self):
        path, surface = self.write(COARSE)
        shifted = xr.load_dataset(surface).assign_coords(longitude=[20.0, 20.25, 20.5])
        shifted.to_netcdf(Path(self.folder.name) / "shifted.nc")
        with self.assertRaises(ValueError):
            self.generator(path, nwm_single_level_path=Path(self.folder.name) / "shifted.nc").run()


    @unittest.skipUnless(find_spec("cfgrib"), "requires cfgrib")
    def test_grib_file_with_levels_surface_and_members(self):
        """One GRIB file with everything gives the same ZTD as the NetCDF files."""
        from cfgrib.xarray_to_grib import to_grib

        path, surface = self.write(COARSE, moist_layer=0.5)
        grib = Path(self.folder.name) / "all.grib"
        names = {"level": "isobaricInhPa"}
        levels = xr.load_dataset(path).rename(names)
        fields = xr.load_dataset(surface)
        packing = {"GRIB_bitsPerValue": 24}
        for var in ("t", "q", "z"):
            levels[var].attrs.update(packing, GRIB_typeOfLevel="isobaricInhPa", GRIB_shortName=var)
        for var in ("sp", "tcwv"):
            fields[var].attrs.update(packing, GRIB_typeOfLevel="surface", GRIB_shortName=var)
        to_grib(levels, grib, mode="wb")
        # Pressure levels only: sp and tcwv are absent, not an error
        without_surface = self.generator(grib)
        np.testing.assert_allclose(
            without_surface.run().ztd, self.generator(path).run().ztd, atol=0.02
        )
        self.assertNotIn("tcwv", without_surface.ds)

        to_grib(fields, grib, mode="ab")
        expected = self.generator(path, nwm_single_level_path=surface).run().ztd
        actual = self.generator(grib).run().ztd
        np.testing.assert_allclose(actual, expected, atol=0.02)

    def test_forecast_start_time_and_step_give_valid_time(self):
        """Names written by cfgrib: time (start), step and valid_time."""
        path, _ = self.write(COARSE, members=1)
        ds = xr.load_dataset(path)
        start = ds.time.values[0]
        steps = np.array([0, 12], dtype="timedelta64[h]")
        ds = ds.isel(time=0).expand_dims(step=[0, 12]).assign_coords(time=start)
        ds = ds.assign_coords(valid_time=("step", start + steps))
        ds.to_netcdf(Path(self.folder.name) / "steps.nc")
        df = self.generator(Path(self.folder.name) / "steps.nc").run()
        np.testing.assert_array_equal(np.unique(df.time.values), start + steps)

    def write_masked(self, path, mask, name="masked.nc"):
        """Copy of path with missing values where mask(ds) is True."""
        ds = xr.load_dataset(path)
        ds.where(~mask(ds)).to_netcdf(Path(self.folder.name) / name)
        return Path(self.folder.name) / name

    def test_missing_levels_below_the_surface_are_extrapolated(self):
        path, surface = self.write(COARSE, moist_layer=1.0)
        # 1000 hPa everywhere, 925 and 850 hPa only at the northern grid points
        masked = self.write_masked(
            path, lambda ds: (ds.level > 925) | ((ds.level > 800) & (ds.latitude > 50.4))
        )
        for level in ("pressure", "height"):
            for tcwv in (True, False):
                options = dict(
                    integration_level=level,
                    nwm_single_level_path=surface,
                    tcwv_humidity_correction=tcwv,
                )
                with self.subTest(**options):
                    reference = self.generator(path, **options).run()
                    with self.assertLogs("trop_nwm", "WARNING") as log:
                        actual = self.generator(masked, **options).run()
                    self.assertIn("below the surface", " ".join(log.output))
                    self.assertFalse(actual.ztd.isna().any())
                    np.testing.assert_allclose(actual.ztd, reference.ztd, atol=25)

    def test_filled_levels_follow_the_extrapolation_formulas(self):
        path, _ = self.write(COARSE, members=1)
        zg = self.generator(self.write_masked(path, lambda ds: ds.level > 800))
        zg.read_met_file()
        original = xr.load_dataset(path).isel(number=0, time=0, latitude=0, longitude=0)
        column = zg.ds.isel(number=0, time=0, lat=0, lon=0)
        for v in ("t", "q", "z"):  # valid levels are not changed
            np.testing.assert_array_equal(
                column[v].sel(pressure_level=COARSE[COARSE < 800]),
                original[v].sel(level=COARSE[COARSE < 800]),
            )
        low = column.sel(pressure_level=700.0)
        e_low = specific_humidity_to_vapor_pressure(low.q.item(), 700.0)
        for p in (850.0, 925.0, 1000.0):
            level = column.sel(pressure_level=p)
            p_h, t_h, e_h = extrapolate_met_parameters(
                700.0, low.t.item(), e_low, low.z.item() / _G0, level.z.item() / _G0
            )
            self.assertAlmostEqual(p_h, p, places=8)
            self.assertAlmostEqual(t_h, level.t.item(), places=8)
            e = specific_humidity_to_vapor_pressure(level.q.item(), p)
            self.assertAlmostEqual(e, e_h, places=10)

    def test_station_above_the_missing_levels_is_not_affected(self):
        path, _ = self.write(COARSE)
        masked = self.write_masked(path, lambda ds: ds.level > 925)
        for level in ("pressure", "height"):
            with self.subTest(level=level):
                reference = self.generator(path, integration_level=level).run()
                actual = self.generator(masked, integration_level=level).run()
                b = actual.site == "B"  # 1500 m, above the 925 hPa level
                np.testing.assert_allclose(actual.ztd[b], reference.ztd[b], atol=1e-6)

    def test_missing_values_above_the_surface_raise_an_error(self):
        path, surface = self.write(COARSE)
        masks = {
            "top": lambda ds: ds.level < 20,
            "middle": lambda ds: ds.level == 500,
            "middle and bottom": lambda ds: (ds.level == 500) | (ds.level == 1000),
            "all": lambda ds: ds.level > 0,
        }
        for name, mask in masks.items():
            masked = self.write_masked(path, mask, f"{name}.nc")
            for level in ("pressure", "height"):
                with self.subTest(name=name, level=level), self.assertRaises(ValueError):
                    self.generator(
                        masked, integration_level=level, nwm_single_level_path=surface
                    ).run()

    def test_surface_variables_in_wrong_units_raise_an_error(self):
        path, surface = self.write(COARSE)
        ds = xr.load_dataset(surface)
        ds["sp"] = ds["sp"] / 100
        ds.to_netcdf(Path(self.folder.name) / "hpa.nc")
        with self.assertRaises(ValueError):
            self.generator(path, nwm_single_level_path=Path(self.folder.name) / "hpa.nc").run()


class AnalyticAtmosphereTests(unittest.TestCase):
    """Compare with quadrature of N dh, for atmospheres given by closed formulas."""

    def check(self, q_surface, atol):
        lat, t, p_0 = 50.0, 260.0, 1013.25
        tv = t * (1 + (_RV / _RD - 1) * q_surface)
        scale = _RD * tv  # Φ = R_d T_v ln(p_0 / p), for constant T and q

        z = scale * np.log(p_0 / COARSE)
        ds = xr.Dataset(
            {
                "t": (("number", "time", "site_index", "pressure_level"), np.full((1, 1, 1, 14), t)),
                "e": (
                    ("number", "time", "site_index", "pressure_level"),
                    (q_surface * COARSE / (_RD / _RV + (1 - _RD / _RV) * q_surface))[None, None, None],
                ),
                "h": (
                    ("number", "time", "site_index", "pressure_level"),
                    geopotential_to_orthometric(lat, z / _G0)[None, None, None],
                ),
                "lat": ("site_index", [lat]),
                "geoid": ("site_index", [0.0]),
            },
            coords={"pressure_level": COARSE},
        )
        ds["p"] = ds.pressure_level
        zg = ZTDNWMGenerator("unused.nc", progress_mode="simple")
        zg.ds = ds
        zg.compute_refractive_index()
        zg.compute_top_level_delay()
        zg.pressure_numerical_integration()
        result = zg.ds.ztd.values[0, 0, 0]

        def refractivity(h):
            # Geopotential of height h, integrating normal_gravity from sea level
            phi = quad(lambda x: normal_gravity(lat, x), 0.0, h)[0]
            p = p_0 * np.exp(-phi / scale)
            e = q_surface * p / (_RD / _RV + (1 - _RD / _RV) * q_surface)
            return sum(calculate_refractivity(p, e, t))

        heights = ds.h.values[0, 0, 0]
        for i in (4, 9, 13):
            expected = result[0] + 1e-6 * quad(refractivity, heights[i], heights[0], epsabs=1e-6, limit=200)[0]
            self.assertAlmostEqual(result[i] * 1000, expected * 1000, delta=atol)

    def test_dry_isothermal_atmosphere(self):
        self.check(q_surface=0.0, atol=0.01)

    def test_moist_isothermal_atmosphere(self):
        self.check(q_surface=0.001, atol=0.01)


class ColumnWaterVaporTests(unittest.TestCase):
    """Properties of the humidity adjustment that follow from its definition."""

    def setUp(self):
        self.p = np.geomspace(100.0, 1000.0, 91)
        self.node = np.arange(0, 91, 15)
        self.t = 285.0 * (self.p / 1000.0) ** 0.19
        self.q = 0.006 * (self.p / 1000.0) ** 3

    def adjust(self, factor, p_s=1000.0, t=None):
        fine = np.geomspace(100.0, min(p_s, 1000.0), 100_000)
        q = np.exp(np.interp(np.log(fine), np.log(self.p), np.log(self.q)))
        column = trapezoid(q, fine) * 100 / _G0 + max(p_s - 1000.0, 0) * self.q[-1] * 100 / _G0
        t = self.t if t is None else t
        return ZTDNWMGenerator._match_column_water_vapor(
            self.p, t[None], self.q[None], self.node, np.array([p_s]), np.array([column * factor])
        )

    def test_no_adjustment_if_column_already_matches(self):
        q_new, _ = self.adjust(1.0)
        np.testing.assert_allclose(q_new[0], self.q, rtol=1e-4)

    def test_column_matches_and_levels_are_kept(self):
        for factor in (0.9, 1.1):
            for p_s in (870.0, 1000.0, 1020.0):
                with self.subTest(factor=factor, p_s=p_s):
                    q_new, residual = self.adjust(factor, p_s)
                    self.assertLess(abs(residual[0]), 1e-3)
                    np.testing.assert_allclose(q_new[0, self.node], self.q[self.node], rtol=1e-9)

    def test_adjustment_is_parabolic_within_a_layer_of_constant_vapor(self):
        self.q = 1.0 / self.p  # q p constant
        q_new, _ = self.adjust(1.001, t=np.full(91, 330.0))
        delta = np.log(q_new[0] / self.q)[60:76]
        s = np.linspace(0, 1, 16)
        np.testing.assert_allclose(delta / delta.max(), s * (1 - s) / (s * (1 - s)).max(), atol=1e-3)

    def test_layers_below_the_surface_are_not_adjusted(self):
        q_new, _ = self.adjust(1.1, p_s=600.0)
        below = self.p > self.p[self.node][self.p[self.node] >= 600.0][0]
        np.testing.assert_allclose(q_new[0, below], self.q[below], rtol=1e-9)

    def test_humidity_does_not_exceed_saturation(self):
        q_new, residual = self.adjust(3.0)
        q_max = np.maximum(saturation_specific_humidity(self.t, self.p), self.q)
        self.assertTrue(np.all(q_new[0] <= q_max * (1 + 1e-12)))
        self.assertGreater(residual[0], 1.0)


class RefractivityTests(unittest.TestCase):
    def test_named_formulas(self):
        p, e, t = np.array([1000.0, 500.0]), np.array([15.0, 1.0]), np.array([290.0, 255.0])
        default = np.add(*calculate_refractivity(p, e, t))
        aparicio = np.add(*calculate_refractivity(p, e, t, "aparicio2026"))
        rueger = np.add(*calculate_refractivity(p, e, t, "rueger2002"))
        np.testing.assert_array_equal(default, aparicio)
        np.testing.assert_allclose(aparicio, rueger, rtol=3e-3)

    def test_rueger2002_is_corrected_for_compressibility(self):
        """k1 Z_d, with Z_d of Owens (1967) checked against CIPM-2007 (Picard et al., 2008)."""
        p, t = 101325.0, 273.15
        z_d = 1 - p / t * 1.58123e-6 + (p / t) ** 2 * 1.83e-11
        corrected, _ = calculate_refractivity(p / 100, 0.0, t, "rueger2002")
        published, _ = calculate_refractivity(p / 100, 0.0, t, (77.689, 71.2952, 375463.0))
        self.assertAlmostEqual(corrected / published, z_d, delta=1e-5)
        self.assertAlmostEqual(dry_air_compressibility(p / 100, t), 1 / 1.000588, delta=1e-6)

    def test_dry_air_coefficient_follows_from_laboratory_polarizabilities(self):
        """Schmidt and Moldover (2003) values for N2, O2, Ar and CO2 give the dry-air term."""
        # Dielectric virial coefficients (cm3/mol), mole fractions
        a = np.array([4.38748, 3.95875, 4.14203, 7.34590])
        x = np.array([0.78081, 0.20937, 0.00933, 0.00043])
        o2_magnetic = 2 * np.pi * 3.449e-3 * 293.0 / 273.15  # cm3/mol, O2 susceptibility (CRC)
        molar = 1.5 * np.sum(a * x) + o2_magnetic * x[1]
        expected = 1e3 * molar / 28.966  # 1e6 (n - 1) per kg/m3
        n_h, _ = calculate_refractivity(1.0, 0.0, 273.15)
        density = 100.0 / (_RD * 273.15)
        np.testing.assert_allclose(n_h / density, expected, rtol=2e-4)

    def test_unknown_formula_name(self):
        with self.assertRaises(ValueError):
            calculate_refractivity(1000.0, 10.0, 290.0, "unknown")


if __name__ == "__main__":
    unittest.main()
