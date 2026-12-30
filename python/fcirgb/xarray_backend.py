"""xarray engine and ``.fci`` accessor on top of the fcirgb Rust engine.

::

    import xarray as xr

    ds = xr.open_dataset("path/to/slots", engine="fcirgb", channels=["ir_105", "wv_63"],
                         bbox=(19, 34, 29, 42))       # lazy: only metadata is read here
    ds.ir_105.isel(time=0).mean().values              # reads, decodes, calibrates on all cores

    ds.fci.rgb("dust")                                 # RGBA image on the grid of ds
    ds.fci.regrid(proj="latlon", res=2)                # new lazy Dataset, sampled from the files
    ds.fci.sel_lonlat(23.73, 37.98)                    # nearest pixel

xarray finds the engine through the ``xarray.backends`` entry point; no import is needed for
``open_dataset``, and opening a dataset also registers the accessor. See docs/XARRAY.md.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from typing import Any, Optional, Union

import numpy as np
import xarray as xr
from xarray.backends import BackendArray, BackendEntrypoint
from xarray.core import indexing

from . import (
    CHANNELS,
    FcirgbError,
    GridInfo,
    __version__,
    _common_args,
    _fcirgb,
    _input_list,
    _what,
    find_slots,
    lonlat_to_scan,
    recipes,
)

__all__ = ["FciAccessor", "FcirgbBackendEntrypoint"]

ATTR = "fcirgb_source"
_NO_LIMIT = 2**62  # the size check is meant for images rendered at once, not for lazy arrays
_FCI_NAME = re.compile(r"FCI-1C-RRAD-.*\.nc$")
_ENGINE_OPTIONS = ("proj", "bbox", "res", "resample", "sunz", "hrfi", "flip_x", "threads")


# ---------------------------------------------------------------------------
# Grid (JSON-friendly, so it can travel in the attributes and be pickled for dask)
# ---------------------------------------------------------------------------
def _grid_info(g: dict) -> GridInfo:
    return GridInfo(
        proj=g["proj"], crs=g["crs"], width=g["width"], height=g["height"],
        geotransform=tuple(g["geotransform"]), extent=tuple(g["extent"]),
        bounds=None if g["bounds"] is None else tuple(g["bounds"]), geos=tuple(g["geos"]),
    )  # fmt: skip


def _plan(what: Sequence[str], files: Sequence[str], options: dict) -> dict:
    g = _fcirgb.plan_grid(_args(what, files, options))
    return {k: list(v) if isinstance(v, tuple) else v for k, v in g.items()}


def _args(what: Sequence[str], files: Sequence[str], options: dict) -> list[str]:
    opts = {"max_pixels": _NO_LIMIT, **options}
    # --format=tif only lifts the CLI's "channels need GeoTIFF" check; nothing is written.
    return [_what(what), *_input_list(files), "--format=tif", *_common_args(**opts)]


def _read_window(what, files, options, grid, window) -> list[np.ndarray]:
    d = _fcirgb.render_window(
        _args(what, files, options), tuple(grid["native"]), (grid["height"], grid["width"]),
        tuple(grid["geos"]), window,
    )  # fmt: skip
    return [p["data"] for p in d["products"]]


# ---------------------------------------------------------------------------
# Lazy array
# ---------------------------------------------------------------------------
def _span(key, size: int) -> tuple[int, int, Any]:
    """Smallest contiguous range that holds an int / slice / integer-array key, and the key inside it."""
    if isinstance(key, slice):
        r = range(size)[key]
        if len(r) == 0:
            return 0, 0, slice(0, 0)
        lo, hi = min(r[0], r[-1]), max(r[0], r[-1])
        if r.step == 1:
            return lo, hi - lo + 1, slice(None)
        return lo, hi - lo + 1, np.arange(r[0] - lo, r[-1] - lo + (1 if r.step > 0 else -1), r.step)
    if np.ndim(key) == 0:
        k = int(key)
        return (k + size if k < 0 else k), 1, 0
    k = np.asarray(key)
    if k.size == 0:
        return 0, 0, k
    k = np.where(k < 0, k + size, k)
    lo = int(k.min())
    return lo, int(k.max()) - lo + 1, k - lo


class _FciArray(BackendArray):
    """One product (time, y, x) or, for composites, (time, y, x, band). Reads only what is indexed."""

    def __init__(self, name: str, slots: list[list[str]], options: dict, grid: dict, rgb: bool):
        self.name, self.slots, self.options, self.grid, self.rgb = name, slots, options, grid, rgb
        self.shape = (len(slots), grid["height"], grid["width"]) + ((4,) if rgb else ())
        self.dtype = np.dtype(np.uint8 if rgb else np.float32)

    def __getitem__(self, key: indexing.ExplicitIndexer):
        return indexing.explicit_indexing_adapter(key, self.shape, indexing.IndexingSupport.OUTER, self._read)

    def _read(self, key: tuple) -> np.ndarray:
        t, y, x, *band = key
        times = np.arange(self.shape[0])[t]
        r0, nr, yk = _span(y, self.shape[1])
        c0, nc, xk = _span(x, self.shape[2])
        many = np.atleast_1d(times)

        def pick(a):  # outer indexing inside the window; an integer drops its dimension
            a = a[:, xk][yk]
            return a[..., band[0]] if band else a

        out = None
        for i, k in enumerate(many):
            if nr and nc:
                a = _read_window([self.name], self.slots[k], self.options, self.grid, (r0, nr, c0, nc))[0]
            else:
                a = np.empty((nr, nc) + self.shape[3:], self.dtype)
            a = pick(a)
            if np.ndim(times) == 0:
                return np.asarray(a)
            if out is None:
                out = np.empty((len(many),) + a.shape, self.dtype)
            out[i] = a
        if out is None:  # no time selected
            return np.empty((0,) + pick(np.empty((nr, nc) + self.shape[3:], self.dtype)).shape, self.dtype)
        return out


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
def _times(slots) -> np.ndarray:
    def one(s):
        if not s.start:
            return np.datetime64("NaT", "ns")
        d = s.start
        return np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:8]}T{d[8:10]}:{d[10:12]}:{d[12:14]}", "ns")

    return np.array([one(s) for s in slots], dtype="datetime64[ns]")


def _coords(g: GridInfo) -> dict:
    if g.proj == "latlon":
        ax = {"units": "degrees_north", "standard_name": "latitude"}, {"units": "degrees_east", "standard_name": "longitude"}
    else:
        ax = tuple({"units": "m", "standard_name": f"projection_{d}_coordinate"} for d in "yx")
    return {
        "y": ("y", g.y(), {**ax[0], "axis": "Y"}),
        "x": ("x", g.x(), {**ax[1], "axis": "X"}),
        "spatial_ref": ((), 0, _grid_mapping(g)),
    }


def _grid_mapping(g: GridInfo) -> dict:
    """CF grid mapping, plus what rioxarray / GDAL read (spatial_ref, GeoTransform)."""
    h, a, b, lon0 = g.geos
    ell = {"semi_major_axis": a, "semi_minor_axis": b}
    if g.proj == "geos":
        m = {
            "grid_mapping_name": "geostationary", "perspective_point_height": h, **ell,
            "longitude_of_projection_origin": lon0, "latitude_of_projection_origin": 0.0,
            "sweep_angle_axis": "y", "false_easting": 0.0, "false_northing": 0.0,
        }  # fmt: skip
    elif g.proj == "latlon":
        m = {"grid_mapping_name": "latitude_longitude", **ell, "longitude_of_prime_meridian": 0.0}
    else:  # Web-Mercator is a Mercator on a sphere
        m = {
            "grid_mapping_name": "mercator", "earth_radius": 6378137.0, "standard_parallel": 0.0,
            "longitude_of_projection_origin": 0.0, "false_easting": 0.0, "false_northing": 0.0,
        }  # fmt: skip
    return {**m, "spatial_ref": g.crs, "GeoTransform": " ".join(repr(v) for v in g.geotransform)}


def _var_attrs(name: str) -> dict:
    if name not in CHANNELS:
        desc = {r.name: r.description for r in recipes()}.get(name.split("+")[0], "")
        return {"long_name": f"{name} RGB composite", "description": desc}
    if name.startswith(("vis", "nir")):
        return {"units": "%", "standard_name": "toa_bidirectional_reflectance", "long_name": f"{name} reflectance"}
    return {"units": "K", "standard_name": "toa_brightness_temperature", "long_name": f"{name} brightness temperature"}


def _open_slots(inputs) -> list:
    for p in inputs:
        if os.fspath(p).lower().endswith(".zip"):
            raise FcirgbError(f"{p}: unzip the EUMETSAT product first and give the folder (or its .nc files)")
    return find_slots(inputs)


def _as_list(v) -> Optional[list[str]]:
    if v is None:
        return None
    return [s.strip() for s in v.split(",")] if isinstance(v, str) else list(v)


def _build(inputs, slots, what: list[str], options: dict, grid: Optional[dict] = None) -> xr.Dataset:
    """The lazy Dataset of ``what`` for ``slots``; every slot shares the grid of the first one."""
    if grid is None:
        grid = _plan(what, slots[0].files, options)
    g = _grid_info(grid)
    files = [list(s.files) for s in slots]
    data = {}
    for name in what:
        rgb = name not in CHANNELS
        arr = _FciArray(name, files, options, grid, rgb)
        dims = ("time", "y", "x") + (("band",) if rgb else ())
        enc = {"grid_mapping": "spatial_ref", "preferred_chunks": {"time": 1, "y": g.height, "x": g.width}}
        data[name] = xr.Variable(dims, indexing.LazilyIndexedArray(arr), _var_attrs(name), enc)
    coords = {"time": ("time", _times(slots), {"standard_name": "time", "long_name": "slot start"}), **_coords(g)}
    if any(n not in CHANNELS for n in what):
        coords["band"] = ("band", np.array(["r", "g", "b", "a"]))
    source = {
        "inputs": [os.path.abspath(p) for p in inputs],
        "options": options,
        "grid": grid,
    }
    attrs = {
        "Conventions": "CF-1.8", "title": "MTG FCI Level-1c", "crs": g.crs,
        "history": f"read by fcirgb {__version__}", ATTR: json.dumps(source),
    }  # fmt: skip
    return xr.Dataset(data, coords, attrs)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class FcirgbBackendEntrypoint(BackendEntrypoint):
    """``xr.open_dataset(path, engine="fcirgb")``: MTG FCI L1c files, calibrated, lazy, on one grid.

    Parameters (besides xarray's own)
    ---------------------------------
    filename_or_obj
        A folder with one or more slots (searched recursively), a ``.nc`` file, or a list of them.
        Every slot becomes one step of the ``time`` dimension.
    channels
        Channel names, e.g. ``["ir_105", "vis_06"]`` or ``"ir_105,vis_06"``. Default: all in the files.
    composites
        RGB composites to add as ``uint8`` variables with a ``band`` dimension, e.g. ``["dust"]``.
    bbox
        ``(west, south, east, north)`` in degrees.
    proj
        ``"geos"`` (default: the satellite's own pixels, no resampling), ``"latlon"`` or ``"merc"``.
    res
        Pixel size: a number (km), ``"2.5km"``, ``"0.05deg"`` or ``"native"`` (geos only, default). With
        ``"native"`` the finest requested channel sets the grid; coarser ones are repeated onto it.
    resample
        ``"nearest"`` (default) or ``"bilinear"``.
    sunz
        ``True``: solar-zenith correction of VIS/NIR.
    hrfi, flip_x, threads
        As in :func:`fcirgb.render`.
    """

    description = "MTG FCI Level-1c NetCDF files, decoded and resampled by the fcirgb Rust engine"
    url = "https://github.com/mixstam1821/fcirgb/blob/main/docs/XARRAY.md"
    open_dataset_parameters = (
        "filename_or_obj", "drop_variables", "channels", "composites", "proj", "bbox", "res", "resample",
        "sunz", "hrfi", "flip_x", "threads",
    )  # fmt: skip

    def open_dataset(
        self,
        filename_or_obj,
        *,
        drop_variables=None,
        channels: Union[str, Sequence[str], None] = None,
        composites: Union[str, Sequence[str], None] = None,
        proj: str = "geos",
        bbox: Optional[Sequence[float]] = None,
        res: Union[float, str, None] = None,
        resample: str = "nearest",
        sunz: bool = False,
        hrfi: bool = True,
        flip_x: bool = True,
        threads: Optional[int] = None,
    ) -> xr.Dataset:
        inputs = [filename_or_obj] if isinstance(filename_or_obj, (str, os.PathLike)) else list(filename_or_obj)
        inputs = [os.fspath(p) for p in inputs]
        slots = _open_slots(inputs)
        channels, composites = _as_list(channels), _as_list(composites) or []
        if channels is None:
            channels = [] if composites else _fcirgb.slot_channels(list(slots[0].files), hrfi)
        unknown = [c for c in channels if c not in CHANNELS]
        if unknown:
            raise FcirgbError(f"unknown channel(s) {unknown}; use {CHANNELS} (RGB names go in composites=)")
        known = [r.name for r in recipes()]
        unknown = [c for c in composites if c not in known]
        if unknown:
            raise FcirgbError(f"unknown composite(s) {unknown}; use {known}")
        drop = {drop_variables} if isinstance(drop_variables, str) else set(drop_variables or ())
        what = [n for n in dict.fromkeys([*channels, *composites]) if n not in drop]
        if not what:
            raise FcirgbError("nothing to open: no channels or composites left")
        options = {
            "proj": proj, "bbox": None if bbox is None else [float(v) for v in bbox], "res": res,
            "resample": resample, "sunz": sunz, "hrfi": hrfi, "flip_x": flip_x, "threads": threads,
        }  # fmt: skip
        return _build(inputs, slots, what, options)

    def guess_can_open(self, filename_or_obj) -> bool:
        """Only folders that directly hold FCI L1c files (single .nc files stay with netCDF4)."""
        try:
            if isinstance(filename_or_obj, (str, os.PathLike)) and os.path.isdir(filename_or_obj):
                with os.scandir(filename_or_obj) as it:
                    return any(_FCI_NAME.search(e.name) for e in it)
        except OSError:
            pass
        return False


# ---------------------------------------------------------------------------
# Accessor
# ---------------------------------------------------------------------------
@xr.register_dataset_accessor("fci")
class FciAccessor:
    """``ds.fci``: operations that go back to the FCI files in one fused, parallel pass.

    They use the *files* behind the dataset for the time steps and area that ``ds`` still has.
    Changes you made to the values in ``ds`` (masks, arithmetic) are therefore not seen.
    """

    def __init__(self, ds: xr.Dataset):
        self._ds = ds

    # ---- where the dataset came from
    @property
    def _src(self) -> dict:
        raw = self._ds.attrs.get(ATTR)
        if raw is None:
            raise FcirgbError(
                'this Dataset was not opened with engine="fcirgb" (or its attributes were dropped; '
                "use xr.set_options(keep_attrs=True) or call .fci on the original)"
            )
        return json.loads(raw)

    @property
    def grid(self) -> GridInfo:
        """The full grid the dataset was opened on (before any selection)."""
        return _grid_info(self._src["grid"])

    def _slots(self, src: dict) -> list:
        slots = _open_slots(src["inputs"])
        if "time" not in self._ds.coords:
            return slots
        have = {t: s for t, s in zip(_times(slots).astype("int64").tolist(), slots)}
        want = np.atleast_1d(self._ds["time"].values).astype("datetime64[ns]").astype("int64").tolist()
        try:
            return [have[t] for t in want]
        except KeyError:
            raise FcirgbError("the dataset has times that are not in its source files") from None

    def _index(self, grid: GridInfo) -> tuple[np.ndarray, np.ndarray]:
        """Rows and columns of the opened grid that ds still has."""
        out = []
        for dim, full, n in (("y", grid.y(), grid.height), ("x", grid.x(), grid.width)):
            if dim not in self._ds.coords:
                raise FcirgbError(f"the dataset has no {dim!r} coordinate any more")
            v = np.atleast_1d(self._ds[dim].values)
            step = (full[-1] - full[0]) / (n - 1) if n > 1 else 1.0
            pos = (v - full[0]) / step
            k = np.rint(pos).astype(int)
            if v.size == 0 or np.abs(pos - k).max() > 0.01 or k.min() < 0 or k.max() >= n:
                raise FcirgbError(f"the {dim!r} coordinate is not a selection of the opened grid")
            out.append(k)
        return out[0], out[1]

    # ---- one pass for everything
    def load(self) -> xr.Dataset:
        """All variables in memory, read together: files are opened once instead of once per variable."""
        src = self._src
        grid = src["grid"]
        rows, cols = self._index(_grid_info(grid))
        names = [n for n in self._ds.data_vars if n in CHANNELS or n in {r.name for r in recipes()}]
        dims = {n: self._ds[n].dims for n in names}
        for n, d in dims.items():
            if d not in (t + ("y", "x") + b for t in ((), ("time",)) for b in ((), ("band",))):
                raise FcirgbError(f"{n}: dimensions {d} changed since opening; use .load() instead")
        out = self._read_many(names, src, rows, cols)
        new = self._ds.copy()
        for n in names:
            data = out[n] if "time" in dims[n] else out[n][0]
            new[n] = (dims[n], data, self._ds[n].attrs, self._ds[n].encoding)
        return new

    def _read_many(self, names, src, rows, cols, **extra) -> dict:
        r0, nr, yk = _span(rows, src["grid"]["height"])
        c0, nc, xk = _span(cols, src["grid"]["width"])
        whole = np.array_equal(yk, np.arange(nr)) and np.array_equal(xk, np.arange(nc))
        slots, out = self._slots(src), {}
        for i, s in enumerate(slots):
            arrs = _read_window(names, s.files, {**src["options"], **extra}, src["grid"], (r0, nr, c0, nc))
            for n, a in zip(names, arrs):
                a = a if whole else a[:, xk][yk]
                if len(slots) == 1:
                    out[n] = a[None]  # no copy
                else:
                    out.setdefault(n, np.empty((len(slots),) + a.shape, a.dtype))[i] = a
        return out

    # ---- products
    def rgb(self, composite: str, *, night: Optional[str] = None, **options) -> xr.DataArray:
        """An RGB composite on the grid, area and times of the dataset, in memory.

        The channels it needs are read from the files, whether or not ds has them. ``options``:
        ``sunz``, ``twilight`` and the overlay options of :func:`fcirgb.render` (``coastlines``,
        ``borders``, ``grid``, ``lines``, ``label``, ...).

        Returns ``uint8`` ``(time, y, x, band)`` with bands r, g, b, a (alpha 0 = no data); ``time`` is
        left out when ds has a single, already selected time. ``rgb.plot.imshow()`` works directly.
        """
        bad = set(options) & {"proj", "bbox", "res", "crop", "max_pixels"}
        if bad:
            raise FcirgbError(f"{sorted(bad)}: the image uses the grid of ds; call ds.fci.regrid(...) first")
        src = self._src
        known = [r.name for r in recipes()]
        if composite not in known:
            raise FcirgbError(f"unknown composite {composite!r}; use {known}")
        rows, cols = self._index(_grid_info(src["grid"]))
        data = self._read_many([composite], src, rows, cols, night=night, **options)[composite]
        name = f"{composite}+{night}" if night else composite
        ds = self._ds
        coords = {"y": np.atleast_1d(ds["y"].values), "x": np.atleast_1d(ds["x"].values), "band": ["r", "g", "b", "a"]}
        coords["spatial_ref"] = ds.coords["spatial_ref"] if "spatial_ref" in ds.coords else ((), 0, _grid_mapping(self.grid))
        dims: tuple[str, ...] = ("time", "y", "x", "band")
        if "time" in ds.coords:
            coords["time"] = ds["time"].variable
        if "time" not in ds.dims and len(data) == 1:
            data, dims = data[0], dims[1:]
        da = xr.DataArray(data, coords, dims, name, {**_var_attrs(name), "crs": self.grid.crs})
        da.encoding["grid_mapping"] = "spatial_ref"
        return da

    def regrid(
        self,
        proj: str = "latlon",
        *,
        res: Union[float, str, None] = None,
        bbox: Optional[Sequence[float]] = None,
        resample: Optional[str] = None,
        channels: Union[str, Sequence[str], None] = None,
        composites: Union[str, Sequence[str], None] = None,
    ) -> xr.Dataset:
        """The same times on another grid, as a new lazy Dataset (sampled from the original pixels).

        ``bbox`` defaults to the area of ds; ``channels`` / ``composites`` to the variables of ds;
        ``res`` to 4 km (or native pixels for ``proj="geos"``).
        """
        src = self._src
        opt = src["options"]
        if channels is None and composites is None:
            known = {r.name for r in recipes()}
            channels = [n for n in self._ds.data_vars if n in CHANNELS]
            composites = [n for n in self._ds.data_vars if n in known]
        what = list(dict.fromkeys([*(_as_list(channels) or []), *(_as_list(composites) or [])]))
        if not what:
            raise FcirgbError("nothing to regrid: name channels= or composites=")
        options = {**opt, "proj": proj, "res": res, "bbox": list(bbox) if bbox is not None else self._bbox(src)}
        if resample is not None:
            options["resample"] = resample
        out = _build(src["inputs"], self._slots(src), what, options)
        if "time" in self._ds.coords and "time" not in self._ds.dims:
            out = out.isel(time=0)
        return out

    def _bbox(self, src: dict) -> Optional[list[float]]:
        """lon/lat box of the current selection; None = the engine's default (whole visible area)."""
        g = _grid_info(src["grid"])
        rows, cols = self._index(g)
        if len(rows) == g.height and len(cols) == g.width:
            if src["options"]["bbox"] is not None:
                return src["options"]["bbox"]
            if g.proj == "geos":
                return None
        ry = np.linspace(rows.min(), rows.max() + 1, 65)  # pixel edges
        rx = np.linspace(cols.min(), cols.max() + 1, 65)
        gt = g.geotransform
        x, y = np.meshgrid(gt[0] + rx * gt[1], gt[3] + ry * gt[5])
        lon, lat = _to_lonlat(g, x, y)
        if not np.isfinite(lon).any():
            raise FcirgbError("the selected area does not see the Earth; give bbox=")
        lim = 85.0 if g.proj == "merc" else 90.0
        return [
            max(float(np.nanmin(lon)), -180.0), max(float(np.nanmin(lat)), -lim),
            min(float(np.nanmax(lon)), 180.0), min(float(np.nanmax(lat)), lim),
        ]  # fmt: skip

    # ---- lon / lat
    def add_lonlat(self) -> xr.Dataset:
        """ds with 2-D ``lon`` and ``lat`` coordinates (degrees, NaN off the Earth)."""
        x, y = np.meshgrid(np.atleast_1d(self._ds["x"].values), np.atleast_1d(self._ds["y"].values))
        lon, lat = _to_lonlat(self.grid, x, y)
        return self._ds.assign_coords(
            lon=(("y", "x"), lon, {"units": "degrees_east", "standard_name": "longitude"}),
            lat=(("y", "x"), lat, {"units": "degrees_north", "standard_name": "latitude"}),
        )

    def sel_lonlat(self, lon, lat) -> xr.Dataset:
        """The nearest pixel(s) to lon/lat (degrees), in any projection.

        Scalars drop ``y`` and ``x``; equally long lists give a ``point`` dimension.
        """
        scalar = np.isscalar(lon) and np.isscalar(lat)
        lo, la = np.broadcast_arrays(np.atleast_1d(np.asarray(lon, float)), np.atleast_1d(np.asarray(lat, float)))
        g = self.grid
        if g.proj == "geos":
            h, a, b, lon0 = g.geos
            x, y = lonlat_to_scan(lo, la, lon0, h=h, a=a, b=b)
            x, y = x * h, y * h
        elif g.proj == "merc":
            x = 6378137.0 * np.radians(lo)
            y = 6378137.0 * np.log(np.tan(np.pi / 4 + np.radians(la) / 2))
        else:
            x, y = lo, la
        idx = {}
        for dim, v, step in (("y", y, abs(g.geotransform[5])), ("x", x, abs(g.geotransform[1]))):
            c = np.atleast_1d(self._ds[dim].values)
            k = np.abs(c[None, :] - np.where(np.isfinite(v), v, np.inf)[:, None]).argmin(axis=1)
            off = ~(np.abs(c[k] - v) <= step)
            if off.any():
                i = int(np.argmax(off))
                raise FcirgbError(f"lon={lo[i]}, lat={la[i]} is outside the dataset")
            idx[dim] = int(k[0]) if scalar else xr.DataArray(k, dims="point")
        return self._ds.isel(idx)


def _to_lonlat(g: GridInfo, x, y):
    if g.proj == "latlon":
        return x, y
    if g.proj == "merc":
        return np.degrees(x / 6378137.0), np.degrees(2 * np.arctan(np.exp(y / 6378137.0)) - np.pi / 2)
    from . import scan_to_lonlat

    h, a, b, lon0 = g.geos
    return scan_to_lonlat(x / h, y / h, lon0, h=h, a=a, b=b)
