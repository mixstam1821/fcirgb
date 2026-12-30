"""Tests of the xarray engine and the .fci accessor (python/fcirgb/xarray_backend.py).

Reference values come from fcirgb.render(), which test_python.py compares with the CLI, and from the
synthetic files' ground truth. Lazy windows must equal the same part of the whole image exactly.
"""

import pickle

import numpy as np
import pytest

fcirgb = pytest.importorskip("fcirgb._fcirgb") and pytest.importorskip("fcirgb")
xr = pytest.importorskip("xarray")

from synth_fci import make_slot  # noqa: E402

BOX = (-30, -20, 30, 40)


@pytest.fixture(scope="module")
def slots(tmp_path_factory):
    root = tmp_path_factory.mktemp("xrslots")
    make_slot(root / "a", n=160)
    make_slot(root / "b", n=160, start="20260620121000", cycle=71)
    return root


def _open(path, **kw):
    return xr.open_dataset(path, engine="fcirgb", **kw)


# ---- opening ---------------------------------------------------------------------------
def test_engine_is_registered():
    assert "fcirgb" in xr.backends.list_engines()


def test_native_values_match_ground_truth(tmp_path):
    truth = make_slot(tmp_path / "s", n=160)
    ds = _open(tmp_path / "s", channels="ir_105")
    ref = truth.channels["ir_105"].values
    assert ds.ir_105.dims == ("time", "y", "x") and ds.ir_105.shape[1:] == ref.shape
    assert np.allclose(ds.ir_105[0].values, ref, atol=0.01, equal_nan=True)


def test_all_slots_and_channels(slots):
    ds = _open(slots)
    assert list(ds.time.dt.strftime("%H%M").values) == ["1200", "1210"]
    assert set(ds.data_vars) == set(fcirgb._fcirgb.slot_channels(list(fcirgb.find_slots(slots / "a")[0].files)))
    assert ds.ir_105.attrs["units"] == "K" and ds.vis_06.attrs["units"] == "%"


@pytest.mark.parametrize("kw", [
    {}, {"bbox": BOX}, {"bbox": BOX, "res": 25}, {"proj": "latlon", "res": "0.2deg"},
    {"proj": "merc", "res": 20, "bbox": BOX}, {"proj": "latlon", "bbox": BOX, "res": 15, "resample": "bilinear"},
])  # fmt: skip
def test_matches_render(slots, kw):
    names = ["ir_105", "vis_06"]
    ds = _open(slots / "a", channels=names, composites=["dust"], **kw)
    sc = fcirgb.render([*names, "dust"], slots / "a", **{"proj": "geos", **kw})
    for n in [*names, "dust"]:
        assert np.array_equal(ds[n].values[0], sc[n].data, equal_nan=n != "dust"), n
    assert np.allclose(ds.x, sc.grid.x(), rtol=0, atol=1e-6) and np.allclose(ds.y, sc.grid.y(), rtol=0, atol=1e-6)


# ---- laziness ------------------------------------------------------------------------------
@pytest.mark.parametrize("proj,res", [("geos", None), ("geos", 40), ("latlon", 15), ("merc", 15)])
@pytest.mark.parametrize("resample", ["nearest", "bilinear"])
def test_windows_equal_the_whole_image(slots, proj, res, resample):
    kw = dict(channels=["ir_105", "vis_06"], proj=proj, res=res, bbox=BOX, resample=resample)
    whole = _open(slots, **kw).load()
    rng = np.random.default_rng(0)
    ny, nx = whole.sizes["y"], whole.sizes["x"]
    for _ in range(12):
        r, c = np.sort(rng.choice(ny, 2, False)), np.sort(rng.choice(nx, 2, False))
        sel = dict(y=slice(*map(int, r)), x=slice(*map(int, c)))
        for n in ("ir_105", "vis_06"):
            assert np.array_equal(_open(slots, **kw)[n].isel(sel).values, whole[n].isel(sel).values, equal_nan=True)


@pytest.mark.parametrize("sel", [
    dict(time=1), dict(y=5, x=7), dict(time=0, y=-1, x=slice(None, None, 9)), dict(x=[30, 2, 2, 11]),
    dict(y=slice(None, None, -3), x=slice(40, 3, -4)), dict(time=[1, 0], y=[4, 9]), dict(time=slice(0, 0)),
    dict(y=slice(3, 3)), dict(y=slice(200, 100000), x=slice(1, 2)),
])  # fmt: skip
def test_indexing(slots, sel):
    ds = _open(slots, channels="ir_105", composites="dust", bbox=BOX)
    ref = _open(slots, channels="ir_105", composites="dust", bbox=BOX).load()
    for n in ("ir_105", "dust"):
        assert np.array_equal(ds[n].isel(sel).values, ref[n].isel(sel).values, equal_nan=n != "dust")
    pts = dict(y=xr.DataArray([1, 5, 9], dims="p"), x=xr.DataArray([2, 2, 60], dims="p"))
    assert np.array_equal(ds.ir_105.isel(pts).values, ref.ir_105.isel(pts).values, equal_nan=True)
    assert np.array_equal(ds.dust.isel(band=0, y=3).values, ref.dust.isel(band=0, y=3).values)


def test_opening_and_small_windows_read_little(slots, monkeypatch):
    import fcirgb.xarray_backend as xb

    calls = []
    real = xb._fcirgb.render_window

    class Spy:
        def __getattr__(self, k):
            return getattr(fcirgb._fcirgb, k)

        def render_window(self, *a):
            d = real(*a)
            calls.append(d["stats"])
            return d

    monkeypatch.setattr(xb, "_fcirgb", Spy())
    ds = _open(slots, channels="ir_105")
    assert calls == []
    ds.ir_105.isel(time=0, y=slice(0, 4), x=slice(0, 4)).values
    assert len(calls) == 1 and calls[0]["skipped"] == calls[0]["chunks"] - 1


def test_dask_and_pickle(slots):
    pytest.importorskip("dask")
    ds = _open(slots, channels="ir_105", bbox=BOX, chunks={"time": 1, "y": 40, "x": 50})
    ref = _open(slots, channels="ir_105", bbox=BOX).ir_105.values
    assert np.array_equal(ds.ir_105.values, ref, equal_nan=True)
    assert np.isclose(float(ds.ir_105.mean()), np.nanmean(ref))
    assert _open(slots, channels="ir_105", chunks={}).ir_105.data.numblocks == (2, 1, 1)
    lazy = pickle.loads(pickle.dumps(_open(slots, channels="ir_105", bbox=BOX)))
    assert np.array_equal(lazy.ir_105.values, ref, equal_nan=True)


def test_netcdf_round_trip(slots, tmp_path):
    ds = _open(slots, channels="ir_105", bbox=BOX)
    ds.to_netcdf(tmp_path / "o.nc")
    with xr.open_dataset(tmp_path / "o.nc") as back:
        assert np.array_equal(back.ir_105.values, ds.ir_105.values, equal_nan=True)
        assert {**back.ir_105.attrs, **back.ir_105.encoding}["grid_mapping"] == "spatial_ref"


@pytest.mark.parametrize("proj", ["geos", "latlon", "merc"])
def test_crs_is_understood(slots, proj):
    pyproj = pytest.importorskip("pyproj")
    ds = _open(slots / "a", channels="ir_105", proj=proj, res=20)
    cf = {k: v for k, v in ds.spatial_ref.attrs.items() if k not in ("spatial_ref", "GeoTransform")}
    a, b = pyproj.CRS.from_cf(cf), pyproj.CRS(ds.attrs["crs"])
    t1, t2 = (pyproj.Transformer.from_crs(4326, c, always_xy=True).transform(20.0, 38.0) for c in (a, b))
    assert np.allclose(t1, t2, atol=1e-3)


def test_errors(slots, tmp_path):
    E = fcirgb.FcirgbError
    for kw, msg in [
        ({"channels": "dust"}, "composites="), ({"composites": "ir_105"}, "unknown composite"),
        ({"channels": "ir_105", "drop_variables": "ir_105"}, "nothing to open"),
        ({"channels": "ir_105", "proj": "utm"}, "proj"),
    ]:  # fmt: skip
        with pytest.raises(E, match=msg):
            _open(slots, **kw)
    with pytest.raises(E, match="unzip"):
        _open(tmp_path / "x.zip")
    with pytest.raises(E, match="not opened with"):
        xr.Dataset().fci.rgb("dust")


# ---- accessor ------------------------------------------------------------------------------
def test_rgb_follows_the_selection(slots):
    ds = _open(slots, channels="ir_105", bbox=BOX, res=20)
    ref = fcirgb.render("dust", slots / "b", proj="geos", bbox=BOX, res=20)["dust"].data
    assert np.array_equal(ds.fci.rgb("dust").values[1], ref)
    sub = ds.isel(time=1, y=slice(10, 60), x=slice(5, 40))
    img = sub.fci.rgb("dust")
    assert img.dims == ("y", "x", "band") and img.dtype == np.uint8
    assert np.array_equal(img.values, ref[10:60, 5:40])
    assert np.array_equal(ds.isel(time=1, y=slice(None, None, 4)).fci.rgb("dust").values, ref[::4])
    assert np.array_equal(ds.isel(time=1).sortby("y").fci.rgb("dust").values, ref[::-1])
    whole = ds.isel(time=1).fci.rgb("dust", coastlines=True).values.astype(int)
    part = ds.isel(time=1, y=slice(20, 200), x=slice(90, 250)).fci.rgb("dust", coastlines=True).values
    assert (whole != ref).any() and abs(whole[20:200, 90:250] - part).max() <= 1  # same lines in a window
    blend = fcirgb.render("natural_color", slots / "b", proj="geos", bbox=BOX, res=20, night="fog", sunz=True)
    fine = _open(slots, channels="vis_06", bbox=BOX, res=20)  # same grid as the 1 km channels of the composite
    got = fine.isel(time=1).fci.rgb("natural_color", night="fog", sunz=True)
    assert np.array_equal(got.values, blend["natural_color+fog"].data)
    with pytest.raises(fcirgb.FcirgbError, match="regrid"):
        ds.fci.rgb("dust", res=3)


def test_regrid(slots):
    ds = _open(slots, channels=["ir_105", "wv_63"], bbox=BOX)
    out = ds.fci.regrid("latlon", res=15)
    ref = fcirgb.render("ir_105", slots / "a", proj="latlon", bbox=BOX, res=15)["ir_105"].data
    assert set(out.data_vars) == {"ir_105", "wv_63"}
    assert np.array_equal(out.ir_105.values[0], ref, equal_nan=True)
    one = ds.isel(time=1).fci.regrid("merc", res=15, composites="dust")
    assert one.dust.dims == ("y", "x", "band") and list(one.data_vars) == ["dust"]
    # a selection keeps (at least) its own area
    sub = ds.isel(y=slice(20, 60), x=slice(30, 70))
    ll = sub.fci.add_lonlat()
    r = sub.fci.regrid("latlon", res=15)
    assert float(r.x.min()) <= float(ll.lon.min()) + 0.3 and float(r.x.max()) >= float(ll.lon.max()) - 0.3
    assert float(r.y.min()) <= float(ll.lat.min()) + 0.3 and float(r.y.max()) >= float(ll.lat.max()) - 0.3
    assert r.sizes["x"] < ds.fci.regrid("latlon", res=15).sizes["x"]


def test_fused_load(slots):
    ds = _open(slots, channels=["ir_105", "vis_06"], composites="dust", bbox=BOX)
    for d in (ds, ds.isel(y=slice(3, 50, 2), x=[9, 4, 30]), ds.isel(time=[1]), ds.isel(time=1)):
        got, ref = d.fci.load(), d.load()
        for n in ds.data_vars:
            assert got[n].dims == ref[n].dims
            assert np.array_equal(got[n].values, ref[n].values, equal_nan=n != "dust"), n


@pytest.mark.parametrize("proj", ["geos", "latlon", "merc"])
def test_lonlat(slots, proj):
    ds = _open(slots, channels="ir_105", proj=proj, res=20)
    lon, lat = 20.0, 38.0
    p = ds.fci.sel_lonlat(lon, lat)
    assert p.ir_105.dims == ("time",)
    ll = ds.fci.add_lonlat()
    k = ((ll.lon - lon) ** 2 + (ll.lat - lat) ** 2).argmin(["y", "x"])
    assert abs(int(k["y"]) - int(np.argmin(abs(ds.y.values - float(p.y))))) <= 1
    assert abs(int(k["x"]) - int(np.argmin(abs(ds.x.values - float(p.x))))) <= 1
    assert ds.fci.sel_lonlat([20, 10], [38, 0]).ir_105.dims == ("time", "point")
    with pytest.raises(fcirgb.FcirgbError, match="outside"):
        ds.fci.sel_lonlat(170, 0)


def test_missing_chunk_is_nan(slots, tmp_path):
    import shutil

    for f in fcirgb.find_slots(slots / "a")[0].files:
        if not f.endswith("_0002.nc"):
            shutil.copy(f, tmp_path)
    a = _open(tmp_path, channels="ir_105").ir_105[0].values
    assert np.isnan(a[40:80]).all() and np.isfinite(a[:40]).any() and np.isfinite(a[80:]).any()


def test_fcidecomp_files(tmp_path):
    """JPEG-LS compressed files (FCIDECOMP filter) work when hdf5plugin is installed."""
    h5py, hdf5plugin = pytest.importorskip("h5py"), pytest.importorskip("hdf5plugin")
    make_slot(tmp_path / "s", n=160, channels=["ir_105"])
    ref = _open(tmp_path / "s", channels="ir_105").ir_105.values
    for f in (tmp_path / "s").glob("*BODY*.nc"):
        with h5py.File(f, "a") as h:
            g = h["data/ir_105/measured"]
            old = g["effective_radiance"]
            v, attrs = old[()], {k: a for k, a in old.attrs.items() if k not in ("DIMENSION_LIST", "_Netcdf4Dimid")}
            del g["effective_radiance"]
            new = g.create_dataset("effective_radiance", data=v, chunks=(20, 80), **hdf5plugin.FciDecomp())
            new.attrs.update(attrs)
    assert np.array_equal(_open(tmp_path / "s", channels="ir_105").ir_105.values, ref, equal_nan=True)
