#!/usr/bin/env python3
"""Is `xr.open_dataset(..., engine="fcirgb")` worth using?  One script, one verdict.

    pip install "fcirgb[xarray]" h5netcdf h5py pyproj         # + netCDF4 satpy pyresample  (recommended)
    python benchmarks/xarray_worth_it.py /path/to/one/slot     # a folder with the .nc files of one slot
    python benchmarks/xarray_worth_it.py                       # no data: writes a synthetic full-disk slot

It runs the same four everyday jobs with

  * fcirgb engine   xarray + this package
  * fcirgb direct   fcirgb.render() without xarray (what does the xarray layer cost?)
  * plain xarray    xarray + h5netcdf, calibration in numpy, exact geostationary lookup with pyproj
  * satpy           Scene + resample(nearest); skipped when not installed or when it can't read the files

Each run is a fresh process. The time is the job itself, without imports; files are in the page cache
(one discarded warm-up run). Memory is the peak of the whole process. The results are compared, so a
fast wrong answer does not count. The verdict uses the FASTEST alternative of each job.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

CH = ["ir_87", "ir_105", "ir_123"]  # the channels of the dust composite
JOBS = {
    "load": "3 calibrated channels, native pixels, in memory",
    "regrid": "3 channels on a regular lon/lat grid",
    "dust": "dust RGB on that lon/lat grid",
    "point": "one pixel of one channel",
}
LANES = ["fcirgb engine", "fcirgb direct", "plain xarray", "satpy"]
WIN = 2.0  # "clearly faster" = at least this factor


# ---------------------------------------------------------------------------
# The jobs. Each returns a numpy array (C, Y, X), (Y, X, 3) or a number.
# ---------------------------------------------------------------------------
def lane_fcirgb_engine(job, a):
    import xarray as xr

    xr.backends.list_engines()  # imports every installed xarray plugin, once per process: not part of the job
    import fcirgb.xarray_backend  # noqa: F401

    def run():
        if job == "point":
            ds = xr.open_dataset(a.slot, engine="fcirgb", channels="ir_105", bbox=a.bbox)
            return float(ds.fci.sel_lonlat(*a.point).ir_105.squeeze())
        kw = {} if job == "load" else {"proj": "latlon", "res": f"{a.deg}deg"}
        ds = xr.open_dataset(a.slot, engine="fcirgb", channels=CH, bbox=a.bbox, **kw).isel(time=0)
        if job == "dust":
            return ds.fci.rgb("dust").values[..., :3]
        ds = ds.fci.load()
        return np.stack([ds[c].values for c in CH])

    return run


def lane_fcirgb_direct(job, a):
    import fcirgb

    def run():
        if job == "point":
            s = fcirgb.render("ir_105", a.slot, proj="geos", bbox=a.bbox)
            return float(s["ir_105"].data[s.grid.rowcol(*a.point)])
        kw = {"proj": "geos"} if job == "load" else {"proj": "latlon", "res": f"{a.deg}deg"}
        s = fcirgb.render("dust" if job == "dust" else CH, a.slot, bbox=a.bbox, **kw)
        return s["dust"].data[..., :3] if job == "dust" else np.stack([s[c].data for c in CH])

    return run


def lane_plain_xarray(job, a):
    import h5netcdf  # noqa: F401
    import pyproj
    import xarray as xr

    xr.backends.list_engines()  # as in lane_fcirgb_engine
    try:
        import hdf5plugin  # noqa: F401  (FCIDECOMP files)
    except ImportError:
        pass
    files = [f for f in a.files if "BODY" in os.path.basename(f)]
    w, s, e, n = a.bbox

    def geos(ds0):
        p = ds0.attrs
        h = float(np.ravel(p["perspective_point_height"])[0])
        major, rf = float(np.ravel(p["semi_major_axis"])[0]), float(np.ravel(p["inverse_flattening"])[0])
        lon0 = float(np.ravel(p["longitude_of_projection_origin"])[0])
        crs = f"+proj=geos +h={h} +a={major} +rf={rf} +lon_0={lon0} +sweep=y"
        return h, pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    def channel(ch, x0, x1, y0, y1):
        """Calibrated DataArray of the scan-angle box, from all chunk files that overlap it."""
        parts = []
        for f in files:
            with xr.open_dataset(f, group=f"data/{ch}/measured", engine="h5netcdf") as d:
                d = d.drop_dims([k for k in d.dims if k not in ("x", "y")])
                y, x = d["y"].values, -d["x"].values  # x in the file is west-positive
                j, i = np.flatnonzero((y >= y0) & (y <= y1)), np.flatnonzero((x >= x0) & (x <= x1))
                if j.size == 0 or i.size == 0:
                    continue
                rad = d["effective_radiance"].isel(y=slice(j[0], j[-1] + 1), x=slice(i[0], i[-1] + 1)).load()
                r = rad.values.astype("f8")
                c = {k: float(d[f"radiance_to_bt_conversion_{k}"]) for k in (
                    "coefficient_wavenumber", "coefficient_a", "coefficient_b", "constant_c1", "constant_c2")}  # fmt: skip
                nu = c["coefficient_wavenumber"]
                with np.errstate(all="ignore"):
                    bt = c["constant_c2"] * nu / np.log(c["constant_c1"] * nu**3 / r + 1)
                    bt = (bt - c["coefficient_b"]) / c["coefficient_a"]
                bt[~(r > 0)] = np.nan
                parts.append(xr.DataArray(bt.astype("f4"), {"y": y[j], "x": x[i]}, ("y", "x")))
        da = xr.concat(parts, "y")
        return da.sortby("y", ascending=False).sortby("x")

    def run():
        with xr.open_dataset(files[0], group="data", engine="h5netcdf") as d0:
            h, tr = geos(d0["mtg_geos_projection"])
        if job == "point":
            px, py = (v / h for v in tr.transform(*a.point))
            d = 3e-4
            return float(channel("ir_105", px - d, px + d, py - d, py + d).sel(x=px, y=py, method="nearest"))
        if job == "load":
            lon, lat = np.meshgrid(np.linspace(w, e, 200), np.linspace(s, n, 200))
        else:
            nx, ny = round((e - w) / a.deg), round((n - s) / a.deg)
            lon, lat = np.meshgrid(w + (np.arange(nx) + 0.5) * a.deg, n - (np.arange(ny) + 0.5) * a.deg)
        x, y = tr.transform(lon, lat)
        x, y = np.where(np.isfinite(x), x / h, np.nan), np.where(np.isfinite(y), y / h, np.nan)
        m = 3e-4
        out = []
        for ch in CH:
            da = channel(ch, np.nanmin(x) - m, np.nanmax(x) + m, np.nanmin(y) - m, np.nanmax(y) + m)
            if job == "load":
                out.append(da.values)
                continue
            xs, ys = da.x.values, da.y.values
            i = np.rint((x - xs[0]) / ((xs[-1] - xs[0]) / (len(xs) - 1)))
            j = np.rint((y - ys[0]) / ((ys[-1] - ys[0]) / (len(ys) - 1)))
            ok = (i >= 0) & (j >= 0) & (i < len(xs)) & (j < len(ys))
            v = np.full(x.shape, np.nan, "f4")
            v[ok] = da.values[j[ok].astype(int), i[ok].astype(int)]
            out.append(v)
        if job != "dust":
            return np.stack(out)
        b87, b105, b123 = out
        rgb = []
        for v, lo, hi, g in ((b123 - b105, -7.1, 2.4, 1.0), (b105 - b87, 0.2, 12.7, 2.5), (b105, 260.9, 289.0, 1.0)):
            rgb.append(np.clip((v - lo) / (hi - lo), 0, 1) ** (1 / g) * 255)
        return np.nan_to_num(np.rint(np.stack(rgb, -1))).astype("u1")

    return run


def lane_satpy(job, a):
    import dask
    from pyresample.geometry import AreaDefinition
    from satpy import Scene

    if a.one_thread:
        dask.config.set(scheduler="synchronous")

    try:
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass
    if job == "point":
        raise NotImplementedError("no one-pixel shortcut in satpy")
    files = [f for f in a.files if "BODY" in os.path.basename(f)]
    w, s, e, n = a.bbox

    def run():
        scn = Scene(filenames=files, reader="fci_l1c_nc")
        want = ["dust"] if job == "dust" else CH
        scn.load(want, upper_right_corner="NE")
        if job == "load":
            scn = scn.crop(ll_bbox=a.bbox)
            return np.stack([np.asarray(scn[c].values, "f4") for c in CH])
        nx, ny = round((e - w) / a.deg), round((n - s) / a.deg)
        area = AreaDefinition("ll", "", "", "EPSG:4326", nx, ny, (w, s, e, n))
        r = scn.resample(area, resampler="nearest", radius_of_influence=10000)
        if job == "dust":
            from satpy.enhancements.enhancer import get_enhanced_image

            img = get_enhanced_image(r["dust"]).data.transpose("y", "x", "bands").values[..., :3]
            return (np.nan_to_num(np.clip(img, 0, 1)) * 255).round().astype("u1")
        return np.stack([np.asarray(r[c].values, "f4") for c in CH])

    return run


def peak_memory() -> int:
    """Peak resident memory of this process in bytes."""
    try:  # Linux: ru_maxrss would include the parent's memory from before exec
        with open("/proc/self/status") as f:
            return next(int(x.split()[1]) * 1024 for x in f if x.startswith("VmHWM"))
    except (OSError, StopIteration):
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # macOS: bytes


def worker(spec: dict) -> None:
    warnings.filterwarnings("ignore")
    a = argparse.Namespace(**spec)
    res = {}
    try:
        run = globals()["lane_" + a.lane.replace(" ", "_")](a.job, a)
        t = time.perf_counter()
        out = run()
        res["s"] = time.perf_counter() - t
        np.save(a.out, np.asarray(out))
    except Exception as ex:  # noqa: BLE001  (reported in the table)
        res["error"] = f"{type(ex).__name__}: {str(ex).splitlines()[0] if str(ex) else ''}"[:160]
    res["gb"] = peak_memory() / 1e9
    print("RESULT " + json.dumps(res))


# ---------------------------------------------------------------------------
# Synthetic slot (only without real data)
# ---------------------------------------------------------------------------
def synthetic_slot(root: Path, n: int = 5568, nchunks: int = 40) -> Path:
    """A full-disk 2 km slot (3 IR channels): FCI geometry, 40 chunk files, noisy 12-bit counts,
    shuffle + deflate. The compression mix of real files differs, so prefer a real slot."""
    import h5py

    out = root / "slot"
    if (out / "done").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    print(f"writing a synthetic full-disk slot to {out} ...", flush=True)
    half = 0.15562
    d = 2 * half / n
    ang = -half + d * (np.arange(n) + 0.5)  # y south -> north, as in the real files
    yy, xx = np.meshgrid(ang, ang, indexing="ij")
    rng = np.random.default_rng(1)
    disk = np.hypot(xx, yy) < 0.1505
    cloud = np.clip(np.sin(90 * xx + 30 * np.sin(40 * yy)) * np.cos(70 * yy) * 2, 0, 1)
    coef = {"ir_87": (1150.0, 0.9996, 0.20, -2.0), "ir_105": (950.0, 0.9996, 0.35, 0.0), "ir_123": (815.0, 0.9997, 0.30, -1.0)}
    c1, c2 = 1.19104e-5, 1.43877
    packed = {}
    for ch, (nu, ca, cb, delta) in coef.items():
        bt = 300 - 400 * np.abs(yy) + delta * (1 - cloud) - 60 * cloud + rng.normal(0, 0.3, yy.shape)
        rad = c1 * nu**3 / (np.exp(c2 * nu / (ca * bt + cb)) - 1)
        scale = float(rad[disk].max()) / 4000
        cnt = np.clip(np.rint(rad / scale), 1, 4095).astype("u2")
        cnt[~disk] = 65535
        packed[ch] = cnt, scale
    for k, rows in enumerate(np.array_split(np.arange(n), nchunks), 1):
        name = ("W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--CHK-BODY--SYN-NC4E_C_EUMT_20260620101000_"
                f"IDPFI_OPE_20260620100000_20260620100957_N__T_0061_{k:04d}.nc")  # fmt: skip
        with h5py.File(out / name, "w") as f:
            p = f.create_dataset("data/mtg_geos_projection", data=np.int32(0))
            p.attrs.update(perspective_point_height=35786400.0, semi_major_axis=6378137.0, inverse_flattening=298.257223563,
                           longitude_of_projection_origin=0.0, sweep_angle_axis="y")  # fmt: skip
            # satpy also wants the following
            f.attrs["platform"] = "MTI1"
            scalars = ["radiance_to_bt_conversion_" + c for c in (
                "coefficient_wavenumber", "coefficient_a", "coefficient_b", "constant_c1", "constant_c2")]  # fmt: skip
            scalars += ["radiance_unit_conversion_coefficient", "channel_effective_solar_irradiance"]
            for ch in "vis_04 vis_05 vis_06 vis_08 vis_09 nir_13 nir_16 nir_22 ir_38 wv_63 wv_73 ir_97 ir_133".split():
                g, z = f.create_group(f"data/{ch}/measured"), 2 if ch[:3] in ("vis", "nir") else 1
                g["start_position_row"] = np.int32(z * rows[0] + 1)
                g["end_position_row"] = np.int32(z * (rows[-1] + 1))
                for v in scalars:
                    g[v] = np.float32(1.0)
                for v in ("effective_radiance", "pixel_quality", "index_map"):
                    g[v] = np.zeros((2, 2), "u2")
                g["x"], g["y"] = np.arange(2, dtype="i2"), np.arange(2, dtype="i2")
            for v in ("data/swath_direction", "data/swath_number", "index", "time", "state/celestial/subsolar_latitude",
                      "state/celestial/subsolar_longitude", "state/celestial/sun_satellite_distance"):  # fmt: skip
                f[v] = np.zeros(3, "f4")
            for v, val in (("subsatellite_latitude", 0.0), ("subsatellite_longitude", 0.0), ("platform_altitude", 35786400.0)):
                f[f"state/platform/{v}"] = np.full(3, val, "f4")
            f["state/celestial/earth_sun_distance"] = np.array([149597870.7 * 1.016])
            for ch, (nu, ca, cb, _) in coef.items():
                g = f.create_group(f"data/{ch}/measured")
                cnt, scale = packed[ch]
                r = g.create_dataset("effective_radiance", data=cnt[rows], chunks=(len(rows), 512), shuffle=True,
                                     compression="gzip", compression_opts=4)  # fmt: skip
                r.attrs.update(scale_factor=scale, add_offset=0.0, _FillValue=np.uint16(65535), long_name="radiance",
                               valid_range=np.array([0, 4095], "u2"), warm_scale_factor=scale, warm_add_offset=0.0,
                               units="mW.m-2.sr-1.(cm-1)-1", ancillary_variables="pixel_quality")  # fmt: skip
                g.create_dataset("pixel_quality", data=np.zeros(cnt[rows].shape, "u1"), chunks=(len(rows), 512), compression="gzip")
                g["radiance_unit_conversion_coefficient"] = np.float32(1.0)
                g["end_position_row"] = np.int32(rows[-1] + 1)
                g["channel_effective_solar_irradiance"] = np.float32(1.0)
                g["index_map"] = np.zeros((2, 2), "u2")
                for v, val, sf, off in (("y", rows, d, -half + d / 2), ("x", np.arange(n), -d, half - d / 2)):
                    g.create_dataset(v, data=val.astype("i2")).attrs.update(scale_factor=sf, add_offset=off)
                    g[v].make_scale(v)
                r.dims[0].attach_scale(g["y"])
                r.dims[1].attach_scale(g["x"])
                g["start_position_row"] = np.int32(rows[0] + 1)
                for key, val in (("coefficient_wavenumber", nu), ("coefficient_a", ca), ("coefficient_b", cb),
                                 ("constant_c1", c1), ("constant_c2", c2)):  # fmt: skip
                    g[f"radiance_to_bt_conversion_{key}"] = np.float32(val)
    (out / "done").touch()
    return out


# ---------------------------------------------------------------------------
# Comparison and verdict
# ---------------------------------------------------------------------------
def agreement(job: str, ref: np.ndarray, got: np.ndarray, need: float = 0.95) -> tuple[bool, str]:
    """Same answer? (ref = fcirgb engine)"""
    if job == "point":
        return bool(abs(ref - got) < 0.1), f"{abs(float(ref) - float(got)):.3f} K apart"
    if job == "load":  # every tool crops a bbox differently: compare distributions here, exact values in "regrid"
        q = [1, 25, 50, 75, 99]
        dq = np.abs(np.nanpercentile(ref, q, axis=(1, 2)) - np.nanpercentile(got, q, axis=(1, 2))).max()
        return bool(dq < 1.0), f"percentiles within {dq:.2f} K (crops differ)"
    if ref.shape != got.shape:
        return False, f"shape {got.shape} instead of {ref.shape}"
    d = np.abs(ref.astype("f8") - got.astype("f8"))
    tol = 0.1 if job == "regrid" else 2
    same = float(np.mean(d[np.isfinite(d)] <= tol))
    return same > need, f"{100 * same:.1f}% of values equal (±{tol})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slot", nargs="?", help="folder with the .nc files of ONE slot (default: synthetic data)")
    ap.add_argument("--bbox", default="-10,30,40,60", help="W,S,E,N in degrees (default %(default)s; write --bbox=...)")
    ap.add_argument("--deg", type=float, default=0.02, help="pixel size of the lon/lat grid (default %(default)s)")
    ap.add_argument("--point", default="22.94,40.64", help="LON,LAT of the single pixel (default: Thessaloniki)")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--lanes", default=",".join(LANES))
    ap.add_argument("--report", default="xarray_worth_it.md", help="Markdown report to write (default %(default)s)")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        worker(json.loads(a.worker))
        return 0
    try:
        import xarray

        import fcirgb
    except ImportError as e:
        print(f'{e}. Install with: pip install "fcirgb[xarray]" h5netcdf h5py pyproj netCDF4 satpy pyresample')
        return 2
    if "fcirgb" not in xarray.backends.list_engines():
        print("the installed fcirgb has no xarray engine: version 0.8.0 or later is needed")
        return 2

    synthetic = a.slot is None
    slot = str(synthetic_slot(Path(tempfile.gettempdir()) / "fcirgb_worth_it") if synthetic else Path(a.slot).resolve())
    try:
        found = fcirgb.find_slots(slot)
    except fcirgb.FcirgbError as e:
        print(f"{e}  (give a folder with the unzipped .nc files)")
        return 2
    if len(found) != 1:
        print(f"{slot} holds {len(found)} slots; give the folder of one slot")
        return 2
    base = {
        "slot": slot, "files": list(found[0].files), "bbox": [float(v) for v in a.bbox.split(",")], "deg": a.deg,
        "point": [float(v) for v in a.point.split(",")],
    }  # fmt: skip
    lanes = [x.strip() for x in a.lanes.split(",")]
    times: dict = {}
    notes: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:

        one_thread: set = set()  # satpy jobs that only work with dask's single-threaded scheduler

        def once(lane, job):
            """satpy runs threaded (its fastest mode). Some netCDF4 builds crash with threads: then without."""
            r = attempt(lane, job)
            if lane == "satpy" and "error" in r and job not in one_thread and ("HDF error" in r["error"] or "died" in r["error"]):
                r = attempt(lane, job)
                if "error" in r:
                    one_thread.add(job)
                    r = attempt(lane, job)
            return r

        def attempt(lane, job):
            out = os.path.join(tmp, f"{lane}_{job}.npy".replace(" ", "_"))
            spec = json.dumps({**base, "lane": lane, "job": job, "out": out, "one_thread": job in one_thread})
            p = subprocess.run([sys.executable, __file__, "--worker", spec], capture_output=True, text=True)
            line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT ")), None)
            r = json.loads(line[7:]) if line else {"error": f"process died (exit code {p.returncode})"}
            return {**r, "out": out}

        for job in JOBS:
            print(f"\n{job}: {JOBS[job]}", flush=True)
            ref = None
            for lane in lanes:
                rs = [once(lane, job)]  # warm-up, discarded (also settles satpy's thread mode)
                if "error" not in rs[0]:
                    rs = [once(lane, job) for _ in range(a.repeat)]
                bad = next((r["error"] for r in rs if "error" in r), None)
                if bad:
                    notes.append(f"{lane} / {job}: skipped ({bad})")
                    print(f"  {lane:<15} skipped: {bad}", flush=True)
                    continue
                t, gb = statistics.median(r["s"] for r in rs), max(r["gb"] for r in rs)
                got = np.load(rs[0]["out"])
                if ref is None:
                    ok, how = True, "reference"
                elif (lane, job) == ("satpy", "dust"):
                    ok, how = True, "own colour stretch, values not compared"
                else:
                    ok, how = agreement(job, ref, got, need=0.75 if lane == "satpy" else 0.95)
                    if (lane, job) == ("satpy", "regrid") and ok:
                        how += "; KD-tree search picks a neighbouring pixel for the rest"
                ref = got if ref is None else ref
                if lane == "satpy" and job in one_thread:
                    how += "; dask single-threaded (crashes with threads here)"
                    notes.append(f"satpy / {job}: measured single-threaded, because netCDF4 crashed with dask threads")
                times[lane, job] = {"s": t, "gb": gb, "ok": ok, "how": how}
                print(f"  {lane:<15} {t:8.3f} s  {gb:5.2f} GB   {how}{'' if ok else '   <-- DIFFERENT RESULT'}", flush=True)

    # ---- verdict
    gain, rows = {}, []
    for job in JOBS:
        me = times.get(("fcirgb engine", job))
        alt = {x: times[x, job] for x in ("plain xarray", "satpy") if (x, job) in times}
        if not me or not alt:
            continue
        best = min(alt, key=lambda x: alt[x]["s"])
        gain[job] = alt[best]["s"] / me["s"]
        rows.append((job, best, gain[job], alt[best]["gb"] / me["gb"]))
    differ = [f"{lane} / {job}" for (lane, job), r in times.items() if not r["ok"]]
    have_satpy = any(x == "satpy" for x, _ in times)
    big = [j for j in ("load", "regrid", "dust") if gain.get(j, 0) >= WIN]
    if not gain:
        verdict = "NO VERDICT: nothing to compare with. Install h5netcdf + pyproj, and satpy."
    elif len(big) == 3:
        verdict = f"WORTH IT: at least {min(gain[j] for j in big):.1f}x faster than the best alternative in every main job."
    elif big:
        verdict = f"PARTLY: clearly faster only for {', '.join(big)}."
    else:
        verdict = f"NOT WORTH IT on this machine: less than {WIN:g}x faster than what you already have."
    caveats = []
    if differ:
        caveats.append("Results differ from the engine's in: " + ", ".join(differ) + ". Look at this before trusting the speed.")
    if synthetic:
        caveats.append("Synthetic data: a preliminary answer. Run it on a real EUMETSAT slot before you decide.")
    if not have_satpy:
        caveats.append("satpy was not measured; for most FCI users it is the tool to beat.")

    lines = ["# Is the fcirgb xarray engine worth it?", "", f"**{verdict}**", ""]
    lines += [f"- {c}" for c in caveats] + ([""] if caveats else [])
    lines += [
        f"- data: {'synthetic full disk' if synthetic else Path(slot).name} ({len(found[0].files)} files)",
        f"- bbox {a.bbox}, lon/lat grid {a.deg}°, {a.repeat} runs (median), files cached",
        f"- {platform.platform()}, {os.cpu_count()} CPUs, Python {platform.python_version()}, fcirgb {fcirgb.__version__}, "
        f"xarray {xarray.__version__}", "",
        "| job | " + " | ".join(lanes) + " |", "|---|" + "---:|" * len(lanes),
    ]  # fmt: skip
    for job, what in JOBS.items():
        cells = [f"{r['s']:.3f} s, {r['gb']:.2f} GB{'' if r['ok'] else ' (!)'}" if (r := times.get((x, job))) else "–" for x in lanes]
        lines.append(f"| {what} | " + " | ".join(cells) + " |")
    lines += ["", "| job | best alternative | engine is faster by | uses less memory by |", "|---|---|---:|---:|"]
    lines += [f"| {j} | {b} | {g:.1f}x | {m:.1f}x |" for j, b, g, m in rows]
    if notes:
        lines += ["", "Notes:"] + [f"- {x}" for x in notes]
    Path(a.report).write_text("\n".join(lines) + "\n")
    print("\n" + "=" * 78)
    for j, b, g, m in rows:
        print(f"{j:<8} {g:6.1f}x faster, {m:4.1f}x less memory than {b}")
    print("\n" + verdict)
    for c in caveats:
        print("  * " + c)
    print(f"\nreport: {a.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
