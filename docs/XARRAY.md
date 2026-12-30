# fcirgb as an xarray engine

```bash
pip install "fcirgb[xarray]"
```

```python
import xarray as xr

ds = xr.open_dataset("slots/", engine="fcirgb", channels=["ir_105", "wv_63"], bbox=(19, 34, 29, 42))
ds.ir_105.isel(time=0).plot()
```

`slots/` is a folder with the `.nc` files of one or more slots (unzipped, searched recursively), a `.nc` file, or a list of them. You get:

- calibrated `float32` variables: brightness temperature (K) or reflectance (%), NaN = no data
- dimensions `(time, y, x)`, one time step per slot
- CF georeferencing (`spatial_ref`), understood by pyproj, rioxarray and cartopy
- **lazy** loading: opening reads only metadata; indexing reads and decodes only what that window needs, on all cores. A window's values are identical to the same part of the whole image.

## Options of `open_dataset`

| Keyword | Meaning | Default |
|---|---|---|
| `channels` | names, e.g. `["ir_105", "vis_06"]` or `"ir_105,vis_06"` | all in the files |
| `composites` | RGB composites as `uint8 (time, y, x, band)` variables, e.g. `["dust"]` | none |
| `bbox` | `(west, south, east, north)` in degrees | whole disk (`latlon`/`merc`: -75, -65, 75, 65) |
| `proj` | `"geos"` = the satellite's own pixels; `"latlon"`; `"merc"` | `"geos"` |
| `res` | km (`2`), `"2.5km"`, `"0.05deg"`, `"native"` (geos) | native; `latlon`/`merc`: 4 km |
| `resample` | `"nearest"`, `"bilinear"` | `"nearest"` |
| `sunz` | solar-zenith correction of VIS/NIR | `False` |
| `hrfi`, `flip_x`, `threads` | as in `fcirgb.render` | |

All variables of a dataset share one grid. With `res="native"` the finest channel you ask for sets it, and coarser ones are repeated onto it. Open 1 km and 2 km channels separately to keep each at its own resolution.

`y` runs north to south, so slices go from high to low: `ds.sel(y=slice(42, 38), x=slice(20, 25))` (for `proj="latlon"`).

## `ds.fci`

```python
ds.fci.rgb("dust")                                 # RGBA image on the grid, area and times of ds
ds.fci.rgb("natural_color", night="fog", sunz=True, coastlines=True)
ds.fci.regrid("latlon", res=2)                     # new lazy Dataset, sampled from the original pixels
ds.fci.regrid("merc", bbox=(10, 30, 30, 45), composites=["dust", "airmass"])
ds.fci.load()                                      # all variables in one pass
ds.fci.sel_lonlat(23.73, 37.98)                    # nearest pixel; lists give a "point" dimension
ds.fci.add_lonlat()                                # 2-D lon / lat coordinates
ds.fci.grid                                        # GridInfo of the opened grid
```

- `rgb`, `regrid` and `load` **go back to the files** in one fused pass. They follow the times and area you selected, but not changes to the values: `ds.where(...)` has no effect on `ds.fci.rgb(...)`. The files must still be where they were.
- `rgb` finds the channels it needs itself; `ds` does not have to contain them.
- Prefer `ds.fci.load()` to `ds.load()` for several variables: `ds.load()` opens the files once per variable.

## Time series and dask

```python
ds = xr.open_dataset("day/", engine="fcirgb", channels="ir_105", bbox=(19, 34, 29, 42), chunks={"time": 1})
cold = (ds.ir_105 < 240).mean(["y", "x"]).compute()
```

Reads of one process run one after another, because libhdf5 is not thread-safe; each read uses all cores. So dask adds memory control, not extra reading speed. For months of data, a Zarr cube ([fcicube](https://github.com/mixstam1821/fcicube)) is the better tool: every time step here still means opening about 40 files.

## Limits

- Linux and macOS (WSL on Windows), like the rest of fcirgb.
- Local, unzipped files only: no `s3://` paths.
- FCIDECOMP (JPEG-LS) compressed files need `pip install "fcirgb[fcidecomp]"` and are read through HDF5, one chunk at a time.
- The grid comes from the first slot; the others are sampled onto it.
- `to_netcdf()` and `to_zarr()` work. Datasets read back from there keep `.fci` only while the original files exist, and after `import fcirgb.xarray_backend`.

## Is it worth it for you?

```bash
pip install h5netcdf h5py pyproj netCDF4 satpy pyresample
python benchmarks/xarray_worth_it.py /path/to/one/slot
```

It times loading, regridding, a dust RGB and a one-pixel read against plain xarray and satpy, checks that the values agree, prints a verdict and writes a Markdown report.
