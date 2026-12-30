# Is the fcirgb xarray engine worth it?

**WORTH IT: at least 16.8x faster than the best alternative in every main job.**

- data: W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--x-x---x_C_EUMT_20261225102250_IDPFI_OPE_20261225102007_20261225102923_N__O_0063_0000 (41 files)
- bbox -10,30,40,60, lon/lat grid 0.02°, 5 runs (median), files cached
- Linux-7.0.0-48-generic-x86_64-with-glibc2.43, 12 CPUs, Python 3.14.4, fcirgb 0.8.0, xarray 2026.12.0

| job | fcirgb engine | fcirgb direct | plain xarray | satpy |
|---|---:|---:|---:|---:|
| 3 calibrated channels, native pixels, in memory | 0.128 s, 0.32 GB | 0.107 s, 0.17 GB | 2.511 s, 0.33 GB | 4.391 s, 1.67 GB |
| 3 channels on a regular lon/lat grid | 0.206 s, 0.35 GB | 0.147 s, 0.17 GB | 3.465 s, 0.61 GB | 8.920 s, 2.11 GB |
| dust RGB on that lon/lat grid | 0.194 s, 0.32 GB | 0.138 s, 0.17 GB | 3.506 s, 0.71 GB | 6.824 s, 2.13 GB |
| one pixel of one channel | 0.088 s, 0.24 GB | 0.087 s, 0.11 GB | 0.877 s, 0.23 GB | – |

| job | best alternative | engine is faster by | uses less memory by |
|---|---|---:|---:|
| load | plain xarray | 19.5x | 1.0x |
| regrid | plain xarray | 16.8x | 1.7x |
| dust | plain xarray | 18.1x | 2.2x |
| point | plain xarray | 10.0x | 1.0x |

Notes:
- satpy / load: measured single-threaded, because netCDF4 crashed with dask threads
- satpy / regrid: measured single-threaded, because netCDF4 crashed with dask threads
- satpy / dust: measured single-threaded, because netCDF4 crashed with dask threads
- satpy / point: skipped (NotImplementedError: no one-pixel shortcut in satpy)
