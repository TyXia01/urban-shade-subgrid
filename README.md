# Urban shade subgrid reconstruction

This repository contains the reproducible Python implementation for a research-oriented study on
subgrid reconstruction of urban shortwave shading. The code converts coarse urban morphology
variables into physically constrained 3D proxy geometry using Bayer ordered dithering, voxelizes
building and vegetation components, performs 3D ray tracing, validates the downscaled shade dose
against Phoenix LiDAR reference data, and tests shade-LST cooling mechanisms.
<img width="1254" height="1254" alt="ChatGPT Image 2026年6月22日 03_07_50" src="https://github.com/user-attachments/assets/ab6315aa-a5a8-4f50-9eb6-fc277cd436a2" />


## What is included

- `src/urban_shade/`: installable Python 3.10 package containing the core algorithms.
- `configs/`: synthetic and template configuration files. Full local data paths are not included.
- `scripts/`: reproducibility scripts used for shade reconstruction, validation, thermal response,
  and figure rendering.
- `notebooks/`: output-stripped Jupyter notebooks for interactive execution.
- `tests/`: unit tests for occupancy allocation, voxelization, ray tracing, sensitivity analysis,
  LiDAR validation helpers, and thermal-response utilities.
- `docs/`: method notes, data schema, and public workflow documentation.

Large input data, LiDAR files, generated rasters, figures, manuscript files, and local result folders
are intentionally excluded from this GitHub package.

## Installation

```bash
python -m pip install -e .
python -m pip install -e ".[geo,stats,notebook]"
```

GPU ray tracing requires a CUDA-capable GPU and CuPy. In the local analysis environment this was run
with a Python 3.10 `cupy_env` kernel.

## Quick checks

```bash
python -m urban_shade verify
python -m pytest
```

## Minimal synthetic run

```bash
python -m urban_shade synthetic --config configs/pilot_synthetic.yaml
```

## Data note

The full four-city and LiDAR workflows require external public datasets such as GUB2018 boundaries,
GHSL built-surface/building-height products, MODIS LAI/LST, ERA5 radiation/weather controls, ETH
canopy height, DEM grids, and USGS 3DEP Phoenix LiDAR tiles. See `DATA_AVAILABILITY.md` and
`configs/templates/` for path placeholders.

## License

No open-source license has been assigned yet. Add a `LICENSE` file before making the repository public
if redistribution or reuse should be explicitly permitted.
