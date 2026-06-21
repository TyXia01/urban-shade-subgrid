# Data availability and local paths

This GitHub-ready package excludes raw and derived geospatial data because the original project uses
large external rasters, NetCDF files, LAZ point clouds, and generated result folders.

To reproduce the full workflow, prepare local copies of:

- Global Urban Boundary 2018 city boundary shapefile.
- GHSL built-surface and building-height rasters.
- ETH global canopy-height data.
- MODIS LAI and daily LST products.
- ERA5 shortwave radiation, cloud, wind, and precipitation controls.
- DEM grids.
- USGS 3DEP Phoenix LiDAR LAZ tiles for the external validation.

Edit the template YAML files in `configs/templates/` to point to your local data locations.
Do not commit large rasters, NetCDF files, LAZ files, or generated `results/` outputs to GitHub.
