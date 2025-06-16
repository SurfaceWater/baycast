# External Data Repository

This directory houses the target repositories for all raw datasets downloaded from external sources. Every `DataSource` module saves the downloaded data products into an appropriate folder here before those files are reprocessed into the formats expected by SCHISM. A brief list of these folders and their contents is provided below.

### FES2014

Finite Element Solution Global Tide Model 2014 (`FES2014`) outputs provide the astronomical tide phases and amplitudes that are used to build the `bctides.in` input file. This folder is the only one that is not downloaded within the `baycast` package, the appropriate tidal consitutents have already been pre-downloaded and saved in this repository.

### HYCOM

Model results from the global HYbrid Coordinate Ocean Model (`HYCOM`) are saved in this folder. HYCOM provides the oceanic circulation information on currents, salinity, and temperature that are used to build the ocean boundary condition files (i.e. the `.th.nc` and `_nu.nc` files).

### NARR

The North American Regional Reanalysis (`NARR`), a nested model run by NCEP for meteorological hindcasting with data assimilation, is the highest-priority source for  meteorological and atmospheric data. These files, when available (i.e. any date prior to ~1 month before present) are the most accurate meteorological source used to construct the `sflux` input files for atmospheric parameters, precipitation, and radiation.

### NCEP

Several meteorological forecast products from NCEP are directed to this folder, including `GFS`, `NAM`, and `GDAS`. These sources are lower priority than `NARR`, but they provide forecasted meteorology and are the best available sources for any dates after ~1 month prior to the present day. These are used to construct the `sflux` input files when `NARR` isn't available.

### NWM

The National Water Model `NWM` provides forecasted riverine discharge that are used to construct the inflow `source.nc` file when the model is in forecast mode. These streamflow forecasts are blended with observations for a seamless time-series.

### OBS

All observational datasets are downloaded to this folder. These include streamflow, water level, currents, salinity, and temperature from a variety of sources, including `USGS`, `NOAA`, `IBWC`, and `WDFT`. Observational data are used to construct boundary condition files and for model validation during post-processing.

