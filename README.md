# TEXAS BAYCAST
## TWDB Operational Forecast Model for Texas Coastal Bays and Estuaries

This package is a Python wrapper for running the next-generation [SCHISM](https://schism-dev.github.io/schism/master/index.html) hydrodynamic forecast model for the coast of Texas, the `TEXAS BAYCAST`. The model was developed in partnership between the Texas Water Development Board (TWDB) and Texas A&M University at Galveston (TAMUG) and was designed to provide state-of-the-art simulations of currents and water quality in Texas nearshore and estuarine environments. The model currently forecasts all standard hydrodynamic variables as well as water salinity and temperature up to five days into the future, with outputs updated daily. Forecasted currents are provided to the Texas General Land Office (TGLO) Oil Spill Prevention and Response (OSPR) program for use during active oil spill events, and the hydrodynamic products are formatted to be directly compatible with the [General NOAA Operational Modeling Environment (GNOME)](https://response.restoration.noaa.gov/oil-and-chemical-spills/oil-spills/response-tools/gnome-suite-oil-spill-modeling.html) program for forecasting spill trajectories. Outputs from the `TEXAS BAYCAST` model are free and available to the public for research purposes, and can be downloaded from the [TWDB modeling server](https://midgewater.twdb.texas.gov/index.html).

This repository is still in active development, and the `TEXAS BAYCAST` model is still in the beta testing phase. While the model has been calibrated and the results have been quality-controlled, they may not be updated daily as issues in the data processing pipeline are identified and addressed.

## Installation

_Note: This package does not include SCHISM itself, which must be installed and compiled according to separate [instructions](https://schism-dev.github.io/schism/master/getting-started/getting-sourcecode.html)._

Currently this software must be installed from source. After you clone this repository, _do not immediately install the package_. Instead, navigate to `baycast/config.py` and open it in a text editor. Change the `_parentdir` variable to match the location of the cloned directory (i.e., level with `setup.py`). Once the `baycast` package has been installed, the `Python` files will be copied into the appropriate directories for your environment, and making this change before install will allow the `baycast` scripts to continue to interact with the other directories and data files in this repository. While `config.py` is open, consider changing any other global settings of interest for your application. It is easy to override any of these settings later in the run script, but it is more convenient to use the global configuration file for this.

Once this step is complete, then navigate to the cloned directory and run the following in the desired environment:
```
python -m pip install .
```
**Minimum requirements**: `numpy`, `matplotlib`, `xarray`, `pandas`, `scipy`, `noaa_coops`, `dataretrieval`, `shapely`, `dask`, `cmocean`

There may be additional datasets that have to be downloaded from elsewhere before all functionality will be available (e.g. FES tidal harmonics are too large for this repository and will need to be downloaded from AVISO). See the `README` in the data repository for more details. 

## Citation

If the model outputs or software are used in a publication, please cite both the following:
- Wright, K., Du, J., Park, K., Kiaghadi, A. (2025) TEXAS BAYCAST: The Next-Generation TWDB Operational Forecast Model for the Texas Coast, (Version 1.1.0) [Computer Software] https://github.com/twdb/baycast
- Du, J., Park, K., (2024) _Development of a Cross-Scale Hydrodynamic Model for All Texas Coastal Waters_, Final Report #2300012715 submitted to Texas Water Development Board
