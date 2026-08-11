# Package Contents

Directory contains the `baycast` Python package, an operational wrapper for running the TWDB SCHISM model for the Texas coast. A brief description of each of the relevant modules is defined below. 

## `config.py`

File contains a collection of default global settings read by all other files. Not all modules use variables from the configuration file, but most do in some capacity. Most global settings can be overwritten using keyword arguments in function calls inside the active run script, but in general any changes to the model settings that are expected to be recurring should be updated in the config file to ensure that they are implemented across runs.

## `data_sources.py`

File contains all modules for downloading external datasets from the cloud, particularly the environmental forcing data used for model boundary conditions and observational data used for model validation. This includes both modeled and observed datasets. Each individual data source has their own module, all of which inherit from an abstract base class named `DataSource` that defines common accessor methods and tools for all sources. Some of these data modules rely on third-party Python packages (e.g., `NOAA` CO-OPS, `USGS` NWIS) while others interface directly with data APIs on the cloud, often through THREDDS data servers (e.g., `GFS`, `HYCOM`). Which data sources are available depend on the time period being simulated, so the active `Simulation` object (defined below) is fed as an input to these modules to read attributes like dates and locations. Outputs are saved in a data directory in `CSV` or `NetCDF` formats. Note that all `DataSource` classes are instantiated into objects inside `data_sources.py`, so upon import the user is already interfacing directly with the objects.

## `forcings.py`

File contains all modules for pre-processing the raw downloaded model data (from the `DataSource` modules) into the formats actually read by the SCHISM model. There are separate classes for meteorology, oceanography, astronomical tides, and fluvial environmental forcings which are used for model boundary conditions, plus a `HotStart` class that handles the model initial conditions. Forcings modules do not actually directly interface with the `DataSource` modules but rather read their output data from the appropriate directory on disk. Forcings modules are instantiated by the active `Simulation` object and stored as attributes. Forcings modules are generally responsible for blending hindcasted and forecasted datasets, enforcing the desired hierarchy of model inputs when multiple options are available, filling data gaps as necessary, and writing data into the files saved in the active run folder.

## `simulation.py`

File contains the `Simulation` class that serves as the “core” of the entire system. Any time the model is run, the user must first instantiate a `Simulation` object and specify the relevant settings to be used for that model run, such as the length of time to be simulated, the data sources to use for inputs, or whether the model should be initialized from a prior model run. All settings which are not explicitly specified when instantiating the object are read from the global `config.py` file. Simulation objects generally serve as containers for all information and data relevant to a model run—the attributes dictionary will include all model settings, instances of each forcings module, and any data or metadata that has been read into memory during pre- or post-processing (e.g., the model grid, bathymetry, various outputs). The `Simulation` class inherits from several abstract base classes (defined below), which compartmentalize certain operations to improve code organization.

## `formatting.py`

File contains an abstract base class named `IO_Geom` (a parent of the `Simulation` class), which defines the methods for all input and output (IO) processing as well as those related to model geometry. For example, reading the model mesh from the `hgrid.gr3` file and determining the node nearest to some set of coordinates would all be handled by the `IO_Geom` base class. Module also contains methods for reformatting model outputs into standardized file formats (e.g., CF-compliant `NetCDF` files). Since most model input and output files are arrays structured by node or element, IO and geometry operations are grouped together for convenience.

## `visualization.py`

File contains an abstract `Visualization` base class (a parent of the `Simulation` class) which groups together all methods related to plotting or visualizing the model setup or results. For example, this class contains methods for displaying various model outputs or bathymetry.

## `validation.py`

File contains two modules for model validation. The first is an abstract `Validation` base class (a parent of the `Simulation` class) that contains methods for locating and iterating over the various observational datasets and comparing them to model outputs. The second is a class named `Stats` which defines the statistical error metrics for comparison and stores those results in a `pandas.DataFrame`. The `Validation` class interfaces with the relevant `DataSource` modules to download validation data.


## `modification.py`

File contains abstract base class named `SimModify` that defines methods to modify attributes of the 
simulation configuration file without actually modifying the configuration file. Currently, this is primarily for adding or modifying inflows/outflows