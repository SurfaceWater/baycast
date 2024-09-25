#!/usr/bin/env python
"""
Script houses global settings for daily simulations.
For system-specific settings, see individual bay folder.
"""
#----------------------------------------
# Timekeeping
#----------------------------------------
# Can either specify BOTH hindcast and forecast length OR BOTH start time and duration
hindcast_length = '30 days' # Simulation hindcast days (str) e.g. '30 days' (past 30 days), or None
forecast_length = '5 days' # Simulation forecast days (str) e.g. '5 days' (today + next 4 days), or None
simulation_start = None # UTC start time (str, %Y-%m-%d %H:%M:%S) e.g. '2022-01-01 00:00:00', or None
simulation_length = None # Total simulation length (str) e.g. '35 days', or None
# If hindcast/forecast length are specified, simulation start and duration are ignored

model_timestep = 300 # Model timestep, in seconds (DELT)
iter_start_save = 4032 # Iteration at which we begin saving outputs to disk (NFRST)
iter_between_saves = 36 # Number of timesteps between outputs that get saved to disk (NOUT)

#---------------------------------------
# NOAA COOPS
#---------------------------------------
datum = 'MSL' # Options are MSL or NAVD
units = 'english' # Options are english and metric

#---------------------------------------
# NAM Wind Forecasts
#---------------------------------------
# Provide base URL for THREDDS servers storing NAM data, with 'primary' as the main source
nam_servers = {
    'primary' : "https://thredds.ucar.edu/thredds/ncss/grid/grib/NCEP/NAM/CONUS_12km/Best?",
    'backup' : "https://tds.scigw.unidata.ucar.edu/thredds/ncss/grid/grib/NCEP/NAM/CONUS_12km/Best?"
}

#---------------------------------------
# USGS NWIS
#---------------------------------------
prefer_filtered_Q = True # Prefer "tidally filtered" discharge if available?

#---------------------------------------
# Miscellaneous
#---------------------------------------
verbose = True
use_outflw1 = False
# List of water level gages to exclude from validation due to known obstructions:
exclude_gages = ['08211500','08162506','08188590','08077658','08030520',
                 '8775238','8775270','8775351','8775421','8776687',
                 '8770590','8773156','8773963']

#---------------------------------------
# Directory information
#---------------------------------------
import os
_parentdir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
_datadir = os.path.join(_parentdir,'data')
_gnomedir = os.path.join(_parentdir,'html','bays_estuaries','GNOME')