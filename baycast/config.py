#!/usr/bin/env python
"""
Script houses global settings for daily simulations.
"""
import os
#---------------------------------------
# Miscellaneous
#---------------------------------------
_simdir = 'run270b'
_parentdir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
verbose = False
SED = False

#----------------------------------------
# Timekeeping
#----------------------------------------
# Can either specify BOTH hindcast and forecast length OR BOTH start time and duration
hindcast_length = '30 days' # Simulation hindcast days (str) e.g. '30 days' (past 30 days), or None
forecast_length = '5 days' # Simulation forecast days (str) e.g. '5 days' (today + next 4 days), or None
time_start = None # UTC start time (str, %Y-%m-%d %H:%M:%S) e.g. '2022-01-01 00:00:00', or None
time_end = None # UTC start time (str, %Y-%m-%d %H:%M:%S) e.g. '2022-01-01 00:00:00', or None
duration = None # Total simulation length (str) e.g. '35 days', or None
# If start/duration are both specified, default hindcast/forecast length are ignored

#---------------------------------------
# Environmental
#---------------------------------------
datum = 'NAVD' # Options are MSL or NAVD
units = 'metric' # Options are english and metric
tide_names = ['O1','K1','Q1','P1','M2','S2','K2','N2']
tide_co_depth = 50 # Cut-off depth for applying tide potential
boundary_wse_offset = 0.4 # Constant elevation to be added to water surf elev at BC
use_hotbase = False # Whether to initialize hotstart from previous run
hotbase_co_depth = 20 # Cut-off depth for initializing with hotbase from previous run
prefer_filtered_Q = True # Prefer "tidally filtered" discharge from USGS if available?
met_priority_GFS = 1 # Priority level to use for GFS meteorology, higher # == higher priority
# met_priority_HRRR = 2 # Priority level to use for HRRR meteorology, higher # == higher priority
met_priority_NARR = 3 # Priority level to use for NARR meteorology, higher # == higher priority

#---------------------------------------
# Validation
#---------------------------------------
# List of water level gages to exclude from validation due to known obstructions:
exclude_gages = ['08211500','08162506','08188590','08077658','08030520',
                 '8775238','8775270','8775351','8775421','8776687',
                 '8770590','8773156','8773963']