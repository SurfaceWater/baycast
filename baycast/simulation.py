#!/usr/bin/env python
"""
Script houses the main Simulation parent class for all bays
"""
import os
import sys
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
from . import config
from .formatting import IO_GEOM
from .visualization import Visualization
from .validation import Validation, Stats
from .data_sources import DataSource, NOAA, USGS, WDFT, HYCOM, GFS, NARR
from . import forcings
import subprocess


class Simulation(IO_GEOM, Visualization, Validation):
    """
    Parent class for TEXAS BAYCAST simulations in all bays
    """
    def __init__(self, **kwargs):
        """
        Initializes a SCHISM model setup. When setting attributes, the order 
        of importance is kwargs > local settings > global config
        
        **Acceptable Keyword Arguments**
            hindcast_length (str)
            forecast_length (str)
            simulation_start (str)
            simulation_length (str)
            verbose (bool)
            _parentdir (str)
            datum (str)
            prefer_filtered_Q (bool)
            tide_settings (dict)
            wind_settings (dict)
            inflow_settings (list of dict)
        """
        # First, set defaults from config (might be overwritten by local settings or kwargs)
        self.hindcast_length = config.hindcast_length
        self.forecast_length = config.forecast_length
        self.simulation_start = config.simulation_start
        self.simulation_length = config.simulation_length
        self.tide_names = config.tide_names
        self.verbose = config.verbose
        self._parentdir = config._parentdir
        
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)

        super().__init__(getattr(self,'mesh_version',None)) # Initialize FixedWidth
        self._check_dates() # Make sense of the date information
        # self._prep_datadir() # prep data directory
        # self._prep_validdir() # prep validation directory

    def __str__(self):
        text = "This is a TEXAS BAYCAST model.\n" + \
               "Simulation will run from %s to %s UTC. Simulation mode is %s." % \
               (self.time_begin, self.time_end, self.simulation_mode)
        return text

    def _check_dates(self):
        """
        Inspects specified simulation dates, make sure we have required information.
        Sets time_start, time_end, simulation_mode parameters
        """
        # Get current time
        time_now = pd.to_datetime('now', utc=True)
        # Assuming hindcast/forecast length have been specified, get simulation start/end dates
        try:
            self.time_begin = time_now.normalize() - pd.Timedelta(self.hindcast_length)
            self.time_end = time_now.normalize() + pd.Timedelta(self.forecast_length)
            # Make sure these produced real times
            if pd.isnull(self.time_begin) or pd.isnull(self.time_end):
                raise Exception("Using hindcast/forecast length failed, trying other methods")
        except:
            # If that failed, try setting start/end dates based on simulation time/duration
            try:
                self.time_begin = pd.to_datetime(self.simulation_start,
                                                 format='%Y-%m-%d %H:%M:%S', utc=True)
                self.time_end = self.time_begin + pd.Timedelta(self.simulation_length)
                # Make sure these produced real times
                if pd.isnull(self.time_begin) or pd.isnull(self.time_end):
                    # If neither method of setting times worked, throw error
                    raise Exception("Start time and/or duration not specified")
            except:
                # If neither method of setting times worked, throw error
                raise Exception("Times incorrectly specified in settings")
        
        # Check if this includes future times
        if time_now < self.time_end:
            self.simulation_mode = 'forecast' # Includes future times
        else:
            self.simulation_mode = 'hindcast' # Entirely in the past
        self.time_now = time_now
        
        if self.verbose:
            print("Simulation will run from %s to %s UTC. Simulation mode is %s." % \
                  (self.time_begin, self.time_end, self.simulation_mode))
        return
    
    def _prep_datadir(self):
        """
        Creates forcings folder corresponding to simulation start/end dates.
        This folder will store all downloaded forcing information. Method
        called when Simulation object is initialized.
        """
        basename = 'forcings_%s_%s' % (self.time_begin.strftime('%Y%m%d'),
                                       self.time_end.strftime('%Y%m%d'))
        self._datadir = os.path.join(config._datadir,basename)
        os.makedirs(self._datadir, exist_ok=True)
        return

    def _prep_validdir(self):
        """
        Creates validation folder corresponding to simulation dates. This
        folder will store all validation information for this object.
        Method called when Simulation object is initialized.
        """
        if self.simulation_mode == 'forecast':
            self._validation_dir = os.path.join(
                config._parentdir,
                'validation',
                self.time_now.strftime('%Y%m.%d'),
                self.bay)
            os.makedirs(self._validation_dir, exist_ok=True)
        else:
            self._validation_dir = os.path.join(
                config._parentdir,
                'validation',
                self.time_begin.strftime('%Y%m.%d')+'-'+self.time_end.strftime('%Y%m.%d'),
                self.bay)
            os.makedirs(self._validation_dir, exist_ok=True)
        return

    # Lumped Operations
    def preprocess(self, on_disk=True):
        """
        Convenience wrapper which handles all necessary model pre-processing,
        including initializing forcings, refreshing the input file, populating
        that input file with forcing information. This method should be called
        prior to running a simulation with self.run().
        
        Calling this function with input of False will not modify anything on disk.
        """
        # Add forcing objects to simulation attributes
        
        return

    def postprocess(self, on_disk=True):
        """
        Convenience wrapper which handles all necessary model post-processing,
        including loading all model information and simulation outputs into memory,
        repackaging outputs into NetCDF format, and creating a zip backup for
        currents data. This method should be called just after running a
        simulation with self.run().
        
        Calling this function with input of False will not modify anything on disk.
        """
        # Load model geometry info
        
        
        # Handle outputs
        
        
        validation_path = os.path.join(self._validation_dir, 'statistics_%s.csv' % (
            self.time_now.strftime('%Y%m%d')))
        self.stats = Stats(validation_path)
        
        # Optionally update files on disk
        if on_disk:
            self.output_to_netcdf()
            self.backup_files()
        return

    def run(self):
        """
        Method to actually run a txblend simulation
        """
        if self.verbose:
            print('Running TxBLEND for %s:' % self.system)
        # Go to local bay directory
        startdir = os.getcwd()
        os.chdir(self._localdir)
        # Run the model
        command = "../../bin/%s" % self.txb_version
        output = subprocess.check_output(command, text=True)
        if self.verbose:
            print(output)
            print('Simulation complete!')
        # Go back
        os.chdir(startdir)
        return

    def validate(self, **kwargs):
        """
        Convenience wrapper which handles all validation steps processes, which
        currently means finding and comparing to water level gage data.
        
        All validation information will get stored in self._validation_dir
        """
        ax = self.show()
        
        try:
            NOAA_IDs = self.validate_wse_NOAA(**kwargs)
            ax = self.show_stations(NOAA, NOAA_IDs, ax=ax, color='tab:red', marker='v')
        except Exception as er:
            print('NOAA water level validation failed with the following error:')
            print(er)
            pass
        
        try:
            USGS_IDs = self.validate_wse_USGS(**kwargs)
            ax = self.show_stations(USGS, USGS_IDs, ax=ax, color='tab:pink', marker='v')
        except Exception as er:
            print('USGS water level validation failed with the following error:')
            print(er)
            pass
        
        try:
            cur_IDs = self.validate_currents_NOAA(**kwargs)
            ax = self.show_stations(NOAA, cur_IDs, ax=ax, color='tab:red', marker='P')
        except Exception as er:
            print('NOAA currents validation failed with the following error:')
            print(er)
            pass
        
        try:
            WDFT_IDs = self.validate_salinity_WDFT(**kwargs)
            ax = self.show_stations(WDFT, WDFT_IDs, ax=ax, color='gold', marker='s')
        except Exception as er:
            print('WDFT salinity validation failed with the following error:')
            print(er)
            pass
        del ax
        return

    # Data Processing
    def get_tide_nodal(self):
        """
        Calculate the nodal factors for each tide species. This function
        calls fortran functions under the scene to calculate the values
        appropriate to the date and length of simulation
        
        Inputs
            None
        Outputs
            nodal (list) : Computed tide nodal factors
            tear (list) : Earth equilibrium argument (in degrees)
        """
        tdir = os.path.join(self_parentdir,'data','FES2014','calculate_nodal')
        ndays = (self.time_end - self.time_begin).days
        
        # compile the code
        if not os.path.exists(os.path.join(tdir,'nodal_func')):
            os.system('cd {}; ifort -o nodal_func tf_main.f90 tf_selfe.f90'.format(tdir))

        # write input
        with open('{}/tide.in'.format(tdir),'w+') as fid:
            tide_in = '{}\n{}\n0\n'
            fid.write(tide_in.format(
                ndays, self.time_begin.strftime('%H %d %m %Y')))

        # run the code
        os.system('cd {}; ./nodal_func <tide.in'.format(tdir))

        # read outputs
        nodal = []
        tear = []
        for tname in self.tide_names:
            lines=[i for i in open('./tide_fac.out','r').readlines() if len(i.split())==3]
            line=[i for i in lines if i.strip().startswith(tname.upper())][0]
            nodal.append(float(line.strip().split()[1]))
            tear.append(float(line.strip().split()[2]))

        os.system('cd {}; rm tide_fac.in tide_fac.out'.format(tdir))
        
        return nodal, tear

    def get_tide_const(self):
        """
        Read global constants for relevant tidal species to prepare bctides.in
        
        Inputs
            None
        Outputs:
            amp (list) : Amplitude constants for each tide species
            freq (list) : Angular frequency of each tide species
        """
        tc = np.load(os.path.join(self._parentdir,'data','FES2014','tide_fac_const.npz'))

        amp = []
        freq = []
        for ti in self.tide_names:
            ind = np.nonzero(tc['name']==ti)[0]
            amp.append(tc['amp'][ind][0])
            freq.append(tc['freq'][ind][0])

        return amp, freq

    def get_forcings(self, overwrite=False):
        """
        Bulk download all forcings at default locations.
        
        **Optional Inputs**
            local (bool) : If local is true, only downloads forcings for local bay.
                Requires local settings to be set.
            overwrite (bool) : Optional flag to overwrite any existing files on disk
        **Outputs**
            Saves all forcings files to disk in relevant data folder.
        """
        NOAA.get_dataset('waterlevels', self, IDs=NOAA_IDs_tide, overwrite=overwrite)
        NOAA.get_dataset('tidepredictions', self, IDs=NOAA_IDs_tide, overwrite=overwrite)
        NOAA.get_dataset('winds', self, IDs=NOAA_IDs_wind, overwrite=overwrite)
        USGS.get_dataset('streamflow', self, IDs=USGS_IDs, overwrite=overwrite)
        NAM.get_dataset('winds', self, overwrite=overwrite)
        return
        
    def add_inflows(self, inflow_settings=None):
        """
        Function to add inflows to a TxBLEND simulation
        
        **Inputs**
            inflow_settings (list of dict) : List containing a separate dictionary for each
                inflow, with each dictionary containing the settings necessary for calling
                txblend.forcings.Inflow(). See that class for details. Default is to use
                self.inflow_settings, potentially inherited from settings.py, but settings
                provided in function call are given priority.
        **Outputs**
            Saves a list of forcings.Inflow objects to self.inflows, and (if provided)
            updates self.inflow_settings to add any provided in function call.
        """
        # If inflow_settings was provided in function call, add to settings attribute
        if inflow_settings is not None:
            if getattr(self,'inflow_settings',None) is None:
                self.inflow_settings = inflow_settings
            else:
                self.inflow_settings.extend(inflow_settings)
        # Above ensures that we always have settings saved that match inflows

        self.inflows = [] # Initialize
        # Loop through settings list
        for setting in self.inflow_settings:
            # Add new forcings.Inflow object using settings from flow
            self.inflows.extend([forcings.Inflow(**setting, _datadir=self._datadir)])
        return

    def clear_inflows(self):
        """
        Because add_inflows merely appends new inflows, if we want to start from scratch,
        this function will clear out any inflows that have been previously added
        """
        self.inflow_settings = None
        self.inflows = None
        return
    
    def gages(self):
        """Return a list of all the USGS gages used by inflows for this model"""
        if getattr(self,'inflow_settings',None) is None:
            return None
        else:
            # Loop through inflow_settings and find gage IDs
            gage_list = []
            for flow in self.inflow_settings:
                if flow['vary'] == 'Daily':
                    for gage in flow['gage_IDs']:
                        gage_list.extend(gage.split('|'))
            return gage_list

    def add_tides(self, tide_settings=None):
        """
        Function to add tides to a TxBLEND simulation. Currently supports one tidal location.

        **Inputs**
            tide_settings (dict) : Dictionary containing the settings necessary for calling
                txblend.forcings.Tide(). See that class for details. Default is to use
                self.tide_settings, potentially inherited from settings.py, but settings
                provided in function call are given priority.
        **Outputs**
            Saves a forcings.Tide object to self.tides
        """
        # If tide_settings was provided in function call, add to settings attribute
        if tide_settings is not None:
            self.tide_settings = tide_settings
        # Above ensures that we always have settings saved that match tides

        # Add new forcings.Tide object using settings
        self.tides = forcings.Tide(**self.tide_settings, _datadir=self._datadir)
        return

    def add_winds(self, wind_settings=None):
        """
        Function to add winds to a TxBLEND simulation.

        **Inputs**
            wind_settings (dict) : Dictionary containing the settings necessary for calling
                txblend.forcings.Wind(). See that class for details. Default is to use
                self.wind_settings, potentially inherited from settings.py, but settings
                provided in function call are given priority.
        **Outputs**
            Saves a forcings.Wind object to self.winds
        """
        # If wind_settings was provided in function call, add to settings attribute
        if wind_settings is not None:
            self.wind_settings = wind_settings
        # Above ensures that we always have settings saved that match winds

        # Add new forcings.Wind object using settings
        self.winds = forcings.Wind(**self.wind_settings, _datadir=self._datadir)
        return

#---------------------------------------------
# Helper functions
#---------------------------------------------
# def to_float(d, epoch):
    # """
    # Helper function to convert datetimes to float epoch for interpolation functions
    # """
    # seconds = (d.tz_localize(None) - epoch.tz_localize(None)).total_seconds()
    # return np.array([float(t) for t in seconds])
