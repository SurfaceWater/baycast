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
import scipy
from . import config
from .formatting import IO_GEOM
from .visualization import Visualization
from .validation import Validation, Stats
from .data_sources import DataSource, NOAA, USGS, WDFT, HYCOM, GFS, NARR, IBWC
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
        
        See config.py file for list of acceptable kwargs
        """
        # First, set defaults from config (might be overwritten by local settings or kwargs)
        self.hindcast_length = config.hindcast_length
        self.forecast_length = config.forecast_length
        self.time_start = config.time_start
        self.time_end = config.time_end
        self.duration = config.duration
        self.timestep = config.timestep
        self.nspool = config.nspool
        self.ihfskip = config.ihfskip
        self.write_hotstart = config.write_hotstart
        self.nhot_write = config.nhot_write
        self.tide_names = config.tide_names
        self.inflow_settings = config.inflow_settings
        self.verbose = config.verbose
        self._parentdir = config._parentdir
        self._simdir = config._simdir
        self.hotstart_from_HYCOM = config.hotstart_from_HYCOM
        self.use_hotbase = config.use_hotbase
        
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)

        self._check_dates() # Make sense of the date information

        # Initialize abstract subclasses
        # super().__init__() # Doesn't work for multiple inheritance
        IO_GEOM.__init__(self)
        Visualization.__init__(self)
        Validation.__init__(self)

        # Initialize forcings
        self.tides = forcings.Tides(self)
        self.ocean = forcings.Ocean(self)
        self.hotstart = forcings.Hotstart(self)
        self.fluvial = forcings.Fluvial(self)
        self.meteorology = forcings.Meteorology(self)

    def __str__(self):
        text = "TWDB TEXAS BAYCAST: \n" + \
               "Simulation will run from %s to %s UTC." % \
               (self.time_start, self.time_end)
        return text

    def _check_dates(self):
        """
        Inspects specified simulation dates, makes sure we have required information.
        Sets time_start, time_end, simulation_mode attributes.
        """
        # Get current time
        self.time_now = pd.to_datetime('now', utc=True)

        # If time_start is specified, work out dates
        if self.time_start is not None:
            # Convert to datetime
            self.time_start = pd.to_datetime(
                self.time_start, format='%Y-%m-%d %H:%M:%S', utc=True)
            if self.time_end is not None:
                # Convert to datetime
                self.time_end = pd.to_datetime(
                    self.time_end, format='%Y-%m-%d %H:%M:%S', utc=True)
                self.duration = self.time_end - self.time_start
            elif self.duration is not None:
                # Work out end from duration
                self.duration = pd.Timedelta(self.duration)
                self.time_end = self.time_start + self.duration
            else:
                raise Exception('Specifying time_start requires also specifying either time_end or duration')
            # Reset these to None for consistency
            self.forecast_length = None
            self.hindcast_length = None
        # This scenario is weird, but technically should be allowed
        elif self.time_end is not None and self.duration is not None:
            # Convert to datetime
            self.time_end = pd.to_datetime(
                self.time_end, format='%Y-%m-%d %H:%M:%S', utc=True)
            # Work out end from duration
            self.duration = pd.Timedelta(self.duration)
            self.time_start = self.time_end - self.duration
            # Reset these to None for consistency
            self.forecast_length = None
            self.hindcast_length = None
        else:
            # Work out dates from hindcast/forecast length
            self.time_start = self.time_now.normalize() - pd.Timedelta(self.hindcast_length)
            self.time_end = self.time_now.normalize() + pd.Timedelta(self.forecast_length)
            self.duration = self.time_end - self.time_start

        # Make sure these produced real times
        if pd.isnull(self.time_start) or pd.isnull(self.time_end):
            # If neither method of setting times worked, throw error
            raise Exception('Supplied date range is invalid')

        # Check if this includes future times
        if self.time_now < self.time_end:
            self.simulation_mode = 'forecast' # Includes future times
        else:
            self.simulation_mode = 'hindcast' # Entirely in the past

        if self.verbose:
            print('Simulation will run from %s to %s UTC. Simulation mode is %s.' % \
                  (self.time_start, self.time_end, self.simulation_mode))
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
                self.time_start.strftime('%Y%m.%d')+'-'+self.time_end.strftime('%Y%m.%d'),
                self.bay)
            os.makedirs(self._validation_dir, exist_ok=True)
        return

    # Lumped Operations
    def get_forcings(self, overwrite=True):
        """
        Bulk download all relevant forcings at default locations.
        
        **Optional Inputs**
            overwrite (bool) : Optional flag to overwrite any existing files on disk
        **Outputs**
            Saves all forcings files to disk in relevant data folder.
        """
        # Download meteorological inputs
        if (self.simulation_mode=='forecast') or ((self.time_now-self.time_end).days<=31):
            try:
                GFS.get_dataset('meteorology', self, overwrite=overwrite)
            except:
                print('GFS download failed')
        if (self.time_start.month<self.time_now.month) or (self.duration.days>31):
            try:
                NARR.get_dataset('meteorology', self, overwrite=overwrite)
            except:
                print('NARR download failed')
        # Download observational inputs
        _,u,i = self.fluvial.sort_gage_IDs('gage_IDs')
        USGS.get_dataset('streamflow', self, IDs=u, overwrite=overwrite)
        IBWC.get_dataset('streamflow', self, IDs=i, overwrite=overwrite)
        n,u,_ = self.fluvial.sort_gage_IDs('temp_IDs')
        NOAA.get_dataset('temperature', self, IDs=n, overwrite=overwrite)
        USGS.get_dataset('temperature', self, IDs=u, overwrite=overwrite)
        # Download ocean boundary inputs
        try:
            HYCOM.get_dataset('ocean', self, overwrite=overwrite)
        except:
            print('HYCOM download failed')
        return

    def preprocess(self, on_disk=True):
        """
        Convenience wrapper which handles all necessary model pre-processing,
        including initializing forcings, refreshing the input file, populating
        that input file with forcing information. This method should be called
        prior to running a simulation with self.run().
        
        Calling this function with input of False will not modify anything on disk.
        """
        # Run generate function on each forcing attribute
        forces = [
            self.tides,
            self.ocean,
            self.fluvial,
            self.meteorology
        ]
        for force in forces:
            try:
                force.generate()
            except Exception as ec:
                print ('Failed to generate %s forcing with following error:' % str(force))
                print(ec)
        if self.hotstart_from_HYCOM:
            self.hotstart.generate()
        return

    def run(self):
        """
        Wrapper method for running the simulation
        """
        if self.verbose:
            print('Running BAYCAST')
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

    def postprocess(self, on_disk=True):
        """
        Convenience wrapper which handles all necessary model post-processing,
        including loading all model information and simulation outputs into memory,
        repackaging outputs into NetCDF format, and creating a zip backup for
        currents data. This method should be called just after running a
        simulation with self.run().
        
        Calling this function with input of False will not modify anything on disk.
        """
        # Merge hotstart files
        self._outdir = os.path.join(self._parentdir,'outputs',self.time_now.strftime('%Y%m%d'))
        try:
            self.hotstart.merge_hotstart_files(self._outdir)
        except:
            print('Failed to merge hotstart outputs')
        
        # Handle outputs
        
        # validation_path = os.path.join(self._validation_dir, 'statistics_%s.csv' % (
            # self.time_now.strftime('%Y%m%d')))
        # self.stats = Stats(validation_path)
        
        # Optionally update files on disk
        # if on_disk:
            # self.output_to_netcdf()
            # self.backup_files()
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


