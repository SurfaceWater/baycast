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
import glob
from . import config
from .formatting import IO_GEOM
from .visualization import Visualization
from .validation import Validation, Stats 
from .modification import SimModify
from .data_sources import (
    DataSource, NOAA, USGS, WDFT, HYCOM, GFS, NARR, IBWC, GDAS, NAM, NWM
)
from . import forcings
import subprocess


class Simulation(IO_GEOM, Visualization, Validation, SimModify):
    """
    Parent class for TEXAS BAYCAST simulations in all bays
    """
    def __init__(self, **kwargs):
        """
        Initialize a SCHISM model setup.

        The initialization process sets default values from the global
        `config` file, which can be overridden by keyword arguments. The
        order of precedence is:

            kwargs > global config

        See `config.py` for the full list of acceptable kwargs.

        Parameters
        ----------
        **kwargs : dict, optional
            Keyword arguments to override default configuration values.
            Common keys include:

            hindcast_length : str or None
                Simulation hindcast days e.g. '7 days' (past 7 days).
            forecast_length : str or None
                Simulation forecast days e.g. '5 days' (includes today).
            time_start : datetime, str, or None
                Simulation start time in UTC (%Y-%m-%d %H:%M:%S) e.g.
                '2022-01-01 00:00:00'.
            time_end : datetime, str, or None
                Simulation end time in UTC (%Y-%m-%d %H:%M:%S) e.g.
                '2022-01-01 00:00:00'.
            duration : str or None
                Total simulation length e.g. '35 days'.
            timestep : int
                Model timestep in seconds (default 150).
            nspool : int
                Save data into output file every nspool timesteps,
                default 48 (48*150 = save every 2 hours).
            ihfskip : int
                Save new output file every ihfskip timesteps, default
                576 (576*150 = new NetCDF file every day).
            write_hotstart : bool
                Whether to write hotstart files.
            nhot_write : int
                Save new hotstart file every nhot_write timesteps,
                default 576 (576*150 = new hotstart file every day).
            tide_names : list of str
                Names of tidal constituents.
            inflow_settings : list of dict
                Configuration for fluvial inflows. See `config.py` for
                formatting guidelines and expected key:value pairs.
            verbose : bool
                Enable verbose logging.
            hotstart_from_HYCOM : bool
                Use HYCOM data for hotstart initialization (as opposed
                to restarting from a previous run)
            use_hotbase : bool
                Use a hotstart base file as the initial condition.
            use_streamflow_forecast : bool
                Include streamflow forecast in simulation. If False,
                discharge is assumed to be constant from most recent
                gage observation.

        Raises
        ------
        None
            Note that improperly specified keywords WILL NOT raise a
            flag, so it is important to make sure that keywords are
            specified correctly.
        """
        # Set defaults from config (might be overwritten by kwargs)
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
        self.outflow_settings = config.outflow_settings
        self.verbose = config.verbose
        self._parentdir = config._parentdir
        self._datadir = config._datadir
        self._simdir = config._simdir
        self.hotstart_from_HYCOM = config.hotstart_from_HYCOM
        self.use_hotbase = config.use_hotbase
        self.use_streamflow_forecast = config.use_streamflow_forecast
        self.schism_exe = config.schism_exe
        self.num_partitions = config.num_partitions
        self.num_scribes = config.num_scribes
        
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)

        self._check_dates() # Make sense of the date information

        # Initialize abstract subclasses
        # super().__init__() # Doesn't work for multiple inheritance
        IO_GEOM.__init__(self)
        Visualization.__init__(self)
        Validation.__init__(self)
        SimModify.__init__(self)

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
        Inspects specified simulation dates, makes sure we have required
        information. Sets time_start, time_end, simulation_mode
        attributes.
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
    
    def _check_coverage(self):
        
        #check source
        source_fname = os.path.join(self._simdir, "source.nc")
        ds_source = xr.open_dataset(source_fname)
        source_date_cov =  {
            'start': pd.to_datetime([ds_source.time_msource.values.min(), ds_source.time_vsink.values.min(), ds_source.time_vsource.values.min()]),
            'end': pd.to_datetime([ds_source.time_msource.values.max(), ds_source.time_vsink.values.max(), ds_source.time_vsource.values.max()])
        }
        if not np.all(source_date_cov['start'].tz_localize('UTC') <= self.time_start):
            raise ValueError("Source NC start time not valid")
        if not np.all(source_date_cov['end'].tz_localize('UTC') >= self.time_end):
            raise ValueError('Source NC end time not valid')

        if np.isnan(ds_source.vsource.values).any():
            raise ValueError('Source NC Had invalid volumes')
        if np.isnan(ds_source.msource.values).any():
            raise ValueError('Source NC Has invalid values')

        #check boundaries
        bnd_fnames = glob.glob(os.path.join(self._simdir, "*.th.nc"))
        bnd_ds = []
        for f in bnd_fnames:
            bnd_ds.append(xr.open_dataset(f))

        bnd_cov = {
            'start': pd.to_datetime([ds.time.values.min() for ds in bnd_ds]),
            'end': pd.to_datetime([ds.time.values.max() for ds in bnd_ds])
        }
        if not np.all(bnd_cov['start'].tz_localize('UTC') <= self.time_start):
            raise ValueError("BND NC start time not valid")
        if not np.all(bnd_cov['end'].tz_localize('UTC') >= self.time_end):
            raise ValueError('BND NC end time not valid')

        #check nudging
        nudg_fnames = glob.glob(os.path.join(self._simdir, "*nu.nc"))
        nudg_ds = []
        for f in nudg_fnames:
            nudg_ds.append(xr.open_dataset(f))

        nudg_cov = {
            'start': pd.to_datetime([ds.time.values.min() for ds in nudg_ds]),
            'end': pd.to_datetime([ds.time.values.max() for ds in nudg_ds])
        }
        if not np.all(nudg_cov['start'].tz_localize('UTC') <= self.time_start):
            raise ValueError("BND NC start time not valid")
        if not np.all(nudg_cov['end'].tz_localize('UTC') >= self.time_end):
            raise ValueError('BND NC end time not valid')
        #check meteorology

        def _check_sflux_cov(part):
            fnames = glob.glob(os.path.join(self._simdir, 'sflux',f'sflux_{part}_*.nc'))
            sfluxes = xr.open_mfdataset(fnames, data_vars='minimal')
            if not pd.to_datetime(sfluxes.time.values.min()).tz_localize('UTC') <= self.time_start:
                raise ValueError(f'{part} sflux file start time too late')
            if not pd.to_datetime(sfluxes.time.values.max()).tz_localize('UTC') >= self.time_end:
                raise ValueError(f'{part} sflux file end time too early')
        
        _check_sflux_cov("air")
        _check_sflux_cov("prc")
        _check_sflux_cov('rad')

    # Lumped Operations
    def get_forcings(self, overwrite=True):
        """
        Bulk download all relevant forcings at default locations.
        
        **Optional Inputs**
            overwrite (bool) : Optional flag to overwrite any existing files on disk
        **Outputs**
            Saves all forcings files to disk in relevant data folder.
        """
        # Download meteorological inputs; sources depend on dates
        in_forecast_range = (self.time_end > self.time_now - pd.to_timedelta('7 days')) # Need forecast product
        in_archive_range = (
            (self.time_start < self.time_now - pd.to_timedelta('7 days'))
            and (self.time_end > self.time_now - pd.to_timedelta('62 days'))
        ) # Need archived forecast product
        in_hindcast_range = (self.time_start < self.time_now - pd.to_timedelta('31 days')) # Check for NARR

        if in_hindcast_range:
            try:
                NARR.get_dataset('meteorology', self, overwrite=overwrite)
            except:
                print('NARR download failed')
        if in_forecast_range or in_archive_range:
            try:
                GFS.get_dataset('meteorology', self, overwrite=overwrite)
            except:
                print('GFS download failed; Trying NAM')
                try:
                    NAM.get_dataset('meteorology', self, overwrite=overwrite)
                except:
                    print('NAM download failed')
        if in_archive_range:
            try:
                # Winds will have been downloaded by GFS, but we also need radiation:
                GDAS.get_dataset('radiation', self, overwrite=overwrite)
            except:
                print('GDAS download failed')

        # Download observational inputs
        _,u,i = self.fluvial.sort_gage_IDs('gage_IDs')
        USGS.get_dataset('streamflow', self, IDs=u, overwrite=overwrite)
        IBWC.get_dataset('streamflow', self, IDs=i, overwrite=overwrite)
        n,u,_ = self.fluvial.sort_gage_IDs('temp_IDs')
        NOAA.get_dataset('temperature', self, IDs=n, overwrite=overwrite)
        USGS.get_dataset('temperature', self, IDs=u, overwrite=overwrite)
        s = self.fluvial.sort_NWM_IDs()
        NWM.get_dataset('streamflow', self, IDs=s)

        # Download ocean boundary inputs
        try:
            HYCOM.get_dataset('ocean', self, overwrite=overwrite)
        except:
            print('HYCOM download failed')
        return

    def preprocess(self):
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
            force.generate()

        if self.hotstart_from_HYCOM:
            self.hotstart.generate()
        else:
            self.hotstart.update()
        return

    def run(self):
        """
        Wrapper method for running the simulation
        """
        self._check_coverage()
        if self.verbose:
            print('Running BAYCAST')
        orig_dir = os.getcwd()
        os.chdir(self._simdir)
        # Run the model
        command = f"mpirun -np {self.num_partitions} {self.schism_exe} {self.num_scribes}"
        output = subprocess.check_output(command, text=True, shell=True)
        if self.verbose:
            print(output)
            print('Simulation complete!')
        os.chdir(orig_dir)
        return

    def postprocess(self, delete_old=True):
        """
        Convenience wrapper which handles all necessary model post-processing,
        including loading all model information and simulation outputs into memory,
        repackaging outputs into NetCDF format, and creating a zip backup for
        currents data. This method should be called just after running a
        simulation with self.run().
        
        Calling this function with input of False will not modify anything on disk.
        """
        # Create directories
        self.initialize_output_dir()
        
        # Merge hotstart files
        try:
            self.hotstart.merge_hotstart_files(self._outdir, delete_old)
            self.hotstart_merge_successful = True
        except:
            print('Failed to merge hotstart outputs')
        
        # Handle outputs
        self.write_chem_2D_surf(self._outdir)
        self.write_hydro_2D_surf(self._outdir)
        self.write_chem_2D_depth(self._outdir)
        self.write_hydro_2D_depth(self._outdir)
        self.write_chem_3D(self._outdir)
        self.write_hydro_3D(self._outdir)
        return

    def validate(self, **kwargs):
        """
        Convenience wrapper which handles all validation steps processes, which
        currently means finding and comparing to water level gage data.
        
        All validation information will get stored in self._validation_dir
        """
        # Initialize validation file
        validation_path = os.path.join(self._validation_dir, 'statistics_%s.csv' % (
            self.time_now.strftime('%Y%m%d')))
        self.stats = Stats(validation_path)
        
        # ax = self.show()
        
        try:
            NOAA_IDs = self.validate_wse_NOAA(**kwargs)
            # ax = self.show_stations(NOAA, NOAA_IDs, ax=ax, color='tab:red', marker='v')
        except Exception as er:
            print('NOAA water level validation failed with the following error:')
            print(er)
            pass
        
        try:
            USGS_IDs = self.validate_wse_USGS(**kwargs)
            # ax = self.show_stations(USGS, USGS_IDs, ax=ax, color='tab:pink', marker='v')
        except Exception as er:
            print('USGS water level validation failed with the following error:')
            print(er)
            pass
        
        try:
            cur_IDs = self.validate_currents_NOAA(**kwargs)
            # ax = self.show_stations(NOAA, cur_IDs, ax=ax, color='tab:red', marker='P')
        except Exception as er:
            print('NOAA currents validation failed with the following error:')
            print(er)
            pass
        
        try:
            WDFT_IDs = self.validate_salinity_WDFT(**kwargs)
            # ax = self.show_stations(WDFT, WDFT_IDs, ax=ax, color='gold', marker='s')
        except Exception as er:
            print('WDFT salinity validation failed with the following error:')
            print(er)
            pass
        # del ax
        return


