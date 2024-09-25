#!/usr/bin/env python
"""
Script houses the main Simulation parent class for all bays
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from . import config
from .formatting import FixedWidth
from .visualization import Viz
from . import forcings
from .data_sources import DataSource, NOAA, USGS, NAM, WDFT
from .stats import Stats
from .local_settings import (
    CCBay_settings,
    CopSA_settings,
    Galv_settings,
    Matag_settings,
    Sabine_settings,
    )
import importlib
import subprocess


class Simulation(FixedWidth, Viz):
    """
    Parent class for TxBLEND simulations in all bays
    """
    def __init__(self, **kwargs):
        """
        Initializes a TxBLEND model setup. When setting attributes, the order 
        of importance is kwargs > local settings > global config
        
        **Acceptable Keyword Arguments**
            hindcast_length (str)
            forecast_length (str)
            simulation_start (str)
            simulation_length (str)
            model_timestep (float)
            iter_start_save (int)
            iter_between_saves (int)
            verbose (bool)
            bay (str)
            _parentdir (str)
            datum (str)
            units (str)
            nam_servers (dict)
            prefer_filtered_Q (bool)
            txb_version (str)
            tide_settings (dict)
            wind_settings (dict)
            inflow_settings (list of dict)
        """
        # First, set defaults from config (might be overwritten by local settings or kwargs)
        self.hindcast_length = config.hindcast_length
        self.forecast_length = config.forecast_length
        self.simulation_start = config.simulation_start
        self.simulation_length = config.simulation_length
        self.model_timestep = config.model_timestep
        self.iter_start_save = config.iter_start_save
        self.iter_between_saves = config.iter_between_saves
        self.verbose = config.verbose
        self.use_outflw1 = config.use_outflw1
        self._parentdir = config._parentdir
        self.bay = None
        
        # If bay is provided, set local settings (might be overwritten by kwargs)
        if 'bay' in kwargs.keys():
            # Find local directory for that bay
            self._localdir = os.path.join(self._parentdir,'bays',kwargs['bay'])
            # Location of template input file
            self.input_template = os.path.join(self._localdir,'input_template')

        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)

        super().__init__(getattr(self,'input_template',None)) # Initialize FixedWidth
        self._check_dates() # Make sense of the date information
        self._prep_datadir() # prep data directory
        self._prep_validdir() # prep validation directory

    def __str__(self):
        text = "This is a TxBLEND model.\n" + \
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
            # Check if this includes future times
            if time_now < self.time_end:
                self.simulation_mode = 'forecast' # Includes future times
            else:
                self.simulation_mode = 'hindcast' # Entirely in the past
            self.time_now = time_now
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
                # Check if this includes future times
                if time_now < self.time_end:
                    self.simulation_mode = 'forecast' # Includes future times
                else:
                    self.simulation_mode = 'hindcast' # Entirely in the past
                self.time_now = time_now
            except:
                # If neither method of setting times worked, throw error
                raise Exception("Times incorrectly specified in settings")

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

    def preprocess(self, on_disk=True):
        """
        Convenience wrapper which handles all necessary model pre-processing,
        including initializing forcings, refreshing the input file, populating
        that input file with forcing information. This method should be called
        prior to running a simulation with self.run().
        
        Calling this function with input of False will not modify anything on disk.
        """
        # Add forcing objects to simulation attributes
        self.add_inflows()
        self.add_tides()
        self.add_winds()
        
        # Optionally update files on disk
        if on_disk:
            self.refresh_input() # Copy template
            self.insert_dates() # Add date info
            self.insert_discharge() # Add inflows
            self.insert_tide() # Add tidal BC
            self.insert_wind() # Add wind forcing
            
            self.show_forcings(save=True, display=False)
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
        self.load_nodes()
        self.load_mesh()
        self.load_bathy()
        self.compute_boundaries()
        
        # Handle outputs
        if self.use_outflw1:
            self.load_outflw1()
        else:
            self.load_outputs()
        
        validation_path = os.path.join(self._validation_dir, 'statistics_%s.csv' % (
            self.time_now.strftime('%Y%m%d')))
        self.stats = Stats(validation_path)
        
        # Optionally update files on disk
        if on_disk:
            self.output_to_netcdf()
            self.backup_files()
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

    def get_forcings(self, local=False, overwrite=False):
        """
        Bulk download all forcings at default locations.
        
        **Optional Inputs**
            local (bool) : If local is true, only downloads forcings for local bay.
                Requires local settings to be set.
            overwrite (bool) : Optional flag to overwrite any existing files on disk
        **Outputs**
            Saves all forcings files to disk in relevant data folder.
        """
        if local is True:
            USGS_IDs = self.gages()
            NOAA_IDs_tide = [self.tide_settings['station_ID']]
            NOAA_IDs_wind = self.wind_settings['station_ID']
        else:
            USGS_IDs = None
            NOAA_IDs_tide = None
            NOAA_IDs_wind = None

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

    def interp_from_grid(self, variable, coordinates, time_ind=-1):
        """
        Function for linearly interpolating outputs at any locations inside the model domain
        
        **Inputs**
            variable (str) : Name of data variable for interpolation. Current acceptable
                options are 'bathy', 'wse', 'depth', 'vel', 'uvel', 'vvel'
            coordinates (list or tuple) : Coordinates at which to interpolate;
                accepts single (x,y) or many [(x1,y1),(x2,y2)]
            time_ind (int) : Optionally specify time index at which to grab data,
                only used if variable is a time-series. Defaults to last index.
        **Outputs**
            values (np.ndarray) : Array of interpolated values, same length as coordinates
        """
        import matplotlib
        
        # Grab relevant data variable at specified time
        if variable == 'bathy':
            data = self.bathy
        else:
            data = self.output[variable][time_ind,:]
        
        # Build interpolation function
        tri_interp = matplotlib.tri.LinearTriInterpolator(self.triang, data)
        
        # Process coordinate information
        try:
            # This will work if more than one coordinate is provided
            x = np.array([c[0] for c in coordinates])
            y = np.array([c[1] for c in coordinates])
        except TypeError:
            # Otherwise, this is just a single coordinate
            x = coordinates[0]
            y = coordinates[1]

        # Interpolate
        values = tri_interp(x, y)
        return values

    def get_bbox(self, UTM=True, buffer=0):
        """
        Helper function returns the model bounding box, in the format
        [left, right, bottom, top]
        """
        import utm
        
        # Determine bounding box including buffer
        if UTM:
            left = min(self.x)-buffer
            right = max(self.x)+buffer
            bottom = min(self.y)-buffer
            top = max(self.y)+buffer
        else:
            # Convert to lat/lon
            bottom, left = utm.to_latlon(min(self.x)-buffer, min(self.y)-buffer,
                                         self.UTM_zone, northern=True)
            top, right = utm.to_latlon(max(self.x)+buffer, max(self.y)+buffer,
                                       self.UTM_zone, northern=True)
        return left, right, bottom, top

    def validate_wse_NOAA(self, buffer=2000, display=False, save=True, 
                          crop_to_overlap=False, save_data=False):
        """
        Function to compare observed and modeled water surface elevation
        at NOAA stations.
        """
        import noaa_coops as nc
        import utm
        if self.verbose:
            # Function is way too verbose by default, use this to change behavior
            reset_verbose = True
            self.verbose = False
        else:
            reset_verbose = False

        if self.simulation_mode == 'forecast':
            datatype = 'waterlevels' # Only look for current stations
        else:
            datatype = 'historicwl' # Look for historic stations as well

        # Determine model bounding box
        left, right, bottom, top = self.get_bbox(UTM=False, buffer=buffer)
        # Find all tidal stations inside that bounding box
        IDs = NOAA.get_stations_from_bbox([bottom, top], [left, right], datatype)
        successful_IDs = []

        # Use appropriate model output
        if self.use_outflw1:
            model_data = self.outflw1 # reads point data at check nodes
        else:
            model_data = self.output # reads field data everywhere

        # Loop through IDs and plot each station
        counter = 0
        for ID in IDs:
            # Skip if this gage has been excluded
            if ID in config.exclude_gages:
                continue

            try:
                st = nc.Station(ID) # Connect to station

                #-----------------------------------------------------------
                # Find obs coordinates, determine which model node to use
                #-----------------------------------------------------------
                # Get station x,y coodinates in UTM from station lat,lon
                stx, sty, _, _ = utm.from_latlon(st.lat_lon['lat'], st.lat_lon['lon'],
                                                 force_zone_number=self.UTM_zone, force_zone_letter='N')
                idx = self.nearest_node([stx, sty]) # Find nearest model node
                if self.use_outflw1:
                    try:
                        # idx is actual node index, nidx is array index for that node in outflw1
                        nidx = int(np.argwhere(self.outflw1['node']==idx)[0])
                    except:
                        if reset_verbose:
                            print('Check node unavailable for station %s, add "%s" to check nodes' % (ID, idx+1))
                            print('Trying nearest check node')
                        # Try using the nearest check node
                        idx = self.nearest_check_node([stx, sty])
                        nidx = int(np.argwhere(self.outflw1['node']==idx)[0])
                else:
                    # if not using outflw1, nidx and idx are the same thing
                    nidx = idx
                # Distance from station to nearest model node
                dist = np.sqrt((self.x[idx] - stx)**2 + (self.y[idx] - sty)**2)

                #-----------------------------------------------------------
                # Compare obs/model (if the distance is less than the buffer)
                #-----------------------------------------------------------
                if dist < buffer:
                    #-------------------------------
                    # Grab water level data
                    #-------------------------------
                    wse = NOAA.get_dataset('waterlevels',
                        self, IDs=[ID], save=False, output=True, freq='6 min', fill=False)
                    counter += 1

                    # Save some validation metadata
                    self.stats.add_metadata(ID,
                        {'x':stx,'y':sty,'type':'wse','idx':idx,'dist':dist}
                    )

                    #-------------------------------
                    # Compute performance statistics
                    #-------------------------------
                    dt = (self.time_begin + pd.to_timedelta(
                        model_data['time'], 'hours')).tz_localize(None)
                    # Create dataframe for modeled wse
                    model_wse = pd.DataFrame({'datetime':dt,
                        ID:model_data['wse'][:,nidx]}).set_index('datetime')
                    # Compute error stats
                    obs_vs_mod = self.stats.prepare_timeseries(ID, wse, model_wse)
                    if save_data:
                        outfile = os.path.join(self._validation_dir, 'compare_%s.csv' % ID)
                        obs_vs_mod.to_csv(outfile)

                    self.stats.calc_bias(ID, obs_vs_mod)
                    self.stats.calc_MAE(ID, obs_vs_mod)
                    self.stats.calc_RMSE(ID, obs_vs_mod)
                    self.stats.calc_Rsquared(ID, obs_vs_mod)
                    self.stats.calc_xcov(ID, obs_vs_mod)
                    self.stats.calc_IQR_ratio(ID, obs_vs_mod)
                    self.stats.calc_IDR_ratio(ID, obs_vs_mod)
                    self.stats.calc_FHV(ID, obs_vs_mod)
                    # self.stats.calc_FLV(ID, obs_vs_mod)

                    #-------------------------------
                    # Generate comparison plot
                    #-------------------------------
                    fig = plt.figure(figsize=(15,5), dpi=200)
                    plt.plot(wse.index, wse[ID], 'k') # Observed
                    plt.plot(dt, model_data['wse'][:,nidx], 'r', alpha=0.9) # Modeled
                    # Add some details/formatting
                    plt.title('NOAA Station %s' % ID)
                    if crop_to_overlap:
                        # Crop figure to region with overlapping data/model
                        plt.xlim([wse[ID].first_valid_index(),
                                  wse[ID].last_valid_index()])
                    else:
                        # Show full model simulation window
                        plt.xlim([self.time_begin, self.time_end])
                    plt.legend(['Observations','Modeled'], loc='upper left')
                    plt.ylabel('Water Level [ft MSL]')

                    # Optionally save to disk or display plot
                    outfile = os.path.join(self._validation_dir, 'wse_NOAA_%s_%s.jpeg' % (
                        ID, self.time_now.strftime('%Y%m%d')))
                    if save:
                        plt.savefig(outfile, bbox_inches='tight')
                    if not display:
                        plt.close(fig)
                    successful_IDs.append(ID)
                else:
                    if reset_verbose:
                        print('No nearby data available, skipping station %s' % ID)
            except Exception as e:
                if reset_verbose:
                    print('Station %s returned the following error:' % ID)
                    print(e)
                # If above fails for any reason, just skip that station
                continue

        #-------------------------------
        # Save performance statistics
        #-------------------------------
        if save:
            self.stats.save()
        if reset_verbose:
            self.verbose = True
            print('Found %s NOAA stations near %s for validation' % (counter, self.system))
        return successful_IDs

    def validate_wse_USGS(self, buffer=4120, display=False,
                          save=True, crop_to_overlap=False,
                          save_data=False):
        """
        Function to compare observed and modeled water surface elevation
        at USGS gages.
        """
        from dataretrieval import nwis
        import utm
        if self.verbose:
            # Function is way too verbose by default, use this to change behavior
            reset_verbose = True
            self.verbose = False
        else:
            reset_verbose = False

        # Determine model bounding box
        left, right, bottom, top = self.get_bbox(UTM=False, buffer=buffer)
        # USGS throws error if more than 6 digits included
        bbox = [round(l,6) for l in [left, bottom, right, top]]

        # Get information on sites available
        sites, md = nwis.get_info(bBox=bbox, parameterCd=USGS.wse_codes, 
                                  startDT=self.time_begin.strftime('%Y-%m-%d'),
                                  endDT=self.time_end.strftime('%Y-%m-%d'))

        # Initialize dataframe to store performance statistics
        IDs = sites['site_no'].to_list()
        successful_IDs = []

        # Use appropriate model output
        if self.use_outflw1:
            model_data = self.outflw1
        else:
            model_data = self.output

        # Loop through IDs and plot each gage
        counter = 0
        for n, ID in enumerate(sites['site_no']):
            # Skip if this gage has been excluded
            if ID in config.exclude_gages:
                continue

            try:
                #-----------------------------------------------------------
                # Find obs coordinates, determine which model node to use
                #-----------------------------------------------------------
                # Get station x,y coodinates in UTM from station lat,lon
                stx, sty, _, _ = utm.from_latlon(
                    sites['dec_lat_va'][n], sites['dec_long_va'][n],
                    force_zone_number=self.UTM_zone, force_zone_letter='N')
                idx = self.nearest_node([stx, sty]) # Find nearest model node
                if self.use_outflw1:
                    try:
                        # idx is actual node index, nidx is array index for that node in outflw1
                        nidx = int(np.argwhere(self.outflw1['node']==idx)[0])
                    except:
                        if reset_verbose:
                            print('Check node unavailable for station %s, add "%s" to check nodes' % (ID, idx+1))
                            print('Trying nearest check node')
                        # Try using the nearest check node
                        idx = self.nearest_check_node([stx, sty])
                        nidx = int(np.argwhere(self.outflw1['node']==idx)[0])
                else:
                    # if not using outflw1, nidx and idx are the same thing
                    nidx = idx
                # Distance from station to nearest model node
                dist = np.sqrt((self.x[idx] - stx)**2 + (self.y[idx] - sty)**2)

                #-----------------------------------------------------------
                # Compare obs/model (if the distance is less than the buffer)
                #-----------------------------------------------------------
                if dist < buffer:
                    #-------------------------------
                    # Grab water level data
                    #-------------------------------
                    wse = USGS.get_dataset('waterlevels', self, IDs=[ID], save=False, output=True)
                    counter += 1
                    codes = wse.columns.to_list()

                    #-------------------------------
                    # Compute performance statistics
                    #-------------------------------
                    dt = (self.time_begin + pd.to_timedelta(
                        model_data['time'], 'hours')).tz_localize(None)

                    # Loop through sensors available at this gage to find best one
                    for code in codes:
                        # Create dataframe for modeled wse
                        model_wse = pd.DataFrame({'datetime':dt,
                            code:model_data['wse'][:,nidx]}).set_index('datetime')

                        # Save some validation metadata
                        self.stats.add_metadata(code,
                            {'x':stx,'y':sty,'type':'wse','idx':idx,'dist':dist}
                        )

                        # Compute error stats
                        obs_vs_mod = self.stats.prepare_timeseries(code, wse, model_wse)
                        if save_data:
                            outfile = os.path.join(self._validation_dir, 'compare_%s.csv' % ID)
                            obs_vs_mod.to_csv(outfile)
                        
                        self.stats.calc_bias(code, obs_vs_mod)
                        self.stats.calc_MAE(code, obs_vs_mod)
                        self.stats.calc_RMSE(code, obs_vs_mod)
                        self.stats.calc_Rsquared(code, obs_vs_mod)
                        self.stats.calc_xcov(code, obs_vs_mod)
                        self.stats.calc_IQR_ratio(code, obs_vs_mod)
                        self.stats.calc_IDR_ratio(code, obs_vs_mod)
                        self.stats.calc_FHV(code, obs_vs_mod)
                        # self.stats.calc_FLV(code, obs_vs_mod)

                    if len(codes) > 1:
                        # Only keep ID of sensor with highest xcov:
                        best = self.stats.df.loc[codes,'peak_xcov'].idxmax()
                        drop_codes = [code for code in codes if code != best]
                        self.stats.df.drop(drop_codes, inplace=True) # Delete non-best
                    else:
                        best = codes[0] # Need 'best' assigned to something for later

                    #-------------------------------
                    # Generate comparison plot
                    #-------------------------------
                    fig = plt.figure(figsize=(15,5), dpi=200)
                    for n, code in enumerate(codes):
                        if codes[n] == best:
                            # Observed (under some miscellaneous parameter code)
                            plt.plot(wse.index, wse[code] + self.stats.df.loc[codes[n],'bias'],
                                     'k', label='Observations')
                    plt.plot(dt, model_data['wse'][:,nidx], 'r', label='Modeled', alpha=0.9)
                    # Add some details/formatting
                    plt.title('USGS Gage %s' % (best))
                    if crop_to_overlap:
                        # Crop figure to region with overlapping data/model
                        plt.xlim([wse[code].first_valid_index(),
                                  wse[code].last_valid_index()])
                    else:
                        # Show full model simulation window
                        plt.xlim([self.time_begin, self.time_end])
                    plt.legend(loc='upper left')
                    plt.ylabel('Water Level [ft, relative]')

                    # Optionally save to disk or display plot
                    outfile = os.path.join(self._validation_dir, 'wse_USGS_%s_%s.jpeg' % (
                        ID, self.time_now.strftime('%Y%m%d')))
                    if save:
                        plt.savefig(outfile, bbox_inches='tight')
                    if not display:
                        plt.close(fig)
                    successful_IDs.append(ID)
                else:
                    if reset_verbose:
                        print('No nearby data available, skipping station %s' % ID)
            except Exception as e:
                if reset_verbose:
                    print('Gage %s returned the following error:' % ID)
                    print(e)
                # If above fails for any reason, just skip that gage
                continue

        #-------------------------------
        # Save performance statistics
        #-------------------------------
        if save:
            self.stats.save()
        if reset_verbose:
            self.verbose = True
            print('Found %s USGS gages near %s for validation' % (counter, self.system))

        return successful_IDs

    def validate_currents_NOAA(self, buffer=500, display=False, save=True, 
                               crop_to_overlap=False, save_data=False):
        """
        Function to compare observed and modeled currents
        at NOAA stations.
        """
        import noaa_coops as nc
        import utm
        if self.verbose:
            # Function is way too verbose by default, use this to change behavior
            reset_verbose = True
            self.verbose = False
        else:
            reset_verbose = False

        # Determine model bounding box
        left, right, bottom, top = self.get_bbox(UTM=False, buffer=buffer)

        # Find all tidal stations inside that bounding box
        IDs = NOAA.get_stations_from_bbox(
            [bottom, top], [left, right], 'currents')
        if self.simulation_mode == 'hindcast':
            IDs.extend(NOAA.get_stations_from_bbox(
                [bottom, top], [left, right], 'historiccurrents')
            )
        successful_IDs = []

        # Use appropriate model output
        if self.use_outflw1:
            model_data = self.outflw1 # reads point data at check nodes
        else:
            model_data = self.output # reads field data everywhere

        # Loop through IDs and plot each station
        counter = 0
        for ID in IDs:
            # Skip if this gage has been excluded
            if ID in config.exclude_gages:
                continue

            try:
                st = nc.Station(ID) # Connect to station

                #-----------------------------------------------------------
                # Find obs coordinates, determine which model node to use
                #-----------------------------------------------------------
                # Get station x,y coodinates in UTM from station lat,lon
                stx, sty, _, _ = utm.from_latlon(st.lat_lon['lat'], st.lat_lon['lon'],
                                                 force_zone_number=self.UTM_zone, force_zone_letter='N')
                idx = self.nearest_node([stx, sty]) # Find nearest model node
                if self.use_outflw1:
                    try:
                        # idx is actual node index, nidx is array index for that node in outflw1
                        nidx = int(np.argwhere(self.outflw1['node']==idx)[0])
                    except:
                        if reset_verbose:
                            print('Check node unavailable for station %s, add "%s" to check nodes' % (ID, idx+1))
                            print('Trying nearest check node')
                        # Try using the nearest check node
                        idx = self.nearest_check_node([stx, sty])
                        nidx = int(np.argwhere(self.outflw1['node']==idx)[0])
                else:
                    # if not using outflw1, nidx and idx are the same thing
                    nidx = idx
                # Distance from station to nearest model node
                dist = np.sqrt((self.x[idx] - stx)**2 + (self.y[idx] - sty)**2)

                #-----------------------------------------------------------
                # Compare obs/model (if the distance is less than the buffer)
                #-----------------------------------------------------------
                if dist < buffer:
                    #-------------------------------
                    # Grab currents data
                    #-------------------------------
                    cur = NOAA.get_dataset('currents', self, IDs=[ID], save=False, output=True)
                    counter += 1

                    # Save some validation metadata
                    self.stats.add_metadata(ID,
                        {'x':stx,'y':sty,'type':'currents','idx':idx,'dist':dist}
                    )

                    #-------------------------------
                    # Compute performance statistics
                    #-------------------------------
                    dt = (self.time_begin + pd.to_timedelta(
                        model_data['time'], 'hours')).tz_localize(None)
                    # Create dataframes for validating velocity magnitude
                    model_cur = pd.DataFrame({'datetime':dt,
                        ID+'_u_avg':model_data['uvel'][:,nidx],
                        ID+'_v_avg':model_data['vvel'][:,nidx]}).set_index('datetime')
                    # Compute error stats
                    obs_vs_mod = self.stats.prepare_2D_timeseries(
                        ID+'_u_avg', ID+'_v_avg',
                        observed_data_x=cur, observed_data_y=cur,
                        modeled_data_x=model_cur, modeled_data_y=model_cur,
                        upper_x=cur[ID+'_u_max'], upper_y=cur[ID+'_v_max'],
                        lower_x=cur[ID+'_u_min'], lower_y=cur[ID+'_v_min'],
                        var_x=cur[ID+'_u_var'], var_y=cur[ID+'_v_var'],
                        ignore_nan=True
                    )
                    if save_data:
                        outfile = os.path.join(self._validation_dir, 'compare_%s.csv' % ID)
                        obs_vs_mod.to_csv(outfile)

                    self.stats.calc_bias(ID, obs_vs_mod)
                    self.stats.calc_MAE(ID, obs_vs_mod)
                    self.stats.calc_RMSE(ID, obs_vs_mod)
                    self.stats.calc_Rsquared(ID, obs_vs_mod)
                    self.stats.calc_xcov(ID, obs_vs_mod)
                    self.stats.calc_IQR_ratio(ID, obs_vs_mod)
                    self.stats.calc_IDR_ratio(ID, obs_vs_mod)
                    self.stats.calc_pct_in_range(ID, obs_vs_mod)
                    self.stats.calc_angle_bias(ID, obs_vs_mod)

                    #-------------------------------
                    # Generate comparison plot
                    #-------------------------------
                    fig, ax = plt.subplots(2,1, figsize=(15,9), dpi=200, sharex=True)
                    fig.subplots_adjust(hspace=0)

                    # Plot x-direction
                    ax[0].plot(cur.index, cur[ID+'_u_avg'], 'k-',
                               label='Observed Mean') # Observed
                    ax[0].fill_between(cur.index, cur[ID+'_u_min'], cur[ID+'_u_max'],
                                       color='silver', label='Observed Min/Max')
                    ax[0].plot(dt, model_data['uvel'][:,nidx], 'r',
                               label='Modeled', alpha=0.9) # Modeled

                    # Plot y-direction
                    ax[1].plot(cur.index, cur[ID+'_v_avg'], 'k-',
                               label='Observations') # Observed
                    ax[1].fill_between(cur.index, cur[ID+'_v_min'], cur[ID+'_v_max'],
                                       color='silver')
                    ax[1].plot(dt, model_data['vvel'][:,nidx], 'r',
                               label='Modeled', alpha=0.9) # Modeled

                    # Add some details/formatting
                    ax[0].set_title('NOAA Currents Station %s' % (ID))
                    if crop_to_overlap:
                        # Crop figure to region with overlapping data/model
                        ax[0].set_xlim([cur.first_valid_index(),
                                        cur.last_valid_index()])
                    else:
                        # Show full model simulation window
                        ax[0].set_xlim([self.time_begin, self.time_end])

                    # Set some intuitive limits on the y axes
                    ymax = max([cur[ID+'_u_avg'].max(), cur[ID+'_v_avg'].max(),
                                np.max(model_data['vvel'][:,nidx]),
                                np.max(model_data['uvel'][:,nidx])])+0.2
                    ymin = min([cur[ID+'_u_avg'].min(), cur[ID+'_v_avg'].min(),
                                np.min(model_data['vvel'][:,nidx]), 
                                np.min(model_data['uvel'][:,nidx])])-0.2

                    ax[0].set_ylim([ymin, ymax])
                    ax[1].set_ylim([ymin, ymax])

                    ax[0].legend(loc='upper left')
                    ax[0].set_ylabel('Water Velocity, X-Direction [ft/s]')
                    ax[1].set_ylabel('Water Velocity, Y-Direction [ft/s]')

                    # Optionally save to disk or display plot
                    outfile = os.path.join(self._validation_dir, 'cur_NOAA_%s_%s.jpeg' % (
                        ID, self.time_now.strftime('%Y%m%d')))
                    if save:
                        plt.savefig(outfile, bbox_inches='tight')
                    if not display:
                        plt.close(fig)
                    successful_IDs.append(ID)
                else:
                    if reset_verbose:
                        print('No nearby data available, skipping station %s' % ID)
            except Exception as er:
                if reset_verbose:
                    print('Station %s returned the following error: %s' % (ID, er))
                # If above fails for any reason, just skip that station
                continue

        #-------------------------------
        # Save performance statistics
        #-------------------------------
        if save:
            self.stats.save()
        if reset_verbose:
            self.verbose = True
            print('Found %s NOAA currents stations near %s for validation' % (counter, self.system))
        return successful_IDs

    def validate_salinity_WDFT(self, buffer=2000, display=False, save=True, 
                               crop_to_overlap=False, save_data=False):
        """
        Function to compare observed and modeled salinity concentrations
        at WDFT (TWDB) stations.
        """
        import utm
        if self.verbose:
            # Function is way too verbose by default, use this to change behavior
            reset_verbose = True
            self.verbose = False
        else:
            reset_verbose = False

        # Determine model bounding box
        left, right, bottom, top = self.get_bbox(UTM=False, buffer=buffer)
        # Find all salinity stations inside that bounding box
        IDs = WDFT.get_stations_from_bbox([bottom, top], [left, right], datatype='salinity')
        successful_IDs = []

        # Use appropriate model output
        if self.use_outflw1:
            model_data = self.outflw1 # reads point data at check nodes
        else:
            model_data = self.output # reads field data everywhere

        # Loop through IDs and plot each station
        counter = 0
        for ID in IDs:
            # Skip if this gage has been excluded
            if ID in config.exclude_gages:
                continue

            try:
                #-----------------------------------------------------------
                # Find obs coordinates, determine which model node to use
                #-----------------------------------------------------------
                # Get station x,y coodinates in UTM from station lat,lon
                lat, lon = WDFT.get_station_coordinates(ID)
                stx, sty, _, _ = utm.from_latlon(lat, lon,
                    force_zone_number=self.UTM_zone, force_zone_letter='N')
                idx = self.nearest_node([stx, sty]) # Find nearest model node
                if self.use_outflw1:
                    try:
                        # idx is actual node index, nidx is array index for that node in outflw1
                        nidx = int(np.argwhere(self.outflw1['node']==idx)[0])
                    except:
                        if reset_verbose:
                            print('Check node unavailable for station %s, add "%s" to check nodes' % (ID, idx+1))
                            print('Trying nearest check node')
                        # Try using the nearest check node
                        idx = self.nearest_check_node([stx, sty])
                        nidx = int(np.argwhere(self.outflw1['node']==idx)[0])
                else:
                    # if not using outflw1, nidx and idx are the same thing
                    nidx = idx
                # Distance from station to nearest model node
                dist = np.sqrt((self.x[idx] - stx)**2 + (self.y[idx] - sty)**2)

                #-----------------------------------------------------------
                # Compare obs/model (if the distance is less than the buffer)
                #-----------------------------------------------------------
                if dist < buffer:
                    #-------------------------------
                    # Grab salinity data
                    #-------------------------------
                    sal = WDFT.get_dataset('salinity',
                        self, IDs=[ID], save=False, output=True)
                    counter += 1

                    # Save some validation metadata
                    self.stats.add_metadata(ID,
                        {'x':stx,'y':sty,'type':'salinity','idx':idx,'dist':dist}
                    )

                    #-------------------------------
                    # Compute performance statistics
                    #-------------------------------
                    dt = (self.time_begin + pd.to_timedelta(
                        model_data['time'], 'hours')).tz_localize(None)
                    # Create dataframe for modeled sal
                    model_sal = pd.DataFrame({'datetime':dt,
                        ID:model_data['salinity'][:,nidx]}).set_index('datetime')
                    # Compute error stats
                    obs_vs_mod = self.stats.prepare_timeseries(ID, sal, model_sal)
                    if save_data:
                        outfile = os.path.join(self._validation_dir, 'compare_%s.csv' % ID)
                        obs_vs_mod.to_csv(outfile)

                    self.stats.calc_bias(ID, obs_vs_mod)
                    self.stats.calc_MAE(ID, obs_vs_mod)
                    self.stats.calc_RMSE(ID, obs_vs_mod)
                    self.stats.calc_Rsquared(ID, obs_vs_mod)
                    self.stats.calc_xcov(ID, obs_vs_mod)
                    self.stats.calc_IQR_ratio(ID, obs_vs_mod)
                    self.stats.calc_IDR_ratio(ID, obs_vs_mod)

                    #-------------------------------
                    # Generate comparison plot
                    #-------------------------------
                    fig = plt.figure(figsize=(15,5), dpi=200)
                    plt.plot(sal.index, sal[ID], 'k') # Observed
                    plt.plot(dt, model_data['salinity'][:,nidx], 'r', alpha=0.9) # Modeled
                    # Add some details/formatting
                    plt.title('WDFT Station %s' % ID)
                    if crop_to_overlap:
                        # Crop figure to region with overlapping data/model
                        plt.xlim([sal[ID].first_valid_index(),
                                  sal[ID].last_valid_index()])
                    else:
                        # Show full model simulation window
                        plt.xlim([self.time_begin, self.time_end])
                    plt.legend(['Observations','Modeled'], loc='upper left')
                    plt.ylabel('Salinity [PSU]')

                    # Optionally save to disk or display plot
                    outfile = os.path.join(self._validation_dir, 'sal_WDFT_%s_%s.jpeg' % (
                        ID, self.time_now.strftime('%Y%m%d')))
                    if save:
                        plt.savefig(outfile, bbox_inches='tight')
                    if not display:
                        plt.close(fig)
                    successful_IDs.append(ID)
                else:
                    if reset_verbose:
                        print('No nearby data available, skipping station %s' % ID)
            except Exception as e:
                if reset_verbose:
                    print('Station %s returned the following error:' % ID)
                    print(e)
                # If above fails for any reason, just skip that station
                continue

        #-------------------------------
        # Save performance statistics
        #-------------------------------
        if save:
            self.stats.save()
        if reset_verbose:
            self.verbose = True
            print('Found %s WDFT stations near %s for validation' % (counter, self.system))
        return successful_IDs


    def interp_to_grid(self, key=None, dataframe=None,
                       input_locations=None, input_values=None,
                       cellsize=30, n_nearest=5, power=4,
                       offsets=None, buffer=1):
        """
        Simple wrapper function that applies inverse-path-distance-weighted
        interpolation to a txblend model geometry
        """
        import ipdw

        # Check for domain topology information
        if getattr(self,'boundaries',None) is None:
            self.load_mesh()
            self.load_boundaries()

        # Reformat geometry a bit
        boundary = np.array([self.x[self.boundaries[0]],
                             self.y[self.boundaries[0]]]).T[:-1]
        holes = [np.array([self.x[bound], self.y[bound]]).T for bound in self.boundaries[1:]]

        # Create a raster interpolation object
        grid = ipdw.Gridded(cellsize, boundary, holes)

        # If key is provided, look for locations/values in performance raster
        if key is not None:
            # Default to self.stats.df if not provided
            if dataframe is None:
                dataframe = self.stats.df

            # Values, locations, and offsets included
            input_values = dataframe[key].to_numpy()
            idx = dataframe['idx_nearest'].to_numpy().astype(int)
            input_locations = np.array([self.x[idx], self.y[idx]]).T
            try:
                offsets = dataframe['dist_nearest'].to_numpy()
            except:
                pass
        
        # Perform interpolation
        output = grid.interpolate(
            input_locations,
            input_values,
            n_nearest=n_nearest,
            power=power,
            offsets=offsets, 
            buffer=1, 
            allow_outside=True
        )
        
        return output, grid


#---------------------------------------------
# Child classes for each bay
#---------------------------------------------
class CCBaySimulation(Simulation):
    """
    Simulation sublass for Corpus Christi Bay
    """
    def __init__(self, **kwargs):

        super().__init__(bay='CCBay', **CCBay_settings.local_settings | kwargs)

    def __str__(self):
        text = "This is a TxBLEND model for Corpus Christi Bay.\n" + \
               "Simulation will run from %s to %s UTC. Simulation mode is %s." % \
               (self.time_begin, self.time_end, self.simulation_mode)
        return text


class CopSASimulation(Simulation):
    """
    Simulation sublass for Copano-San Antonio Estuaries
    """
    def __init__(self, **kwargs):

        super().__init__(bay='CopSA', **CopSA_settings.local_settings | kwargs)

    def __str__(self):
        text = "This is a TxBLEND model for the Copano-San Antonio Estuary system.\n" + \
               "Simulation will run from %s to %s UTC. Simulation mode is %s." % \
               (self.time_begin, self.time_end, self.simulation_mode)
        return text

class MatagSimulation(Simulation):
    """
    Simulation sublass for Matagorda Bay
    """
    def __init__(self, **kwargs):
        
        super().__init__(bay='Matag', **Matag_settings.local_settings | kwargs)

    def __str__(self):
        text = "This is a TxBLEND model for Matagorda Bay.\n" + \
               "Simulation will run from %s to %s UTC. Simulation mode is %s." % \
               (self.time_begin, self.time_end, self.simulation_mode)
        return text

class GalvSimulation(Simulation):
    """
    Simulation sublass for Galveston Bay
    """
    def __init__(self, **kwargs):
        
        super().__init__(bay='Galv', **Galv_settings.local_settings | kwargs)
    
    def __str__(self):
        text = "This is a TxBLEND model for Galveston Bay.\n" + \
               "Simulation will run from %s to %s UTC. Simulation mode is %s." % \
               (self.time_begin, self.time_end, self.simulation_mode)
        return text

class SabineSimulation(Simulation):
    """
    Simulation sublass for Sabine-Neches Estuary
    """
    def __init__(self, **kwargs):
        
        super().__init__(bay='Sabine', **Sabine_settings.local_settings | kwargs)

    def __str__(self):
        text = "This is a TxBLEND model for the Sabine-Neches Estuary.\n" + \
               "Simulation will run from %s to %s UTC. Simulation mode is %s." % \
               (self.time_begin, self.time_end, self.simulation_mode)
        return text


#---------------------------------------------
# Helper functions
#---------------------------------------------
def to_float(d, epoch):
    """
    Helper function to convert datetimes to float epoch for interpolation functions
    """
    seconds = (d.tz_localize(None) - epoch.tz_localize(None)).total_seconds()
    return np.array([float(t) for t in seconds])
