#!/usr/bin/env python
"""
Python scripts for downloading forcing data for model boundary conditions.
Includes functions for downloading streamflow, tidal, and meteorological
hindcasts and forecasts.
"""
import numpy as np
import pandas as pd
import xarray as xr
import datetime as dt
import os
import glob
import requests
import urllib
import noaa_coops as nc
import dataretrieval.nwis as nwis
from . import config

import warnings # Suppress some uninformative pandas error
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

#---------------------------------------------
# Parent class for all data sources
#---------------------------------------------
class DataSource():
    """
    Semi-abstract base class for downloading external data sources
    """
    def __init__(self, simulation=None):
        """
        Initialize a DataSource object corresponding to some simulation object.
        """
        self.simulation = simulation

    def get_dataset(self, variable, simulation=None, **kwargs):
        """
        Public-facing accessor method for downloading datasets. The necessary
        kwargs vary depending on the source/dataset; for help with inputs,
        see the documentation for the actual download function. These functions
        are defined in the child class and always named self._get_variable(),
        where "variable" is replaced with whatever the variable is. For example,
        for input specs for NOAA water levels, see docs for NOAA._get_waterlevels()

        **Inputs**
            variable (str) : Environmental variable to download. Recognized options
                include waterlevels, tidepredictions, winds, currents, streamflow,
                meteorology, ocean, and salinity
        """
        if simulation is not None:
            self.simulation = simulation

        try:
            if variable == 'waterlevels':
                output = self._get_waterlevels(**kwargs)
                return output
            elif variable == 'tidepredictions':
                output = self._get_tidepredictions(**kwargs)
                return output
            elif variable == 'winds':
                output = self._get_winds(**kwargs)
                return output
            elif variable == 'meteorology':
                output = self._get_met(**kwargs)
                return output
            elif variable == 'ocean':
                output = self._get_ocean(**kwargs)
                return output
            elif variable == 'currents':
                output = self._get_currents(**kwargs)
                return output
            elif variable == 'streamflow':
                output = self._get_streamflow(**kwargs)
                return output
            elif variable == 'salinity':
                output = self._get_salinity(**kwargs)
                return output
            else:
                raise TypeError("Variable type not recognized")
        except:
            raise TypeError("Variable type does not appear to be available from this data source")
        return

    @staticmethod
    def _initialize_datetime_df(begin_date, end_date, freq="1H"):
        """Initialize an empty DataFrame with correct datetime index"""
        # Build dataframe in which to save data
        dti = pd.date_range(start=begin_date, end=end_date, freq=freq)
        # Create dataframe with datetime index
        df = pd.DataFrame({'datetime': dti})
        df.set_index('datetime', inplace=True)
        return df

    @staticmethod
    def _append_existing_df(path, new_df):
        """Helper function to update a pre-existing dataframe with new values.
        Used to avoid overwriting forcing files on the disk when we download new data"""
        # Read downloaded gage data, making sure to parse datetimes
        old_df = pd.read_csv(path, index_col='datetime',
                             parse_dates=True, infer_datetime_format=True)
        try:
            # Add new data to dataframe and save
            old_df = old_df.join(new_df)
            old_df.to_csv(path, index_label='datetime')
        except ValueError:
            # Data already exists in that dataframe, ignore
            pass
        return old_df

#---------------------------------------------
# NOAA Stations
#---------------------------------------------
class _NOAA(DataSource):
    """
    Child data_source class for NOAA datasets
    """
    def __init__(self, simulation=None, **kwargs):
        """
        Initialize a NOAA object
        """
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)
        # Initialize DataSource
        super().__init__(simulation)

    def get_station_coordinates(self, ID):
        """
        Function will return the lat,lon coordinates of a NOAA station ID

        **Inputs**
            ID (str) : ID of station
        **Outputs**
            latitude (float) : Station latitude
            longitude (float) : Station longitude
        """
        # Connect to station to get location
        st = nc.Station(ID)
        return st.lat_lon['lat'], st.lat_lon['lon']

    def _get_waterlevels(self,
                         IDs=None,
                         save=True,
                         output=False,
                         overwrite=False,
                         freq="1H",
                         fill=True,
                         **kwargs):
        """
        For a list of NOAA station IDs, download water levels corresponding
        to date range for a given txblend Simulation object.

        **Inputs**
            IDs (list of str) : List of NOAA tide station IDs from
                which to download data. If None are given, defaults to
                all of the tide stations used for daily simulations.
            save (bool) : Whether to save the downloaded tide data in
                .csv format to the relevant data folder. Default True
            output (bool) : Whether to return the tide data after the
                function call. Default False.
            overwrite (bool) : If save is True, this flag will determines
                whether we overwrite any data already saved on disk.
            freq (str) : Temporal frequency at which to return tide data,
                in str format recognizable to Pandas.date_range(). Defaults
                to hourly.
            fill (bool) : Whether to fill NaNs in the returned data. Should
                be True for boundary condition data, False for validation.
        **Outputs**
            waterlevels (pandas.Dataframe) : Tidal water surface elevation
                observations. Only returned if output flag is True.
        """
        # If ID list not provided, grab default list from datadir
        if IDs is None:
            NOAA_stations = pd.read_csv(os.path.join(config._datadir,'Stations_NOAA.csv'))
            IDs = [str(ID) for ID in NOAA_stations['ID'].tolist()]

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_begin - pd.Timedelta('1 day')
        if self.simulation.simulation_mode == 'forecast':
            end_date = self.simulation.time_now
        else:
            end_date = self.simulation.time_end + pd.Timedelta('1 day')

        # Create dataframe with datetime index
        waterlevels = self._initialize_datetime_df(begin_date, end_date, freq).tz_localize(None)

        # Loop through NOAA station IDs
        for n, ID in enumerate(IDs):
            station = nc.Station(ID) # Connect to station

            # Check to see if this station's data overlaps with simulation window
            # data_avail = _compare_NOAA_data_inventory(station,begin_date,end_date)
            # if not data_avail:
                # No data overlap, skip to next station
                # continue

            # Check multiple products until we get all the data we want:
            for product in ['water_level','hourly_height']:
                # Request water levels
                station_waterlevels = station.get_data(
                    begin_date=begin_date.strftime('%Y%m%d %H:%M'),
                    end_date=end_date.strftime('%Y%m%d %H:%M'),
                    product=product,
                    datum=config.datum,
                    units=config.units,
                    time_zone="gmt")

                # Get rid of columns that aren't "value" (v), rename column to station ID
                station_waterlevels = station_waterlevels[['v']].rename(
                    columns={'v': ID})

                # Create temporary dataframe at high temp. res, used to fill NaNs
                if fill:
                    fillgaps = self._initialize_datetime_df(
                        begin_date, end_date, '6 min').tz_localize(None)
                    # Resample to consistent 6-min intervals to interpolate
                    station_waterlevels = fillgaps.join(station_waterlevels)
                    # Fill up to 6 hours of NaNs using interpolation:
                    station_waterlevels.interpolate(
                        'time', limit=60, limit_area='inside', inplace=True)
                # Save into combined dataframe at actual desired temporal resolution
                station_waterlevels.dropna(subset=ID, inplace=True)
                try:
                    waterlevels = waterlevels.join(station_waterlevels)
                except ValueError:
                    # If column already exists, just try to fill NaNs
                    waterlevels[ID].fillna(station_waterlevels[ID], inplace=True)
                
                # Check whether we have gotten sufficient data
                nan_fraction = float(waterlevels.isna().sum()[ID]) / len(waterlevels)
                if nan_fraction < 0.05:
                    # No need to check other product
                    break

        if self.simulation.verbose:
            print("Water levels successfully downloaded from NOAA! Here's an output snippet:")
            print(waterlevels.head())
        if save:
            # Save to data folder
            basename = 'wse_NOAA_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                               end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,basename)
            if overwrite is True or not os.path.exists(filename):
                waterlevels.to_csv(filename, index_label='datetime')
            else:
                waterlevels = self._append_existing_df(filename, waterlevels)
        if output:
            return waterlevels
        else:
            return

    def _get_tidepredictions(self,
                             IDs=None,
                             save=True,
                             output=False,
                             overwrite=False,
                             **kwargs):
        """
        For a list of NOAA station IDs, download tide predictions corresponding
        to date range for a given txblend Simulation object.

        **Inputs**
            IDs (list of str) : List of NOAA tide station IDs from
                which to download data. If None are given, defaults to
                all of the tide stations used for daily simulations.
            save (bool) : Whether to save the downloaded tide data in
                .csv format to the relevant data folder. Default True
            output (bool) : Whether to return the tide data after the
                function call. Default False.
            overwrite (bool) : If save is True, this flag will determines
                whether we overwrite any data already saved on disk.
        **Outputs**
            tidepred (pandas.Dataframe) : Tidal water surface elevation
                prediction. Only returned if output flag is True.
        """
        # If ID list not provided, grab default list from datadir
        if IDs is None:
            NOAA_stations = pd.read_csv(os.path.join(config._datadir,'Stations_NOAA.csv'))
            IDs = [str(ID) for ID in NOAA_stations['ID'].tolist()]

        # Date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_begin - pd.Timedelta('1 day')
        end_date = self.simulation.time_end + pd.Timedelta('1 day')

        # Create dataframe with datetime index
        tidepred = self._initialize_datetime_df(begin_date, end_date).tz_localize(None)

        # Loop through NOAA station IDs
        for n, ID in enumerate(IDs):
            station = nc.Station(ID) # Connect to station
            # Request tide predictions
            station_tidepred = station.get_data(
                begin_date=begin_date.strftime('%Y%m%d %H:%M'),
                end_date=end_date.strftime('%Y%m%d %H:%M'),
                product="predictions",
                datum=config.datum,
                interval='h',
                units=config.units,
                time_zone="gmt")

            # Often returns duplicate dates for some reason, filter those out:
            station_tidepred = station_tidepred[~station_tidepred.index.duplicated(keep='first')]

            # Get rid of columns that aren't "value" (v), rename column to station ID
            station_tidepred = station_tidepred[['v']].rename(
                columns={'v': ID})
            # Save into combined dataframe
            tidepred = tidepred.join(station_tidepred)

        if self.simulation.verbose:
            print("Tide predictions successfully downloaded from NOAA! Here's an output snippet:")
            print(tidepred.head())
        if save:
            # Save to data folder
            basename = 'pred_NOAA_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                                end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,basename)
            if overwrite is True or not os.path.exists(filename):
                tidepred.to_csv(filename, index_label='datetime')
            else:
                tidepred = self._append_existing_df(filename, tidepred)
        if output:
            return tidepred
        else:
            return

    def _get_winds(self,
                   IDs=None,
                   save=True,
                   output=False,
                   overwrite=False,
                   **kwargs):
        """
        For a list of NOAA station IDs, download wind observations corresponding
        to date range for a given txblend Simulation object.

        **Inputs**
            IDs (list of str) : List of NOAA wind station IDs from
                which to download data. If None are given, defaults to
                all of the wind stations used for daily simulations.
            save (bool) : Whether to save the downloaded wind data in
                .csv format to the relevant data folder. Default True
            output (bool) : Whether to return the wind data after the
                function call. Default False.
            overwrite (bool) : If save is True, this flag will determines
                whether we overwrite any data already saved on disk.
        **Outputs**
            winds (pandas.Dataframe) : Wind velocity data in the (x,y)
                directions. Only returned if output flag is True.
        """
        # If ID list not provided, grab default list from datadir
        if IDs is None:
            NOAA_stations = pd.read_csv(os.path.join(config._datadir,'Stations_NOAA.csv'))
            IDs = [str(ID) for ID in NOAA_stations['ID'].tolist()]

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_begin - pd.Timedelta('1 day')
        if self.simulation.simulation_mode == 'forecast':
            end_date = self.simulation.time_now
        else:
            end_date = self.simulation.time_end + pd.Timedelta('1 day')

        # Create dataframe with datetime index
        winds = self._initialize_datetime_df(begin_date, end_date).tz_localize(None)

        # Loop through NOAA station IDs
        for n, ID in enumerate(IDs):
            station = nc.Station(ID) # Connect to station
            # Request wind observations
            station_winds = station.get_data(
                begin_date=begin_date.strftime('%Y%m%d %H:%M'),
                end_date=end_date.strftime('%Y%m%d %H:%M'),
                product="wind",
                interval='h',
                units=config.units,
                time_zone="gmt")

            # Get rid of columns that aren't speed/dir, add station ID to column names
            station_winds = station_winds[['s','d']].rename(
                columns={'s': ID+'_speed','d': ID+'_direction'})
            # Convert from knots to mph
            station_winds[ID+'_speed'] *= 1.15078
            # Save into combined dataframe
            winds = winds.join(station_winds)

        if self.simulation.verbose:
            print("Winds successfully downloaded from NOAA! Here's an output snippet:")
            print(winds.head())
        if save:
            # Save to data folder
            basename = 'wind_NOAA_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                                end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,basename)
            if overwrite is True or not os.path.exists(filename):
                winds.to_csv(filename, index_label='datetime')
            else:
                winds = self._append_existing_df(filename, winds)
        if output:
            return winds
        else:
            return

    def _get_currents(self,
                      IDs,
                      save=False,
                      output=True,
                      overwrite=False,
                      bin_interval=1,
                      **kwargs):
        """
        For a list of NOAA station IDs, download observed currents corresponding
        to date range for a given txblend Simulation object.

        **Inputs**
            IDs (list of str) : List of NOAA currents station IDs from
                which to download data. NOTE: Function currently only accepts
                ONE station at a time. This variable should still be input as
                a list for backwards-compatibility.
            save (bool) : Whether to save the downloaded currents data in
                .csv format to the relevant data folder. Default False
            output (bool) : Whether to return the currents data after the
                function call. Default True.
            overwrite (bool) : If save is True, this flag will determines
                whether we overwrite any data already saved on disk.
            bin_interval (int) : Determines the spacing between bins
                that we bother to download at this station. Usually 7-50
                bins exist at each station, and using an interval > 1 will
                save time for long simulations. Defaults to 1 (all bins).
        **Outputs**
            currents (pandas.Dataframe) : Currents data, returned as summary
                statistics across all bins at each time-step. Returns velocity
                average, variance, minimum, and maximum in the (x,y) directions.
                Only returned if output flag is True.
        """
        if len(IDs) > 1:
            raise ValueError('This function cannot yet handle more than one ID at a time. '+\
                             'For now, please iteratively call for each ID in your list.')
        ID = IDs[0]

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_begin - pd.Timedelta('1 day')
        if self.simulation.simulation_mode == 'forecast':
            end_date = self.simulation.time_now
        else:
            end_date = self.simulation.time_end + pd.Timedelta('1 day')

        # Create dataframe with datetime index
        currents_u = self._initialize_datetime_df(
            begin_date, end_date, '1 min').tz_localize(None)
        currents_v = self._initialize_datetime_df(
            begin_date, end_date, '1 min').tz_localize(None)

        # Loop through NOAA station IDs
        station = nc.Station(ID) # Connect to station
        count = station.bins['bins'][-1]['num'] # Total number of bins
        for bin_num in range(1,count+1,bin_interval):
            try:
                # Request currents
                station_currents = station.get_data(
                    begin_date=begin_date.strftime('%Y%m%d %H:%M'),
                    end_date=end_date.strftime('%Y%m%d %H:%M'),
                    product="currents",
                    bin_num=bin_num,
                    units=config.units,
                    time_zone="gmt")

                # Compute u/v from speed/dir, drop other columns
                bin_num = str(bin_num)
                station_currents[bin_num+'_u'] = np.sin(np.radians(
                    station_currents['d'].to_numpy())
                    )*station_currents['s'].to_numpy()
                station_currents[bin_num+'_v'] = np.cos(np.radians(
                    station_currents['d'].to_numpy())
                    )*station_currents['s'].to_numpy()

                # Save into combined dataframe
                currents_u = currents_u.join(station_currents[[bin_num+'_u']])
                currents_v = currents_v.join(station_currents[[bin_num+'_v']])

            except Exception as er:
                if self.simulation.verbose:
                    print('Bin %s returned the following error: %s' % (bin_num, er))
                # No data found for that bin, skip
                continue

        # Drop time slices with just NaNs
        currents_u.dropna(how='all', inplace=True)
        currents_v.dropna(how='all', inplace=True)

        # For each time-step, find mean, min, max, save to currents
        var_u = currents_u.var(axis=1)
        currents_u[ID+'_u_avg'] = currents_u.mean(axis=1)
        currents_u[ID+'_u_max'] = currents_u.max(axis=1)
        currents_u[ID+'_u_min'] = currents_u.min(axis=1)
        currents_u[ID+'_u_var'] = var_u
        currents = currents_u[
            [ID+'_u_avg',ID+'_u_var',ID+'_u_min',ID+'_u_max']
        ]
        var_v = currents_v.var(axis=1)
        currents_v[ID+'_v_avg'] = currents_v.mean(axis=1)
        currents_v[ID+'_v_max'] = currents_v.max(axis=1)
        currents_v[ID+'_v_min'] = currents_v.min(axis=1)
        currents_v[ID+'_v_var'] = var_v
        currents = currents.join(currents_v[
            [ID+'_v_avg',ID+'_v_var',ID+'_v_min',ID+'_v_max']
        ])

        if self.simulation.verbose:
            print("Currents successfully downloaded from NOAA! Here's an output snippet:")
            print(currents.head())
        if save:
            # Save to data folder
            basename = 'cur_NOAA_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                               end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,basename)
            if overwrite is True or not os.path.exists(filename):
                currents.to_csv(filename, index_label='datetime')
            else:
                print('Warning: Time indices of currents DataFrame might not match saved file, I recommend setting overwrite=True')
                currents = self._append_existing_df(filename, currents)
        if output:
            return currents
        else:
            return

    def get_stations_from_bbox(self, lat_coords, lon_coords, datatype='historicwl'):
        """
        Local implementation of noaa_coops.Station.get_stations_from_bbox() which
        allows for grabbing station IDs that have historical data, or other kinds
        of data (e.g. currents). Otherwise function is identical.

        Inputs:
            lat_coords (list[float]) : The lower and upper latitudes of the box.
            lon_coords (list[float]) : The lower and upper longitudes of the box.
            datatype (str) : Type of data for which we want stations, options
                include 'historicwl' (past+present water levels), 'met', 
                'currents', 'historiccurrents'. See here for full list:
                https://api.tidesandcurrents.noaa.gov/mdapi/prod/
        Outputs:
            list[str] : A list of station IDs.
        """
        station_list = []
        data_url = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type=%s&units=english" % datatype
        response = requests.get(data_url)
        json_dict = response.json()

        if len(lat_coords) != 2 or len(lon_coords) != 2:
            raise ValueError("lat_coords and lon_coords must be of length 2.")

        # Ensure lat_coords and lon_coords are in the correct order
        lat_coords = sorted(lat_coords)
        lon_coords = sorted(lon_coords)

        # Find stations in bounding box
        for station_dict in json_dict["stations"]:
            if lon_coords[0] < station_dict["lng"] < lon_coords[1]:
                if lat_coords[0] < station_dict["lat"] < lat_coords[1]:
                    station_list.append(station_dict["id"])

        return station_list

    def _compare_data_inventory(self, station, sim_time_begin, sim_time_end):
        """
        Check tidal station's data inventory to see if water level data overlaps
        with simulation window. Used to save time in get_NOAA_waterlevels by
        skipping stations with no data.
        If the data_inventory attribute isn't available, defaults to True
        """
        for product in ['Verified 6-Minute Water Level',
                        'Verified Hourly Height Water Level']:
            try:
                date_range = station.data_inventory[product]
                start_date = pd.to_datetime(date_range['start_date'],
                                            infer_datetime_format = True).tz_localize('UTC')
                end_date = pd.to_datetime(date_range['end_date'],
                                          infer_datetime_format = True).tz_localize('UTC')

                if sim_time_begin < end_date and sim_time_end > start_date:
                    # Times overlap, return true
                    return True
                else:
                    # Times didn't overlap, check next product
                    continue
            except AttributeError:
                # This error indicates no data_inventory available, default True
                return True
        else:
            # If loop exited, no products overlapped with inventory window
            return False

#---------------------------------------------
# USGS Gages
#---------------------------------------------
class _USGS(DataSource):
    """
    Child data_source class for U.S. Geological Survey datasets
    """
    def __init__(self, simulation=None, **kwargs):
        """
        Initialize a USGS object
        """
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)
        # Initialize DataSource
        super().__init__(simulation)
        
        # Every parameter code that might provide water surface elevation in feet:
        self.wse_codes = ['00065','62600','62614','62615','62619','62620','62623','63158',
                          '63160','72251','72276','72292','72293','72346','72361','72363',
                          '72365','72367','72369','72371','72373','72383','72385','72387']

    def get_station_coordinates(self, ID):
        """
        Function will return the lat,lon coordinates of a USGS gage ID

        **Inputs**
            ID (str) : ID of station
        **Outputs**
            latitude (float) : Station latitude
            longitude (float) : Station longitude
        """
        # Connect to station to get location
        st, md = nwis.get_info(sites=[ID])
        return st['dec_lat_va'][0], st['dec_long_va'][0]

    def _get_streamflow(self,
                        IDs=None,
                        save=True,
                        output=False,
                        overwrite=False,
                        **kwargs):
        """
        For a list of USGS gage IDs, download daily discharge corresponding
        to date range for a given txblend Simulation object.

        **Inputs**
            IDs (list of str) : List of USGS gage IDs from
                which to download data. If None are given, defaults to
                all of the inflow gages used for daily simulations.
            save (bool) : Whether to save the downloaded inflow data in
                .csv format to the relevant data folder. Default True
            output (bool) : Whether to return the inflow data after the
                function call. Default False.
            overwrite (bool) : If save is True, this flag will determines
                whether we overwrite any data already saved on disk.
        **Outputs**
            flows (pandas.Dataframe) : Daily discharge observations.
                Only returned if output flag is True.
        """
        # If ID list not provided, grab default list from datadir
        if IDs is None:
            USGS_gages = pd.read_csv(os.path.join(config._datadir,'Gages_USGS.csv'))
            IDs = [str(ID).zfill(8) for ID in USGS_gages['ID'].tolist()]

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_begin - pd.Timedelta('1 day')
        if self.simulation.simulation_mode == 'forecast':
            end_date = self.simulation.time_now
            end = None # No need to specify
            # Create dataframe with datetime index
            flows = self._initialize_datetime_df(begin_date, end_date, freq='1D').tz_localize(None)
        else:
            end_date = self.simulation.time_end + pd.Timedelta('1 day')
            end = end_date.strftime('%Y-%m-%d')
            # Create dataframe with datetime index
            flows = self._initialize_datetime_df(begin_date, end_date, freq='1D').tz_localize(None)

        # Loop through USGS gage IDs
        for n, ID in enumerate(IDs):
            filt_unavailable = False # Initialize flag
            # If we want "tidally filtered Q", check for parameter 72137
            if config.prefer_filtered_Q:
                # Request streamflow
                gage_flow = nwis.get_record(sites=ID, service='dv', 
                                            start=begin_date.strftime('%Y-%m-%d'),
                                            end=end, parameterCd='72137')
                # If we got data back, great! Tidally filtered is available
                if not gage_flow.empty:
                    mean_key = '72137_Mean'
                    suffix = 'F' # F indicates end product is 'filtered'
                else:
                    # If we didn't, tidally filtered data must not exist here
                    filt_unavailable = True
                    mean_key = '00060_Mean'
                    suffix = 'R' # R indicates end product is 'raw'
            # If tidally filtered unavailable or we don't want it, request raw data
            if filt_unavailable or not config.prefer_filtered_Q:
                # Request streamflow
                gage_flow = nwis.get_record(sites=ID, service='dv', 
                                            start=begin_date.strftime('%Y-%m-%d'),
                                            end=end, parameterCd='00060')
            # If gage data is still empty, gage is unavailable, skip it
            if gage_flow.empty:
                continue
            # Get rid of columns that aren't mean discharge, rename column to gage ID
            try:
                gage_flow = gage_flow[[mean_key]].rename(
                    columns={mean_key: ID+suffix})
            except KeyError:
                # If 72137_Mean or 00060_Mean unavailable, skip it
                continue
            # Filter out obvious instrument errors
            gage_flow[gage_flow < -1000] = np.nan
            gage_flow[gage_flow > 100000] = np.nan
            # Save into combined dataframe
            flows = flows.join(gage_flow.tz_localize(None))

        if self.simulation.verbose:
            print("Discharge successfully downloaded from USGS! Here's an output snippet:")
            print(flows.head())
        if save:
            # Save to data folder
            basename = 'flow_USGS_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                                end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,basename)
            if overwrite is True or not os.path.exists(filename):
                flows.to_csv(filename, index_label='datetime')
            else:
                flows = self._append_existing_df(filename, flows)
        if output:
            return flows
        else:
            return

    def _get_waterlevels(self,
                         IDs,
                         save=False,
                         output=True,
                         overwrite=False,
                         **kwargs):
        """
        For a given USGS gage ID, download water levels corresponding
        to date range for a given txblend Simulation object.
        TO-DO: For now, only works on one gage at a time. Regardless, IDs should be a list
        for future-compatibility.

        **Inputs**
            IDs (list of str) : List of USGS gage IDs from
                which to download data. NOTE: Function currently only accepts
                ONE gage at a time. This variable should still be input as
                a list for backwards-compatibility.
            save (bool) : Whether to save the downloaded water level data in
                .csv format to the relevant data folder. Default False.
            output (bool) : Whether to return the water level data after the
                function call. Default True.
            overwrite (bool) : If save is True, this flag will determines
                whether we overwrite any data already saved on disk.
        **Outputs**
            waterlevels (pandas.Dataframe) : Water surface elevation
                observations. Only returned if output flag is True.
        """
        if len(IDs) > 1:
            raise ValueError('This function cannot yet handle more than one ID at a time. '+\
                             'For now, please iteratively call for each ID in your list.')
        
        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_begin - pd.Timedelta('1 day')
        if self.simulation.simulation_mode == 'forecast':
            end_date = self.simulation.time_now
            end = None # No need to specify
            # Create dataframe with datetime index
            # flows = self._initialize_datetime_df(begin_date, end_date, freq='15 min').tz_localize(None)
        else:
            end_date = self.simulation.time_end + pd.Timedelta('1 day')
            end = end_date.strftime('%Y-%m-%d')
            # Create dataframe with datetime index
            # flows = self._initialize_datetime_df(begin_date, end_date, freq='15 min').tz_localize(None)

        # Loop through USGS gage IDs
        # for n, ID in enumerate(IDs):
        ID = IDs[0]
        # Grab water level data
        waterlevels = nwis.get_record(sites=ID, service='iv', 
                                      parameterCd=self.wse_codes,
                                      start=begin_date.strftime('%Y-%m-%d'),
                                      end=end)
        waterlevels = waterlevels.tz_localize(None)
        # Figure out which parameter type is actually available
        keycodes = [k for k in waterlevels.keys() if k.split('_')[0] in self.wse_codes and 'cd' not in k]
        
        # Get rid of columns that aren't water level
        waterlevels = waterlevels[keycodes]
        
        # Add ID to column names
        waterlevels.columns = [ID+'_'+code for code in waterlevels.columns]
        
        if self.simulation.verbose:
            print("Water level successfully downloaded from USGS! Here's an output snippet:")
            print(waterlevels.head())
        if save:
            # Save to data folder
            basename = 'wse_USGS_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                               end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,basename)
            if overwrite is True or not os.path.exists(filename):
                waterlevels.to_csv(filename, index_label='datetime')
            else:
                waterlevels = self._append_existing_df(filename, waterlevels)
        if output:
            return waterlevels
        else:
            return

#---------------------------------------------
# North American Mesoscale (NAM) Wind Forecasts
#---------------------------------------------
class _NAM(DataSource):
    """
    Child data_source class for North-American-Mesoscale model datasets
    """
    def __init__(self, simulation=None, **kwargs):
        """
        Initialize a NAM object
        """
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)
        # Initialize DataSource
        super().__init__(simulation)

    def _get_winds(self,
                   locations=None,
                   server='primary',
                   save=True,
                   output=False,
                   overwrite=False,
                   **kwargs):
        """
        For a list of location IDs, download NAM wind forecasts for a given
        txblend Simulation object.
        
        **Inputs**
            locations (list of str) : List of location IDs from
                which to download data. If None are given, defaults to
                all of the wind locations used for daily simulations.
            server (str) : Title for server from which to download data.
                Default is the 'primary' server in txblend.config
            save (bool) : Whether to save the downloaded wind data in
                .csv format to the relevant data folder. Default True
            output (bool) : Whether to return the wind data after the
                function call. Default False.
            overwrite (bool) : If save is True, this flag will determines
                whether we overwrite any data already saved on disk.
        **Outputs**
            winds (pandas.Dataframe) : Wind velocity data in the (x,y)
                directions. Only returned if output flag is True.
        """
        if locations is None:
            locations = pd.read_csv(os.path.join(config._datadir,'Locations_NAM.csv'))

        # Grab server base URL from config file
        server = config.nam_servers[server]

        # Loop through locations
        for n in range(len(locations['ID'])):
            # Call helper function to build URL
            myURL = self._url_constructor(server, 
                locations['Latitude'][n], locations['Longitude'][n])

            point_wind = pd.read_csv(myURL)

            # Get rid of columns that aren't speed/dir, add station ID to column names
            point_wind['datetime'] = pd.to_datetime(point_wind['time'])
            point_wind.set_index('datetime', inplace=True)
            point_wind.rename(inplace=True, columns={
                'Wind_direction_from_which_blowing_height_above_ground[unit="degree_true"]': locations['ID'][n]+'_direction',
                'Wind_speed_height_above_ground[unit="m/s"]': locations['ID'][n]+'_speed'})
            # Above returns column names like "twdb052_speed", "twdb052_direction"
            point_wind = point_wind[[locations['ID'][n]+'_speed', locations['ID'][n]+'_direction']]
            # Convert from m/s to mph
            point_wind[locations['ID'][n]+'_speed'] *= 2.23694
            
            # Save into combined dataframe
            if n==0:
                winds = point_wind.tz_localize(None).copy()
            else:
                winds = winds.join(point_wind.tz_localize(None))
        
        if self.simulation.verbose:
            print("Winds successfully downloaded from NAM! Here's an output snippet:")
            print(winds.head())
        if save:
            # Save to data folder
            basename = 'wind_NAM_%s_%s.csv' % (winds.index[0].strftime('%Y%m%d'),
                                               winds.index[-1].strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,basename)
            if overwrite is True or not os.path.exists(filename):
                winds.to_csv(filename, index_label='datetime')
            else:
                winds = self._append_existing_df(filename, winds)
        if output:
            return winds
        else:
            return

    def _url_constructor(self, server, lat, lon):
        """Construct THREDDS server URL for NAM wind data"""
        # Requests wind direction, speed for available time range at given location
        myURL = "%svar=Wind_direction_from_which_blowing_height_above_ground&" % server +\
                "var=Wind_speed_height_above_ground&" +\
                "latitude=%s&longitude=%s&time=all&&&accept=csv" % (lat, lon)

                # Add these lines in the middle of the url to download velocities
                # "var=u-component_of_wind_height_above_ground&" +\
                # "var=v-component_of_wind_height_above_ground&" +\
        return myURL

#---------------------------------------------
# Global Forecast System (GFS) Wind Forecasts
#---------------------------------------------
class _GFS(DataSource):
    """
    Child data_source class for GFS model datasets
    """
    def __init__(self, simulation=None, **kwargs):
        """
        Initialize a GFS object
        """
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)
            
            self.servers = [
                r'https://thredds.ucar.edu/thredds/ncss/grid/grib/NCEP/GFS/Global_0p25deg/Best?',
                r'https://tds.scigw.unidata.ucar.edu/thredds/ncss/grid/grib/NCEP/GFS/Global_0p25deg/Best?'
            ]
            
            self.var_names = {
                'uwind' : 'u-component_of_wind_height_above_ground',
                'vwind' : 'v-component_of_wind_height_above_ground',
                'stmp' : 'Temperature_surface',
                'prmsl' : 'MSLP_Eta_model_reduction_msl',
                'spfh' : 'Specific_humidity_height_above_ground',
                'prate' : 'Precipitation_rate_surface',#'Precipitation_rate_surface_Mixed_intervals_Average',
                'dlwrf' : 'Downward_Short-Wave_Radiation_Flux_surface_Mixed_intervals_Average',
                'dswrf' : 'Downward_Long-Wave_Radp_Flux_surface_Mixed_intervals_Average'
            }

        # Initialize DataSource
        super().__init__(simulation)

    def _get_met(self,
                 save=True,
                 output=False,
                 **kwargs):
        """
        Download GFS meteorological forecast corresponding to the dates
        of a simulation.

        **Inputs**
            save (bool) : Whether to save the downloaded meteorology data in
                to the relevant data folder. Default True
            output (bool) : Whether to return the meteorology data after the
                function call. Default False.
        **Outputs**
            sflux_air_1.*.nc (NetCDF) : Saves a SCHISM-formatted NetCDF file
                containing wind velocity, pressure, specific humidity, and
                temperature.
            sflux_prc_1.*.nc (NetCDF) : Saves a SCHISM-formatted NetCDF file
                containing precipitation.
            sflux_rad_1.*.nc (NetCDF) : Saves a SCHISM-formatted NetCDF file
                containing downward shortwave and longwave radiation.
        """
        basename_raw = 'met_GFS_%s.nc' % self.simulation.time_now.strftime('%Y%m%d')
        filename_raw = os.path.join(self.simulation._datadir,basename_raw)
        
        for idx in range(len(self.servers)):
            try:
                # Download file from THREDDS
                url = self._url_constructor(idx)
                urllib.request.urlretrieve(url, filename_raw)
                break
            except:
                if self.simulation.verbose:
                    print('Request to GFS server failed, trying next option')
                continue
        else:
            raise Exception('All servers for GFS download failed')
        
        # Open file and reformat variables
        met = xr.open_dataset(filename_raw)
        met = met.rename({v: k for k, v in self.var_names.items()})
        lat = np.tile(met['latitude'], (len(met['longitude']), 1)).transpose(1,0)
        lon = np.tile(met['longitude'] - 360, (len(met['latitude']), 1))
        time_name = met['uwind'].dims[0]
        base_date = np.array([
            int(met[time_name][0].dt.year),
            int(met[time_name][0].dt.month),
            int(met[time_name][0].dt.day),
            int(met[time_name][0].dt.hour)
        ], dtype=np.int64)
        
        # Reformat files to SCHISM expectations
        met_air = self._reformat_air(met, lat, lon, base_date)
        met_prc = self._reformat_prc(met, lat, lon, base_date)
        met_rad = self._reformat_rad(met, lat, lon, base_date)
        
        if self.simulation.verbose:
            print("Winds successfully downloaded from GFS!")
        if save:
            # Save to data folder
            basename = 'sflux_{type}_1.01.nc'
            filename = os.path.join(self.simulation._datadir,basename)
            
            met_air.to_netcdf(filename.format(type='air'), unlimited_dims='time')
            met_prc.to_netcdf(filename.format(type='prc'), unlimited_dims='time')
            met_rad.to_netcdf(filename.format(type='rad'), unlimited_dims='time')

        if output:
            return met_air, met_prc, met_rad
        else:
            return

    def _url_constructor(self, server_idx=0):
        """Construct THREDDS server URL for NAM wind data"""
        # Requests wind direction, speed for available time range at given location
        url = self.servers[server_idx] + 'var=' + '&var='.join(self.var_names.values()) + \
            '&north=31&west=-98&east=-86&south=25&horizStride=1&time=all&&&accept=netcdf3&addLatLon=true'
        return fr"{url}"

    def _reformat_air(self, met, lat, lon, base_date):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "air" file, containing wind velocity, pressure, and temperature.
        """
        time_name = met['uwind'].dims[0]

        met_air = xr.Dataset(
            coords={
                'time' : ((met[time_name] - met[time_name][0]) / pd.Timedelta("1 day")).values
            },
            data_vars = {
                'lon' : (['ny_grid','nx_grid'], lon),
                'lat' : (['ny_grid','nx_grid'], lat),
                'uwind' : (['time','ny_grid','nx_grid'], met['uwind'][:,0,:,:].values),
                'vwind' : (['time','ny_grid','nx_grid'], met['vwind'][:,0,:,:].values),
                'prmsl' : (['time','ny_grid','nx_grid'], met['prmsl'].values),
                'stmp' : (['time','ny_grid','nx_grid'], met['stmp'].values),
                'spfh' : (['time','ny_grid','nx_grid'], met['spfh'][:,0,:,:].values)
            }
        )

        met_air['time'].attrs = {
            'standard_name': 'time',
            'long_name': 'time',
            'units': 'days since {t}'.format(t=pd.to_datetime(str(met[time_name][0].values)).strftime('%Y-%m-%dT%H:%M:%SZ')),
            'base_date': base_date,
            'coverage_content_type': 'coordinate',
            'calendar': 'standard',
            'axis': 'T'
        }
        met_air['lat'].attrs = {
            'standard_name': 'latitude',
            'long_name': 'nodal latitude in degrees north',
            'units': 'degrees_north',
            'coverage_content_type': 'coordinate',
            'axis': 'Y'
        }
        met_air['lon'].attrs = {
            'standard_name': 'longitude',
            'long_name': 'nodal longitude in degrees east',
            'units': 'degrees_east',
            'coverage_content_type': 'coordinate',
            'axis': 'X'
        }
        met_air['uwind'].attrs = {
            'standard_name': 'eastward_wind',
            'long_name': 'Surface Eastward Air Velocity (10m)',
            'units': 'm/s',
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data',
            'reference_height': '10m'
        }
        met_air['vwind'].attrs = {
            'standard_name': 'northward_wind',
            'long_name': 'Surface Northward Air Velocity (10m)',
            'units': 'm/s',
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data',
            'reference_height': '10m'
        }
        met_air['prmsl'].attrs = {
            'standard_name': 'air_pressure_at_sea_level',
            'long_name': 'Pressure reduced to MSL',
            'units': 'Pa',
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data'
        }
        met_air['stmp'].attrs = {
            'standard_name': 'air_temperature',
            'long_name': 'Surface Air Temperature',
            'units': 'K',
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data'
        }
        met_air['spfh'].attrs = {
            'standard_name': 'specific_humidity',
            'long_name': 'Surface Specific Humidity (2m)',
            'units': '1',
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data',
            'reference_height': '2m'
        }
        met_air.attrs = met.attrs
        met_air.attrs.update({
            'title': 'GFS Meteorology Input File for TWDB SCHISM',
            'intitution': 'U.S. National Weather Service',
            'source': 'GFS Forecast',
            'creator_name': 'Kyle Wright',
            'creator_email': 'Kyle.Wright at twdb.texas.gov',
            'Conventions': 'CF-1.10, ACDD-1.3',
            'summary': 'Reformatted GFS wind file for SCHISM simulation',
            'keywords': 'meteorology, winds, model, forecast',
            'license': 'Freely Distributed'
        })
        return met_air

    def _reformat_prc(self, met, lat, lon, base_date):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "prc" file, containing precipitation flux.
        """
        time_name = met['prate'].dims[0]
        
        met_prc = xr.Dataset(
            coords={
                'time' : ((met[time_name] - met[time_name][0]) / pd.Timedelta("1 day")).values
            },
            data_vars = {
                'lon' : (['ny_grid','nx_grid'], lon),
                'lat' : (['ny_grid','nx_grid'], lat),
                'prate' : (['time','ny_grid','nx_grid'], met['prate'].values)
            }
        )

        met_prc['time'].attrs = {
            'standard_name': 'time',
            'long_name': 'time',
            'units': 'days since {t}'.format(t=pd.to_datetime(str(met[time_name][0].values)).strftime('%Y-%m-%dT%H:%M:%SZ')),
            'base_date': base_date,
            'coverage_content_type': 'coordinate',
            'calendar': 'standard',
            'axis': 'T'
        }
        met_prc['lat'].attrs = {
            'standard_name': 'latitude',
            'long_name': 'nodal latitude in degrees north',
            'units': 'degrees_north',
            'coverage_content_type': 'coordinate',
            'axis': 'Y'
        }
        met_prc['lon'].attrs = {
            'standard_name': 'longitude',
            'long_name': 'nodal longitude in degrees east',
            'units': 'degrees_east',
            'coverage_content_type': 'coordinate',
            'axis': 'X'
        }
        met_prc['prate'].attrs = {
            'standard_name': 'precipitation_flux',
            'long_name': 'Surface Precipitation Rate',
            'units': 'kg/m^2/s',
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data'
        }
        met_prc.attrs = met.attrs
        met_prc.attrs.update({
            'title': 'GFS Meteorology Input File for TWDB SCHISM',
            'intitution': 'U.S. National Weather Service',
            'source': 'GFS Forecast',
            'creator_name': 'Kyle Wright',
            'creator_email': 'Kyle.Wright at twdb.texas.gov',
            'Conventions': 'CF-1.10, ACDD-1.3',
            'summary': 'Reformatted GFS wind file for SCHISM simulation',
            'keywords': 'meteorology, winds, model, forecast',
            'license': 'Freely Distributed'
        })
        return met_prc

    def _reformat_rad(self, met, lat, lon, base_date):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "rad" file, containing downward radiation.
        """
        
        time_name = met['dswrf'].dims[0]

        met_rad = xr.Dataset(
            coords={
                'time' : ((met[time_name] - met[time_name][0]) / pd.Timedelta("1 day")).values
            },
            data_vars = {
                'lon' : (['ny_grid','nx_grid'], lon),
                'lat' : (['ny_grid','nx_grid'], lat),
                'dlwrf' : (['time','ny_grid','nx_grid'], met['dlwrf'].values),
                'dswrf' : (['time','ny_grid','nx_grid'], met['dswrf'].values)
            }
        )

        met_rad['time'].attrs = {
            'standard_name': 'time',
            'long_name': 'time',
            'units': 'days since {t}'.format(t=pd.to_datetime(str(met[time_name][0].values)).strftime('%Y-%m-%dT%H:%M:%SZ')),
            'base_date': base_date,
            'coverage_content_type': 'coordinate',
            'calendar': 'standard',
            'axis': 'T'
        }
        met_rad['lat'].attrs = {
            'standard_name': 'latitude',
            'long_name': 'nodal latitude in degrees north',
            'units': 'degrees_north',
            'coverage_content_type': 'coordinate',
            'axis': 'Y'
        }
        met_rad['lon'].attrs = {
            'standard_name': 'longitude',
            'long_name': 'nodal longitude in degrees east',
            'units': 'degrees_east',
            'coverage_content_type': 'coordinate',
            'axis': 'X'
        }
        met_rad['dswrf'].attrs = {
            'standard_name': 'surface_downwelling_shortwave_flux_in_air',
            'long_name': 'Downward Short Wave Radiation Flux',
            'units': 'W/m^2',
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data'
        }
        met_rad['dlwrf'].attrs = {
            'standard_name': 'surface_downwelling_longwave_flux_in_air',
            'long_name': 'Downward Long Wave Radiation Flux',
            'units': 'W/m^2',
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data'
        }
        met_rad.attrs = met.attrs
        met_rad.attrs.update({
            'title': 'GFS Meteorology Input File for TWDB SCHISM',
            'intitution': 'U.S. National Weather Service',
            'source': 'GFS Forecast',
            'creator_name': 'Kyle Wright',
            'creator_email': 'Kyle.Wright at twdb.texas.gov',
            'Conventions': 'CF-1.10, ACDD-1.3',
            'summary': 'Reformatted GFS wind file for SCHISM simulation',
            'keywords': 'meteorology, winds, model, forecast',
            'license': 'Freely Distributed'
        })
        return met_rad

#---------------------------------------------
# North American Regional Reanalysis (NARR) Winds
#---------------------------------------------
class _NARR(DataSource):
    """
    Child data_source class for NARR datasets
    """
    def __init__(self, simulation=None, **kwargs):
        """
        Initialize a NARR object
        """
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)
            
            self.servers = [
                r'https://psl.noaa.gov/thredds/ncss/grid/Datasets/NARR/monolevel'
            ]

            # Here the variable names include the level, as that shows up in the URL
            self.var_names = {
                'uwind' : 'uwnd.10m',
                'vwind' : 'vwnd.10m',
                'stmp' : 'air.2m',
                'prmsl' : 'prmsl',
                'spfh' : 'shum.2m',
                'prate' : 'prate',
                'dlwrf' : 'dlwrf',
                'dswrf' : 'dswrf'
            }

        # Initialize DataSource
        super().__init__(simulation)

    def _get_met(self,
                 **kwargs):
        """
        Download NARR meteorological reanalysis corresponding to the dates
        of a simulation.

        **Inputs**
            None expected. Data is saved by default, no outputs are returned.
        **Outputs**
            sflux_air_3.*.nc (NetCDF) : Saves a SCHISM-formatted NetCDF file
                containing wind velocity, pressure, specific humidity, and
                temperature.
            sflux_prc_3.*.nc (NetCDF) : Saves a SCHISM-formatted NetCDF file
                containing precipitation.
            sflux_rad_3.*.nc (NetCDF) : Saves a SCHISM-formatted NetCDF file
                containing downward shortwave and longwave radiation.
        """
        basename_raw = 'met_NARR_{var}_{n}_%s.nc' % self.simulation.time_now.strftime('%Y%m%d')
        filename_raw = os.path.join(self.simulation._datadir,basename_raw)

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_begin - pd.Timedelta('1 day')
        if self.simulation.simulation_mode == 'forecast':
            end_date = self.simulation.time_now
        else:
            end_date = self.simulation.time_end + pd.Timedelta('1 day')

        # Requests need to be less than ~8 months to succeed, and from the same year
        if (end_date-begin_date < pd.Timedelta('200 days')) and (end_date.year==begin_date.year):
            date_requests = [(begin_date.strftime('%Y-%m-%dT%H:%M:%SZ'),
                              end_date.strftime('%Y-%m-%dT%H:%M:%SZ'))]
        else:
            # If we can't get it all in one, break up into 6-month segments
            # Generate list of dates every quarter
            dti = pd.date_range(
                start=pd.to_datetime('%s-01-01 00:00:00' % begin_date.year),
                end=pd.to_datetime('%s-01-01 00:00:00' % (int(end_date.year)+1)),
                freq='Q'
            )
            # Remove any outside the window
            dti = dti[(dti>begin_date) & (dti<end_date)]
            # Reduce from 3-months to 6-months, and add one day to align with start of quarters
            dti = [begin_date] + [d+pd.to_timedelta('1 day') for d in dti if d.month in (6,12)] + [end_date]
            dti = [d.strftime('%Y-%m-%dT%H:%M:%SZ') for d in dti] # Format strings
            # Make into a list of (begin,end) tuples
            date_requests = [(dti[n-1], dti[n]) for n in range(1,len(dti))]

        for var in self.var_names:
            for n, date_range in enumerate(date_requests):
                try:
                    # Download file from THREDDS
                    filename_var = filename_raw.format(var=var, n=n)
                    url = self._url_constructor(var_names[var], date_range)
                    urllib.request.urlretrieve(url, filename_var)
                except:
                    print('NARR download failed for variable %s and date range %s' % (var, date_range))

        # Reformat files to SCHISM expectations
        self._reformat_air()
        self._reformat_prc()
        self._reformat_rad()

        if self.simulation.verbose:
            print("Winds successfully downloaded from NARR!")
        # save is by default true, output is disabled
        return

    def _url_constructor(self, variable, date_range, server_idx=0):
        """Construct THREDDS server URL for NARR met data"""
        base_url = '{server}/{var_level}.{year}.nc?var={var}&var=lat&var=lon&north=31&west=-98&east=-86&south=25&horizStride=1&time_start={time_begin}&time_end={time_end}&&&accept=netcdf3'
        
        url = base_url.format(
            server = self.servers[server_idx],
            var_level = variable,
            year = date_range[0][0:4],
            var = variable.split('.')[0],
            time_begin = date_range[0],
            time_end = date_range[1]
        )
        return fr"{url}"

    def _reformat_air(self):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "air" file, containing wind velocity, pressure, and temperature.
        """
        
        files_uwind = glob.glob(os.path.join(self.simulation._datadir,'met_NARR_uwind*.nc'))
        files_vwind = glob.glob(os.path.join(self.simulation._datadir,'met_NARR_vwind*.nc'))
        files_prmsl = glob.glob(os.path.join(self.simulation._datadir,'met_NARR_prmsl*.nc'))
        files_stmp = glob.glob(os.path.join(self.simulation._datadir,'met_NARR_stmp*.nc'))
        files_spfh = glob.glob(os.path.join(self.simulation._datadir,'met_NARR_spfh*.nc'))

        basename = 'sflux_air_3.0{n}.nc'
        filename = os.path.join(self.simulation._datadir,basename)

        for n in range(len(files_uwind)):
            met_uwind = xr.open_dataset(files_uwind[n])
            met_vwind = xr.open_dataset(files_vwind[n])
            met_prmsl = xr.open_dataset(files_prmsl[n])
            met_stmp = xr.open_dataset(files_stmp[n])
            met_spfh = xr.open_dataset(files_spfh[n])

            met_air = xr.Dataset(
                coords={
                    'time' : ((met_uwind['time'] - met_uwind['time'][0]) / pd.Timedelta("1 day")).values
                },
                data_vars = {
                    'lon' : (['ny_grid','nx_grid'], met_uwind['lon'].values),
                    'lat' : (['ny_grid','nx_grid'], met_uwind['lat'].values),
                    'uwind' : (['time','ny_grid','nx_grid'], met_uwind['uwnd'].values),
                    'vwind' : (['time','ny_grid','nx_grid'], met_vwind['vwnd'].values),
                    'prmsl' : (['time','ny_grid','nx_grid'], met_prmsl['prmsl'].values),
                    'stmp' : (['time','ny_grid','nx_grid'], met_stmp['air'].values),
                    'spfh' : (['time','ny_grid','nx_grid'], met_spfh['shum'].values)
                }
            )

            base_date = np.array([
                int(met_uwind['time'][0].dt.year),
                int(met_uwind['time'][0].dt.month),
                int(met_uwind['time'][0].dt.day),
                int(met_uwind['time'][0].dt.hour)
            ], dtype=np.int64)

            met_air['time'].attrs = {
                'standard_name': 'time',
                'long_name': 'time',
                'units': 'days since {t}'.format(t=pd.to_datetime(str(met_uwind['time'][0].values)).strftime('%Y-%m-%dT%H:%M:%SZ')),
                'base_date': base_date,
                'coverage_content_type': 'coordinate',
                'calendar': 'standard',
                'axis': 'T'
            }
            met_air['lat'].attrs = {
                'standard_name': 'latitude',
                'long_name': 'nodal latitude in degrees north',
                'units': 'degrees_north',
                'coverage_content_type': 'coordinate',
                'axis': 'Y'
            }
            met_air['lon'].attrs = {
                'standard_name': 'longitude',
                'long_name': 'nodal longitude in degrees east',
                'units': 'degrees_east',
                'coverage_content_type': 'coordinate',
                'axis': 'X'
            }
            met_air['uwind'].attrs = met_uwind['uwnd'].attrs
            met_air['uwind'].attrs.update({
                'standard_name': 'eastward_wind',
                'long_name': 'Surface Eastward Air Velocity (10m)',
                'units': 'm/s',
                'coverage_content_type': 'modelResult',
                'coordinates': 'time lat lon',
                'type' : 'data',
                'reference_height': '10m'
            })
            met_air['vwind'].attrs = met_vwind['vwnd'].attrs
            met_air['vwind'].attrs.update({
                'standard_name': 'northward_wind',
                'long_name': 'Surface Northward Air Velocity (10m)',
                'units': 'm/s',
                'coverage_content_type': 'modelResult',
                'coordinates': 'time lat lon',
                'type' : 'data',
                'reference_height': '10m'
            })
            met_air['prmsl'].attrs = met_prmsl['prmsl'].attrs
            met_air['prmsl'].attrs.update({
                'standard_name': 'air_pressure_at_sea_level',
                'long_name': 'Pressure reduced to MSL',
                'units': 'Pa',
                'coverage_content_type': 'modelResult',
                'coordinates': 'time lat lon',
                'type' : 'data'
            })
            met_air['stmp'].attrs = met_stmp['air'].attrs
            met_air['stmp'].attrs.update({
                'standard_name': 'air_temperature',
                'long_name': 'Surface Air Temperature',
                'units': 'K',
                'coverage_content_type': 'modelResult',
                'coordinates': 'time lat lon',
                'type' : 'data'
            })
            met_air['spfh'].attrs = met_spfh['shum'].attrs
            met_air['spfh'].attrs.update({
                'standard_name': 'specific_humidity',
                'long_name': 'Surface Specific Humidity (2m)',
                'units': '1',
                'coverage_content_type': 'modelResult',
                'coordinates': 'time lat lon',
                'type' : 'data',
                'reference_height': '2m'
            })
            met_air.attrs = met_uwind.attrs
            met_air.attrs.update({
                'title': 'NARR Meteorology Input File for TWDB SCHISM',
                'intitution': 'NOAA PSL',
                'source': 'NARR',
                'creator_name': 'Kyle Wright',
                'creator_email': 'Kyle.Wright at twdb.texas.gov',
                'Conventions': 'CF-1.10, ACDD-1.3',
                'summary': 'Reformatted NARR wind file for SCHISM simulation',
                'keywords': 'meteorology, winds, model, forecast, humidity, pressure, temperature',
                'license': 'Freely Distributed'
            })

            met_air.to_netcdf(filename.format(n=n), unlimited_dims='time')
        return

    def _reformat_prc(self):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "prc" files, containing precipitation flux.
        """
        files_prate = glob.glob(os.path.join(self.simulation._datadir,'met_NARR_prate*.nc'))

        basename = 'sflux_prc_3.0{n}.nc'
        filename = os.path.join(self.simulation._datadir,basename)

        for n in range(len(files_prate)):
            met = xr.open_dataset(files_prate[n])

            met_prc = xr.Dataset(
                coords={
                    'time' : ((met['time'] - met['time'][0]) / pd.Timedelta("1 day")).values
                },
                data_vars = {
                    'lon' : (['ny_grid','nx_grid'], met['lon'].values),
                    'lat' : (['ny_grid','nx_grid'], met['lat'].values),
                    'prate' : (['time','ny_grid','nx_grid'], met['prate'].values)
                }
            )

            base_date = np.array([
                int(met['time'][0].dt.year),
                int(met['time'][0].dt.month),
                int(met['time'][0].dt.day),
                int(met['time'][0].dt.hour)
            ], dtype=np.int64)

            met_prc['time'].attrs = {
                'standard_name': 'time',
                'long_name': 'time',
                'units': 'days since {t}'.format(t=pd.to_datetime(str(met['time'][0].values)).strftime('%Y-%m-%dT%H:%M:%SZ')),
                'base_date': base_date,
                'coverage_content_type': 'coordinate',
                'calendar': 'standard',
                'axis': 'T'
            }
            met_prc['lat'].attrs = {
                'standard_name': 'latitude',
                'long_name': 'nodal latitude in degrees north',
                'units': 'degrees_north',
                'coverage_content_type': 'coordinate',
                'axis': 'Y'
            }
            met_prc['lon'].attrs = {
                'standard_name': 'longitude',
                'long_name': 'nodal longitude in degrees east',
                'units': 'degrees_east',
                'coverage_content_type': 'coordinate',
                'axis': 'X'
            }
            met_prc['prate'].attrs = met['prate'].attrs
            met_prc['prate'].attrs.update({
                'standard_name': 'precipitation_flux',
                'long_name': 'Surface Precipitation Rate',
                'units': 'kg/m^2/s',
                'coverage_content_type': 'modelResult',
                'coordinates': 'time lat lon',
                'type' : 'data'
            })
            met_prc.attrs = met.attrs
            met_prc.attrs.update({
                'title': 'NARR Rainfall Input File for TWDB SCHISM',
                'intitution': 'NOAA PSL',
                'source': 'NARR',
                'creator_name': 'Kyle Wright',
                'creator_email': 'Kyle.Wright at twdb.texas.gov',
                'Conventions': 'CF-1.10, ACDD-1.3',
                'summary': 'Reformatted NARR rainfall file for SCHISM simulation',
                'keywords': 'meteorology, winds, model, forecast, precipitation',
                'license': 'Freely Distributed'
            })

            met_prc.to_netcdf(filename.format(n=n), unlimited_dims='time')
        return

    def _reformat_rad(self):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "rad" file, containing downward radiation.
        """
        
        files_dlwrf = glob.glob(os.path.join(self.simulation._datadir,'met_NARR_dlwrf*.nc'))
        files_dswrf = glob.glob(os.path.join(self.simulation._datadir,'met_NARR_dswrf*.nc'))

        basename = 'sflux_rad_3.0{n}.nc'
        filename = os.path.join(self.simulation._datadir,basename)

        for n in range(len(files_dlwrf)):
            met_dlwrf = xr.open_dataset(files_dlwrf[n])
            met_dswrf = xr.open_dataset(files_dswrf[n])

            met_rad = xr.Dataset(
                coords={
                    'time' : ((met_dlwrf['time'] - met_dlwrf['time'][0]) / pd.Timedelta("1 day")).values
                },
                data_vars = {
                    'lon' : (['ny_grid','nx_grid'], met_dlwrf['lon'].values),
                    'lat' : (['ny_grid','nx_grid'], met_dlwrf['lon'].values),
                    'dlwrf' : (['time','ny_grid','nx_grid'], met_dlwrf['dlwrf'].values),
                    'dswrf' : (['time','ny_grid','nx_grid'], met_dswrf['dswrf'].values)
                }
            )

            base_date = np.array([
                int(met_dlwrf['time'][0].dt.year),
                int(met_dlwrf['time'][0].dt.month),
                int(met_dlwrf['time'][0].dt.day),
                int(met_dlwrf['time'][0].dt.hour)
            ], dtype=np.int64)

            met_rad['time'].attrs = {
                'standard_name': 'time',
                'long_name': 'time',
                'units': 'days since {t}'.format(t=pd.to_datetime(str(met_dlwrf['time'][0].values)).strftime('%Y-%m-%dT%H:%M:%SZ')),
                'base_date': base_date,
                'coverage_content_type': 'coordinate',
                'calendar': 'standard',
                'axis': 'T'
            }
            met_rad['lat'].attrs = {
                'standard_name': 'latitude',
                'long_name': 'nodal latitude in degrees north',
                'units': 'degrees_north',
                'coverage_content_type': 'coordinate',
                'axis': 'Y'
            }
            met_rad['lon'].attrs = {
                'standard_name': 'longitude',
                'long_name': 'nodal longitude in degrees east',
                'units': 'degrees_east',
                'coverage_content_type': 'coordinate',
                'axis': 'X'
            }
            met_rad['dswrf'].attrs = met_dswrf['dswrf'].attrs
            met_rad['dswrf'].attrs.update({
                'standard_name': 'surface_downwelling_shortwave_flux_in_air',
                'long_name': 'Downward Short Wave Radiation Flux',
                'units': 'W/m^2',
                'coverage_content_type': 'modelResult',
                'coordinates': 'time lat lon',
                'type' : 'data'
            })
            met_rad['dlwrf'].attrs = met_dlwrf['dlwrf'].attrs
            met_rad['dlwrf'].attrs.update({
                'standard_name': 'surface_downwelling_longwave_flux_in_air',
                'long_name': 'Downward Long Wave Radiation Flux',
                'units': 'W/m^2',
                'coverage_content_type': 'modelResult',
                'coordinates': 'time lat lon',
                'type' : 'data'
            })
            met_rad.attrs = met_dlwrf.attrs
            met_rad.attrs.update({
                'title': 'NARR Radiation Input File for TWDB SCHISM',
                'intitution': 'NOAA PSL',
                'source': 'NARR',
                'creator_name': 'Kyle Wright',
                'creator_email': 'Kyle.Wright at twdb.texas.gov',
                'Conventions': 'CF-1.10, ACDD-1.3',
                'summary': 'Reformatted NARR radiation file for SCHISM simulation',
                'keywords': 'meteorology, winds, model, forecast, radiation',
                'license': 'Freely Distributed'
            })

            met_rad.to_netcdf(filename.format(n=n), unlimited_dims='time')
        return

#---------------------------------------------
# HYCOM Oceanographic Model
#---------------------------------------------
class _HYCOM(DataSource):
    """
    Child data_source class for HYCOM datasets
    """
    def __init__(self, simulation=None, **kwargs):
        """
        Initialize a HYCOM object
        """
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)
            
            self.servers = [
                {'first':'2024-08-10',
                 'last': '2100-01-01',
                 'server':r'https://ncss.hycom.org/thredds/ncss/FMRC_ESPC-D-V02_all/FMRC_ESPC-D-V02_all_best.ncd?'},
                {'first':'2018-12-04',
                 'last':'2024-09-04',
                 'server':r'https://ncss.hycom.org/thredds/ncss/GLBy0.08/expt_93.0?'},
                {'first':'2018-01-01',
                 'last':'2020-02-18',
                 'server':r'https://ncss.hycom.org/thredds/ncss/GLBv0.08/expt_93.0?'},
                {'first':'2017-10-01',
                 'last':'2017-12-31',
                 'server':r'https://ncss.hycom.org/thredds/ncss/GLBv0.08/expt_92.9?'},
                {'first':'2017-06-01',
                 'last':'2017-09-30',
                 'server':r'https://ncss.hycom.org/thredds/ncss/GLBv0.08/expt_57.7?'},
                {'first':'2017-01-01',
                 'last':'2017-05-31',
                 'server':r'https://ncss.hycom.org/thredds/ncss/GLBv0.08/expt_92.8?'},
                {'first':'2016-05-01',
                 'last':'2017-01-31',
                 'server':r'https://ncss.hycom.org/thredds/ncss/GLBv0.08/expt_57.2?'},
                {'first':'2014-06-01',
                 'last':'2016-04-30',
                 'server':r'https://ncss.hycom.org/thredds/ncss/GLBv0.08/expt_56.3?'},
                {'first':'1994-01-01',
                 'last':'2015-12-30',
                 'server':r'https://ncss.hycom.org/thredds/ncss/GLBv0.08/expt_53.X?'},
            ]

            # variable names used by HYCOM
            self.var_names = {
                'wse' : 'surf_el',
                'u' : 'water_u',
                'v' : 'water_v',
                'temp' : 'water_temp',
                'salinity' : 'salinity'
            }

        # Initialize DataSource
        super().__init__(simulation)

    def _get_ocean(self,
                   **kwargs):
        """
        Download HYCOM oceanographic model outputs corresponding to the dates
        of a simulation.

        **Inputs**
            None expected. Data is saved by default, no outputs are returned.
        **Outputs**
            {variable}_HYCOM_{date}.nc (NetCDF) : Saves a NetCDF file for each
                variable (wse, u, v, temp, salinity) for each day of the simulation
        """
        basename_raw = '{var}_HYCOM_{date}.nc'
        filename_raw = os.path.join(self.simulation._datadir,basename_raw)
        
        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_begin - pd.Timedelta('1 day')
        if self.simulation.simulation_mode == 'forecast':
            end_date = self.simulation.time_now + pd.Timedelta('6 days')
        else:
            end_date = self.simulation.time_end + pd.Timedelta('1 day')
        
        days = self._initialize_datetime_df(begin_date, end_date, freq="1D")
        
        for day in days.index:
            for var in self.var_names:
                # Download file from THREDDS
                filename_var = filename_raw.format(var=var, date=day.strftime(%Y%m%d))
                url = self._url_constructor(var, day)
                try:
                    urllib.request.urlretrieve(url, filename_var)
                except:
                    if self.simulation.verbose:
                        print('HYCOM download failed for variable %s on date %s' % (var, day))

        if self.simulation.verbose:
            print("Oceanography successfully downloaded from HYCOM!")
        # save is by default true, output is disabled
        return

    def _url_constructor(self, variable, date):
        """
        Construct THREDDS server URL for HYCOM ocean data
        Can only handle one day and one variable at a time
        """
        base_url = r'{server}var={variable}' + \
            '&north=31&west=-98&east=-86&south=25&disableProjSubset=on&horizStride=1' + \
            '&time_start={day}T00%3A00%3A00Z&time_end={day}T23%3A00%3A00Z' + \
            '&addLatLon=true&accept=netcdf'

        day = pd.to_datetime(date)
        for server in self.servers:
            if (day >= pd.to_datetime(server['first'])) \
                & (day <= pd.to_datetime(server['last'])):

                url = base_url.format(
                    server=server['server'],
                    variable=self.var_names[variable],
                    day=day.strftime('%Y-%m-%d')
                )
                return fr"{url}"
        else:
            if self.simulation.verbose:
                print('No server available for the requested date')
            return None

#---------------------------------------------
# National Water Model Forecasts
#---------------------------------------------
class _NWM(DataSource):
    """
    Child data_source class for National Water Model data
    """
    def __init__(self, simulation=None, **kwargs):
        """
        Initialize a NWM object
        """
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)
        # Initialize DataSource
        super().__init__(simulation)

    def _get_streamflow(self,
                        IDs=None,
                        forecast_init_time='00',
                        forecast_member='1',
                        save=True,
                        output=False,
                        overwrite=False,
                        **kwargs):
        """
        For a list of stream IDs, download NWM streamflow forecasts for a given
        txblend Simulation object.
        """
        # If ID list not provided, grab default list from datadir
        if IDs is None:
            NWM_streams = pd.read_csv(os.path.join(config._datadir,'StreamIDs_NWM.csv'))
            IDs = NWM_streams['ID'].tolist()

        # First forecast file will be 3 hours after midnight today
        forecast_start = self.simulation.time_now.normalize()
        first_forecast_file = forecast_start + pd.Timedelta("3 hr")
        # Create dataframe with datetime index
        nwm_forecast = self._initialize_datetime_df(first_forecast_file, self.simulation.time_end, freq="3H")
        # Let's build out the dataframe in which data will be stored
        timesteps = []
        for i in range(len(nwm_forecast.index)):
            timesteps.append("%03d" % ((i+1)*3)) # Hour index for 3-hourly timesteps
        nwm_forecast['forecast_hour'] = timesteps
        # Add columns for each stream ID
        for ID in IDs:
            nwm_forecast[ID] = 0

        # Loop through every third forecast hour, download file, grab relevant data
        for ts in timesteps:
            # Get the appropriate NWM URL for this forecast hour
            myURL = _url_constructor(forecast_start.strftime('%Y%m%d'),
                                     forecast_init_time, forecast_member, ts)

            # Attempt to download that file to disk
            filename = self._download_forecast(myURL)

            # Open that dataset
            data = xr.open_dataset(filename, engine='netcdf4')
            # Loop through streams, save Q at this time to column for appropriate stream
            for ID in IDs:
                Q = float(data.sel(feature_id=int(ID)).streamflow.values)
                nwm_forecast[ID].loc[nwm_forecast['forecast_hour'] == ts] = Q

        if self.simulation.verbose:
            print("Streamflow forecasts successfully downloaded from NWM! Here's an output snippet:")
            print(nwm_forecast.head())
        if save:
            # Save to data folder
            basename = 'flow_NWM_%s_%s.csv' % (nwm_forecast.index[0].strftime('%Y%m%d'),
                                               nwm_forecast.index[-1].strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,basename)
            if overwrite is True or not os.path.exists(filename):
                nwm_forecast.to_csv(filename, index_label='datetime')
            else:
                nwm_forecast = self._append_existing_df(filename, nwm_forecast)
        if output:
            return nwm_forecast
        else:
            return

    def _url_constructor(self,
                         forecast_start,
                         forecast_init_time='00',
                         forecast_member='1',
                         timestep='001'):
        """Generates the URL filename for the appropriate 10-day medium-range NWM forecast
        Note: If you append "#mode=bytes" to end of URL, file should in theory be
        accessible to xarray directly. I've had mixed results with this."""
        server = 'https://nomads.ncep.noaa.gov/pub/data/nccf/com/nwm/prod/nwm.'
        myURL = "%s%s/medium_range_mem%s/nwm.t%sz.medium_range.channel_rt_%s.f%s.conus.nc" % (
            server, forecast_start, forecast_member, forecast_init_time, forecast_member, timestep)
        return myURL

    def _download_forecast(self, url):
        """This function downloads the given forecast file from NOMADS using its url."""
        # Relevant folder for raw data files:
        folder = os.path.join(self.simulation._datadir,'NWM')
        os.makedirs(folder, exist_ok=True)
        # Convert URL to filename
        filename = os.path.join(folder,os.path.basename(url))
        # Remove pre-existing files from previous download
        if os.path.exists(filename):
            os.remove(filename)
        # Download NetCDF file from NOMADS
        r = requests.get(url, allow_redirects=True)
        open(filename, 'wb').write(r.content)
        return filename

#---------------------------------------------
# TWDB Stations
#---------------------------------------------
class _WDFT(DataSource):
    """
    Child data_source class for Water Data for Texas datasets
    """
    def __init__(self, simulation=None, **kwargs):
        """
        Initialize a WDFT object
        """
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)
        # Initialize DataSource
        super().__init__(simulation)
        
        self.url = 'https://waterdatafortexas.org/coastal/api/stations'

    def get_stations_from_bbox(self, lat_coords, lon_coords, datatype='salinity'):
        """
        Function will return a list of stations on WDFT inside a given
        bounding box that has the desired data type.

        Inputs:
            lat_coords (list[float]) : The lower and upper latitudes of the box.
            lon_coords (list[float]) : The lower and upper longitudes of the box.
            datatype (str) : Type of data for which we want stations, options
                include 'salinity', 'depth', 'temperature', etc
        Outputs:
            list[str] : A list of station IDs.
        """
        station_list = []

        if len(lat_coords) != 2 or len(lon_coords) != 2:
            raise ValueError("lat_coords and lon_coords must be of length 2.")

        # Request list of stations from WDFT inside bounding box
        stations = requests.get('%s?bbox=[[%s,%s],[%s,%s]]&all_stations=False' % (
            self.url, min(lon_coords), min(lat_coords), max(lon_coords), max(lat_coords))).json()
        
        # Check whether each station has datatype
        for n in range(len(stations)):
            ID = stations[n]['station_code']
            # Get available parameters
            params = requests.get('%s/%s/parameters' % (self.url, ID)).json()
            # Check whether given datatype is one of them
            has_dtype = any([datatype in params[i]['code'] for i in range(len(params))])
            if has_dtype:
                station_list.append(ID) # If so, add to list

        return station_list

    def get_station_coordinates(self, ID):
        """
        Function will return the lat,lon coordinates of a WDFT station ID

        **Inputs**
            ID (str) : ID of station
        **Outputs**
            latitude (float) : Station latitude
            longitude (float) : Station longitude
        """
        # Request list of all stations from WDFT 
        stations = requests.get(self.url).json()
        
        # Check whether each station has datatype
        for n in range(len(stations)):
            if stations[n]['station_code'] == ID:
                longitude, latitude = stations[n]['coordinates']
                return latitude, longitude

    def _get_salinity(self,
                      IDs,
                      save=False,
                      output=True,
                      overwrite=False,
                      **kwargs):
        """
        For a list of WDFT station IDs, download salinity data corresponding
        to date range for a given txblend Simulation object.

        **Inputs**
            IDs (list of str) : List of WDFT station IDs from
                which to download data.
            save (bool) : Whether to save the downloaded salinity data in
                .csv format to the relevant data folder. Default False.
            output (bool) : Whether to return the salinity data after the
                function call. Default True.
            overwrite (bool) : If save is True, this flag will determines
                whether we overwrite any data already saved on disk.
        **Outputs**
            salinity (pandas.Dataframe) : Salinity data in PSU. Only
                returned if output flag is True.
        """
        # Date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_begin - pd.Timedelta('1 day')
        end_date = self.simulation.time_end + pd.Timedelta('1 day')

        # Create dataframe with datetime index
        salinity = self._initialize_datetime_df(begin_date, end_date).tz_localize(None)

        # Loop through WDFT station IDs
        for n, ID in enumerate(IDs):
            try:
                # Get available parameters
                params = requests.get('%s/%s/parameters' % (self.url, ID)).json()
                param_code = [params[i]['code'] for i in range(len(params)) if 'salinity' in params[i]['code']][0]
                
                # We don't know how big the header is, need to try several sizes until one fits
                for header in range(0,10):
                    try:
                        # Request salinity data
                        station_sal = pd.read_csv('%s/%s/data/%s?start_date=%s&end_date=%s&output_format=csv&binning=hour' % (
                            self.url, ID, param_code, begin_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')),
                            header=header, index_col='datetime')
                        # If it works, stop incrementing 'header'
                        break
                    except:
                        # If it doesn't work, increment 'header'
                        header += 1
                else:
                    raise ValueError('CSV for %s is either incompatible or unavailable' % ID)

                station_sal.index = pd.to_datetime(station_sal.index, utc=True).tz_localize(None)
                # Get rid of columns that aren't "value", rename column to station ID
                station_sal = station_sal.rename(columns={'value': ID})
                # Save into combined dataframe
                salinity = salinity.join(station_sal)

            except Exception as er:
                if self.simulation.verbose:
                    print('Station %s returned the following error: %s' % (ID, er))
                # No data found for that station, skip
                continue

        if self.simulation.verbose:
            print("Salinity successfully downloaded from WDFT! Here's an output snippet:")
            print(salinity.head())
        if save:
            # Save to data folder
            basename = 'sal_WDFT_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                               end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,basename)
            if overwrite is True or not os.path.exists(filename):
                salinity.to_csv(filename, index_label='datetime')
            else:
                salinity = self._append_existing_df(filename, salinity)
        if output:
            return salinity
        else:
            return

#---------------------------------------------
# Instantiate each class for import
#---------------------------------------------
NOAA = _NOAA()
USGS = _USGS()
NAM = _NAM()
GFS = _GFS()
NARR = _NARR()
NWM = _NWM()
WDFT = _WDFT()