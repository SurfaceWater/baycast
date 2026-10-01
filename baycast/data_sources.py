#!/usr/bin/env python
"""
Python scripts for downloading environmental data for inputs/validation.
Includes functions for downloading streamflow, tidal, meteorological data,
and oceanographic data.
"""
import numpy as np
import pandas as pd
import xarray as xr
import datetime as dt
import time
import os
import glob
import requests
import urllib
import noaa_coops as nc
from dataretrieval import nwis, waterdata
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
                meteorology, ocean, salinity, and temperature (and some common aliases)
        """
        if simulation is not None:
            self.simulation = simulation

        try:
            variable = variable.replace('_','').lower()
            if variable in ['wse','waterlevel','waterlevels','surfel']:
                output = self._get_waterlevels(**kwargs)
                return output
            elif variable in ['tidepred','tidepredictions']:
                output = self._get_tidepredictions(**kwargs)
                return output
            elif variable in ['wind','winds','windvel','windvelocity','windspeed']:
                output = self._get_winds(**kwargs)
                return output
            elif variable in ['met','meteorology','precip','precipitation','rad','radiation','rainfall','pressure','humidity']:
                output = self._get_met(**kwargs)
                return output
            elif variable in ['ocean']:
                output = self._get_ocean(**kwargs)
                return output
            elif variable in ['vel','currents','watervel','watervelocity','u','v','uvel','vvel']:
                output = self._get_currents(**kwargs)
                return output
            elif variable in ['q','flow','streamflow','discharge']:
                output = self._get_streamflow(**kwargs)
                return output
            elif variable in ['s','sal','salinity','seasurfacesalinity']:
                output = self._get_salinity(**kwargs)
                return output
            elif variable in ['t','temp','temperature','watertemp','watertemperature']:
                output = self._get_temp(**kwargs)
                return output
            else:
                # If none of the above were specified, last resort is to just try:
                output = self._get_var(variable, **kwargs)
        except:
            raise TypeError("Variable type does not appear to be available from this data source")
        return

    @staticmethod
    def _initialize_datetime_df(begin_date, end_date, freq="1h"):
        """Initialize an empty DataFrame with correct datetime index"""
        # Build dataframe in which to save data
        dti = pd.date_range(start=begin_date, end=end_date, freq=freq)
        # Create dataframe with datetime index
        df = pd.DataFrame({'datetime': dti})
        df = df.set_index('datetime')
        return df

    @staticmethod
    def _append_existing_df(path, new_df):
        """Helper function to update a pre-existing dataframe with new values.
        Used to avoid overwriting forcing files on the disk when we download new data"""
        # Read downloaded gage data, making sure to parse datetimes
        old_df = pd.read_csv(path, index_col='datetime',
                             parse_dates=True)
        try:
            # Add new data to dataframe and save
            old_df = old_df.join(new_df)
            old_df.to_csv(path, index_label='datetime')
        except ValueError:
            # Data already exists in that dataframe, ignore
            pass
        return old_df
    
    @staticmethod
    def _to_float(d, epoch):
        """
        Helper function to convert datetimes to float epoch for interpolation functions
        """
        seconds = (d.tz_localize(None) - epoch.tz_localize(None)).total_seconds()
        return np.array([float(t) for t in seconds])

    @staticmethod
    def _rename_time(ds, time_name='time'):
        """
        Preprocessing function for loading environmental data
        """
        name_options = ['time','time1','time2','time3','time4']
        name_options = [n for n in name_options if n!=time_name]
        for name in name_options:
            try:
                ds = ds.rename_dims({name : time_name}).rename_vars({name : time_name})
            except:
                pass
        try:
            ds = ds.drop_vars(['reftime','reftime1','reftime2','reftime3','reftime4'], errors='ignore')
        except:
            pass
        return ds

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

    def get_currents_coordinates(self, ID):
        """
        Function will return the projected lat,lon coordinates of the
        "real time bin" of a currents station

        **Inputs**
            ID (str) : ID of station
        **Outputs**
            latitude (float) : Station latitude
            longitude (float) : Station longitude
        """
        meters_per_deg = 111278 # approx meters per degree near tx coast
        # Connect to station to get location
        st = nc.Station(ID)
        lat, lon = st.lat_lon['lat'], st.lat_lon['lon']
        sensor_depth = np.nan # initialize
        
        df = pd.read_csv(os.path.join(config._parentdir,'currents_angles.csv'))
        try:
            df = df[df['ID']==ID]
            if df['orientation'].values[0] == 'side':
                sensor_depth = float(df['sensor_depth_m']) # depth of sensor below surface
                angle = float(df['assumed_dir_deg']) # angle in which sensor is looking

                rtb = st.bins['real_time_bin']-1 # bin NOAA uses for real-time data
                dist = st.bins['bins'][rtb]['distance'] # distance to that bin

                lat += (dist/meters_per_deg)*np.sin(np.pi*angle/180.) # y-shift
                lon += (dist/meters_per_deg)*np.cos(np.pi*angle/180.) # x-shift
        except:
            # ID must not have data in the CSV, return station coord
            pass
        
        return lat, lon, sensor_depth

    def _get_waterlevels(self,
                         IDs,
                         save=True,
                         output=False,
                         overwrite=False,
                         freq="1h",
                         fill=True,
                         **kwargs):
        """
        For a list of NOAA station IDs, download water levels corresponding
        to date range for a given Simulation object.

        **Inputs**
            IDs (list of str) : List of NOAA tide station IDs from
                which to download data.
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
        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start - pd.Timedelta('1 day')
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
                try:
                    # Request water levels
                    station_waterlevels = station.get_data(
                        begin_date=begin_date.strftime('%Y%m%d %H:%M'),
                        end_date=end_date.strftime('%Y%m%d %H:%M'),
                        product=product,
                        datum=config.validation_datum,
                        units=config.units,
                        time_zone="gmt")
                except:
                    continue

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
                    station_waterlevels = station_waterlevels.interpolate(
                        'time', limit=60, limit_area='inside')
                # Save into combined dataframe at actual desired temporal resolution
                station_waterlevels = station_waterlevels.dropna(subset=ID)
                try:
                    waterlevels = waterlevels.join(station_waterlevels)
                except ValueError:
                    # If column already exists, just try to fill NaNs
                    waterlevels[ID] = waterlevels[ID].fillna(station_waterlevels[ID])
                
                # Check whether we have gotten sufficient data
                nan_fraction = float(waterlevels.isna().sum()[ID]) / len(waterlevels)
                if nan_fraction < 0.05:
                    # No need to check other product
                    break

        if self.simulation.verbose:
            print("Water levels downloaded from NOAA stations %s" % IDs)
        if save:
            # Save to data folder
            basename = 'NOAA_wse_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                               end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,'OBS',basename)
            if overwrite is True or not os.path.exists(filename):
                waterlevels.to_csv(filename, index_label='datetime')
            else:
                waterlevels = self._append_existing_df(filename, waterlevels)
        if output:
            return waterlevels
        else:
            return

    def _get_tidepredictions(self,
                             IDs,
                             save=True,
                             output=False,
                             overwrite=False,
                             **kwargs):
        """
        For a list of NOAA station IDs, download tide predictions corresponding
        to date range for a given Simulation object.

        **Inputs**
            IDs (list of str) : List of NOAA tide station IDs from
                which to download data.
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
        # Date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start - pd.Timedelta('1 day')
        end_date = self.simulation.time_end + pd.Timedelta('1 day')

        # Create dataframe with datetime index
        tidepred = self._initialize_datetime_df(begin_date, end_date).tz_localize(None)

        # Loop through NOAA station IDs
        for n, ID in enumerate(IDs):
            try:
                station = nc.Station(ID) # Connect to station
                # Request tide predictions
                station_tidepred = station.get_data(
                    begin_date=begin_date.strftime('%Y%m%d %H:%M'),
                    end_date=end_date.strftime('%Y%m%d %H:%M'),
                    product="predictions",
                    datum=config.validation_datum,
                    interval='h',
                    units=config.units,
                    time_zone="gmt")
            except:
                if self.simulation.verbose:
                    print('Failed to connect to station %s; skipping' % ID)
                continue

            # Often returns duplicate dates for some reason, filter those out:
            station_tidepred = station_tidepred[~station_tidepred.index.duplicated(keep='first')]

            # Get rid of columns that aren't "value" (v), rename column to station ID
            station_tidepred = station_tidepred[['v']].rename(
                columns={'v': ID})
            # Save into combined dataframe
            tidepred = tidepred.join(station_tidepred)

        if self.simulation.verbose:
            print("Tide predictions downloaded from NOAA stations %s" % IDs)
        if save:
            # Save to data folder
            basename = 'NOAA_pred_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                                end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,'OBS',basename)
            if overwrite is True or not os.path.exists(filename):
                tidepred.to_csv(filename, index_label='datetime')
            else:
                tidepred = self._append_existing_df(filename, tidepred)
        if output:
            return tidepred
        else:
            return

    def _get_winds(self,
                   IDs,
                   save=True,
                   output=False,
                   overwrite=False,
                   **kwargs):
        """
        For a list of NOAA station IDs, download wind observations corresponding
        to date range for a given Simulation object.

        **Inputs**
            IDs (list of str) : List of NOAA wind station IDs from
                which to download data.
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
        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start - pd.Timedelta('1 day')
        if self.simulation.simulation_mode == 'forecast':
            end_date = self.simulation.time_now
        else:
            end_date = self.simulation.time_end + pd.Timedelta('1 day')

        # Create dataframe with datetime index
        winds = self._initialize_datetime_df(begin_date, end_date).tz_localize(None)

        # Loop through NOAA station IDs
        for n, ID in enumerate(IDs):
            try:
                station = nc.Station(ID) # Connect to station
                # Request wind observations
                station_winds = station.get_data(
                    begin_date=begin_date.strftime('%Y%m%d %H:%M'),
                    end_date=end_date.strftime('%Y%m%d %H:%M'),
                    product="wind",
                    interval='h',
                    units=config.units,
                    time_zone="gmt")
            except:
                if self.simulation.verbose:
                    print('Failed to connect to station %s; skipping' % ID)
                continue

            # Get rid of columns that aren't speed/dir, add station ID to column names
            station_winds = station_winds[['s','d']].rename(
                columns={'s': ID+'_speed','d': ID+'_direction'})
            # Convert from knots to mph
            station_winds[ID+'_speed'] *= 1.15078
            # Save into combined dataframe
            winds = winds.join(station_winds)

        if self.simulation.verbose:
            print("Winds downloaded from NOAA station %s" % IDs)
        if save:
            # Save to data folder
            basename = 'NOAA_wind_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                                end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,'OBS',basename)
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
        to date range for a given Simulation object.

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
        begin_date = self.simulation.time_start - pd.Timedelta('1 day')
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
        currents_u = currents_u.dropna(how='all')
        currents_v = currents_v.dropna(how='all')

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
        if config.units == 'metric':
            currents /= 100

        if self.simulation.verbose:
            print("Currents downloaded from NOAA station %s" % ID)
        if save:
            # Save to data folder
            basename = 'NOAA_cur_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                               end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,'OBS',basename)
            if overwrite is True or not os.path.exists(filename):
                currents.to_csv(filename, index_label='datetime')
            else:
                print('Warning: Time indices of currents DataFrame might not match saved file, I recommend setting overwrite=True')
                currents = self._append_existing_df(filename, currents)
        if output:
            return currents
        else:
            return

    def _get_temp(self,
                  IDs,
                  save=True,
                  output=False,
                  overwrite=False,
                  **kwargs):
        """
        For a list of NOAA station IDs, download temperature corresponding
        to date range for a given Simulation object. Automatically returns
        a daily average.

        **Inputs**
            IDs (list of str) : List of NOAA tide station IDs from
                which to download data.
            save (bool) : Whether to save the downloaded tide data in
                .csv format to the relevant data folder. Default True
            output (bool) : Whether to return the tide data after the
                function call. Default False.
            overwrite (bool) : If save is True, this flag will determines
                whether we overwrite any data already saved on disk.
        **Outputs**
            temps (pandas.Dataframe) : Water temperature observations.
                Only returned if output flag is True.
        """
        # Date range for which we want data, add buffer
        begin_date = self.simulation.time_start - pd.Timedelta('3 days')
        if self.simulation.simulation_mode == 'forecast':
            end_date = self.simulation.time_now
        else:
            end_date = self.simulation.time_end + pd.Timedelta('1 day')

        # Create dataframe with datetime index
        temps = self._initialize_datetime_df(begin_date, end_date, '1D').tz_localize(None)

        # Loop through NOAA station IDs
        for n, ID in enumerate(IDs):
            try:
                station = nc.Station(ID) # Connect to station
                # Request tide predictions
                station_temp = station.get_data(
                    begin_date=begin_date.strftime('%Y%m%d %H:%M'),
                    end_date=end_date.strftime('%Y%m%d %H:%M'),
                    product="water_temperature",
                    interval='h',
                    units=config.units,
                    time_zone="gmt")
            except:
                if self.simulation.verbose:
                    print('Failed to connect to station %s; skipping' % ID)
                continue

            # Get rid of columns that aren't "value" (v), rename column to station ID
            station_temp = station_temp[['v']].rename(
                columns={'v': ID})
            # Resample to daily average
            temps = temps.join(station_temp.resample('D').mean())

        if self.simulation.verbose:
            print("Temperature downloaded from NOAA stations %s" % IDs)
        if save:
            # Save to data folder
            basename = 'NOAA_temp_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                                end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,'OBS',basename)
            if overwrite is True or not os.path.exists(filename):
                temps.to_csv(filename, index_label='datetime')
            else:
                temps = self._append_existing_df(filename, temps)
        if output:
            return temps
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

    def _compare_data_inventory(self, station, sim_time_start, sim_time_end):
        """
        TODO: This function does not currently work correctly
        
        Check tidal station's data inventory to see if water level data overlaps
        with simulation window. Used to save time in get_NOAA_waterlevels by
        skipping stations with no data.
        If the data_inventory attribute isn't available, defaults to True
        """
        for product in ['Verified 6-Minute Water Level',
                        'Verified Hourly Height Water Level']:
            try:
                date_range = station.data_inventory[product]
                start_date = pd.to_datetime(date_range['start_date']).tz_localize('UTC')
                end_date = pd.to_datetime(date_range['end_date']).tz_localize('UTC')

                if sim_time_start < end_date and sim_time_end > start_date:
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
        """
        station_info, _ = waterdata.get_monitoring_locations(
            monitoring_location_id=f"USGS-{ID}",
            skip_geometry=False,
        )

        geometry = station_info.iloc[0]["geometry"]

        # Water Data API returns a Shapely Point.
        longitude = geometry.x
        latitude = geometry.y

        return latitude, longitude

    def _get_streamflow(self,
                        IDs,
                        save=True,
                        output=False,
                        overwrite=False,
                        **kwargs):
        """
        For a list of USGS gage IDs, download daily discharge corresponding
        to date range for a given Simulation object.

        **Inputs**
            IDs (list of str) : List of USGS gage IDs from
                which to download data.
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
        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start - pd.Timedelta('3 days')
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
            filt_unavailable = True

            # Build Water Data API time range
            time_range = (
                f"{begin_date.strftime('%Y-%m-%d')}T00:00:00Z/"
                f"{end_date.strftime('%Y-%m-%d')}T23:59:59Z"
            )

            suffix = "R"

            # Try tidally filtered discharge first
            if config.prefer_filtered_Q:
                try:
                    filtered, _ = waterdata.get_daily(
                        monitoring_location_id=f"USGS-{ID}",
                        parameter_code="72137",
                        statistic_id="00003",
                        time=time_range,
                        skip_geometry=True,
                    )

                    if not filtered.empty:
                        gage_flow = filtered
                        suffix = "F"
                        filt_unavailable = False

                except Exception as error:
                    raise RuntimeError(
                        "USGS Water Data filtered-discharge request failed "
                        f"for station {ID}, parameter 72137, "
                        f"time range {time_range}"
                    ) from error

            # Fall back to raw discharge
            if filt_unavailable or not config.prefer_filtered_Q:
                gage_flow, _ = waterdata.get_daily(
                    monitoring_location_id=f"USGS-{ID}",
                    parameter_code="00060",
                    statistic_id="00003",
                    time=time_range,
                    skip_geometry=True,
                )

            # No data available
            if gage_flow.empty:
                continue

            # Convert timestamps and values
            gage_flow["time"] = pd.to_datetime(
                gage_flow["time"],
                utc=True,
            )

            gage_flow["value"] = pd.to_numeric(
                gage_flow["value"],
                errors="coerce",
            )

            # Convert to BAYCAST format
            series = (
                gage_flow.set_index("time")["value"]
                .sort_index()
                .tz_localize(None)
                .rename(ID + suffix)
            )

            # Filter obvious instrument errors
            series[series < -1e3] = np.nan
            series[series > 1e7] = np.nan

            # Join into combined dataframe
            flows = flows.join(series)

        if config.units == 'metric':
            flows *= 0.028316847 # Convert from cfs to m3/s
        if self.simulation.verbose:
            print("Discharge downloaded from USGS stations %s" % IDs)
        if save:
            # Save to data folder
            basename = 'USGS_flow_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                                end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,'OBS',basename)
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
        to date range for a given Simulation object.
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
        begin_date = self.simulation.time_start - pd.Timedelta('1 day')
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
        
        if config.units == 'metric':
            waterlevels *= 0.3048 # Convert from ft to m
        if self.simulation.verbose:
            print("Water level downloaded from USGS station %s" % IDs)
        if save:
            # Save to data folder
            basename = 'USGS_wse_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                               end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,'OBS',basename)
            if overwrite is True or not os.path.exists(filename):
                waterlevels.to_csv(filename, index_label='datetime')
            else:
                waterlevels = self._append_existing_df(filename, waterlevels)
        if output:
            return waterlevels
        else:
            return

    def _get_temp(self,
                  IDs,
                  save=True,
                  output=False,
                  overwrite=False,
                  **kwargs):
        """
        For a given USGS gage ID, download temperatures corresponding
        to date range for a given Simulation object. Automatically returns a daily average.

        **Inputs**
            IDs (list of str) : List of USGS gage IDs from
                which to download data.
            save (bool) : Whether to save the downloaded water level data in
                .csv format to the relevant data folder. Default False.
            output (bool) : Whether to return the water level data after the
                function call. Default True.
            overwrite (bool) : If save is True, this flag will determines
                whether we overwrite any data already saved on disk.
        **Outputs**
            temps (pandas.Dataframe) : Temperature observations.
                Only returned if output flag is True.
        """
        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start - pd.Timedelta('3 days')
        if self.simulation.simulation_mode == 'forecast':
            end_date = self.simulation.time_now
            end = None # No need to specify
        else:
            end_date = self.simulation.time_end + pd.Timedelta('1 day')
            end = end_date.strftime('%Y-%m-%d')
        # Create dataframe with datetime index
        temps = self._initialize_datetime_df(begin_date, end_date, freq='1D').tz_localize(None)
        
        if config.units == 'metric':
            paramCd = '00010' # degC
        else:
            paramCd = '00011' # degF

        # Loop through USGS gage IDs
        for n, ID in enumerate(IDs):
            # Match the legacy NWIS request boundary: a date-only start
            # was interpreted as midnight in the station's Central time.
            # Convert that local midnight to UTC, including DST, before
            # requesting continuous observations from Water Data.
            begin_utc = (
                begin_date.tz_localize(None)
                .tz_localize("America/Chicago")
                .tz_convert("UTC")
            )
            time_range = (
                f"{begin_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}/"
                f"{end_date.strftime('%Y-%m-%d')}T23:59:59Z"
            )

            # Download continuous temperature from Water Data API
            tdata, _ = waterdata.get_continuous(
                monitoring_location_id=f"USGS-{ID}",
                parameter_code=paramCd,
                time=time_range,
            )

            # Skip unavailable stations
            if tdata.empty:
                continue

            # Preserve legacy NWIS behavior by using the first temperature
            # time series returned instead of averaging multiple sensors.
            first_time_series_id = tdata["time_series_id"].dropna().iloc[0]
            tdata = tdata.loc[
                tdata["time_series_id"] == first_time_series_id
            ].copy()

            # Convert timestamps and values
            tdata["time"] = pd.to_datetime(
                tdata["time"],
                utc=True,
            )

            tdata["value"] = pd.to_numeric(
                tdata["value"],
                errors="coerce",
            )

            # Ensure one reading per timestamp before daily averaging.
            tdata = tdata.drop_duplicates(subset="time", keep="first")

            # Convert to a daily-average temperature series
            series = (
                tdata.set_index("time")["value"]
                .sort_index()
                .tz_localize(None)
                .resample("D")
                .mean()
                .to_frame(name=ID)
            )

            # Add to combined dataframe
            temps = temps.join(series)

        if self.simulation.verbose:
            print("Temperature downloaded from USGS station %s" % IDs)
        if save:
            # Save to data folder
            basename = 'USGS_temp_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                                end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,'OBS',basename)
            if overwrite is True or not os.path.exists(filename):
                temps.to_csv(filename, index_label='datetime')
            else:
                temps = self._append_existing_df(filename, temps)
        if output:
            return temps
        else:
            return

    def get_monthly_mean(self, IDs, variable='streamflow'):
        """
        Function for computing the historical monthly average of a
        given variable at a station. Used for gap-filling.
        
        **Inputs**
            IDs (str or list) : USGS Station IDs
            variable (str) : alias for streamflow or temperature
        **Outputs**
            Pandas series of the long-term monthly mean of that variable
        """
        variable = variable.replace('_','').lower()
        monthly_mean = pd.DataFrame(index=np.arange(1,13)) # initialize
        for ID in IDs:
            # If variable is discharge, compute monthly mean
            if variable in ['q','flow','streamflow','discharge']:
                get_00060 = True # flag
                if config.prefer_filtered_Q:
                    # Check for tidally filtered product
                    try:
                        df,_ = nwis.get_stats(
                            sites=ID, parameterCd='72137', statReportType='monthly', statTypeCd='mean')
                        if not df.empty:
                            get_00060 = False # If successful, don't download other product
                    except:
                        pass
                # If flag didn't get updated, download normal Q instead
                if get_00060:
                    df,_ = nwis.get_stats(
                        sites=ID, parameterCd='00060', statReportType='monthly', statTypeCd='mean')
                # Compute monthly mean and convert from cfs to m3/s
                monthly_mean[ID] = df.groupby('month_nu')['mean_va'].mean()*0.028316847
            # If variable is temperature, compute monthly mean
            elif variable in ['t','temp','temperature','watertemp','watertemperature']:
                df,_ = nwis.get_stats(
                    sites=ID, parameterCd='00010', statReportType='monthly', statTypeCd='mean')
                monthly_mean[ID] = df.groupby('month_nu')['mean_va'].mean()
            else:
                print('Variable not recognized, only works for streamflow or temperature')
                return
        return monthly_mean

#---------------------------------------------
# IBWC Gages
#---------------------------------------------
class _IBWC(DataSource):
    """
    Child data_source class for International Boundary and Water Commission datasets
    """
    def __init__(self, simulation=None, **kwargs):
        """
        Initialize a IBWC object
        """
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)
        # Initialize DataSource
        super().__init__(simulation)

        self.base_url = r'https://waterdata.ibwc.gov/AQWebportal/Export/DataSet?DataSet={variable}%40{ID}'+\
            '&Calendar=CALENDARYEAR&DateRange=EntirePeriodOfRecord&UnitID=128&Conversion=Aggregate'+\
            '&IntervalPoints=Daily&ApprovalLevels=False&Qualifiers=False&Step=1&ExportFormat=csv&Compressed=False'+\
            '&RoundData=True&GradeCodes=False&InterpolationTypes=False&Timezone=0&_=1746569469775'

        self.var_names = {
            'flow' : 'Discharge.Daily%20Rounded',
            'wse' : 'Stage.Historic%20Daily'
        }

    def get_station_coordinates(self, ID):
        """
        Function will return the lat,lon coordinates of a IBWC gage ID
        **Station locations accessed via USGS database**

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
                        IDs,
                        save=True,
                        output=False,
                        overwrite=True,
                        **kwargs):
        """
        For a list of IBWC gage IDs, download daily discharge. Automatically
        downloads entire time series.

        **Inputs**
            IDs (list of str) : List of IBWC gage IDs from
                which to download data.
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
        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start - pd.Timedelta('3 days')
        if self.simulation.simulation_mode == 'forecast':
            end_date = self.simulation.time_now
        else:
            end_date = self.simulation.time_end + pd.Timedelta('1 day')
        # Create dataframe with datetime index
        flows = self._initialize_datetime_df(begin_date, end_date, freq='1D').tz_localize(None)

        # Loop through IBWC gage IDs
        for n, ID in enumerate(IDs):
            # Request streamflow
            url = self._url_constructor('flow',ID)
            gage_flow = pd.read_csv(url, encoding='unicode_escape', header=4)
            
            # Reformat the file a bit
            gage_flow = gage_flow.iloc[:-1] # Delete disclaimer in last row
            gage_flow.index = pd.to_datetime(gage_flow[gage_flow.keys()[0]])
            gage_flow = gage_flow[[gage_flow.keys()[-1]]]
            gage_flow = gage_flow.rename(columns={gage_flow.keys()[0]: ID+'R'})
            # Filter out obvious instrument errors
            gage_flow[gage_flow < 0] = np.nan
            gage_flow[gage_flow > 100000] = np.nan
            # Save into combined dataframe
            flows = flows.join(gage_flow.tz_localize(None))

        if self.simulation.verbose:
            print("Discharge downloaded from IBWC stations %s" % IDs)
        if save:
            # Save to data folder
            basename = 'IBWC_flow_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                                end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,'OBS',basename)
            if overwrite is True or not os.path.exists(filename):
                flows.to_csv(filename, index_label='datetime')
            else:
                flows = self._append_existing_df(filename, flows)
        if output:
            return flows
        else:
            return

    def _url_constructor(self, variable, ID):
        """
        Construct server URL for IBWC timeseries data.
        Optional variables are flow and wse.
        """
        url = self.base_url.format(
            variable = self.var_names[variable],
            ID = ID
        )
        return fr"{url}"

#----------------------------------------------
# North American Mesoscale (NAM) Wind Forecasts
#----------------------------------------------
class _NAM(DataSource):
    """
    Child data_source class for NAM model datasets
    """
    def __init__(self, simulation=None, **kwargs):
        """
        Initialize a NAM object
        """
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)

        self.servers = [
            r'https://thredds.ucar.edu/thredds/ncss/grid/grib/NCEP/NAM/CONUS_12km/conduit/Best?', # forecast run collection
            r'https://tds.scigw.unidata.ucar.edu/thredds/ncss/grid/grib/NCEP/NAM/CONUS_12km/conduit/Best?' # forecast run collection
        ]

        self.var_names = {
            'uwind' : 'u-component_of_wind_height_above_ground',
            'vwind' : 'v-component_of_wind_height_above_ground',
            'stmp' : 'Temperature_surface',
            'prmsl' : 'MSLP_Eta_model_reduction_msl',
            'spfh' : 'Specific_humidity_height_above_ground',
            'prate' : 'Precipitation_rate_surface',
            'dlwrf' : 'Downward_Long-Wave_Radp_Flux_surface',
            'dswrf' : 'Downward_Short-Wave_Radiation_Flux_surface'
        }

        # Initialize DataSource
        super().__init__(simulation)

    def _get_met(self,
                 save=True,
                 output=False,
                 **kwargs):
        """
        Download NAM meteorological forecast corresponding to the dates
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
        filename_raw = os.path.join(self.simulation._datadir,'NCEP','NAM_met_r.nc')
        for idx in range(len(self.servers)):
            try:
                # Download file from THREDDS
                url = self._url_constructor(idx)
                urllib.request.urlretrieve(url, filename_raw)
                break
            except:
                if self.simulation.verbose:
                    print('Request to NAM server failed, trying next option')
                continue
        else:
            raise Exception('All servers for NAM forecast download failed')

        # Rename file to include correct time window
        with xr.open_dataset(filename_raw) as xrds:
            time_name = xrds[self.var_names['uwind']].dims[0]
            xrds = xrds.rename({v: k for k, v in self.var_names.items()})
            first = xrds[time_name][0].dt.strftime('%Y%m%d').values
            last = xrds[time_name][-1].dt.strftime('%Y%m%d').values
            basename = 'NAM_met_%s_%s.nc' % (first, last)
            filename = os.path.join(self.simulation._datadir,'NCEP',basename)
            xrds.to_netcdf(filename)
        os.remove(filename_raw)

        if self.simulation.verbose:
            print("Meteorology downloaded from NAM")
        # save is by default true, output is disabled
        return

    def _url_constructor(self, server_idx=0):
        """Construct THREDDS server URL for NAM met data"""
        base_url = r'{server}var={vars}&north={north}&west={west}'+\
            '&east={east}&south={south}&horizStride=1'+\
            '&time=all&&&accept=netcdf3&addLatLon=true'

        bbox = self.simulation.get_bbox(buffer=1)
        bbox = [round(b) for b in bbox]

        # Recent servers just need locations and variables
        url = base_url.format(
            server = self.servers[server_idx],
            vars = '&var='.join(self.var_names.values()),
            west = bbox[0],
            east = bbox[1],
            south = bbox[2],
            north = bbox[3]
        )
        return fr"{url}"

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
            r'https://thredds.ucar.edu/thredds/ncss/grid/grib/NCEP/GFS/Global_0p25deg/Best?', # 0.25 degree forecast run collection
            r'https://tds.scigw.unidata.ucar.edu/thredds/ncss/grid/grib/NCEP/GFS/Global_0p25deg/Best?', # 0.25 degree forecast run collection
            r'https://thredds.rda.ucar.edu/thredds/ncss/grid/files/g/d084001/{yyyy}/{yyyy}{mmdd}/gfs.0p25.{yyyy}{mmdd}{run_hr}.f{frc_hr}.grib2?' # long-term storage
        ]

        # Base names remain unchanged for the dated archive workflow.
        self.var_names = {
            'uwind' : 'u-component_of_wind_height_above_ground',
            'vwind' : 'v-component_of_wind_height_above_ground',
            'stmp' : 'Temperature_surface',
            'prmsl' : 'MSLP_Eta_model_reduction_msl',
            'spfh' : 'Specific_humidity_height_above_ground',
            'prate' : 'Precipitation_rate_surface',#'Precipitation_rate_surface_Mixed_intervals_Average',
            'dswrf' : 'Downward_Short-Wave_Radiation_Flux_surface_Mixed_intervals_Average',
            'dlwrf' : 'Downward_Long-Wave_Radp_Flux_surface_Mixed_intervals_Average'
        }

        # The two rolling GFS hosts currently expose different generated
        # radiation variable names. Keep their request and rename mappings
        # separate, while using the same BAYCAST aliases after download.
        self.forecast_var_names = {
            0: {
                **self.var_names,
                'dswrf' : 'Downward_Shortwave_Radiation_Flux_surface_Mixed_intervals_Average',
                'dlwrf' : 'Downward_Longwave_Radiation_Flux_surface_Mixed_intervals_Average'
            },
            1: {
                **self.var_names,
                'dswrf' : 'Downward_Short-Wave_Radiation_Flux_surface_Mixed_intervals_Average',
                'dlwrf' : 'Downward_Long-Wave_Radp_Flux_surface_Mixed_intervals_Average'
            }
        }
        self.rad_suffixes = ['_Mixed_intervals_Average','_3_Hour_Average','_6_Hour_Average']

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
        starts_near_present = (self.simulation.time_now - self.simulation.time_start).days < 7
        ends_near_present = (self.simulation.time_now - self.simulation.time_end).days <= 7

        if not starts_near_present:
            self._get_archive_met()
        if ends_near_present:
            try:
                self._get_forecast_met(0)
            except:
                self._get_forecast_met(1)
        # save is by default true, output is disabled
        return

    def _get_forecast_met(self, server_idx=0,
                          **kwargs):
        """
        Download GFS meteorological data from short-term storage
        """
        first = (self.simulation.time_now - pd.to_timedelta('7 days')).normalize()
        last = (self.simulation.time_now + pd.to_timedelta('16 days')).normalize()

        basename_raw = 'GFS_met_%s_%s_r.nc' % (first.strftime('%Y%m%d'), last.strftime('%Y%m%d'))
        filename_raw = os.path.join(self.simulation._datadir,'NCEP',basename_raw)

        for i in range(config.download_attempts):
            try:
                # Download file from THREDDS
                url = self._url_constructor(server_idx)
                urllib.request.urlretrieve(url, filename_raw)
                break
            except:
                print('Request to GFS server %s failed, trying again in two minutes' % server_idx)
                time.sleep(120)
                continue
        else:
            raise RuntimeError('GFS download failed from server %s after multiple attempts' % server_idx)
        with xr.open_dataset(filename_raw) as xrds:
            forecast_names = self.forecast_var_names[server_idx]
            xrds = xrds.rename({v: k for k, v in forecast_names.items()})
            xrds.to_netcdf(filename_raw.replace('_r.nc','.nc'))
        os.remove(filename_raw)

        if self.simulation.verbose:
            print("Meteorology downloaded from GFS")
        return

    def _get_archive_met(self, **kwargs):
        """
        Download GFS meteorological data from long-term storage

        **Inputs**
            None expected. Data is saved by default, no outputs are returned.
        **Outputs**
            GFS_{variable}_{date}.nc (NetCDF) : Saves a NetCDF file for each
                variable (wse, u, v, temp, salinity) for each day of the simulation
        """
        from concurrent.futures import ThreadPoolExecutor

        # Use ThreadPoolExecutor to parallelize across variables
        with ThreadPoolExecutor(max_workers=8) as executor:
            executor.map(self._get_var, self.var_names.keys())

        # Merge individual variable files
        files = glob.glob(os.path.join(self.simulation._datadir,'NCEP','GFS_*_*_*.nc'))
        with xr.open_mfdataset(files, data_vars='minimal', decode_cf=False, compat='override') as xrds:
            filename_merged = files[0].replace(files[0].split('_')[-3],'met')
            xrds.to_netcdf(filename_merged)
        [os.remove(f) for f in files] # Delete individual files
        
        if self.simulation.verbose:
            print("Meteorology downloaded from GFS")
        return

    def _get_var(self, variable, **kwargs):
        """
        Download GFS meteorological data from long-term storage
        """
        # Figure out date range for which we want data
        begin_date = (self.simulation.time_start - pd.Timedelta('1 day')).normalize()
        end_date = min(self.simulation.time_now - pd.Timedelta('4 days'),
                       self.simulation.time_end).normalize()

        dti = self._initialize_datetime_df(begin_date, end_date, freq="3h")
        files = []

        for dt in dti.index:
            basename_raw = 'GFS_%s_%s.nc' % (variable, dt.strftime('%Y%m%df%H'))
            filename_raw = os.path.join(self.simulation._datadir,'NCEP',basename_raw)
            for i in range(config.download_attempts):
                try:
                    # Download file from THREDDS
                    url = self._url_constructor(2, variable, dt)
                    urllib.request.urlretrieve(url, filename_raw)
                    files.append(filename_raw)
                    break
                except:
                    if self.simulation.verbose:
                        print('GFS download failed for for time %s' % dt)
                        print('Trying again in 30 seconds')
                    time.sleep(30)
                    continue

        # Merge into one dataset
        if variable not in ['dlwrf','dswrf']:
            with xr.open_mfdataset(files, data_vars='minimal', preprocess=self._rename_time) as xrds:
                xrds = xrds.rename({self.var_names[variable]: variable})
                basename_merged = 'GFS_%s_%s_%s.nc' % (variable, dti.index[0].strftime('%Y%m%d'),
                                                       dti.index[-1].strftime('%Y%m%d'))
                filename_merged = os.path.join(self.simulation._datadir,'NCEP',basename_merged)
                xrds.to_netcdf(filename_merged)
        else:
            with xr.open_mfdataset(files, data_vars='minimal', preprocess=self._rename_rad) as xrds:
                basename_merged = 'GFS_%s_%s_%s.nc' % (variable, dti.index[0].strftime('%Y%m%d'),
                                                       dti.index[-1].strftime('%Y%m%d'))
                filename_merged = os.path.join(self.simulation._datadir,'NCEP',basename_merged)
                xrds.to_netcdf(filename_merged)
        [os.remove(f) for f in files] # Delete individual files
        return

    def _rename_rad(self, ds):
        """Pre-processing function for correcting the multiple possible names for radiation variables"""
        ds = self._rename_time(ds, 'time2')
        for suffix in self.rad_suffixes:
            for variable in ['dlwrf','dswrf']:
                try:
                    ds = ds.rename({
                        self.var_names[variable].replace(self.rad_suffixes[0], suffix) :
                        variable
                    })
                except:
                    pass
        return ds

    def _url_constructor(self, server_idx=0, variable=None, date=None):
        """Construct THREDDS server URL for GFS met data"""
        base_url = r'{server}var={vars}&north={north}&west={west}'+\
            '&east={east}&south={south}&horizStride=1'+\
            '&time=all&&&accept=netcdf3&addLatLon=true'

        bbox = self.simulation.get_bbox(buffer=1)
        bbox = [round(b) for b in bbox]

        if server_idx < 2:
            # Recent servers use host-specific generated radiation names.
            server = self.servers[server_idx]
            var = '&var='.join(self.forecast_var_names[server_idx].values())
        else:
            # Archive server also needs datetime specified throughout
            run_hr, frc_hr = divmod(date.hour,6)
            if variable not in ['dlwrf','dswrf']:
                var = self.var_names[variable]
            else:
                if frc_hr == 3:
                    var = self.var_names[variable].replace(self.rad_suffixes[0], self.rad_suffixes[1])
                elif run_hr != 0:
                    run_hr -= 1
                    frc_hr += 6
                    var = self.var_names[variable].replace(self.rad_suffixes[0], self.rad_suffixes[2])
                else:
                    date -= pd.to_timedelta('1D')
                    run_hr = 3
                    frc_hr = 6
                    var = self.var_names[variable].replace(self.rad_suffixes[0], self.rad_suffixes[2])
            server = self.servers[server_idx].format(
                yyyy = date.strftime('%Y'),
                mmdd = date.strftime('%m%d'),
                run_hr = str(run_hr*6).zfill(2),
                frc_hr = str(frc_hr).zfill(3)
            )
        
        url = base_url.format(
            server = server,
            vars = var,
            west = bbox[0],
            east = bbox[1],
            south = bbox[2],
            north = bbox[3]
        )
        return fr"{url}"

#--------------------------------------------------------------
# Global Data Assimilation System (GDAS) Meterological Analysis
#--------------------------------------------------------------
class _GDAS(DataSource):
    """
    Child data_source class for GDAS model datasets
    """
    def __init__(self, simulation=None, **kwargs):
        """
        Initialize a GDAS object
        """
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)

        self.server = r'https://thredds.rda.ucar.edu/thredds/ncss/grid/files/g/d084004/{yyyy}/{yyyy}{mm}/gdas1.sflux.{yyyy}{mm}{dd}{run_hr}.f{frc_hr}.grib2?' # long-term storage

        self.var_names = {
            # 'uwind' : 'u-component_of_wind_height_above_ground',
            # 'vwind' : 'v-component_of_wind_height_above_ground',
            # 'stmp' : 'Temperature_surface',
            # 'prmsl' : 'Pressure_surface',
            # 'spfh' : 'Specific_humidity_height_above_ground',
            'dlwrf' : 'Downward_Short-Wave_Radiation_Flux_surface',
            'dswrf' : 'Downward_Long-Wave_Radp_Flux_surface'
        } # Commented variables are available, but shouldn't be needed. No precipitation product

        # Initialize DataSource
        super().__init__(simulation)

    def _get_met(self,
                 save=True,
                 output=False,
                 **kwargs):
        """
        Download GDAS meteorological forecast corresponding to the dates
        of a simulation. Used as a backup for GFS radiation products, which is
        not available from the long-term storage.

        **Inputs**
            save (bool) : Whether to save the downloaded meteorology data in
                to the relevant data folder. Default True
            output (bool) : Whether to return the meteorology data after the
                function call. Default False.
        **Outputs**
            sflux_rad_*.nc (NetCDF) : Saves a SCHISM-formatted NetCDF file
                containing downward shortwave and longwave radiation.
        """
        # Figure out date range for which we want data
        begin_date = (self.simulation.time_start - pd.Timedelta('1 day')).normalize()
        # max(self.simulation.time_now - pd.Timedelta('62 days'),
                         # self.simulation.time_start - pd.Timedelta('1 day')).normalize()
        end_date = (self.simulation.time_now - pd.Timedelta('6 days')).normalize()

        dti = self._initialize_datetime_df(begin_date, end_date, freq="3h")
        files = []

        for dt in dti.index:
            basename_raw = 'GDAS_met_%s_r.nc' % dt.strftime('%Y%m%df%H')
            filename_raw = os.path.join(self.simulation._datadir,'NCEP',basename_raw)
            for i in range(3):
                try:
                    # Download file from THREDDS
                    url = self._url_constructor(dt)
                    urllib.request.urlretrieve(url, filename_raw)
                    files.append(filename_raw.replace('_r.nc','.nc'))
                    break
                except:
                    if self.simulation.verbose:
                        print('Request to GDAS server failed')
                    print('GDAS download failed for for time %s' % dt)
                    print('Trying again in 30 seconds')
                    time.sleep(30)
                    continue
            # Fix time-axis name to be consistent across downloads
            with xr.open_dataset(filename_raw) as xrds:
                time_name = xrds[self.var_names['dlwrf']].dims[0]
                if time_name != 'time':
                    xrds = xrds.rename_dims({time_name : 'time'}
                              ).rename_vars({time_name : 'time'})
                xrds.to_netcdf(filename_raw.replace('_r.nc','.nc'))
            os.remove(filename_raw)

        # Merge into one dataset
        with xr.open_mfdataset(files, data_vars='minimal') as xrds:
            basename_merged = 'GDAS_met_%s_%s.nc' % (dti.index[0].strftime('%Y%m%d'),
                                                     dti.index[-1].strftime('%Y%m%d'))
            filename_merged = os.path.join(self.simulation._datadir,'NCEP',basename_merged)
            xrds.to_netcdf(filename_merged)
        [os.remove(f) for f in files] # Delete individual files

        if self.simulation.verbose:
            print("Meteorology downloaded from GDAS")
        # save is by default true, output is disabled
        return

    def _url_constructor(self, date=None):
        """Construct THREDDS server URL for GDAS met data"""
        base_url = r'{server}var={vars}&north={north}&west={west}'+\
            '&east={east}&south={south}&horizStride=1'+\
            '&time=all&&&accept=netcdf3&addLatLon=true'

        bbox = self.simulation.get_bbox(buffer=1)
        bbox = [round(b) for b in bbox]

        # Archive server also needs datetime specified throughout
        run_hr, frc_hr = divmod(date.hour,6)
        url = base_url.format(
            server = self.server.format(
                yyyy = date.strftime('%Y'),
                mm = date.strftime('%m'),
                dd = date.strftime('%d'),
                run_hr = str(run_hr*6).zfill(2),
                frc_hr = str(frc_hr).zfill(2)
            ),
            vars = '&var='.join(self.var_names.values()),
            west = bbox[0],
            east = bbox[1],
            south = bbox[2],
            north = bbox[3]
        )
        return fr"{url}"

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

    def _get_met(self, **kwargs):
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
        from concurrent.futures import ThreadPoolExecutor

        # Use ThreadPoolExecutor to parallelize across variables
        with ThreadPoolExecutor(max_workers=8) as executor:
            executor.map(self._get_var, self.var_names)

        if self.simulation.verbose:
            print("Meteorology downloaded from NARR")
        # save is by default true, output is disabled
        return

    def _get_var(self, var, **kwargs):
        """
        Download NARR meteorological reanalysis variable corresponding to the dates
        of a simulation.

        **Inputs**
            var (str) : Variable to be requested (iterated over self.var_names)
        **Outputs**
            sflux_air_3.*.nc (NetCDF) : Saves a SCHISM-formatted NetCDF file
                containing wind velocity, pressure, specific humidity, and
                temperature.
            sflux_prc_3.*.nc (NetCDF) : Saves a SCHISM-formatted NetCDF file
                containing precipitation.
            sflux_rad_3.*.nc (NetCDF) : Saves a SCHISM-formatted NetCDF file
                containing downward shortwave and longwave radiation.
        """
        basename_raw = 'NARR_{var}_{first}_{last}.nc'
        filename_raw = os.path.join(self.simulation._datadir,'NARR',basename_raw)

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start #- pd.Timedelta('1 day')
        if self.simulation.simulation_mode == 'forecast':
            end_date = self.simulation.time_now
        else:
            end_date = self.simulation.time_end + pd.Timedelta('1 day')

        # Requests need to be less than ~4 months, and from the same year
        if (end_date-begin_date < pd.Timedelta('100 days')) and (end_date.year==begin_date.year):
            date_requests = [(begin_date.strftime('%Y-%m-%dT%H:%M:%SZ'),
                              end_date.strftime('%Y-%m-%dT%H:%M:%SZ'))]
        else:
            # If we can't get it all in one, break up into 3-month segments
            # Generate list of dates every quarter
            dti = pd.date_range(
                start=pd.to_datetime('%s-01-01 00:00:00' % begin_date.year),
                end=pd.to_datetime('%s-01-01 00:00:00' % (int(end_date.year)+1)),
                freq='Q', tz='UTC'
            )
            # Remove any outside the window
            dti = dti[(dti>=begin_date) & (dti<=end_date)]
            # Add one day to align with start of quarters
            dti = [begin_date] + [d+pd.to_timedelta('1 day') for d in dti] + [end_date]
            dti = [d.strftime('%Y-%m-%dT%H:%M:%SZ') for d in dti] # Format strings
            # Make into a list of (begin,end) tuples
            date_requests = [(dti[n-1], dti[n]) for n in range(1,len(dti))]

        for n, date_range in enumerate(date_requests):
            for i in range(3):
                try:
                    # Download file from THREDDS
                    filename_var = filename_raw.format(var=var,
                        first=date_range[0][:10].replace('-',''),
                        last=date_range[1][:10].replace('-',''))
                    url = self._url_constructor(self.var_names[var], date_range)
                    urllib.request.urlretrieve(url, filename_var)
                    break
                except:
                    print('NARR download failed for variable %s and date range %s' % (var, date_range))
                    print('Trying again in 30 seconds')
                    time.sleep(30)
                    continue
            else:
                raise RuntimeError('NARR download failed after multiple attempts')
        # save is by default true, output is disabled
        return

    def _url_constructor(self, variable, date_range, server_idx=0):
        """Construct THREDDS server URL for NARR met data"""
        base_url = '{server}/{var_level}.{year}.nc?var={var}'+\
            '&var=lat&var=lon&north={north}&west={west}&east={east}&south={south}&horizStride=1'+\
            '&time_start={time_start}&time_end={time_end}&&&accept=netcdf3'

        bbox = self.simulation.get_bbox(buffer=1)
        bbox = [round(b) for b in bbox]

        url = base_url.format(
            server = self.servers[server_idx],
            var_level = variable,
            year = date_range[0][0:4],
            var = variable.split('.')[0],
            west = bbox[0],
            east = bbox[1],
            south = bbox[2],
            north = bbox[3],
            time_start = date_range[0],
            time_end = date_range[1]
        )
        return fr"{url}"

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

        # Recent aggregation product only available for last ~9 days
        agg_available = pd.to_datetime('now', utc=True) - pd.to_timedelta('9 days')

        self.servers = [
            {'first':agg_available.strftime('%Y-%m-%d'),
             'last':'2100-01-01',
             'server':r'https://ncss.hycom.org/thredds/ncss/FMRC_ESPC-D-V02_all/FMRC_ESPC-D-V02_all_best.ncd?'},
            {'first':'2024-08-10',
             'last':agg_available.strftime('%Y-%m-%d'),
             'server':r'https://ncss.hycom.org/thredds/ncss/ESPC-D-V02/{abv}/{yyyy}?'},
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

        # Variable names used by HYCOM
        self.var_names = {
            'wse' : 'surf_el',
            'u' : 'water_u',
            'v' : 'water_v',
            'temp' : 'water_temp',
            'salinity' : 'salinity'
        }
        # Abbreviations used in URL
        self.var_abv = {'wse':'ssh', 'u':'u3z','v':'v3z','temp':'t3z','salinity':'s3z'}
        # Time axis names for each variable
        self.time_names = {
            'wse' : 'time_1hr',
            'u' : 'time_3hr',
            'v' : 'time_3hr',
            'temp' : 'time_3hr',
            'salinity' : 'time_3hr'
        }

    def _get_ocean(self, **kwargs):
        """
        Download HYCOM oceanographic model outputs corresponding to the dates
        of a simulation. Wrapper for _get_var that distributes requests across
        multiple threads.

        **Inputs**
            None expected. Data is saved by default, no outputs are returned.
        **Outputs**
            HYCOM_{variable}_{date}.nc (NetCDF) : Saves a NetCDF file for each
                variable (wse, u, v, temp, salinity) for each day of the simulation
        """
        from concurrent.futures import ThreadPoolExecutor

        # Use ThreadPoolExecutor to parallelize across variables
        with ThreadPoolExecutor(max_workers=5) as executor:
            executor.map(self._get_var, self.var_names)

        if self.simulation.verbose:
            print("Oceanography downloaded from HYCOM")
        # save is by default true, output is disabled
        return

    def _get_var(self, var, **kwargs):
        """
        Helper function to request datasets in parallel across multiple threads

        **Inputs**  
            var (str) : The variable to be requested (iterable of self.var_names)
        **Outputs**
            {variable}_HYCOM_{date}.nc (NetCDF) : Saves a NetCDF file for specified
                variable (wse, u, v, temp, salinity) for each day of the simulation
        """
        basename_raw = 'HYCOM_{var}_{date}_r.nc'
        filename_raw = os.path.join(self.simulation._datadir,'HYCOM',basename_raw)

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start - pd.Timedelta('1 day')
        end_date = self.simulation.time_end # + pd.Timedelta('1 day')

        days = self._initialize_datetime_df(begin_date, end_date, freq="1D")

        for day in days.index:
            # Filename for new file
            filename_var = filename_raw.format(var=var, date=day.strftime('%Y%m%d'))
            if os.path.exists(filename_var.replace('_r.nc','.nc')) and ((self.simulation.time_now-day).days>1):
                continue # If we already have it, skip download
            # Otherwise, download file from THREDDS
            url = self._url_constructor(var, day)
            for i in range(config.download_attempts):
                try:
                    # Attempt download
                    urllib.request.urlretrieve(url, filename_var)

                    # Fix time-axis name to be consistent across downloads
                    with xr.open_dataset(filename_var) as xrds:
                        time_name = xrds[self.var_names[var]].dims[0]
                        xrds = xrds.rename_dims({time_name : self.time_names[var]}
                                  ).rename_vars({time_name : self.time_names[var]})
                        xrds.to_netcdf(filename_var.replace('_r.nc','.nc'))

                    # Check whether conversion worked
                    if self._file_conversion_check(filename_var):
                        os.remove(filename_var) # Remove raw file
                        break
                    else:
                        os.remove(filename_var)
                        os.remove(filename_var.replace('_r.nc','.nc'))
                        raise FileNotFoundError('File conversion failed, trying again')
                except:
                    print('HYCOM download failed for variable %s on date %s' % (var, day))
                    print('Trying again in two minutes')
                    time.sleep(120)
                    continue
            else:
                print('HYCOM download failed for variable %s on day %s after multiple attempts' % (var, day.strftime('%Y-%m-%d')))
                try:
                    # If it completely failed, delete any bad files and see if we can interpolate
                    os.remove(filename_var)
                    os.remove(filename_var.replace('_r.nc','.nc'))
                except:
                    pass
        return

    def _url_constructor(self, variable, date):
        """
        Construct THREDDS server URL for HYCOM ocean data
        Can only handle one day and one variable at a time
        """
        base_url = r'{server}var={variable}' + \
            '&north={north}&west={west}&east={east}&south={south}' +\
            '&disableProjSubset=on&horizStride=1' + \
            '&time_start={day_start}T00%3A00%3A00Z&time_end={day_end}T23%3A00%3A00Z' + \
            '&addLatLon=true&accept=netcdf'

        day = pd.to_datetime(date)
        # If it's NYE, extend the request to catch missing data for the year change
        if (day.month==12) and (day.day==31):
            day_end = day + pd.to_timedelta('1 day')
        else:
            day_end = day
        bbox = self.simulation.get_bbox(buffer=1)
        bbox = [round(b) for b in bbox]

        for server in self.servers:
            if (day >= pd.to_datetime(server['first'], utc=True)) \
                & (day <= pd.to_datetime(server['last'], utc=True)):

                if 'yyyy' in server['server']:
                    formatted_server = server['server'].format(
                        yyyy = day.strftime('%Y'),
                        abv = self.var_abv[variable]
                    )
                else:
                    formatted_server = server['server']
                
                url = base_url.format(
                    server = formatted_server,
                    variable = self.var_names[variable],
                    west = bbox[0],
                    east = bbox[1],
                    south = bbox[2],
                    north = bbox[3],
                    day_start = day.strftime('%Y-%m-%d'),
                    day_end = day_end.strftime('%Y-%m-%d')
                )
                return fr"{url}"
        else:
            if self.simulation.verbose:
                print('No server available for the requested date')
            return None

    def _file_conversion_check(self, filename_var):
        """Checks to make sure that HYCOM file was correctly converted from {date}_r.nc to {date}.nc"""
        if os.path.getsize(filename_var.replace('_r.nc','.nc')) > 10:
            return True
        else:
            return False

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
        
        self.server = r'https://nomads.ncep.noaa.gov/pub/data/nccf/com/nwm/prod/nwm.{yyyymmdd}/medium_range_blend/nwm.t{init}z.medium_range_blend.channel_rt.f{frc_hr}.conus.nc'
        
        # Initialize DataSource
        super().__init__(simulation)

    def _get_streamflow(self,
                        IDs,
                        save=True,
                        output=False,
                        overwrite=False,
                        **kwargs):
        """
        For a list of NWM stream IDs, download daily discharge corresponding
        to date range for a given Simulation object.

        **Inputs**
            IDs (list of str) : List of NWM stream IDs for
                which to download data.
            save (bool) : Whether to save the downloaded inflow data in
                .csv format to the relevant data folder. Default True
            output (bool) : Whether to return the inflow data after the
                function call. Default False.
            overwrite (bool) : If save is True, this flag will determines
                whether we overwrite any data already saved on disk.
        **Outputs**
            flows (pandas.Dataframe) : Daily discharge forecasts.
                Only returned if output flag is True.
        """
        # Figure out date range for which we want data
        begin_date = self.simulation.time_now.normalize().tz_localize(None) - pd.Timedelta('1 day')
        end_date = min(
            self.simulation.time_end.normalize()+pd.Timedelta('1 day'),
            self.simulation.time_now.normalize()+pd.Timedelta('10 days')
        ).tz_localize(None)

        flows_hrly = self._initialize_datetime_df(
            begin_date, end_date, "1h").tz_localize(None)
        flows_hrly[IDs] = np.nan # initialize columns as stream IDs

        for datetime in flows_hrly.index:
            url = self._url_constructor(datetime) # generate url for timeslice
            try:
                # Request data through xarray
                ds = xr.open_dataset(url, engine='h5netcdf')
            except:
                print('NWM forecast download failed for datetime %s' % datetime.strftime('%Y%m%d-%H'))
                continue
            flows_hrly.loc[datetime] = ds.sel(feature_id=IDs).streamflow.values # Save into dataframe

        # Compute daily avergae flow
        flows_daily = self._initialize_datetime_df(
            begin_date, end_date, "1D").tz_localize(None)
        flows_daily[IDs] = flows_hrly.groupby(flows_hrly.index.date).mean() # units = m3/s

        if self.simulation.verbose:
            print("Discharge forecasts successfully downloaded from National Water Model")
        if save:
            # Save to data folder
            basename = 'NWM_flow_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                               end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,'NWM',basename)
            if overwrite is True or not os.path.exists(filename):
                flows_daily.to_csv(filename, index_label='datetime')
            else:
                flows_daily = self._append_existing_df(filename, flows_daily)
        if output:
            return flows_daily
        else:
            return

    def _url_constructor(self, datetime):
        """
        Construct an appropriate NOMADS URL for NWM file matching the desired datetime
        
        **Inputs**
            datetime (pandas datetime) : Pandas datetime object matching the requested time
        **Outputs**
            An appropriate download URL for NOMADS NWM data
        """
        datetime = datetime.tz_localize('utc') # enforce timezone

        # basedate on nomads is either yesterday or today
        if datetime < self.simulation.time_now.normalize():
            basedate = self.simulation.time_now.normalize() - pd.Timedelta('1 day')
        else:
            basedate = self.simulation.time_now.normalize()

        # figure out most recent initialization for everything after present time
        init,_ = divmod(self.simulation.time_now.hour, 6)
        init_recent = self.simulation.time_now.normalize() + pd.to_timedelta((init-1)*6,'H')

        # determine best available initialization/forecast hour
        if datetime < init_recent:
            init,frc_hr = divmod(datetime.hour, 6)
            init = int(init*6)
            frc_hr = int(frc_hr)
        else:
            init = int(init_recent.hour)
            frc_hr = int((datetime-init_recent)/pd.Timedelta(hours=1))
        if frc_hr==0: # forecasts start at hour 1, use prev 006 forecast for hour 0
            if init==0:
                basedate -= pd.Timedelta('1 day') # fix date if this crosses midnight
            init = (init-6)%24
            frc_hr += 6

        # generate url
        url = self.server.format(
            yyyymmdd=basedate.strftime('%Y%m%d'),
            init=str(init).zfill(2),
            frc_hr=str(frc_hr).zfill(3)
        )
        return fr"{url}"

    def get_comid_from_gage(self, ID, verbose=config.verbose):
        """
        Function requests the National Water Model stream COMID co-located
        with the specified USGS gage. Useful for defining NWM inflow settings.

        **Inputs**
            ID (str) : USGS gage ID
            verbose (bool) : Whether to print out the COMID information
        **Outputs**
            Returns the COMID associated with that gage. 
        """
        nldi = r'https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-{gage}?f=json'
        response = requests.get(nldi.format(gage=ID))
        data = response.json()
        try:
            comid = data['features'][0]['properties']['comid']
            name = data['features'][0]['properties']['name']
            if verbose:
                print('Gage: %s, NWM: %s, %s' % (ID, comid, name))
        except:
            if verbose:
                print('Could not determine COMID for gage %s' % ID)
            pass
        return str(comid)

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

    def _get_temperature(self,
                         IDs,
                         save=False,
                         output=True,
                         overwrite=False,
                         **kwargs):
        """Download hourly WDFT water-temperature data in degrees Celsius."""
        begin_date = self.simulation.time_start - pd.Timedelta('1 day')
        end_date = self.simulation.time_end + pd.Timedelta('1 day')
        temperature = self._initialize_datetime_df(
            begin_date, end_date
        ).tz_localize(None)

        for ID in IDs:
            try:
                params = requests.get(
                    '%s/%s/parameters' % (self.url, ID),
                    timeout=60,
                ).json()
                matches = [
                    parameter for parameter in params
                    if parameter.get('code') == 'water_temperature'
                ]
                if not matches:
                    raise ValueError(
                        'No water_temperature parameter available for %s' % ID
                    )
                parameter = matches[0]
                units = parameter.get('units_abbreviation')
                if units != 'C':
                    raise ValueError(
                        'Unexpected WDFT temperature units for %s: %s'
                        % (ID, units)
                    )
                parameter_code = parameter['code']

                for header in range(0, 10):
                    try:
                        station_temperature = pd.read_csv(
                            '%s/%s/data/%s?start_date=%s&end_date=%s'
                            '&output_format=csv&binning=hour' % (
                                self.url,
                                ID,
                                parameter_code,
                                begin_date.strftime('%Y-%m-%d'),
                                end_date.strftime('%Y-%m-%d'),
                            ),
                            header=header,
                            index_col='datetime',
                        )
                        break
                    except Exception:
                        continue
                else:
                    raise ValueError(
                        'CSV for %s is either incompatible or unavailable' % ID
                    )

                station_temperature.index = pd.to_datetime(
                    station_temperature.index, utc=True
                ).tz_localize(None)
                station_temperature = station_temperature.rename(
                    columns={'value': ID}
                )
                temperature = temperature.join(station_temperature[[ID]])

            except Exception as error:
                if self.simulation.verbose:
                    print(
                        'Station %s returned the following error: %s'
                        % (ID, error)
                    )
                continue

        if self.simulation.verbose:
            print('Temperature downloaded from WDFT for stations %s' % IDs)
        if save:
            basename = 'WDFT_temp_%s_%s.csv' % (
                begin_date.strftime('%Y%m%d'),
                end_date.strftime('%Y%m%d'),
            )
            filename = os.path.join(
                self.simulation._datadir, 'OBS', basename
            )
            if overwrite is True or not os.path.exists(filename):
                temperature.to_csv(filename, index_label='datetime')
            else:
                temperature = self._append_existing_df(
                    filename, temperature
                )
        if output:
            return temperature
        return

    def _get_salinity(self,
                      IDs,
                      save=False,
                      output=True,
                      overwrite=False,
                      **kwargs):
        """
        For a list of WDFT station IDs, download salinity data corresponding
        to date range for a given Simulation object.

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
        begin_date = self.simulation.time_start - pd.Timedelta('1 day')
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
            print("Salinity downloaded from WDFT for stations %s" % IDs)
        if save:
            # Save to data folder
            basename = 'WDFT_sal_%s_%s.csv' % (begin_date.strftime('%Y%m%d'),
                                               end_date.strftime('%Y%m%d'))
            filename = os.path.join(self.simulation._datadir,'OBS',basename)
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
IBWC = _IBWC()
NAM = _NAM()
GFS = _GFS()
GDAS = _GDAS()
NARR = _NARR()
HYCOM = _HYCOM()
NWM = _NWM()
WDFT = _WDFT()
