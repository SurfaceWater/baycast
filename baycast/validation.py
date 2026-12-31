#!/usr/bin/env python
"""
Python scripts for 
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from . import config
from .data_sources import DataSource, NOAA, USGS, WDFT

class Validation():
    """
    Abstract base class housing all validation methods
    """

    matching_tolerances = {
        'NOAA water level': '15min',
        'NOAA currents': '15min',
        'WDFT temperature': '60min',
        'WDFT salinity': '60min',
    }
    def __init__(self):
        """
        Initializes a Validation object
        
        **Inputs**
            None specific to this module
        """

    def validate_wse_NOAA(self, buffer=0.02, display=False, save=True, 
                          crop_to_overlap=False, save_data=False):
        """
        Function to compare observed and modeled water surface elevation
        at NOAA stations.
        """
        import noaa_coops as nc

        if self.simulation_mode == 'forecast':
            datatype = 'waterlevels' # Only look for current stations
        else:
            datatype = 'historicwl' # Look for historic stations as well

        # Determine model bounding box
        left, right, bottom, top = self.bound_texas # self.get_bbox(buffer=buffer)
        # Find all tidal stations inside that bounding box
        IDs = NOAA.get_stations_from_bbox([bottom, top], [left, right], datatype)
        successful_IDs = []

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
                stx, sty = st.lat_lon['lon'], st.lat_lon['lat']
                idx = self.nearest_node([[stx, sty]])[0] # Find nearest model node
                # Distance from station to nearest model node
                dist = np.sqrt((self.x[idx] - stx)**2 + (self.y[idx] - sty)**2)

                #-----------------------------------------------------------
                # Compare obs/model (if the distance is less than the buffer)
                #-----------------------------------------------------------
                if dist > buffer:
                    if self.verbose:
                        print('No nearby data available, skipping station %s' % ID)
                    continue
                
                #-------------------------------
                # Grab water level data
                #-------------------------------
                wse = NOAA.get_dataset('waterlevels',
                    self, IDs=[ID], save=False, output=True, freq='6 min', fill=False)
                counter += 1

                # Save some validation metadata
                self.stats.add_metadata(ID,
                    {
                        'source': 'NOAA',
                        'station_id': ID,
                        'sensor_code': np.nan,
                        'parameter_code': 'water_level',
                        'component': 'NOAA water level',
                        'variable': 'water_level',
                        'x': stx,
                        'y': sty,
                        'type': 'wse',
                        'idx': idx,
                        'dist': dist,
                        'matching_method': 'nearest_observation_to_model_time',
                    }
                )

                #-------------------------------
                # Compute performance statistics
                #-------------------------------
                dt = pd.to_datetime(self.outputs['time']).tz_localize(None)
                # Create dataframe for modeled wse
                model_wse = pd.DataFrame({'datetime':dt,
                    ID:self.outputs['wse'][:,idx]}).set_index('datetime')
                # Compute error stats
                obs_vs_mod = self.stats.match_observations_to_model_times(
                    ID,
                    observed_data=wse,
                    modeled_data=model_wse,
                    tolerance=self.matching_tolerances['NOAA water level'],
                )
                if save_data:
                    outfile = os.path.join(self._validation_dir, 'compare_%s.csv' % ID)
                    obs_vs_mod.to_csv(outfile)

                # Calculate all error metrics
                self.stats.calculate_1D_metrics(ID, obs_vs_mod)

                #-------------------------------
                # Generate comparison plot
                #-------------------------------
                self.plot_validation_1D(
                    wse.index, wse[ID], model_wse.index, model_wse[ID], 'NOAA', ID, 'wse',
                    'Water Level [m %s]' % config.validation_datum, display, save, crop_to_overlap
                )
                successful_IDs.append(ID)
                
            except Exception as e:
                if self.verbose:
                    print('Station %s returned the following error:' % ID)
                    print(e)
                # If above fails for any reason, just skip that station
                continue

        #-------------------------------
        # Save performance statistics
        #-------------------------------
        if save:
            self.stats.save()
        if self.verbose:
            print('Found %s NOAA stations near for validation' % counter)
        return successful_IDs

    def validate_wse_USGS(self, buffer=0.02, display=False,
                          save=True, crop_to_overlap=False,
                          save_data=False):
        """
        Function to compare observed and modeled water surface elevation
        at USGS gages.
        """
        from dataretrieval import nwis

        # Determine model bounding box
        left, right, bottom, top = self.bound_texas  # self.get_bbox(buffer=buffer)
        # USGS throws error if more than 6 digits included
        bbox = [round(l,6) for l in [left, bottom, right, top]]

        # Get information on sites available
        sites, md = nwis.get_info(bBox=bbox, parameterCd=USGS.wse_codes, 
                                  startDT=self.time_start.strftime('%Y-%m-%d'),
                                  endDT=self.time_end.strftime('%Y-%m-%d'))

        # Initialize dataframe to store performance statistics
        IDs = sites['site_no'].to_list()
        successful_IDs = []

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
                stx, sty = sites['dec_long_va'][n], sites['dec_lat_va'][n]
                idx = self.nearest_node([[stx, sty]])[0] # Find nearest model node
                # Distance from station to nearest model node
                dist = np.sqrt((self.x[idx] - stx)**2 + (self.y[idx] - sty)**2)

                #-----------------------------------------------------------
                # Compare obs/model (if the distance is less than the buffer)
                #-----------------------------------------------------------
                if dist > buffer:
                    if self.verbose:
                        print('No nearby data available, skipping station %s' % ID)
                    continue
                    
                #-------------------------------
                # Grab water level data
                #-------------------------------
                wse = USGS.get_dataset('waterlevels', self, IDs=[ID], save=False, output=True)
                counter += 1
                codes = wse.columns.to_list()

                #-------------------------------
                # Compute performance statistics
                #-------------------------------
                dt = pd.to_datetime(self.outputs['time']).tz_localize(None)

                # Loop through sensors available at this gage to find best one
                for code in codes:
                    # Create dataframe for modeled wse
                    model_wse = pd.DataFrame({'datetime':dt,
                        code:self.outputs['wse'][:,idx]}).set_index('datetime')

                    # Save some validation metadata
                    self.stats.add_metadata(code,
                        {'x':stx,'y':sty,'type':'wse','idx':idx,'dist':dist}
                    )

                    # Compute error stats
                    obs_vs_mod = self.stats.prepare_1D_timeseries(code, wse, model_wse)
                    if save_data:
                        outfile = os.path.join(self._validation_dir, 'compare_%s.csv' % ID)
                        obs_vs_mod.to_csv(outfile)
                    
                    # Calculate all error metrics
                    self.stats.calculate_1D_metrics(ID, obs_vs_mod)

                if len(codes) > 1:
                    # Only keep ID of sensor with highest xcov:
                    best = self.stats.df.loc[codes,'peak_xcov'].idxmax()
                    drop_codes = [code for code in codes if code != best]
                    self.stats.df = self.stats.df.drop(drop_codes)
                else:
                    best = codes[0] # Need 'best' assigned to something for later

                #-------------------------------
                # Generate comparison plot
                #-------------------------------
                for n, code in enumerate(codes):
                    if codes[n] == best:
                        self.plot_validation_1D(
                            wse.index, wse[code] + self.stats.df.loc[codes[n],'bias'],
                            dt, self.outputs['wse'][:,idx], 'USGS', best, 'wse',
                            'Water Level [m, relative]', display, save, crop_to_overlap
                        )
                successful_IDs.append(ID)
                
            except Exception as e:
                if self.verbose:
                    print('Gage %s returned the following error:' % ID)
                    print(e)
                # If above fails for any reason, just skip that gage
                continue

        #-------------------------------
        # Save performance statistics
        #-------------------------------
        if save:
            self.stats.save()
        if self.verbose:
            print('Found %s USGS gages near for validation' % counter)
        return successful_IDs

    def validate_currents_NOAA(self, buffer=0.01, display=False, save=True, 
                               crop_to_overlap=False, save_data=False):
        """
        Function to compare observed and modeled currents
        at NOAA stations.
        """
        import noaa_coops as nc

        # Determine model bounding box
        left, right, bottom, top = self.bound_texas # self.get_bbox(buffer=buffer)
        zcor = self.compute_zcor(np.nanmean(self.outputs['wse'], axis=0)) # Avg vertical levels

        # Find all tidal stations inside that bounding box
        IDs = NOAA.get_stations_from_bbox(
            [bottom, top], [left, right], 'currents')
        if self.simulation_mode == 'hindcast':
            IDs.extend(NOAA.get_stations_from_bbox(
                [bottom, top], [left, right], 'historiccurrents')
            )
        successful_IDs = []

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
                sty, stx, sensor_depth = NOAA.get_currents_coordinates(ID)
                idx = self.nearest_node([[stx, sty]])[0] # Find nearest model node
                # Distance from station to nearest model node
                dist = np.sqrt((self.x[idx] - stx)**2 + (self.y[idx] - sty)**2)

                #-----------------------------------------------------------
                # Compare obs/model (if the distance is less than the buffer)
                #-----------------------------------------------------------
                if dist > buffer:
                    if self.verbose:
                        print('No nearby data available, skipping station %s' % ID)
                    continue
                
                #-------------------------------
                # Grab currents data
                #-------------------------------
                cur = NOAA.get_dataset('currents', self, IDs=[ID], save=False, output=True)
                counter += 1

                # Save some validation metadata
                self.stats.add_metadata(ID,
                    {
                        'source': 'NOAA',
                        'station_id': ID,
                        'sensor_code': np.nan,
                        'parameter_code': 'currents',
                        'component': 'NOAA currents',
                        'variable': 'currents',
                        'x': stx,
                        'y': sty,
                        'type': 'currents',
                        'idx': idx,
                        'dist': dist,
                        'sensor_depth': sensor_depth,
                        'matching_method': 'nearest_observation_to_model_time',
                        'included_operational_summary': True,
                    }
                )

                #-------------------------------
                # Compute performance statistics
                #-------------------------------
                dt = pd.to_datetime(self.outputs['time']).tz_localize(None)
                # Create dataframes for validating velocity magnitude
                if not np.isnan(sensor_depth):
                    # use model velocity near the appropriate depth for side-looking sensors
                    level = int(np.argmin(abs(-1*sensor_depth - zcor[idx])))
                    model_cur = pd.DataFrame({'datetime':dt,
                        ID+'_u_avg':self.outputs['u'][:,idx,level],
                        ID+'_v_avg':self.outputs['v'][:,idx,level]}).set_index('datetime')
                else:
                    # use depth-averaged model velocity for down/up-looking sensors
                    model_cur = pd.DataFrame({'datetime':dt,
                        ID+'_u_avg':self._depth_average(self.outputs['u'][:,idx,:],idx),
                        ID+'_v_avg':self._depth_average(self.outputs['v'][:,idx,:],idx)}).set_index('datetime')
                        
                # Compute error stats
                obs_vs_mod = self.stats.match_vector_observations_to_model_times(
                    ID+'_u_avg',
                    ID+'_v_avg',
                    observed_data=cur,
                    modeled_data=model_cur,
                    tolerance=self.matching_tolerances['NOAA currents'],
                    upper_x=cur[ID+'_u_max'],
                    upper_y=cur[ID+'_v_max'],
                    lower_x=cur[ID+'_u_min'],
                    lower_y=cur[ID+'_v_min'],
                    var_x=cur[ID+'_u_var'],
                    var_y=cur[ID+'_v_var'],
                )
                if save_data:
                    outfile = os.path.join(self._validation_dir, 'compare_%s.csv' % ID)
                    obs_vs_mod.to_csv(outfile)

                # Calculate all error metrics
                self.stats.calculate_1D_metrics(ID, obs_vs_mod)
                self.stats.calculate_2D_metrics(ID, obs_vs_mod)

                #-------------------------------
                # Generate comparison plot
                #-------------------------------
                self.plot_validation_2D(
                    cur.index, cur[ID+'_u_avg'], cur[ID+'_v_avg'], cur[ID+'_u_max'], cur[ID+'_v_max'],
                    cur[ID+'_u_min'], cur[ID+'_v_min'], dt, model_cur[ID+'_u_avg'], model_cur[ID+'_v_avg'],
                    'NOAA', ID, 'cur', display, save, crop_to_overlap
                )
                successful_IDs.append(ID)
                
            except Exception as er:
                if self.verbose:
                    print('Station %s returned the following error: %s' % (ID, er))
                # If above fails for any reason, just skip that station
                continue

        #-------------------------------
        # Save performance statistics
        #-------------------------------
        if save:
            self.stats.save()
        if self.verbose:
            print('Found %s NOAA currents stations near for validation' % counter)
        return successful_IDs

    def validate_temperature_WDFT(self, buffer=0.02, display=False,
                                  save=True, crop_to_overlap=False,
                                  save_data=False):
        """Compare WDFT water temperature with BAYCAST surface temperature."""
        left, right, bottom, top = self.bound_texas
        IDs = WDFT.get_stations_from_bbox(
            [bottom, top], [left, right], datatype='temperature'
        )
        successful_IDs = []
        counter = 0

        for ID in IDs:
            if ID in config.exclude_gages:
                continue
            try:
                sty, stx = WDFT.get_station_coordinates(ID)
                idx = self.nearest_node([[stx, sty]])[0]
                dist = np.sqrt(
                    (self.x[idx] - stx)**2 + (self.y[idx] - sty)**2
                )
                if dist > buffer:
                    if self.verbose:
                        print(
                            'No nearby data available, skipping station %s' % ID
                        )
                    continue

                temperature = WDFT.get_dataset(
                    'temperature', self, IDs=[ID], save=False, output=True
                )
                counter += 1
                self.stats.add_metadata(ID, {
                    'source': 'WDFT',
                    'station_id': ID,
                    'sensor_code': np.nan,
                    'parameter_code': 'water_temperature',
                    'component': 'WDFT temperature',
                    'variable': 'temperature',
                    'x': stx,
                    'y': sty,
                    'type': 'temperature',
                    'idx': idx,
                    'dist': dist,
                    'model_layer': -1,
                    'vertical_method': 'surface_layer',
                    'matching_method': 'nearest_observation_to_model_time',
                    'included_operational_summary': True,
                })

                dt = pd.to_datetime(self.outputs['time']).tz_localize(None)
                model_temperature = pd.DataFrame({
                    'datetime': dt,
                    ID: self.outputs['temperature'][:, idx, -1],
                }).set_index('datetime')
                obs_vs_mod = self.stats.match_observations_to_model_times(
                    ID,
                    observed_data=temperature,
                    modeled_data=model_temperature,
                    tolerance=self.matching_tolerances['WDFT temperature'],
                )
                if save_data:
                    outfile = os.path.join(
                        self._validation_dir, 'compare_%s.csv' % ID
                    )
                    obs_vs_mod.to_csv(outfile)

                self.stats.calculate_1D_metrics(ID, obs_vs_mod)
                self.plot_validation_1D(
                    temperature.index,
                    temperature[ID],
                    model_temperature.index,
                    model_temperature[ID],
                    'WDFT',
                    ID,
                    'temp',
                    'Water Temperature [degrees C]',
                    display,
                    save,
                    crop_to_overlap,
                )
                successful_IDs.append(ID)
            except Exception as error:
                if self.verbose:
                    print('Station %s returned the following error:' % ID)
                    print(error)
                continue

        if save:
            self.stats.save()
        if self.verbose:
            print(
                'Found %s WDFT temperature stations near for validation'
                % counter
            )
        return successful_IDs

    def validate_salinity_WDFT(self, buffer=0.02, display=False, save=True, 
                               crop_to_overlap=False, save_data=False):
        """
        Function to compare observed and modeled salinity concentrations
        at WDFT (TWDB) stations.
        """
        # Determine model bounding box
        left, right, bottom, top = self.bound_texas # self.get_bbox(buffer=buffer)
        # Find all salinity stations inside that bounding box
        IDs = WDFT.get_stations_from_bbox([bottom, top], [left, right], datatype='salinity')
        successful_IDs = []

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
                sty, stx = WDFT.get_station_coordinates(ID)
                idx = self.nearest_node([[stx, sty]])[0] # Find nearest model node
                # Distance from station to nearest model node
                dist = np.sqrt((self.x[idx] - stx)**2 + (self.y[idx] - sty)**2)

                #-----------------------------------------------------------
                # Compare obs/model (if the distance is less than the buffer)
                #-----------------------------------------------------------
                if dist > buffer:
                    if self.verbose:
                        print('No nearby data available, skipping station %s' % ID)
                    continue
                    
                #-------------------------------
                # Grab salinity data
                #-------------------------------
                sal = WDFT.get_dataset('salinity',
                    self, IDs=[ID], save=False, output=True)
                counter += 1

                # Save some validation metadata
                self.stats.add_metadata(ID,
                    {
                        'source': 'WDFT',
                        'station_id': ID,
                        'sensor_code': np.nan,
                        'parameter_code': 'salinity',
                        'component': 'WDFT salinity',
                        'variable': 'salinity',
                        'x': stx,
                        'y': sty,
                        'type': 'salinity',
                        'idx': idx,
                        'dist': dist,
                        'model_layer': -1,
                        'vertical_method': 'surface_layer',
                        'matching_method': 'nearest_observation_to_model_time',
                        'included_operational_summary': True,
                    }
                )

                #-------------------------------
                # Compute performance statistics
                #-------------------------------
                dt = pd.to_datetime(self.outputs['time']).tz_localize(None)
                # Create dataframe for modeled sal
                model_sal = pd.DataFrame({'datetime':dt,
                    ID:self.outputs['salinity'][:,idx,-1]}).set_index('datetime')
                # Compute error stats
                obs_vs_mod = self.stats.match_observations_to_model_times(
                    ID,
                    observed_data=sal,
                    modeled_data=model_sal,
                    tolerance=self.matching_tolerances['WDFT salinity'],
                )
                if save_data:
                    outfile = os.path.join(self._validation_dir, 'compare_%s.csv' % ID)
                    obs_vs_mod.to_csv(outfile)

                # Calculate all error metrics
                self.stats.calculate_1D_metrics(ID, obs_vs_mod)

                #-------------------------------
                # Generate comparison plot
                #-------------------------------
                self.plot_validation_1D(
                    sal.index, sal[ID], model_sal.index, model_sal[ID], 'WDFT', ID,
                    'sal', 'Salinity [ppt]', display, save, crop_to_overlap
                )
                successful_IDs.append(ID)
                
            except Exception as e:
                if self.verbose:
                    print('Station %s returned the following error:' % ID)
                    print(e)
                # If above fails for any reason, just skip that station
                continue

        #-------------------------------
        # Save performance statistics
        #-------------------------------
        if save:
            self.stats.save()
        if self.verbose:
            print('Found %s WDFT stations near for validation' % counter)
        return successful_IDs

#---------------------------------------------
# Collection of static methods for validation
#---------------------------------------------
class Stats():
    """TxBLEND validation object"""
    def __init__(self, save_path=None):
        """
        Defines a stats object that holds functions for computing
        validation metrics and the resulting values from those functions.
        """
        self.df = pd.DataFrame()
        self.df.index.name = 'ID'
        self.archive_batches = {}
        if save_path is None:
            self.save_path = 'statistics.csv'
        else:
            self.save_path = save_path

    @staticmethod
    def classify_component_RMSE(current_rmse, historical_rmse, minimum_history=6):
        """Classify current RMSE against comparable historical values."""
        if pd.isna(current_rmse):
            return 'No data', np.nan, np.nan, 0

        history = pd.to_numeric(
            pd.Series(historical_rmse, dtype='float64'), errors='coerce'
        ).dropna()
        historical_count = int(len(history))
        if historical_count < minimum_history:
            return 'No history', np.nan, np.nan, historical_count

        historical_p25 = float(history.quantile(0.25))
        historical_p75 = float(history.quantile(0.75))
        if current_rmse < historical_p25:
            status = 'Low'
        elif current_rmse <= historical_p75:
            status = 'Typical'
        else:
            status = 'High'
        return status, historical_p25, historical_p75, historical_count

    def build_component_summary(
        self,
        historical_summary=None,
        minimum_history=6,
    ):
        """Build compact operational component rows for the validation email."""
        columns = [
            'component', 'active_stations', 'matched_pairs', 'median_RMSE',
            'historical_count', 'historical_p25', 'historical_p75', 'status',
        ]
        if self.df.empty:
            return pd.DataFrame(columns=columns)

        station_results = self.df.copy()
        included = station_results.get(
            'included_operational_summary',
            pd.Series(True, index=station_results.index),
        ).fillna(True).astype(bool)
        station_results = station_results[included]

        component_definitions = [
            ('NOAA water level', 'RMSE'),
            ('NOAA current speed', 'speed_RMSE'),
            ('NOAA vector-current error', 'vector_RMSE'),
            ('GCOOS temperature', 'RMSE'),
            ('GCOOS salinity', 'RMSE'),
            ('USGS salinity', 'RMSE'),
        ]
        rows = []
        for output_component, metric_column in component_definitions:
            source_component = (
                'NOAA currents'
                if output_component in {
                    'NOAA current speed', 'NOAA vector-current error'
                }
                else output_component
            )
            if 'component' not in station_results.columns:
                component_rows = station_results.iloc[0:0]
            else:
                component_rows = station_results[
                    station_results['component'].eq(source_component)
                ]

            metric = pd.to_numeric(
                component_rows.get(
                    metric_column,
                    pd.Series(index=component_rows.index, dtype='float64'),
                ),
                errors='coerce',
            )
            matched = pd.to_numeric(
                component_rows.get(
                    'matched_count',
                    pd.Series(0, index=component_rows.index),
                ),
                errors='coerce',
            ).fillna(0)
            valid_metric = metric.notna() & matched.gt(0)
            active_stations = int(valid_metric.sum())
            matched_pairs = int(matched[valid_metric].sum())
            median_rmse = (
                float(metric[valid_metric].median())
                if valid_metric.any() else np.nan
            )

            history_values = []
            if historical_summary is not None and not historical_summary.empty:
                history_rows = historical_summary[
                    historical_summary['component'].eq(output_component)
                ]
                history_values = history_rows['median_RMSE']
            status, p25, p75, history_count = self.classify_component_RMSE(
                median_rmse, history_values, minimum_history
            )
            rows.append({
                'component': output_component,
                'active_stations': active_stations,
                'matched_pairs': matched_pairs,
                'median_RMSE': median_rmse,
                'historical_count': history_count,
                'historical_p25': p25,
                'historical_p75': p75,
                'status': status,
            })

        return pd.DataFrame(rows, columns=columns)

    def write_operational_outputs(
        self,
        validation_dir,
        run_date,
        historical_summary=None,
        run_metadata=None,
        minimum_history=6,
        archive_summary=None,
    ):
        """Write compact operational validation products to one directory."""
        import json

        validation_dir = Path(validation_dir)
        validation_dir.mkdir(parents=True, exist_ok=True)
        run_date = pd.to_datetime(run_date).strftime('%Y%m%d')

        paths = {
            'station_results': validation_dir / (
                f'validation_station_results_{run_date}.csv'
            ),
            'component_summary': validation_dir / (
                f'validation_component_summary_{run_date}.csv'
            ),
            'failures': validation_dir / (
                f'validation_failures_{run_date}.csv'
            ),
            'run_summary': validation_dir / (
                f'validation_run_summary_{run_date}.json'
            ),
            'validation_log': validation_dir / (
                f'validation_{run_date}.log'
            ),
        }

        station_results = self.df.copy()
        station_results.index.name = 'record_id'
        station_results.to_csv(paths['station_results'])

        component_summary = archive_summary
        if component_summary is None:
            component_summary = self.build_component_summary(
                historical_summary=historical_summary,
                minimum_history=minimum_history,
            )
        component_summary.to_csv(paths['component_summary'], index=False)

        status = station_results.get(
            'status', pd.Series('', index=station_results.index)
        ).fillna('').astype(str).str.lower()
        reason = station_results.get(
            'reason', pd.Series('', index=station_results.index)
        ).fillna('').astype(str)
        excluded = ~station_results.get(
            'included_operational_summary',
            pd.Series(True, index=station_results.index),
        ).fillna(True).astype(bool)
        failure_mask = status.isin(
            ['failed', 'no data', 'excluded', 'too distant']
        ) | reason.ne('') | excluded
        failures = station_results[failure_mask].copy()
        failures.to_csv(paths['failures'])

        metadata = dict(run_metadata or {})
        metadata.update({
            'run_date': run_date,
            'station_record_count': int(len(station_results)),
            'component_count': int(len(component_summary)),
            'failure_or_exclusion_count': int(len(failures)),
            'outputs': {key: str(value) for key, value in paths.items()},
        })
        paths['run_summary'].write_text(
            json.dumps(metadata, indent=2, default=str) + '\n'
        )

        log_lines = [
            f'BAYCAST validation run: {run_date}',
            f'Station records: {len(station_results)}',
            f'Components summarized: {len(component_summary)}',
            f'Failures or exclusions: {len(failures)}',
            '',
            'Component summary:',
        ]
        for row in component_summary.itertuples(index=False):
            rmse = (
                'NA' if pd.isna(row.median_RMSE)
                else f'{row.median_RMSE:.4f}'
            )
            log_lines.append(
                f'{row.component}: active={row.active_stations}, '
                f'pairs={row.matched_pairs}, median_RMSE={rmse}, '
                f'status={row.status}'
            )
        paths['validation_log'].write_text('\n'.join(log_lines) + '\n')

        return {
            'paths': paths,
            'station_results': station_results,
            'component_summary': component_summary,
            'failures': failures,
            'run_summary': metadata,
        }

    def save(self):
        """Save to disk"""
        self.df.to_csv(self.save_path)
        return

    def add_metadata(self, ID, metadata):
        """
        Add any miscellaneous metadata fields for some given gage ID.
        Specified as key:value pairs in "metadata" dictionary.
        """
        for key in metadata:
            self.df.at[ID,key] = metadata[key]
        return

    @staticmethod
    def match_observations_to_model_times(
        ID,
        observed_data,
        modeled_data,
        tolerance,
        direction='nearest',
    ):
        """Match observations to native model-output times without model interpolation."""
        if ID not in observed_data.columns:
            raise KeyError(f"Observation column not found: {ID}")
        if ID not in modeled_data.columns:
            raise KeyError(f"Model column not found: {ID}")

        observations = observed_data[[ID]].copy()
        observations[ID] = pd.to_numeric(observations[ID], errors='coerce')
        observations = observations.dropna(subset=[ID])
        observations.index = pd.to_datetime(observations.index).tz_localize(None)
        observations = observations.sort_index()
        observations = observations[~observations.index.duplicated(keep='first')]
        observations = observations.rename(columns={ID: 'obs'})
        observations['observation_time'] = observations.index

        model = modeled_data[[ID]].copy()
        model[ID] = pd.to_numeric(model[ID], errors='coerce')
        model = model.dropna(subset=[ID])
        model.index = pd.to_datetime(model.index).tz_localize(None)
        model = model.sort_index()
        model = model[~model.index.duplicated(keep='first')]
        model = model.rename(columns={ID: 'mod'})
        model['model_time'] = model.index

        if model.empty or observations.empty:
            matched = pd.DataFrame(
                columns=['obs', 'mod', 'observation_time', 'time_difference_minutes']
            ).rename_axis('model_time')
            matched.attrs['n_observed'] = int(len(observations))
            matched.attrs['n_modeled'] = int(len(model))
            matched.attrs['matching_tolerance_minutes'] = (
                pd.to_timedelta(tolerance).total_seconds() / 60.0
            )
            return matched

        matched = pd.merge_asof(
            model.reset_index(drop=True),
            observations.reset_index(drop=True),
            left_on='model_time',
            right_on='observation_time',
            direction=direction,
            tolerance=pd.to_timedelta(tolerance),
        )
        matched = matched.dropna(subset=['obs', 'mod'])
        matched['time_difference_minutes'] = (
            matched['observation_time'] - matched['model_time']
        ).abs().dt.total_seconds() / 60.0
        matched = matched.set_index('model_time')
        matched = matched[
            ['obs', 'mod', 'observation_time', 'time_difference_minutes']
        ]
        matched.attrs['n_observed'] = int(len(observations))
        matched.attrs['n_modeled'] = int(len(model))
        matched.attrs['matching_tolerance_minutes'] = (
            pd.to_timedelta(tolerance).total_seconds() / 60.0
        )
        return matched

    @staticmethod
    def prepare_1D_timeseries(ID,
                              observed_data,
                              modeled_data,
                              upper=None,
                              lower=None,
                              var=None,
                              ignore_nan=True):
        """
        Function will sample/interpolate modeled values to exactly match the time
        indices of the observational data, and return one pandas DataFrame
        formatted correctly for all other stats functions.
        
        **Inputs**
            observed_data (pandas.DataFrame) : DataFrame containing observational
                data against which we are evaluating model performance. Should have
                a datetime index in UTC and values should be stored in the column
                with the key that matches ID. Format is assumed to match the typical
                outputs from txblend.DataSource.get_dataset() functions.
            modeled_data (pandas.DataFrame) : DataFrame containing modeled data
                corresponding to the variable being validated (e.g. wse, salinity).
                Should have a datetime index in UTC (need not be identical to obs yet)
                and values should be stored in the key that matches ID.
            ID (str) : Column key that contains the relevant data in
                observed_data and modeled_data, typically the gage ID. This will
                also be the index name for the row of self.df containing
                the validation metrics.
            upper (pandas.DataFrame, optional) : DataFrame similar to observed_data,
                but containing the upper bound of observations at each timestep for
                sources which collect more than one observation.
            lower (pandas.DataFrame, optional) : DataFrame similar to observed_data,
                but containing the lower bound of observations at each timestep for
                sources which collect more than one observation.
            var (pandas.DataFrame, optional) : DataFrame similar to observed_data,
                but containing the variance of observations at each timestep for
                sources which collect more than one observation.
            ignore_nan (bool, default True) : Whether to ignore NaN values in the
                model outputs when computing validation metrics.
        **Outputs**
            pandas.DataFrame containing time-matched observations and model
                outputs with no NaNs or empty fields, exactly matching required
                inputs for other stats functions.
        """
        # Get rid of empty rows in observation dataframe and filter by date
        observations = observed_data.apply(pd.to_numeric, errors='coerce')
        observations = observations[[ID]]
        obs_vs_mod = observations.dropna(subset=[ID]).rename(
                columns={ID: 'obs'})
        obs_vs_mod = obs_vs_mod[obs_vs_mod.index >= modeled_data.index[0]]
        # Create blank dataframe at higher temp res to fill gaps
        fillgaps = DataSource._initialize_datetime_df(
            obs_vs_mod.index[0] - pd.to_timedelta('1H'), 
            obs_vs_mod.index[-1] + pd.to_timedelta('1H'), 
            freq='1 min').tz_localize(None)
        # Populate blank dataframe with model data and interpolate
        modeled_filt = fillgaps.join(modeled_data)
        modeled_filt = modeled_filt.interpolate('time', limit=60,
            limit_area='inside')
        # Combine into one dataframe at matching time indices
        obs_vs_mod = obs_vs_mod.join(modeled_filt.rename(columns={ID:'mod'}))
        obs_vs_mod = obs_vs_mod[['obs','mod']]
        
        # Handle observation stats, if necessary
        if upper is not None:
            if not isinstance(upper,pd.DataFrame):
                upper=upper.to_frame()
            upper=upper.rename(columns={upper.columns[0]:'upper'})
            obs_vs_mod = obs_vs_mod.join(upper['upper'])
        if lower is not None:
            if not isinstance(lower,pd.DataFrame):
                lower=lower.to_frame()
            lower=lower.rename(columns={lower.columns[0]:'lower'})
            obs_vs_mod = obs_vs_mod.join(lower['lower'])
        if var is not None:
            if not isinstance(var,pd.DataFrame):
                var=var.to_frame()
            var=var.rename(columns={var.columns[0]:'var'})
            obs_vs_mod = obs_vs_mod.join(var['var'])
        # NaNs in the model column are possible. Option to drop them:
        if ignore_nan:
            obs_vs_mod = obs_vs_mod.dropna()
        
        return obs_vs_mod

    @staticmethod
    def match_vector_observations_to_model_times(
        ID_x,
        ID_y,
        observed_data,
        modeled_data,
        tolerance,
        upper_x=None,
        upper_y=None,
        lower_x=None,
        lower_y=None,
        var_x=None,
        var_y=None,
    ):
        """Match paired observed current components to native model times."""
        for column in [ID_x, ID_y]:
            if column not in observed_data.columns:
                raise KeyError(f"Observation column not found: {column}")
            if column not in modeled_data.columns:
                raise KeyError(f"Model column not found: {column}")

        observations = observed_data[[ID_x, ID_y]].copy()
        observations.columns = ['obs_x', 'obs_y']
        observations = observations.apply(pd.to_numeric, errors='coerce')
        observations = observations.dropna(subset=['obs_x', 'obs_y'])
        observations.index = pd.to_datetime(observations.index).tz_localize(None)
        observations = observations.sort_index()
        observations = observations[~observations.index.duplicated(keep='first')]
        observations['observation_time'] = observations.index

        optional_series = {
            'upper_x': upper_x, 'upper_y': upper_y,
            'lower_x': lower_x, 'lower_y': lower_y,
            'var_x': var_x, 'var_y': var_y,
        }
        for name, values in optional_series.items():
            if values is None:
                continue
            series = values.iloc[:, 0] if isinstance(values, pd.DataFrame) else values
            series = pd.to_numeric(series, errors='coerce').copy()
            series.index = pd.to_datetime(series.index).tz_localize(None)
            observations = observations.join(series.rename(name))

        model = modeled_data[[ID_x, ID_y]].copy()
        model.columns = ['mod_x', 'mod_y']
        model = model.apply(pd.to_numeric, errors='coerce')
        model = model.dropna(subset=['mod_x', 'mod_y'])
        model.index = pd.to_datetime(model.index).tz_localize(None)
        model = model.sort_index()
        model = model[~model.index.duplicated(keep='first')]
        model['model_time'] = model.index

        if model.empty or observations.empty:
            matched = pd.DataFrame(
                columns=[
                    'obs_x', 'obs_y', 'mod_x', 'mod_y', 'observation_time',
                    'time_difference_minutes', 'obs', 'mod', 'obs_ang', 'mod_ang',
                ]
            ).rename_axis('model_time')
            matched.attrs['n_observed'] = int(len(observations))
            matched.attrs['n_modeled'] = int(len(model))
            matched.attrs['matching_tolerance_minutes'] = (
                pd.to_timedelta(tolerance).total_seconds() / 60.0
            )
            return matched

        matched = pd.merge_asof(
            model.reset_index(drop=True),
            observations.reset_index(drop=True),
            left_on='model_time',
            right_on='observation_time',
            direction='nearest',
            tolerance=pd.to_timedelta(tolerance),
        )
        matched = matched.dropna(subset=['obs_x', 'obs_y', 'mod_x', 'mod_y'])
        matched['time_difference_minutes'] = (
            matched['observation_time'] - matched['model_time']
        ).abs().dt.total_seconds() / 60.0
        matched['obs'] = np.sqrt(matched['obs_x']**2 + matched['obs_y']**2)
        matched['mod'] = np.sqrt(matched['mod_x']**2 + matched['mod_y']**2)
        matched['obs_ang'] = np.arctan2(matched['obs_y'], matched['obs_x'])
        matched['mod_ang'] = np.arctan2(matched['mod_y'], matched['mod_x'])
        if all(column in matched.columns for column in ['upper_x', 'upper_y']):
            matched['upper'] = np.sqrt(matched['upper_x']**2 + matched['upper_y']**2)
        if all(column in matched.columns for column in ['lower_x', 'lower_y']):
            matched['lower'] = np.sqrt(matched['lower_x']**2 + matched['lower_y']**2)
        if all(column in matched.columns for column in ['var_x', 'var_y']):
            matched['var'] = np.sqrt(matched['var_x']**2 + matched['var_y']**2)
        matched = matched.set_index('model_time')
        matched.attrs['n_observed'] = int(len(observations))
        matched.attrs['n_modeled'] = int(len(model))
        matched.attrs['matching_tolerance_minutes'] = (
            pd.to_timedelta(tolerance).total_seconds() / 60.0
        )
        return matched

    @staticmethod
    def prepare_2D_timeseries(ID_x,
                              ID_y,
                              observed_data_x,
                              observed_data_y,
                              modeled_data_x,
                              modeled_data_y,
                              upper_x=None,
                              upper_y=None,
                              lower_x=None,
                              lower_y=None,
                              var_x=None,
                              var_y=None,
                              ignore_nan=True):
        """
        Similar to prepare_timeseries, but for datasets with data in both x,y directions.
        Function will sample/interpolate modeled values to exactly match the time
        indices of the observational data, and return one pandas DataFrame
        formatted correctly for all other stats functions.
        
        **Inputs**
            observed_data_x,_y (pandas.DataFrame) : DataFrame containing observational
                data against which we are evaluating model performance. Should have
                a datetime index in UTC and values should be stored in the column
                with the key that matches ID. Format is assumed to match the typical
                outputs from txblend.DataSource.get_dataset() functions.
            modeled_data_x,_y (pandas.DataFrame) : DataFrame containing modeled data
                corresponding to the variable being validated (e.g. wse, salinity).
                Should have a datetime index in UTC (need not be identical to obs yet)
                and values should be stored in the key that matches ID.
            ID_x,_y (str) : Column key that contains the relevant data in
                observed_data and modeled_data, typically the gage ID. This will
                also be the index name for the row of self.df containing
                the validation metrics.
            upper_x,_y (pandas.DataFrame, optional) : DataFrame similar to observed_data,
                but containing the upper bound of observations at each timestep for
                sources which collect more than one observation.
            lower_x,_y (pandas.DataFrame, optional) : DataFrame similar to observed_data,
                but containing the lower bound of observations at each timestep for
                sources which collect more than one observation.
            var_x,_y (pandas.DataFrame, optional) : DataFrame similar to observed_data,
                but containing the variance of observations at each timestep for
                sources which collect more than one observation.
            ignore_nan (bool, default True) : Whether to ignore NaN values in the
                model outputs when computing validation metrics.
        **Outputs**
            pandas.DataFrame containing time-matched observations and model
                outputs with no NaNs or empty fields, exactly matcing required
                inputs for other stats functions.
        """
        # Clean up data by feeding x and y individually into prepare_timeseries
        obs_vs_mod_x = Stats.prepare_1D_timeseries(
            ID_x, observed_data_x, modeled_data_x, upper_x, lower_x, var_x, ignore_nan
        ).add_suffix('_x')
        obs_vs_mod_y = Stats.prepare_1D_timeseries(
            ID_y, observed_data_y, modeled_data_y, upper_y, lower_y, var_y, ignore_nan
        ).add_suffix('_y')
        obs_vs_mod = obs_vs_mod_x.join(obs_vs_mod_y) # Join into one

        # Compute magnitudes from x,y
        obs_vs_mod['obs'] = np.sqrt(obs_vs_mod['obs_x']**2 + obs_vs_mod['obs_y']**2)
        obs_vs_mod['mod'] = np.sqrt(obs_vs_mod['mod_x']**2 + obs_vs_mod['mod_y']**2)
        # Compute angles from x,y
        obs_vs_mod['obs_ang'] = np.arctan2(obs_vs_mod['obs_y'], obs_vs_mod['obs_x'])
        obs_vs_mod['mod_ang'] = np.arctan2(obs_vs_mod['mod_y'], obs_vs_mod['mod_x'])

        # Handle observation stats, if necessary
        if upper_x is not None and lower_x is not None:
            obs_vs_mod['upper'] = np.sqrt(obs_vs_mod['upper_x']**2 + obs_vs_mod['upper_y']**2)
            obs_vs_mod['lower'] = np.sqrt(obs_vs_mod['lower_x']**2 + obs_vs_mod['lower_y']**2)
            obs_vs_mod['upper_ang'] = np.arctan2(obs_vs_mod['upper_y'], obs_vs_mod['lower_x'])
            obs_vs_mod['lower_ang'] = np.arctan2(obs_vs_mod['lower_y'], obs_vs_mod['upper_x'])
        if var_x is not None:
            obs_vs_mod['var'] = np.sqrt(obs_vs_mod['var_x']**2 + obs_vs_mod['var_y']**2)

        return obs_vs_mod

    def calculate_1D_metrics(self, ID, obs_vs_mod):
        """
        Compute the existing scalar metrics and preserve basic match
        coverage information for the station or sensor record.
        """
        if ID in self.df.index and 'observation_time' in obs_vs_mod:
            from .validation_archive import capture
            batch = capture(self.df.loc[ID].to_dict(), obs_vs_mod)
            if batch is not None:
                key, frame = batch
                self.archive_batches[key] = frame
        self.calculate_match_metadata(ID, obs_vs_mod)
        self.calculate_bias(ID, obs_vs_mod)
        self.calculate_MAE(ID, obs_vs_mod)
        self.calculate_RMSE(ID, obs_vs_mod)
        self.calculate_Rsquared(ID, obs_vs_mod)
        self.calculate_xcov(ID, obs_vs_mod)
        self.calculate_IQR_ratio(ID, obs_vs_mod)
        self.calculate_IDR_ratio(ID, obs_vs_mod)
        self.calculate_FHV(ID, obs_vs_mod)
        return

    def calculate_2D_metrics(self, ID, obs_vs_mod):
        """
        Compute metrics that require paired vector-current components.

        RMSE calculated by calculate_1D_metrics is the current-speed RMSE.
        vector_RMSE is calculated separately from the u and v errors.
        """
        self.df.at[ID, 'speed_RMSE'] = self.df.at[ID, 'RMSE']
        self.calculate_vector_RMSE(ID, obs_vs_mod)
        self.calculate_pct_in_range(ID, obs_vs_mod)
        self.calculate_angle_bias(ID, obs_vs_mod)
        return

    def calculate_match_metadata(self, ID, obs_vs_mod):
        """
        Store the number and temporal extent of valid model-observation
        pairs used to calculate validation metrics.
        """
        required = ['obs', 'mod']

        if not all(column in obs_vs_mod.columns for column in required):
            self.df.at[ID, 'matched_count'] = 0
            self.df.at[ID, 'overlap_start'] = pd.NaT
            self.df.at[ID, 'overlap_end'] = pd.NaT
            return

        valid = obs_vs_mod[required].dropna()

        matched_count = int(len(valid))
        n_observed = int(obs_vs_mod.attrs.get('n_observed', matched_count))
        n_modeled = int(obs_vs_mod.attrs.get('n_modeled', matched_count))

        self.df.at[ID, 'n_observed'] = n_observed
        self.df.at[ID, 'n_modeled'] = n_modeled
        self.df.at[ID, 'matched_count'] = matched_count
        self.df.at[ID, 'coverage_fraction'] = (
            matched_count / n_modeled if n_modeled else np.nan
        )
        self.df.at[ID, 'matching_tolerance_minutes'] = obs_vs_mod.attrs.get(
            'matching_tolerance_minutes', np.nan
        )
        self.df.at[ID, 'median_abs_time_difference_minutes'] = (
            pd.to_numeric(
                obs_vs_mod.get('time_difference_minutes'),
                errors='coerce',
            ).median()
            if 'time_difference_minutes' in obs_vs_mod.columns
            else np.nan
        )

        if valid.empty:
            self.df.at[ID, 'overlap_start'] = pd.NaT
            self.df.at[ID, 'overlap_end'] = pd.NaT
        else:
            self.df.at[ID, 'overlap_start'] = valid.index.min()
            self.df.at[ID, 'overlap_end'] = valid.index.max()

        return

    def calculate_vector_RMSE(self, ID, obs_vs_mod):
        """
        Calculate vector-current RMSE from paired eastward and northward
        current-component errors.
        """
        required = ['obs_x', 'obs_y', 'mod_x', 'mod_y']

        if not all(column in obs_vs_mod.columns for column in required):
            self.df.at[ID, 'vector_RMSE'] = np.nan
            return

        valid = obs_vs_mod[required].dropna()

        if valid.empty:
            self.df.at[ID, 'vector_RMSE'] = np.nan
            return

        difference_u = valid['mod_x'] - valid['obs_x']
        difference_v = valid['mod_y'] - valid['obs_y']

        self.df.at[ID, 'vector_RMSE'] = np.sqrt(
            np.mean(difference_u**2 + difference_v**2)
        )
        return

    def calculate_bias(self, ID, obs_vs_mod):
        """Update validation dataframe with bias"""
        # error is offset between prediction and true
        error = obs_vs_mod['mod'] - obs_vs_mod['obs']
        self.df.at[ID,'bias'] = np.nanmean(error)
        return

    def calculate_MAE(self, ID, obs_vs_mod):
        """Update validation dataframe with mean-absolute error"""
        mae = np.nanmean(np.abs(obs_vs_mod['mod'] - obs_vs_mod['obs']))
        self.df.at[ID,'MAE'] = mae
        return

    def calculate_RMSE(self, ID, obs_vs_mod):
        """Update validation dataframe with root-mean-squared error"""
        rmse = np.sqrt(np.nanmean((obs_vs_mod['mod'] - obs_vs_mod['obs'])**2))
        self.df.at[ID,'RMSE'] = rmse
        return

    def calculate_Rsquared(self, ID, obs_vs_mod):
        """Update validation dataframe with R-squared value"""
        import scipy
        r, p = scipy.stats.pearsonr(obs_vs_mod['mod'],
                                    obs_vs_mod['obs'])
        self.df.at[ID,'R2'] = r**2
        return

    def calculate_xcov(self, ID, obs_vs_mod):
        """Update validation dataframe with cross-covariance"""
        import matplotlib.pyplot as plt
        import scipy

        try:
            # Compute number of minutes between timesteps
            tdi = obs_vs_mod.index[1:] - obs_vs_mod.index[:-1]
            sec = tdi.seconds.to_numpy()
            median_timestep = scipy.stats.mode(sec)[0][0]/60 # most common timestep

            # Compare lag times, using a max lag of 5 hours
            xc = plt.figure()
            # Compute up to five hours of lag time
            lags = plt.xcorr(obs_vs_mod['obs'] - np.nanmean(obs_vs_mod['obs']),
                             obs_vs_mod['mod'] - np.nanmean(obs_vs_mod['mod']), 
                             maxlags=int(5*60/median_timestep), normed=True)
            # Time-lag is the lag at which covariance is maximized
            time_lag = (lags[0][np.argmax(lags[1])])*median_timestep
            if abs(time_lag) == 300:
                # If peak lag is five hours (300 min), the fit is bad, return nan
                self.df.at[ID,'time_lag'] = np.nan
                self.df.at[ID,'peak_xcov'] = 0
            else:
                self.df.at[ID,'time_lag'] = time_lag
                self.df.at[ID,'peak_xcov'] = lags[1][np.argmax(lags[1])]
            plt.close(xc)
            return
        except:
            return

    def calculate_pct_in_range(self, ID, obs_vs_mod):
        """
        Update validation dataframe with percent of modeled values
        between the upper and lower bound of the observations
        """
        ind = (obs_vs_mod['mod'] < obs_vs_mod['upper']) & \
            (obs_vs_mod['mod'] > obs_vs_mod['lower'])
        self.df.at[ID,'pct_in_range'] = ind.sum()/len(ind)
        return

    def calculate_IQR_ratio(self, ID, obs_vs_mod):
        """
        Update validation dataframe with the ratio of modeled
        to observed interquartile ranges
        """
        iqr_obs = np.subtract(*np.percentile(obs_vs_mod['obs'], [75, 25]))
        iqr_mod = np.subtract(*np.percentile(obs_vs_mod['mod'], [75, 25]))
        self.df.at[ID,'IQR_ratio'] = iqr_mod/iqr_obs
        return

    def calculate_IDR_ratio(self, ID, obs_vs_mod):
        """
        Update validation dataframe with the ratio of modeled
        to observed interdecile ranges
        """
        idr_obs = np.subtract(*np.percentile(obs_vs_mod['obs'], [90, 10]))
        idr_mod = np.subtract(*np.percentile(obs_vs_mod['mod'], [90, 10]))
        self.df.at[ID,'IDR_ratio'] = idr_mod/idr_obs
        return

    def calculate_angle_bias(self, ID, obs_vs_mod, thres=25):
        """Update validation dataframe with angular bias.
        Only considers flows above some threshold percentile
        in magnitude, as angles can be quite volatile at small
        velocities."""
        obs = obs_vs_mod[['obs_x','obs_y']].to_numpy()
        mod = obs_vs_mod[['mod_x','mod_y']].to_numpy()

        # Find angle between obs and mod
        dot = np.sum(obs * mod, axis=1)
        cross = obs[:, 0] * mod[:, 1] - obs[:, 1] * mod[:, 0]
        ang = np.arctan2(cross, dot)
        
        # Filter to only consider non-trivial flow velocities
        ind = np.abs(obs_vs_mod['obs']) > np.percentile(np.abs(obs_vs_mod['obs']), thres)
        
        # Use circular mean for angles:
        mean_diff = np.arctan2(np.sum(np.sin(ang[ind])),
                               np.sum(np.cos(ang[ind])))
        self.df.at[ID,'angle_bias'] = mean_diff*180/np.pi
        return

    def calculate_FHV(self, ID, obs_vs_mod, thres=75):
        """
        Update validation dataframe with FHV
        """
        cutoff_value = np.percentile(obs_vs_mod['obs'],thres)
        ind_obs = (obs_vs_mod['obs'] >= cutoff_value)
        ind_mod = (obs_vs_mod['mod'] >= cutoff_value)
        
        obs_vol = np.sum(obs_vs_mod['obs'][ind_obs] - cutoff_value)
        mod_vol = np.sum(obs_vs_mod['mod'][ind_mod] - cutoff_value)
        
        metric_name = 'FHV_%s' % thres
        
        self.df.at[ID,metric_name] = (mod_vol - obs_vol)/obs_vol
        return
