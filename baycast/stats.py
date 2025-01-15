#!/usr/bin/env python
"""
Python scripts for 
"""
import numpy as np
import pandas as pd
from .data_sources import DataSource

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
        if save_path is None:
            self.save_path = 'statistics.csv'
        else:
            self.save_path = save_path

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
    def prepare_timeseries(ID,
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
                outputs with no NaNs or empty fields, exactly matcing required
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
        modeled_filt.interpolate('time', limit=60,
            limit_area='inside', inplace=True)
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
        obs_vs_mod_x = Stats.prepare_timeseries(
            ID_x, observed_data_x, modeled_data_x, upper_x, lower_x, var_x, ignore_nan
        ).add_suffix('_x')
        obs_vs_mod_y = Stats.prepare_timeseries(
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

    def calc_bias(self, ID, obs_vs_mod):
        """Update validation dataframe with bias"""
        # error is offset between prediction and true
        error = obs_vs_mod['mod'] - obs_vs_mod['obs']
        self.df.at[ID,'bias'] = np.nanmean(error)
        return

    def calc_MAE(self, ID, obs_vs_mod):
        """Update validation dataframe with mean-absolute error"""
        mae = np.nanmean(np.abs(obs_vs_mod['mod'] - obs_vs_mod['obs']))
        self.df.at[ID,'MAE'] = mae
        return

    def calc_RMSE(self, ID, obs_vs_mod):
        """Update validation dataframe with root-mean-squared error"""
        rmse = np.sqrt(np.nanmean((obs_vs_mod['mod'] - obs_vs_mod['obs'])**2))
        self.df.at[ID,'RMSE'] = rmse
        return

    def calc_Rsquared(self, ID, obs_vs_mod):
        """Update validation dataframe with R-squared value"""
        import scipy
        r, p = scipy.stats.pearsonr(obs_vs_mod['mod'],
                                    obs_vs_mod['obs'])
        self.df.at[ID,'R2'] = r**2
        return

    def calc_xcov(self, ID, obs_vs_mod):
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

    def calc_pct_in_range(self, ID, obs_vs_mod):
        """
        Update validation dataframe with percent of modeled values
        between the upper and lower bound of the observations
        """
        ind = (obs_vs_mod['mod'] < obs_vs_mod['upper']) & \
            (obs_vs_mod['mod'] > obs_vs_mod['lower'])
        self.df.at[ID,'pct_in_range'] = ind.sum()/len(ind)
        return

    def calc_IQR_ratio(self, ID, obs_vs_mod):
        """
        Update validation dataframe with the ratio of modeled
        to observed interquartile ranges
        """
        iqr_obs = np.subtract(*np.percentile(obs_vs_mod['obs'], [75, 25]))
        iqr_mod = np.subtract(*np.percentile(obs_vs_mod['mod'], [75, 25]))
        self.df.at[ID,'IQR_ratio'] = iqr_mod/iqr_obs
        return

    def calc_IDR_ratio(self, ID, obs_vs_mod):
        """
        Update validation dataframe with the ratio of modeled
        to observed interdecile ranges
        """
        idr_obs = np.subtract(*np.percentile(obs_vs_mod['obs'], [90, 10]))
        idr_mod = np.subtract(*np.percentile(obs_vs_mod['mod'], [90, 10]))
        self.df.at[ID,'IDR_ratio'] = idr_mod/idr_obs
        return

    def calc_angle_bias(self, ID, obs_vs_mod, thres=25):
        """Update validation dataframe with angular bias.
        Only considers flows above some threshold percentile
        in magnitude, as angles can be quite volatile at small
        velocities."""
        obs = obs_vs_mod[['obs_x','obs_y']].to_numpy()
        mod = obs_vs_mod[['mod_x','mod_y']].to_numpy()

        # Find angle between obs and mod
        dot = [np.dot(i, mod[n]) for n,i in enumerate(obs)]
        cross = [np.cross(i, mod[n]) for n,i in enumerate(obs)]
        ang = np.arctan2(np.array(cross), np.array(dot))
        
        # Filter to only consider non-trivial flow velocities
        ind = np.abs(obs_vs_mod['obs']) > np.percentile(np.abs(obs_vs_mod['obs']), thres)
        
        # Use circular mean for angles:
        mean_diff = np.arctan2(np.sum(np.sin(ang[ind])),
                               np.sum(np.cos(ang[ind])))
        self.df.at[ID,'angle_bias'] = mean_diff*180/np.pi
        return

    def calc_FHV(self, ID, obs_vs_mod, thres=75):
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

    # def calc_FLV(self, ID, obs_vs_mod, thres=25):
        # """
        # Update validation dataframe with FLV
        # """
        # cutoff_value = np.percentile(obs_vs_mod['obs'],thres)
        # ind_obs = (obs_vs_mod['obs'] <= cutoff_value)
        # ind_mod = (obs_vs_mod['mod'] <= cutoff_value)
        
        # obs_vol = np.sum(obs_vs_mod['obs'][ind_obs] - np.min(obs_vs_mod['obs']))
        # mod_vol = np.sum(obs_vs_mod['mod'][ind_mod] - np.min(obs_vs_mod['obs']))
        
        # metric_name = 'FLV_%s' % thres
        
        # self.df.at[ID,metric_name] = (mod_vol - obs_vol)/obs_vol
        # return