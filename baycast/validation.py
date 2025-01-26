#!/usr/bin/env python
"""
Python scripts for 
"""
import numpy as np
import pandas as pd
from .data_sources import DataSource

class Validation():
    """
    Abstract base class housing all validation methods
    """
    def __init__(self):
        """
        Initializes a Validation object
        
        **Inputs**
            None yet
        """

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
