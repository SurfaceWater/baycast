#!/usr/bin/env python
"""
Python scripts for repackaging forcing data for model boundary conditions.
These objects serve as the bridge between DataSource objects and Simulation objects.
"""
import os
import numpy as np
import pandas as pd
import xarray as xr
# import datetime as dt
import scipy
# import glob
from . import config
from .data_sources import DataSource

# import warnings # Suppress some uninformative pandas error
# warnings.filterwarnings("ignore", category=RuntimeWarning)
# warnings.filterwarnings("ignore", category=FutureWarning)

#---------------------------------------------
# Classes for adding forcings to simulations
#---------------------------------------------
class Tides():
    """
    Class for adding tidal boundary conditions to a SCHISM model
    Files updated: bctides.in
    """
    def __init__(self, simulation, **kwargs):
        """
        Initialize a Tide object
        """
        self.simulation = simulation
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)

    def __str__(self):
        return 'tide'

    def generate(self):
        """
        Function for writing the "bctides.in" file containing
        astronomical tidal phase and amplitude for all included tidal
        species at each boundary node. Uses data from FES.

        Outputs
            Saves updated "bctides.in" file in self._simdir
        """
        ibnds = [1,] # Order of open boundaries (starts from 1)
        flags = [[5,5,4,4],] # SCHISM bnd flags for each boundary
        if self.simulation.SED:
            flags = [[5,5,4,4,3],] # Add bnd flag if SED is active
        Z0 = 0.0 # Add Z0 constant if Z0!=0.0

        # read bndinfo, amp, freq, nodal factor and tear
        amp, freq = self.get_tide_const()
        nodal, tear = self.get_tide_nodal()

        # Write bctides.in
        bctides = os.path.join(self.simulation._simdir,'bctides.in')
        fid = open(bctides,'w+')
        fid.write('!{}:00:00 UTC\n'.format(
            self.simulation.time_start.strftime('%m/%d/%Y %H')))

        # tidal potential and frequency
        fid.write(' {:d}  {}.000 !number of earth tidal potential, cut-off depth for applying tidal potential\n'.format(
            len(self.simulation.tide_names), config.tide_co_depth))
        for i,tname in enumerate(self.simulation.tide_names):
            fid.write('{}\n{} {:<.6f}  {:<.9e}  {:7.5f}  {:.2f}\n'.format(
                tname,tname[1],amp[i],freq[i],nodal[i],tear[i]))
        fid.write('{} !nbfr\n'.format(len(self.simulation.tide_names)+int(Z0!=0)))
        if Z0!=0:
            fid.write('Z0\n  0.0 1.0 0.0\n')
        for i,tname in enumerate(self.simulation.tide_names):
            fid.write('{}\n  {:<.9e}  {:7.5f}  {:.2f}\n'.format(
                tname,freq[i],nodal[i],tear[i])) 
        fid.write('{} !nope\n'.format(self.simulation.nob))

        # write tidal harmonic for each boundary
        for i,ibnd in enumerate(ibnds):
            fstr = '{} '+'{} '*len(flags[i])+'!ocean\n'
            fid.write(fstr.format(self.simulation.nobn[ibnd-1],*flags[i]))

            # Interpolate to boundary
            ap = self.interp_tides_to_bnd(ibnd)

            # Write tidal amp and phase for elevation
            if Z0!=0:
                fid.write('Z0\n')
                [fid.write('{} 0.0\n'.format(Z0)) for i in np.arange(self.simulation.nobn)]
            for m,tname in enumerate(self.simulation.tide_names):  
                fid.write('{}\n'.format(tname.lower()))
                for k in np.arange(self.simulation.nobn):
                    fid.write('{:8.6f} {:.6f}\n'.format(*ap[0,m,k]))

            # Write tidal amp and phase for velocities
            if Z0!=0:
                fid.write('Z0\n')
                [fid.write('0.0 0.0 0.0 0.0\n') for i in np.arange(self.simulation.nobn)]
            for m,tname in enumerate(self.simulation.tide_names): 
                fid.write('{}\n'.format(tname.lower()))
                for k in np.arange(nobn):
                    fid.write('{:8.6f} {:.6f} {:8.6f} {:.6f}\n'.format(*ap[1,m,k],*ap[2,m,k]))

        fid.write('1 !temperature relax\n')
        fid.write('1 !salinity relax\n')
        if self.simulation.SED:
            fid.write('0.1 !SED nudge\n')
        fid.close()
        return

    def get_tide_nodal(self):
        """
        Calculate the nodal factors for each tide species. This function
        calls fortran functions under the scene to calculate the values
        appropriate to the date and length of simulation.
        Called by write_bctides()

        Outputs
            nodal (list) : Computed tide nodal factors
            tear (list) : Earth equilibrium argument (in degrees)
        """
        tdir = os.path.join(self.simulation._parentdir,'data','FES2014','calculate_nodal')
        ndays = (self.simulation.time_end - self.simulation.time_start).days

        # compile the code
        if not os.path.exists(os.path.join(tdir,'nodal_func')):
            os.system('cd {}; ifort -o nodal_func tf_main.f90 tf_selfe.f90'.format(tdir))

        # write input
        tidein = os.path.join(tdir,'tide.in')
        with open(tidein,'w+') as fid:
            tide_in = '{}\n{}\n0\n'
            fid.write(tide_in.format(
                ndays, self.simulation.time_start.strftime('%H %d %m %Y')))

        # run the code
        os.system('cd {}; ./nodal_func <tide.in'.format(tdir))

        # read outputs
        nodal = []
        tear = []
        tideout = os.path.join(tdir,'tide_fac.out')
        for tname in self.simulation.tide_names:
            lines=[i for i in open(tideout,'r').readlines() if len(i.split())==3]
            line=[i for i in lines if i.strip().startswith(tname.upper())][0]
            nodal.append(float(line.strip().split()[1]))
            tear.append(float(line.strip().split()[2]))

        os.system('cd {}; rm tide_fac.in tide_fac.out'.format(tdir))
        
        return nodal, tear

    def get_tide_const(self):
        """
        Read global constants for relevant tidal species to prepare bctides.in
        Called by write_bctides()
        
        Outputs:
            amp (list) : Amplitude constants for each tide species
            freq (list) : Angular frequency of each tide species
        """
        tc = np.load(os.path.join(self.simulation._parentdir,'data','FES2014','tide_fac_const.npz'))

        amp = []
        freq = []
        for ti in self.simulation.tide_names:
            ind = np.nonzero(tc['name']==ti)[0]
            amp.append(tc['amp'][ind][0])
            freq.append(tc['freq'][ind][0])

        return amp, freq

    def interp_tides_to_bnd(self,ibnd):
        """
        Function contains the interpolation from FES tide files to
        the boundary nodes of the open boundary. Called by write_bctides()

        Inputs:
            ibnd (int) : Open boundary ID
        Outputs:
            ap (np.ndarray) : Interpolated amplitude and phase
        """
        # Location of FES source files
        fes = os.path.join(self.simulation._parentdir,'data','FES2014')

        # Get bundary lon&lat
        nobn = self.simulation.nobn[ibnd-1]
        sind = self.simulation.iobn[ibnd-1]
        xi = np.mod(self.simulation.x[sind]+360,360)
        yi = self.simulation.y[sind]

        ap = [] # Initialize amp,phase data array
        for m,tname in enumerate(self.simulation.tide_names): 
            if self.simulation.verbose:
                print('Computing amp. and pha. for tide {} of boundary'.format(tname))
            api = [] # Initialize
            for n in np.arange(3):  
                if n==0:
                    fname = os.path.join(fes,'ocean_tide_extrapolated','{}.nc').format(tname.lower())
                    an,pn = 'amplitude','phase'
                if n==1:
                    fname = os.path.join(fes,'eastward_velocity','{}.nc').format(tname.lower())
                    an,pn = 'Ua','Ug'
                if n==2:
                    fname = os.path.join(fes,'northward_velocity','{}.nc').format(tname.lower())
                    an,pn = 'Va','Vg'

                # Read FES tide files from which we are interpolating
                C = xr.open_dataset(fname)
                lon = C['lon'].values
                lat = C['lat'].values
                amp0 = C[an].values/100 # Convert cm to m
                pha0 = C[pn].values
                del C

                # Compute some variables for interp
                fpn = pha0<0
                pha0[fpn] = pha0[fpn]+360
                dxs = np.unique(np.diff(lon))
                dys = np.unique(np.diff(lat))
                if len(dxs)!=1 or len(dys)!=1:
                    sys.exit('{}: lon,lat not uniform specified'.format(fname))
                dx = dxs[0]
                dy = dys[0]

                # Get interp index
                idx = np.floor((xi-lon[0])/dx).astype('int')
                sind = np.nonzero((lon[idx]-xi)>0)[0]
                idx[sind] = idx[sind]-1
                idy = np.floor((yi-lat[0])/dy).astype('int')
                sind = np.nonzero((lat[idy]-yi)>0)[0]
                idy[sind] = idy[sind]-1 
                xrat = (xi-lon[idx])/(lon[idx+1]-lon[idx])
                yrat = (yi-lat[idy])/(lat[idy+1]-lat[idy])
                if sum((xrat>1)|(xrat<0)|(yrat>1)|(yrat<0))!=0:
                    sys.exit('xrat or yrat >1 or <0')

                # Actually do interpolation for amp,pha
                apii = [] # Initialize
                for k in np.arange(2):
                    # Construct a small array around each boundary node
                    if k==0:
                        v0 = np.c_[amp0[idy,idx],
                                   amp0[idy,idx+1],
                                   amp0[idy+1,idx],
                                   amp0[idy+1,idx+1]].T
                        vm = 100
                    if k==1: 
                        v0 = np.c_[pha0[idy,idx],
                                   pha0[idy,idx+1],
                                   pha0[idy+1,idx],
                                   pha0[idy+1,idx+1]].T
                        vm = 370
                    vmax = v0.max(axis=0)
                    vmin = v0.min(axis=0)
                    if k==1:
                        # Deal with phase jump
                        for kk in np.nonzero(abs(vmax-vmin)>180)[0]: 
                            fpn = abs(v0[:,kk]-vmax[kk])>180
                            v0[fpn,kk] = v0[fpn,kk]+360
                    # Determine value at boundary node
                    v1 = v0[0]*(1-xrat)+v0[1]*xrat
                    v2 = v0[2]*(1-xrat)+v0[3]*xrat
                    apiii = v1*(1-yrat)+v2*yrat
                    sind = np.nonzero((vmax>vm)*(vmin<=vm)*(vmin>=0))[0]
                    apiii[sind] = vmin[sind]
                    if sum((vmax>vm)*((vmin>vm)|(vmin<0)))!=0:
                        sys.exit('All junk for amp or pha')
                    # Append to data arrays
                    apii.append(apiii)
                api.append(apii)
            ap.append(api)
        ap = np.array(ap).transpose([1,0,3,2])
        return ap


class Ocean():
    """
    Class for adding oceanic boundary conditions to a SCHISM model
    Files updated: *.th.nc, *.nu.nc
    """
    def __init__(self, simulation, **kwargs):
        """
        Initialize an Ocean object
        """
        self.simulation = simulation
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)

    def __str__(self):
        return 'ocean'

class Meteorology():
    """
    Class for adding meteorology to a SCHISM model
    Files updated: sflux/*.nc
    """
    def __init__(self, simulation, **kwargs):
        """
        Initialize a Meteorology object
        """
        self.simulation = simulation
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)

    def __str__(self):
        return 'met'

class Inflows():
    """
    Class for adding fluvial inflows to a SCHISM model
    Files updated: source.nc
    """
    def __init__(self, simulation, **kwargs):
        """
        Initialize a Tide object
        """
        self.simulation = simulation
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)

    def __str__(self):
        return 'inflows'

class Hotstart():
    """
    Class for applying a "hotstart" to a SCHISM model
    Files updated: hotstart.nc
    """
    def __init__(self, simulation, **kwargs):
        """
        Initialize a Hotstart object
        """
        self.simulation = simulation
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)

    def __str__(self):
        return 'hotstart'

class Tide():
    """
    Class for adding tidal boundary conditions to TxBLEND simulations
    """
    def __init__(self, station_ID, hours_blended=72, **kwargs):
        """
        Initializes tidal boundary object
        
        **Required Inputs**
            station_ID (str) : NOAA station ID to use for tides, both measurements and predictions
            hours_blended (float) : Number of hours over which we blend the tidal observations and predictions
        **Optional Inputs**
            vert_offset (float) : Vertical offset by which to increase or decrease water level. Default none.
            time_offset (str) : Time by which to offset the tidal signal to correct for difference
                in location between station and boundary, expressed as a string readable by pandas.Timedelta().
                For example, "45 min" will shift tidal signal 45 minutes earlier. Default none.
            _datadir (str) : Path to simulation forcings data
        """
        self.station_ID = station_ID
        self.hours_blended = hours_blended
        # Set any other tide attributes
        for attr, value in kwargs.items():
            setattr(self,attr,value)
        
        self._initialize_NOAA_tide() # Initialize tidal BC

    def _initialize_NOAA_tide(self):
        """
        Initialize a tidal boundary using NOAA observations + predictions
        Current steps are: (1) correct for offset between water levels and tide predictions,
        (2) blend the two over the specified blend window, (3) combine, (4) interpolate any NaNs
        """
        # Read downloaded tide data, making sure to parse datetimes
        filename_NOAA_wse = glob.glob(os.path.join(self._datadir,r'wse_NOAA*.csv'))[0]
        obs = pd.read_csv(filename_NOAA_wse, index_col='datetime',
                         parse_dates=True, infer_datetime_format=True)
        obs.rename(columns={self.station_ID: 'waterlevels'}, inplace=True)
        filename_NOAA_pred = glob.glob(os.path.join(self._datadir,r'pred_NOAA*.csv'))[0]
        pred = pd.read_csv(filename_NOAA_pred, index_col='datetime',
                           parse_dates=True, infer_datetime_format=True)
        pred.rename(columns={self.station_ID: 'tidepred'}, inplace=True)
        
        data = pred[['tidepred']].join(obs[['waterlevels']]) # Combine into one dataframe
        
        # Correct for time offset
        if getattr(self,'time_offset',None) is not None:
            data.index = data.index - pd.Timedelta(self.time_offset)
        
        # Find average offset between observations and predictions over this window
        self.pred_offset = np.nanmedian(data['waterlevels'] - data['tidepred'])
        data['tidepred_offset'] = data['tidepred'] + self.pred_offset
        
        # Create epoch array of standard integer hours since initial time
        data['epoch'] = (data.index - data.index[0]) // pd.Timedelta("1 hr")
        
        # Find last valid observation, and work out from that the hours to blend
        last_valid_time = data['waterlevels'].last_valid_index()
        end_blend = float(data[data.index == last_valid_time]['epoch'])
        begin_blend = end_blend - self.hours_blended
        
        # Generate array of weights ranging from 0 to 1 over blend window
        weight=(np.arange(begin_blend,end_blend+1,1)-begin_blend)/(end_blend-begin_blend)
        
        # Blend tide predictions and observations using weight array
        mask = (data['epoch'] >= begin_blend) & (data['epoch'] <= end_blend)
        tp = data[mask]['tidepred_offset'].to_numpy()
        wl = data[mask]['waterlevels'].to_numpy()
        blended = tp*weight + wl*(1-weight)
        
        # Add back into dataframe
        data['blended'] = data['waterlevels'] # copy raw waterlevels
        data.loc[data['epoch'] >= end_blend, 'blended'] = \
            data.loc[data['epoch'] >= end_blend, 'tidepred_offset'] # replace future with predictions
        data.loc[mask, 'blended'] = blended # replace blended window with blended water levels
        
        # Save to attribute, get rid of other columns, eliminate NaNs
        self.data = data['blended'].interpolate(method='linear')
        # End init

    def wse(self, year=None, month=None, day=None, hour=None, date=None):
        """
        Function to return the tidal water surface elevation for
        this boundary at the given date.
        
        **Inputs**
            year, month, day, hour (int) : Datetime at which to return water level
            date (datetime object) : optionally provide pre-existing datetime object
        **Outputs**
            wsurf (float) : Water surface elevation at that time
        """
        # Filter for the date we're looking for
        if date is None:
            date = dt.datetime(year, month, day, hour)
        # Grab water level nearest to that time
        row = self.data.iloc[self.data.index.get_indexer([date], method='nearest')]
        wsurf = float(row.values)
        # Modify value if needed
        wsurf += getattr(self,'vert_offset',0)
        return wsurf

class Inflow():
    """
    Class for adding discharge inflows to TxBLEND simulations
    """
    def __init__(self, **kwargs):
        """
        Initializes any kind of inflow
        
        **Required Inputs**
            ID (str or int) : Integer ID, where to assign inflow
            vary (str) : 'Constant', 'Monthly', or 'Daily'
        **Optional Inputs**
            name (str) : Colloquial name for this inflow; defaults to ID
            gage_IDs (list of str) : USGS gage IDs to use for a varying inflow. Default is
                to sum all gauges in the list. Note that multiple options can be given for
                a single stream by using the or operator "|" inside a single string, with
                preference given to the first option. For example,
                gage_IDs=['08211500|08211200','08211520'] will return
                (08211500 OR 08211200) + 08211520
            values (float or list of floats) : Discharge values for a constant or
                monthly inflow [cfs]; list length must equal 1 or 12
            stream_IDs (list of str) : NWM stream IDs to use for a varying inflow forecast
            adcon (float) : Constant value to add to a varying input
            factr (float) : Factor value by which to scale varying input
            _datadir (str) : Path to simulation forcings data
        """
        # Set inflow attributes
        for attr, value in kwargs.items():
            setattr(self,attr,value)
        # Check for essential attributes
        if getattr(self,'ID',None) is None:
            raise AttributeError("Inflow requires 'vary' to be specified")
        self.ID = str(self.ID) # Ensure it's a string
        if getattr(self,'vary',None) is None:
            raise AttributeError("Inflow requires 'vary' to be specified")

        # Depending on type of input, initialize other details
        if self.vary == 'Constant':
            self._initialize_constant_flow()
        elif self.vary == 'Monthly':
            self._initialize_monthly_flow()
        elif self.vary == 'Daily':
            self._initialize_daily_flow()
        else:
            raise TypeError("Input for 'vary' not recognized. Options are 'Constant', 'Monthly', or 'Daily'")

    def _initialize_constant_flow(self):
        """Initialize a constant inflow"""
        if getattr(self,'values',None) is None:
            raise AttributeError("Constant inflow requires value to be specified")
        if type(self.values)==list:
            if len(self.values) > 1:
                raise TypeError("Inflow of type 'Constant' does not accept multiple values")
            else:
                self.values = self.values[0]
        return

    def _initialize_monthly_flow(self):
        """Initialize a monthly-varying inflow"""
        if getattr(self,'values',None) is None:
            raise AttributeError("Monthly inflow requires values to be specified")
        if len(self.values) != 12:
            raise TypeError("Inflow of type 'Monthly' requires 12 values")
        return

    def _initialize_daily_flow(self):
        """Initialize a daily-varying inflow"""
        if getattr(self,'gage_IDs',None) is None:
            raise AttributeError("Daily inflow requires USGS gage IDs to be specified")
        
        # Read downloaded gage data, making sure to parse datetimes
        filename_USGS = glob.glob(os.path.join(self._datadir,r'flow_USGS*.csv'))[0]
        df = pd.read_csv(filename_USGS, index_col='datetime',
                         parse_dates=True, infer_datetime_format=True)
        
        # Need to narrow down df to the columns included in inflow
        columns = [] # initialize
        # Loop through gages included in this inflow
        for n, ID in enumerate(self.gage_IDs):
            # Check if any gages allow substitutes
            if '|' in ID:
                # If so, we need to figure out which gage to use
                gage_options = ID.split('|') # Separate options
                for gage in gage_options:
                    # Figure out each gage's column name
                    columns.extend([str(c) for c in df.keys() if gage in c])
            else:
                # Figure out single gage's column name
                columns.extend([str(c) for c in df.keys() if ID in c])
        # Filter df down to relevant inflows, and save into attribute
        data = df[columns]

        # Fill data gaps with lower-priority gages until NaNs are <10% of the timeseries
        for n in range(1,len(columns)):
            # Check whether % of NaNs in column 0 is > 10%
            if data.isna().sum()[0]/len(data[columns[0]]) > 0.1:
                # If so, fill NaNs with next-priority gage
                data[columns[0]] = data[columns[0]].fillna(data[columns[n]])
            else:
                # If not, we have enough data
                break
        # Get rid of all but column 0
        self.data = data[columns[0]]
        # clear out sparse nans / nodata by interpolating over them
        self.data = self.data.interpolate(method='linear')
        # TO-DO: blend hind / fore once NWM module is supported
        return

    def Q(self, year=None, month=None, day=None, date=None):
        """
        Function to return the discharge at this inflow for the given date.
        Currently, date requests outside the range of downloaded data return
        the nearest values available.
        
        **Inputs**
            year, month, day (int) : Datetime at which to return discharge
            date (datetime object) : optionally provide pre-existing datetime object
        **Outputs**
            flow (int) : Daily discharge on that day, rounded to nearest integer
        """

        # If inflow is constant, return the same value as always
        if self.vary == 'Constant':
            return round(self.values)
        
        # Otherwise, filter for the date we're looking for
        if date is None:
            date = dt.datetime(year, month, day)
        
        # If inflow is monthly, return the Nth number from values
        if self.vary == 'Monthly':
            return round(self.values[int(date.month)-1])
        
        # If inflow varies daily, read from downloaded data
        if self.vary == 'Daily':
            # Return nearest date in dataframe
            row = self.data.iloc[self.data.index.get_indexer([date], method='nearest')]
            # ^Dates before/after range return first/last row, respectively
            # Sum the values in that row
            flow = np.nansum(row.to_numpy())
            # Modify value if needed
            flow += getattr(self,'adcon',0)
            flow *= getattr(self,'factr',1)
            return round(flow)

class Wind():
    """
    Class for adding wind forcings to TxBLEND simulations
    """
    def __init__(self, speed=0, direction=0, station_IDs=None,
                 NAM_ID=None, **kwargs):
        """
        Initializes wind forcing object. Options include (1) setting a constant
        speed/direction, (2) using wind observations from NOAA stations, (3) using
        forecasted winds from NAM, and blended combinations of these choices.
        
        **Optional Inputs**
            speed (float) : Default or constant wind speed
            direction (float) : Default or constant wind direction in degrees
            station_ID (list of str) : NOAA station IDs to use for wind measurements
                TO-DO: Currently only uses first ID, need to add ability to average more than one
            NAM_ID (str) : Location ID to use for NAM wind forecasts, should match one
                downloaded into forcings folder.
            _datadir (str) : Path to simulation forcings data
        """
        self.speed = speed
        self.direction = direction
        self.station_IDs = station_IDs
        self.NAM_ID = NAM_ID
        # Set any other wind attributes
        for attr, value in kwargs.items():
            setattr(self,attr,value)
        
        if station_IDs is not None:
            self._initialize_NOAA_wind() # initialize observations
            self.data = self.observations.copy()
        
        if NAM_ID is not None:
            self._initialize_NAM_wind() # initialize forecast
            self.data = self.forecast.copy()
        
        if station_IDs is not None and NAM_ID is not None:
            # if both are used, create seamless merged dataset
            self.data = DataSource._initialize_datetime_df(self.observations.index[0], 
                                                   self.forecast.index[-1], freq="1H")
            self.data = self.data.join(self.observations)
            self.data.fillna(self.forecast, inplace=True)
            # NAM data is 3-hourly, fill in the NaNs just in case
            self.data = self.data.interpolate(method='nearest', limit=2)

    def _initialize_NOAA_wind(self):
        """
        Function loads relevant NOAA wind observations and saves them into 'observations'
        attribute with two columns, 'speed' and 'direction'. Also fills some NaNs.
        """
        # Read downloaded wind data, making sure to parse datetimes
        filename_NOAA_wind = glob.glob(os.path.join(self._datadir,r'wind_NOAA*.csv'))[0]
        obs = pd.read_csv(filename_NOAA_wind, index_col='datetime',
                         parse_dates=True, infer_datetime_format=True)
        
        # Need to narrow down df to the stations included
        columns = [] # initialize
        #---------this section will change when we add averaging----
        ID = self.station_IDs[0].split('_')[0]
        # Figure out column names
        columns.extend([str(c) for c in obs.keys() if ID in c])
        # Filter df to relevant stations, rename columns
        obs = obs[columns].rename(columns={ID+'_speed':'speed',
                                           ID+'_direction':'direction'})
        #----------------------------------
        # fill up to 6 hours of NaNs, save into attribute
        self.observations = obs.interpolate(method='nearest', limit=6)
        return

    def _initialize_NAM_wind(self):
        """
        Function loads relevant NAM wind forecasts and saves them into 'forecast'
        attribute with two columns, 'speed' and 'direction'.
        """
        # Read forecasted wind data, making sure to parse datetimes
        filename_NAM_wind = glob.glob(os.path.join(self._datadir,r'wind_NAM*.csv'))[0]
        fore = pd.read_csv(filename_NAM_wind, index_col='datetime',
                           parse_dates=True, infer_datetime_format=True)
        # Figure out column names
        ID = self.NAM_ID
        columns = [str(c) for c in fore.keys() if ID in c]
        # Filter df to relevant location, rename columns
        self.forecast = fore[columns].rename(columns={ID+'_speed':'speed',
                                                      ID+'_direction':'direction'})
        return

    def spd_dir(self, year=None, month=None, day=None, hour=None, date=None):
        """
        Function to return the wind speed and direction at the given date.
        
        **Inputs**
            year, month, day, hour (int) : Datetime at which to return wind
            date (datetime object) : optionally provide pre-existing datetime object
        **Outputs**
            speed (float) : Wind speed at that time
            direction (float) : Wind direction at that time
        """
        # Filter for the date we're looking for
        if date is None:
            date = dt.datetime(year, month, day, hour)
        else:
            # Make sure datetime is rounded to nearest hour to ensure match
            date = date.replace(minute=0, second=0, microsecond=0)
        
        try:
            # Find row in self.data matching that date
            row = self.data[self.data.index == date]
            speed = float(row['speed'])
            direction = float(row['direction'])
        except:
            # If that fails for any reason, return default speed/dir
            speed = self.speed
            direction = self.direction

        return speed, direction

    def spd(self, year=None, month=None, day=None, hour=None, date=None):
        """Convenience wrapper for Wind.speed_dir that returns only speed
        
        **Inputs**
            year, month, day, hour (int) : Datetime at which to return wind
            date (datetime object) : optionally provide pre-existing datetime object
        **Outputs**
            speed (float) : Wind speed at that time
        """
        speed, direction = self.spd_dir(year, month, day, hour, date)
        return speed

    def dir(self, year=None, month=None, day=None, hour=None, date=None):
        """Convenience wrapper for Wind.speed_dir that returns only direction
        
        **Inputs**
            year, month, day, hour (int) : Datetime at which to return wind
            date (datetime object) : optionally provide pre-existing datetime object
        **Outputs**
            direction (float) : Wind direction at that time
        """
        speed, direction = self.spd_dir(year, month, day, hour, date)
        return direction