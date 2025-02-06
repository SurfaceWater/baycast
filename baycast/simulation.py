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
            time_start (str)
            duration (str)
            verbose (bool)
            _parentdir (str)
            _simdir (str)
            datum (str)
            prefer_filtered_Q (bool)
            tide_settings (dict)
            wind_settings (dict)
            inflow_settings (list of dict)
        """
        # First, set defaults from config (might be overwritten by local settings or kwargs)
        self.hindcast_length = config.hindcast_length
        self.forecast_length = config.forecast_length
        self.time_start = config.time_start
        self.time_end = config.time_end
        self.duration = config.duration
        self.tide_names = config.tide_names
        self.verbose = config.verbose
        self._parentdir = config._parentdir
        self._simdir = config._simdir
        self.SED = config.SED
        self.use_hotbase = config.use_hotbase
        
        # Add attribute information based on kwargs
        for attr, value in kwargs.items():
            setattr(self,attr,value)

        # Initialize abstract subclasses
        # super().__init__() # Doesn't work for multiple inheritance
        IO_GEOM.__init__(self)
        Visualization.__init__(self)
        Validation.__init__(self)
        
        self._check_dates() # Make sense of the date information
        # self._prep_validdir() # prep validation directory
        self.read_gr3() # Load mesh, coordinates needed for data download

    def __str__(self):
        text = "This is a TEXAS BAYCAST model.\n" + \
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
                self.time_end = self.time_start + pd.Timedelta(self.duration)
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
            self.time_start = self.time_end - pd.Timedelta(self.duration)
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
    def write_bctides(self):
        """
        Function for writing the "bctides.in" file containing
        astronomical tidal phase and amplitude for all included tidal
        species at each boundary node. Uses data from FES.

        Outputs
            Saves updated "bctides.in" file in self._simdir
        """
        ibnds = [1,] # Order of open boundaries (starts from 1)
        flags = [[5,5,4,4],] # SCHISM bnd flags for each boundary
        if self.SED:
            flags = [[5,5,4,4,3],] # Add bnd flag if SED is active
        Z0 = 0.0 # Add Z0 constant if Z0!=0.0

        # read bndinfo, amp, freq, nodal factor and tear
        amp, freq = self.get_tide_const()
        nodal, tear = self.get_tide_nodal()

        # Write bctides.in
        bctides = os.path.join(self._simdir,'bctides.in')
        fid = open(bctides,'w+')
        fid.write('!{}:00:00 UTC\n'.format(
            self.time_start.strftime('%m/%d/%Y %H')))

        # tidal potential and frequency
        fid.write(' {:d}  {}.000 !number of earth tidal potential, cut-off depth for applying tidal potential\n'.format(
            len(self.tide_names), config.tide_co_depth))
        for i,tname in enumerate(self.tide_names):
            fid.write('{}\n{} {:<.6f}  {:<.9e}  {:7.5f}  {:.2f}\n'.format(
                tname,tname[1],amp[i],freq[i],nodal[i],tear[i]))
        fid.write('{} !nbfr\n'.format(len(self.tide_names)+int(Z0!=0)))
        if Z0!=0:
            fid.write('Z0\n  0.0 1.0 0.0\n')
        for i,tname in enumerate(self.tide_names):
            fid.write('{}\n  {:<.9e}  {:7.5f}  {:.2f}\n'.format(
                tname,freq[i],nodal[i],tear[i])) 
        fid.write('{} !nope\n'.format(self.nob))

        #write tidal harmonic for each boundary
        for i,ibnd in enumerate(ibnds):
            fstr = '{} '+'{} '*len(flags[i])+'!ocean\n'
            fid.write(fstr.format(self.nobn[ibnd-1],*flags[i]))

            # Interpolate to boundary
            ap = self.interp_tides_to_bnd(ibnd)

            # Write tidal amp and phase for elevation
            if Z0!=0:
                fid.write('Z0\n')
                [fid.write('{} 0.0\n'.format(Z0)) for i in np.arange(self.nobn)]
            for m,tname in enumerate(self.tide_names):  
                fid.write('{}\n'.format(tname.lower()))
                for k in np.arange(self.nobn):
                    fid.write('{:8.6f} {:.6f}\n'.format(*ap[0,m,k]))

            # Write tidal amp and phase for velocities
            if Z0!=0:
                fid.write('Z0\n')
                [fid.write('0.0 0.0 0.0 0.0\n') for i in np.arange(self.nobn)]
            for m,tname in enumerate(self.tide_names): 
                fid.write('{}\n'.format(tname.lower()))
                for k in np.arange(nobn):
                    fid.write('{:8.6f} {:.6f} {:8.6f} {:.6f}\n'.format(*ap[1,m,k],*ap[2,m,k]))

        fid.write('1 !temperature relax\n')
        fid.write('1 !salinity relax\n')
        if self.SED:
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
        tdir = os.path.join(self._parentdir,'data','FES2014','calculate_nodal')
        ndays = (self.time_end - self.time_start).days

        # compile the code
        if not os.path.exists(os.path.join(tdir,'nodal_func')):
            os.system('cd {}; ifort -o nodal_func tf_main.f90 tf_selfe.f90'.format(tdir))

        # write input
        tidein = os.path.join(tdir,'tide.in')
        with open(tidein,'w+') as fid:
            tide_in = '{}\n{}\n0\n'
            fid.write(tide_in.format(
                ndays, self.time_start.strftime('%H %d %m %Y')))

        # run the code
        os.system('cd {}; ./nodal_func <tide.in'.format(tdir))

        # read outputs
        nodal = []
        tear = []
        tideout = os.path.join(tdir,'tide_fac.out')
        for tname in self.tide_names:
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
        tc = np.load(os.path.join(self._parentdir,'data','FES2014','tide_fac_const.npz'))

        amp = []
        freq = []
        for ti in self.tide_names:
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
        fes = os.path.join(self._parentdir,'data','FES2014')

        # Get bundary lon&lat
        nobn = self.nobn[ibnd-1]
        sind = self.iobn[ibnd-1]
        xi = np.mod(self.x[sind]+360,360)
        yi = self.y[sind]

        ap = [] # Initialize amp,phase data array
        for m,tname in enumerate(self.tide_names): 
            if self.verbose:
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

    def clip_hycom_extremes(self,ds):
        """
        Screen extreme values in hycom files. Specifically enforces a valid
        range for temperature [0,40], salinity [0,40], wse [-2,2], and
        velocities [-10,10]. Preserves NaNs to interpolate out later.

        Inputs
            ds (xarray.DataSet) : Merged HYCOM simulation data
        Outputs
            ds (xarray.DataSet) : The same dataset, but values outside valid
                range have been clipped.
        """
        # Define valid min/max for each variable
        variable_bounds = {
            'water_temp' : [0,40],
            'salinity' : [0,40],
            'surf_el' : [-2,2],
            'water_u' : [-10,10],
            'water_v' : [-10,10]
        }
        
        # xarray.where() returns the array unchanged where condition is true, and elsewhere sets to specified value
        # Each of these is stuck in try/except in case that variable is absent
        for variable in variable_bounds.keys():
            try:
                # In order to prevent any discontinuities, retain NaNs and interpolate later
                nan_mask = ds[variable].where(ds[variable].isnull(), 0)
                # Enforce minimum bound
                ds[variable] = ds[variable].where(
                    ds[variable] > variable_bounds[variable][0],
                    variable_bounds[variable][0])
                # Enforce maximum bound
                ds[variable] = ds[variable].where(
                    ds[variable] < variable_bounds[variable][1],
                    variable_bounds[variable][1])
                # Reset NaNs
                ds[variable] = xr.where(nan_mask, np.nan, ds[variable])
            except:
                # variable not in dataset
                pass
        return ds

    def hycom_file_date(self,filename):
        """
        There are two possible datetime conventions in the filename.
        Find the filename date (without reading the file) for either.
        
        Inputs:
            filename (str) : Name of a HYCOM file
        Outputs:
            date (pd.datetime) : Pandas datetime in UTC
        """
        filename = os.path.basename(filename)
        filename = filename.lower()[6:-3].replace('_', '')
        if filename.isdigit():
            date = pd.to_datetime(filename[:-2],format='%Y%m%d', utc=True)
        else:
            date = pd.to_datetime(filename[-8:],format='%Y%m%d', utc=True)
        return date

    def write_hotstart(self):
        """
        Function creates an initialization file used to "hot start" tracers
        in the model. Currently interpolates from HYCOM, but will need to add
        the ability to directly use outputs from previous runs.
        
        Inputs:
            None, but relies on the existence of up-to-date HYCOM data in the
            forcings folder.
        Outputs:
            Saves to disk a NetCDF file named "hotstart.nc" in the format
            expected by SCHISM.
        """
        # Variables to be interpolated
        vars_hycom = ['water_temp','salinity']
        vars_schism = ['temp','salt']

        hdir = os.path.join(self._parentdir,'data','HYCOM')
        hycom_files = [os.path.join(hdir,f) for f in os.listdir(hdir)]

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.time_start - pd.Timedelta('1 day')
        end_date = self.time_start + pd.Timedelta('1 day')

        # Filter only files within valid time range
        hycom_files = [f for f in hycom_files if self.hycom_file_date(f) >= begin_date and self.hycom_file_date(f) <= end_date]

        # Load hycom files to get dimensions
        ds = xr.open_mfdataset(hycom_files)
        # Filter any bad data
        ds = self.clip_hycom_extremes(ds)

        # Get SCHISM node xyz
        lxi = self.x % 360
        lyi = self.y
        lzi0 = abs(self.compute_zcor()).T # Positive convention
        # Find time closest to model start time
        idt = np.argmin(abs(pd.to_datetime(ds['time'], utc=True)-self.time_start))

        # Get HYCOM node xyz
        sx = np.array(ds['lon'][:]) % 360 # hycom lon
        sy = np.array(ds['lat'][:]) # hycom lat
        sz = np.array(ds['depth'][:]) # hycom depth
        lzi0[lzi0>=sz.max()] = sz.max()-1e-6 # adjust model z-coord to not exceed hycom depth

        # Initialize
        ts_interp = {}
        [exec("ts_interp['{}']=[]".format(i)) for i in vars_schism]
        # Iterate over vertical layers
        for k in np.arange(self.nvrt):
            lzi = lzi0[k]
            #for each variable
            for m,var_h in enumerate(vars_hycom):
                # Get array of values at time_0 and interpolate
                cv = np.array(ds[var_h][idt,:,:,:])
                layer = self.interp_between_grids(cv,sx,lxi,sy,lyi,sz,lzi,True)
                # Save interpolated layer
                ts_interp[vars_schism[m]].append(layer)

        # Convert to arrays
        for var_s in vars_schism:
            ts_interp[var_s] = np.array(ts_interp[var_s])

        # Lump into node- and element-centered variables
        tr_nd = np.r_[ts_interp['temp'][None,...],ts_interp['salt'][None,...]].T
        tr_el = tr_nd[self.mesh[:,:3]].mean(axis=1)

        # Create NetCDF
        xrds = xr.Dataset(
            data_vars = {
                'time' : (['one'], np.array([0], dtype=float)),
                'iths' : (['one'], np.array([0], dtype=int)),
                'ifile' : (['one'], np.array([1], dtype=int)),
                'nsteps_from_cold' : (['one'], np.array([0], dtype=int)),
                'idry_e' : (['elem'], np.zeros(self.ne, dtype=int)),
                'idry_s' : (['side'], np.zeros(self.ns, dtype=int)),
                'idry' : (['node'], np.zeros(self.nn, dtype=int)),
                'eta2' : (['node'], np.zeros(self.nn)),
                'cumsum_eta' : (['node'], np.zeros(self.nn)),
                'we' : (['elem','nVert'], np.zeros([self.ne,self.nvrt])),
                'su2' : (['side','nVert'], np.zeros([self.ns,self.nvrt])),
                'sv2' : (['side','nVert'], np.zeros([self.ns,self.nvrt])),
                'q2' : (['node','nVert'], np.zeros([self.nn,self.nvrt])),
                'xl' : (['node','nVert'], np.zeros([self.nn,self.nvrt])),
                'dfv' : (['node','nVert'], np.zeros([self.nn,self.nvrt])),
                'dfh' : (['node','nVert'], np.zeros([self.nn,self.nvrt])),
                'dfq1' : (['node','nVert'], np.zeros([self.nn,self.nvrt])),
                'dfq2' : (['node','nVert'], np.zeros([self.nn,self.nvrt])),
                'tr_el' : (['elem','nVert','ntracers'], tr_el),
                'tr_nd' : (['node','nVert','ntracers'], tr_nd),
                'tr_nd0' : (['node','nVert','ntracers'], tr_nd),
            }
        )

        # Add some attributes
        for dv in xrds.data_vars:
            xrds[dv].attrs = {'dimnname' : list(xrds[dv].dims)}
        xrds.attrs = {
            'file_format' : 'NETCDF4',
            'dimname' : list(xrds.dims),
            'dims' : [xrds.dims[d] for d in xrds.dims],
            'vars' : list(xrds.data_vars),
            'title': 'SCHISM hotstart file',
            'intitution': 'Texas Water Development Board',
            'source': 'HYCOM',
            'creator_name': 'Kyle Wright',
            'creator_email': 'Kyle.Wright at twdb.texas.gov',
            'Conventions': 'Not CF Compliant',
            'summary': 'hotstart file for initializing TWDB SCHISM model',
            'history': 'Data interpolated from HYCOM results nearest to model initialization time',
            'references': 'https://schism-dev.github.io/schism/master/index.html',
            'keywords': 'SCHISM, hydrodynamic model, coastal, estuary, Texas',
            'license': 'Freely Distributed'
        }

        # Update with hotbase
        if self.use_hotbase is True:
            xrds = self.update_with_hotbase(xrds)

        # Save to disk in relevant folder
        xrds.to_netcdf(os.path.join(self._simdir,'hotstart.nc'))
        return

    def update_with_hotbase(self,xrds):
        """
        Function updates the hotstart.nc file with values from a previous
        run's "hotbase" file. Only applied to the top config.hotbase_co_depth
        layers of water, below which HYCOM is used.
        
        Inputs:
            xrds (xarray dataset) : hotstart.nc file to update
        Outputs:
            The same input dataset updated with values from hotbase
        """
        # TO-DO: Need to determine general hotbase_file path
        hotbase_file = os.path.join(self._parentdir,'outputs','2018_sz_40layer.npz')
        # be careful of nan values in hotbase
        try:
            prev_tracers = xr.load_dataset(hotbase_file)
        except:
            prev_tracers = np.load(hotbase_file)

        # Initialize some variables
        mxy = np.c_[prev_tracers['x'], prev_tracers['y']]
        bxy = np.c_[self.x, self.y]
        fp = abs(self.bathy)<=config.hotbase_co_depth

        # Loop through vertical layers
        for k in np.arange(self.nvrt):
            # currently only surface layer is used (why?)
            tmptemp = prev_tracers['temp'][:,-1] # [:,min(len(prev_tracers['temp'][0])-1,k)]
            tmpsalt = prev_tracers['salt'][:,-1] # [:,min(len(prev_tracers['salt'][0])-1,k)]
            
            # Don't use extreme values
            mfp=(abs(tmptemp)<99)*(abs(tmpsalt)<99)
            
            # Update node values
            xrds['tr_nd'].values[fp,k,0] = scipy.interpolate.griddata(
                mxy[mfp], tmptemp[mfp], bxy[fp], 'nearest', rescale=True)
            xrds['tr_nd'].values[fp,k,1] = scipy.interpolate.griddata(
                mxy[mfp], tmpsalt[mfp], bxy[fp], 'nearest', rescale=True)
            # Update element values
            xrds['tr_el'][:,k,0] = self.interp_node_to_elem(xrds['tr_nd'].values[:,k,0]) # to element
            xrds['tr_el'][:,k,1] = self.interp_node_to_elem(xrds['tr_nd'].values[:,k,1]) # to element

        xrds['tr_nd0'] = xrds['tr_nd']

        return xrds

    def write_BC(self):
        """
        Function to generate BC {var}.th.nc files. Data interpolated
        to model boundary from HYCOM outputs.

        Inputs:
            None, but relies on the existence of up-to-date HYCOM data in
            the forcings folder.
        Outputs:
            Saves to disk the NetCDF files named "*.th.nc" in the format
            expected by SCHISM.
        """
        # Variables for each file
        filenames = ['elev2D.th.nc','TEM_3D.th.nc','SAL_3D.th.nc','uv3D.th.nc']
        vars_hycom = ['surf_el','water_temp','salinity',['water_u','water_v']] # variable names in hycom
        vars_schism = ['elev','temp','salt',['u','v']] # variable names in schism

        hdir = os.path.join(self._parentdir,'data','HYCOM')
        hycom_files = [os.path.join(hdir,f) for f in os.listdir(hdir)]

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.time_start
        end_date = self.time_end + pd.Timedelta('1 day')

        # Filter only files within valid time range
        hycom_files = [f for f in hycom_files if self.hycom_file_date(f) >= begin_date and self.hycom_file_date(f) <= end_date]

        # Load hycom files to get dimensions
        # TO-DO: This command won't work well at HYCOM version breaks, fix later with loop
        ds = xr.open_mfdataset(hycom_files)
        # Filter any bad data
        ds = self.clip_hycom_extremes(ds)

        # Get SCHISM boundary node xyz
        # 2D grid for wse
        lxi0 = self.x[self.iobn[0]] % 360
        lyi0 = self.y[self.iobn[0]]
        # 3D grid for everything else
        lxi = np.tile(lxi0,[self.nvrt,1]).T.ravel()
        lyi = np.tile(lyi0,[self.nvrt,1]).T.ravel()
        lzi = abs(self.compute_zcor()[self.iobn[0]].ravel()) # Positive convention

        # Get HYCOM node xyz
        sx = np.array(ds['lon'][:]) % 360 # hycom lon
        sy = np.array(ds['lat'][:]) # hycom lat
        sz = np.array(ds['depth'][:]) # hycom depth
        lzi[lzi>=sz.max()] = sz.max()-1e-6 # adjust model z-coord to not exceed hycom depth

        # Target times
        dti = DataSource._initialize_datetime_df(begin_date, end_date, "3H")

        # for each filename
        for fn,filename in enumerate(filenames):
            # Variables which go in that file
            vars_h = vars_hycom[fn]
            vars_s = vars_schism[fn]
            if isinstance(vars_h,str):
                vars_h = [vars_h]
                vars_s = [vars_s]
            # Initialize for storage
            ts_interp = {'time':[]}
            [exec("ts_interp['{}']=[]".format(i)) for i in vars_s]
            # Get the name of the time variable, which can vary
            time_name = ds[vars_h[0]].dims[0]
            # Get datetimes for that variable in UTC
            hycom_times = pd.to_datetime(ds[time_name], utc=True)

            # for each time
            for target_time in dti.index:
                try:
                    # Find the time index in the HYCOM data
                    tt = int(np.argwhere(hycom_times==target_time))
                    ts_interp['time'].append(tt)

                    # for each variable in that filename
                    for sk,var_h in enumerate(vars_h):
                        # Grab data for that time
                        cv = np.array(ds[var_h][tt])
                        if vars_s[sk]=='elev':
                            # If 2D, ignore z
                            bc_t = self.interp_between_grids(
                                cv,sx,lxi0,sy,lyi0,filter_nan=True)
                        else:
                            # If 3D, include z
                            bc_t = self.interp_between_grids(
                                cv,sx,lxi,sy,lyi,sz,lzi,True)
                        # Save interpolated layer
                        ts_interp[vars_s[sk]].append(bc_t)
                except:
                    # Time must not be available in HYCOM results
                    pass

            # Convert all variables to arrays
            [exec("ts_interp['{}']=np.array(ts_interp['{}'])".format(
                i,i)) for i in ts_interp.keys()]

            # Interp in time if any data was missing
            if len(ts_interp['time'])!=len(dti):
                for var_s in vars_s:
                    ts_interp[var_s] = scipy.interpolate.interp1d(
                        hycom_times[ts_interp['time']],
                        ts_interp[var_s], axis=0)(dti.index)

            # TO-DO: Low pass filter the data
            # svi = pylib.lpfilt(svi,dt,0.5)

            # Convert times to seconds
            ts_interp['time'] = DataSource._to_float(
                hycom_times[ts_interp['time']], dti.index[0])
            # Reshape the data
            [exec("ts_interp['{}']=ts_interp['{}'].reshape([{},{},{}])".format(
                i,i,len(dti),self.nobn,self.nvrt)) for i in vars_s if i!='elev']

            # Package dataset into appropriate shapes for NetCDF
            if 'elev' in filename:
                time_series = ts_interp['elev'][...,None,None] + config.boundary_wse_offset
            elif 'uv' in filename:
                time_series = np.c_[ts_interp['u'][...,None],ts_interp['v'][...,None]]
            else:
                time_series = ts_interp[vars_s[0]][...,None]

            # Create NetCDF
            xrds = xr.Dataset(
                coords = {'time' : (['time'], ts_interp['time'])},
                data_vars = {
                    'time_step' : (['one'], np.array([10800.])),
                    'time_series' : (['time','nOpenBndNodes',
                                      'nLevels','nComponents'], time_series)
                }
            )
            xrds['time'].attrs = {
                'standard_name': 'time',
                'long_name': 'simulation time in seconds',
                'units': 'seconds since {t}'.format(
                    t=self.time_start.strftime('%Y-%m-%dT%H:%M:%SZ'))
            }
            xrds['time_step'].attrs = {'long_name': 'time step in seconds'}
            xrds['time_series'].attrs = {'variable': filename.split('.')[0]}
            xrds.attrs = {
                'file_format' : 'NETCDF4',
                'dimname' : list(xrds.dims),
                'dims' : [xrds.dims[d] for d in xrds.dims],
                'vars' : list(xrds.data_vars),
                'title': 'SCHISM boundary condition file',
                'intitution': 'Texas Water Development Board',
                'source': 'HYCOM',
                'creator_name': 'Kyle Wright',
                'creator_email': 'Kyle.Wright at twdb.texas.gov',
                'Conventions': 'Not CF Compliant',
                'summary': 'boundary condition file for forcing TWDB SCHISM model',
                'history': 'Data interpolated from HYCOM results to boundary nodes',
                'references': 'https://schism-dev.github.io/schism/master/index.html',
                'keywords': 'SCHISM, hydrodynamic model, coastal, estuary, Texas',
                'license': 'Freely Distributed'
            }

            # Save to disk in relevant folder
            xrds.to_netcdf(os.path.join(self._simdir,filename))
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


