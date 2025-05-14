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
from .data_sources import DataSource, GFS, NARR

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

    def generate(self):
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
        filenames = ['elev2D.th.nc','TEM_3D.th.nc','SAL_3D.th.nc','uv3D.th.nc','TEM_nu.nc','SAL_nu.nc']
        nudging_filenames = [None,None,None,None,'TEM_nudge.gr3','SAL_nudge.gr3']
        vars_hycom = ['surf_el','water_temp','salinity',['water_u','water_v'],'water_temp','salinity'] # variable names in hycom
        vars_schism = ['elev','temp','salt',['u','v'],'temp','salt'] # variable names in schism

        hdir = os.path.join(self.simulation._parentdir,'data','HYCOM')
        hycom_files = [os.path.join(hdir,f) for f in os.listdir(hdir)]

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start
        end_date = self.simulation.time_end + pd.Timedelta('1 day')

        # Filter only files within valid time range
        hycom_files = [f for f in hycom_files if self.hycom_file_date(f) >= begin_date and self.hycom_file_date(f) <= end_date]

        # Load hycom files to get dimensions
        # TO-DO: This command won't work well at HYCOM version breaks, fix later with loop
        ds = xr.open_mfdataset(hycom_files)
        # Filter any bad data
        ds = self.clip_hycom_extremes(ds)

        # Get SCHISM boundary node xyz
        # 2D grid for wse
        lxi0 = self.simulation.x[self.simulation.iobn[0]] % 360
        lyi0 = self.simulation.y[self.simulation.iobn[0]]
        # 3D grid for everything else (z-coord is computed later)
        lxi = np.tile(lxi0,[self.simulation.nvrt,1]).T.ravel()
        lyi = np.tile(lyi0,[self.simulation.nvrt,1]).T.ravel()

        # Get HYCOM node xyz
        sx = np.array(ds['lon'][:]) % 360 # hycom lon
        sy = np.array(ds['lat'][:]) # hycom lat
        sz = np.array(ds['depth'][:]) # hycom depth

        # for each filename
        for fn,filename in enumerate(filenames):
            # Determine whether this is a boundary or nudging file
            if '_nu' not in filename:
                # Boundary th.nc file
                dti = DataSource._initialize_datetime_df(begin_date, end_date, "3H")
                lzi = abs(self.simulation.compute_zcor()[self.simulation.iobn[0]].ravel())
            else:
                # Nudging nu.nc file
                dti = DataSource._initialize_datetime_df(begin_date, end_date, "1D")
                self.simulation.read_gr3(nudging_filenames[fn])
                bind = np.unique(self.simulation.mesh[
                    self.simulation.interp_node_to_elem(self.simulation.TEM_nudge)!=0,:])
                bind = bind[bind>=0] # any elem with nudging coeff > 0
                lzi = abs(self.simulation.compute_zcor()[self.simulation.sigma[bind]].ravel())
            lzi[lzi>=sz.max()] = sz.max()-1e-6 # adjust model z-coord to not exceed hycom depth
            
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
                            # Note that lzi variable is different for nu and th files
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

            # Convert times to epoch
            ts_interp['time'] = DataSource._to_float(
                hycom_times[ts_interp['time']], dti.index[0])
            # Reshape the data
            [exec("ts_interp['{}']=ts_interp['{}'].reshape([{},{},{}])".format(
                i,i,len(dti),self.simulation.nobn,self.simulation.nvrt)) for i in vars_s if i!='elev']

            # Package dataset into appropriate shapes for NetCDF
            if 'elev' in filename:
                time_series = ts_interp['elev'][...,None,None] + config.boundary_wse_offset
            elif 'uv' in filename:
                time_series = np.c_[ts_interp['u'][...,None],ts_interp['v'][...,None]]
            else:
                time_series = ts_interp[vars_s[0]][...,None]

            # Create NetCDF file according to conventions
            if '_nu' not in filename:
                # Boundary th.nc file
                xrds = xr.Dataset(
                    coords = {'time' : (['time'], ts_interp['time'])},
                    data_vars = {
                        'time_step' : (['one'], np.array([10800.])),
                        'time_series' : (['time','nOpenBndNodes',
                                          'nLevels','nComponents'], time_series)
                    }
                )
                xrds['time_series'].attrs = {'variable': filename.split('.')[0]}
                xrds['time_step'].attrs = {'long_name': 'time step in seconds'}
                xrds['time'].attrs = {
                    'standard_name': 'time',
                    'long_name': 'simulation time in seconds',
                    'units': 'seconds since {t}'.format(
                        t=self.simulation.time_start.strftime('%Y-%m-%dT%H:%M:%SZ'))
                }
            else:
                # Nudging nu.nc file
                xrds = xr.Dataset(
                    coords = {'time' : (['time'], ts_interp['time']/86400.)},
                    data_vars = {
                        'map_to_global_node' : (['node'], bind+1),
                        'tracer_concentration' : (['time','node',
                                                   'nLevels','one'], time_series)
                    }
                )
                xrds['tracer_concentration'].attrs = {'variable': filename.split('.')[0]}
                xrds['map_to_global_node'].attrs = {'long_name': 'map array index to mesh node',
                                                    'units': 'index_start_1'}
                # Add metadata
                xrds['time'].attrs = {
                    'standard_name': 'time',
                    'long_name': 'simulation time in days',
                    'units': 'days since {t}'.format(
                        t=self.simulation.time_start.strftime('%Y-%m-%dT%H:%M:%SZ'))
                }

            # Add metadata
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
            xrds.to_netcdf(os.path.join(self.simulation._simdir,filename))
        return

    @staticmethod
    def clip_hycom_extremes(ds):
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

    @staticmethod
    def hycom_file_date(filename):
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

    @staticmethod
    def interp_between_grids(cv,sx,lxi,sy,lyi,sz=None,lzi=None,filter_nan=False):
        """
        Function for interpolating data from a source 3D grid (e.g. HYCOM) to a target
        grid (e.g. this SCHISM model), returning either a 2D or 1D layer depending on
        the shape of the specified target coordinates.
        
        Used for hotstart, ocean boundary, and nudging inputs.
        
        Inputs
            cv (2D or 3D array) : Actual values from the source dataset
            sx (1D array) : X coordinates of the source dataset
            lxi (1D array) : X coordinates of the target dataset
            sy (1D array) : Y coordinates of the source dataset
            lyi (1D array) : Y coordinates of the target dataset
            sz (1D array) : Z coordinates of the source dataset, optional
            lzi (1D array) : Z coordinates of the target dataset, optional
            filter_nan (bool) : If true, removes NaN and extreme values > 1e3
        Outputs
            Returns a 1D array the same shape as lxi containing the
                interpolated values. If input is 2D, output is likely a
                line, and if input is 3D, output is likely a plane.
        """
        # Used for hotstart and 3D *th.nc files
        # lxi, lyi, and lzi generally differ between different applications
        # sx,sy,sz are usually the same but can vary in time
        if lzi is None:
            ignore_z = True
        else:
            ignore_z = False
        
        # Find the nearest data to each node
        idx=((lxi[:,None]-sx[None,:])>=0).sum(axis=1)-1
        ratx=(lxi-sx[idx])/(sx[idx+1]-sx[idx])
        idy=((lyi[:,None]-sy[None,:])>=0).sum(axis=1)-1
        raty=(lyi-sy[idy])/(sy[idy+1]-sy[idy])
        if not ignore_z:
            idz=((lzi[:,None]-sz[None,:])>=0).sum(axis=1)-1
            ratz=(lzi-sz[idz])/(sz[idz+1]-sz[idz])
        
        # Surround each target node with a (flattened) square/cube of source data
        if ignore_z:
            # 2D problem, create square
            v0=np.array([cv[idy,idx],cv[idy,idx+1],cv[idy+1,idx],cv[idy+1,idx+1]])
        else:
            # 3D problem, create cube
            v0 = np.array(
                [cv[idz,idy,idx],cv[idz,idy,idx+1],cv[idz,idy+1,idx],cv[idz,idy+1,idx+1],
                 cv[idz+1,idy,idx],cv[idz+1,idy,idx+1],cv[idz+1,idy+1,idx],cv[idz+1,idy+1,idx+1]]
            )
        
        # Apply NaN and extrema filter if filter_nan is true
        if filter_nan:
            if ignore_z:
                bxyz = np.c_[lxi,lyi]
            else:
                bxyz = np.c_[lxi,lyi,lzi]
            for ii in np.arange(v0.shape[0]):
                fpn = abs(v0[ii])>1e3
                fpn[np.isnan(v0[ii])] = True
                v0[ii,fpn]=scipy.interpolate.griddata(
                    bxyz[~fpn,:],v0[ii,~fpn],bxyz[fpn,:],'nearest',rescale=~ignore_z)
        
        # Compute the weighted sum of the surrounding data points
        v11=v0[0]*(1-ratx)+v0[1]*ratx
        v12=v0[2]*(1-ratx)+v0[3]*ratx
        v1=v11*(1-raty)+v12*raty
        if ignore_z:
            return v1
        v21=v0[4]*(1-ratx)+v0[5]*ratx
        v22=v0[6]*(1-ratx)+v0[7]*ratx
        v2=v21*(1-raty)+v22*raty
        vi=v1*(1-ratz)+v2*ratz
        return vi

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

    def reformat_gfs(self):
        """
        Function for finding downloaded GFS data and reformatting it to SCHISM expectations
        """
        # TO-DO: Determine best available GFS file in folder
        # Open file and reformat variables
        met = xr.open_dataset(filename_raw)
        met = met.rename({v: k for k, v in GFS.var_names.items()})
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
        met_air = self._reformat_air_gfs(met, lat, lon, base_date)
        met_prc = self._reformat_prc_gfs(met, lat, lon, base_date)
        met_rad = self._reformat_rad_gfs(met, lat, lon, base_date)

        # Save to data folder
        basename = 'sflux_{type}_{pri}.01.nc'
        filename = os.path.join(self.simulation._parentdir,'data','GFS',basename)

        met_air.to_netcdf(filename.format(
            type='air', pri=config.met_priority_GFS), unlimited_dims='time')
        met_prc.to_netcdf(filename.format(
            type='prc', pri=config.met_priority_GFS), unlimited_dims='time')
        met_rad.to_netcdf(filename.format(
            type='rad', pri=config.met_priority_GFS), unlimited_dims='time')
        return

    def reformat_narr(self):
        """
        Function for finding downloaded NARR data and reformatting it to SCHISM expectations
        """
        # Reformat files to SCHISM expectations
        self._reformat_air()
        self._reformat_prc()
        self._reformat_rad()
        return

    def _reformat_air_gfs(self, met, lat, lon, base_date):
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

    def _reformat_prc_gfs(self, met, lat, lon, base_date):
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

    def _reformat_rad_gfs(self, met, lat, lon, base_date):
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

    def _reformat_air_narr(self):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "air" file, containing wind velocity, pressure, and temperature.
        """
        files_uwind = glob.glob(os.path.join(self.simulation._parentdir,'data','NARR','NARR_uwind*.nc'))
        files_vwind = glob.glob(os.path.join(self.simulation._parentdir,'data','NARR','NARR_vwind*.nc'))
        files_prmsl = glob.glob(os.path.join(self.simulation._parentdir,'data','NARR','NARR_prmsl*.nc'))
        files_stmp = glob.glob(os.path.join(self.simulation._parentdir,'data','NARR','NARR_stmp*.nc'))
        files_spfh = glob.glob(os.path.join(self.simulation._parentdir,'data','NARR','NARR_spfh*.nc'))

        basename = 'sflux_air_{pri}.0{n}.nc'
        filename = os.path.join(self.simulation._parentdir,'data','NARR',basename)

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

            met_air.to_netcdf(filename.format(n=n,pri=config.met_priority_NARR), unlimited_dims='time')
        return

    def _reformat_prc_narr(self):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "prc" files, containing precipitation flux.
        """
        files_prate = glob.glob(os.path.join(self.simulation._parentdir,'data','NARR','NARR_prate*.nc'))

        basename = 'sflux_prc_{pri}.0{n}.nc'
        filename = os.path.join(self.simulation._parentdir,'data','NARR',basename)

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

            met_prc.to_netcdf(filename.format(n=n, pri=config.met_priority_NARR), unlimited_dims='time')
        return

    def _reformat_rad_narr(self):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "rad" file, containing downward radiation.
        """
        files_dlwrf = glob.glob(os.path.join(self.simulation._parentdir,'data','NARR','NARR_dlwrf*.nc'))
        files_dswrf = glob.glob(os.path.join(self.simulation._parentdir,'data','NARR','NARR_dswrf*.nc'))

        basename = 'sflux_rad_{pri}.0{n}.nc'
        filename = os.path.join(self.simulation._parentdir,'data','NARR',basename)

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

            met_rad.to_netcdf(filename.format(n=n,pri=config.met_priority_NARR), unlimited_dims='time')
        return

class Fluvial():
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

    def generate(self):
        """
        
        """
        flows = self.build_forecast(self.build_hindcast('flow'))
        temps = self.build_forecast(self.build_hindcast('temp'))

        # Reshape temps to add salinity=0 everywhere
        msource = np.c_[temps.to_numpy(), np.zeros(temps.shape)].reshape(
            len(temps),2,len(self.simulation.inflow_settings))

        coords = [[i['lon'], i['lat']] for i in self.simulation.inflow_settings]
        ele = self.simulation.nearest_elem(coords)

        xrds = xr.Dataset(
            coords = {
                'time_vsource' : (['time_vsource'], np.arange(len(flows))),
                'time_msource' : (['time_msource'], np.arange(len(flows)))},
            data_vars = {
                'source_elem' : (['nsources'], np.array(ele, dtype=int)+1),
                'vsource' : (['time_vsource','nsources'], flows.to_numpy()),
                'msource' : (['time_msource','ntracers','nsources'], msource),
                'time_step_msource' : (['one'], np.array([86400.])),
                'time_step_vsource' : (['one'], np.array([86400.])),
                'time_step_vsink' : (['one'], np.array([86400.])) # Do we need this?
            }
        )
        xrds['time_vsource'].attrs = {
            'standard_name': 'time',
            'long_name': 'time',
            'units': 'days since {t}'.format(t=self.simulation.time_start.strftime('%Y-%m-%dT%H:%M:%SZ')),
            'coverage_content_type': 'coordinate',
            'calendar': 'standard',
            'axis': 'T'
        }
        xrds['time_msource'].attrs = xrds['time_vsource'].attrs
        xrds['source_elem'].attrs = {
            'long_name': 'source element index',
            'units': 'index_start_1'
        }
        xrds['vsource'].attrs = {
            'standard_name': 'water_volume_transport_in_river_channel',
            'long_name': 'source discharge',
            'units': 'm^3/s',
            'coverage_content_type': 'physicalMeasurement',
            'coordinates': 'time source_elem',
            'type' : 'data'
        }
        xrds['msource'].attrs = {
            'standard_name': 'water_temperature and water_salinity',
            'long_name': 'source temperature and salinity',
            'units': 'degree_C and 1',
            'coverage_content_type': 'physicalMeasurement',
            'coordinates': 'time source_elem',
            'type' : 'data'
        }
        xrds['time_step_vsource'].attrs = {'long_name': 'time step in seconds'}
        xrds['time_step_msource'].attrs = {'long_name': 'time step in seconds'}
        xrds.attrs = {
            'file_format' : 'NETCDF4',
            'dimname' : list(xrds.dims)+['nsinks','time_vsink'],
            'dims' : [xrds.dims[d] for d in xrds.dims]+[0,0],
            'vars' : list(xrds.data_vars),
            'title': 'SCHISM boundary condition file',
            'intitution': 'Texas Water Development Board',
            'source': 'USGS, NOAA, IBWC',
            'creator_name': 'Kyle Wright',
            'creator_email': 'Kyle.Wright at twdb.texas.gov',
            'Conventions': 'CF-1.10, ACDD-1.3',
            'summary': 'Inflow file for forcing TWDB SCHISM model',
            'history': 'Data pre-processed to continuous timeseries',
            'references': 'https://schism-dev.github.io/schism/master/index.html',
            'keywords': 'SCHISM, hydrodynamic model, coastal, estuary, Texas',
            'license': 'Freely Distributed'
        }
        # Save to disk in relevant folder
        xrds.to_netcdf(os.path.join(self.simulation._simdir,'source.nc'))
        return

    def sort_gage_IDs(self, key='gage_IDs'):
        """
        Sort through all inflows to find the observation stations at which we
        need to download a given data type, as specified by the inflows key name.
        
        **Inputs**
            key (str) : Key of the 'inflows' dictionary through which to search.
                Options are currently 'gage_IDs' and 'temp_IDs'
        **Outputs**
            Three lists of station IDs in the order (IDs_NOAA, IDs_USGS, IDs_IBWC)
        """
        IDs_noaa = [] # Initialize lists
        IDs_usgs = []
        IDs_ibwc = []

        for inflow in self.simulation.inflow_settings:
            for gage_ID in inflow[key]:
                if '|' not in gage_ID:
                    if len(gage_ID)==7:
                        IDs_noaa.extend([gage_ID])
                    elif len(gage_ID)==8:
                        IDs_usgs.extend([gage_ID])
                    elif len(gage_ID)==9:
                        IDs_ibwc.extend([gage_ID])
                else:
                    gage_options = gage_ID.split('|')
                    for gage_option in gage_options:
                        if len(gage_option)==7:
                            IDs_noaa.extend([gage_option])
                        elif len(gage_option)==8:
                            IDs_usgs.extend([gage_option])
                        elif len(gage_option)==9:
                            IDs_ibwc.extend([gage_option])
                        else:
                            print('Gage %s not recognized' % gage_option)

        IDs_noaa = sorted(list(set(IDs_noaa)))
        IDs_usgs = sorted(list(set(IDs_usgs)))
        IDs_ibwc = sorted(list(set(IDs_ibwc)))
        IDs_ibwc = [i[1:] for i in IDs_ibwc] # Get rid of starting I in each ID
        return IDs_noaa, IDs_usgs, IDs_ibwc

    def build_hindcast(self, keyword='flow'):
        """
        Sorts through the downloaded data for streamflow/temperature and creates a timeseries
        for each inflow point. Returns a cleaned pandas dataframe with data for all hindcast
        days and NaNs for all forecast days.
        
        **Inputs**
            keyword (str) : Either 'flow' or 'temp'; specifies which data type to use
        **Outputs**
            Pandas dataframe containing cleaned hindcast data, with one column for each inflow
        """
        import glob
        keyterm = {'flow':'gage_IDs','temp':'temp_IDs'}

        dfs = []
        # Use glob to find all files with 'flow' in the filename
        files = glob.glob(os.path.join(self.simulation._parentdir,'data','OBS','*%s*.csv' % keyword))
        for file_path in files:
            dfs.append(pd.read_csv(file_path, index_col='datetime',
                       parse_dates=True, infer_datetime_format=True))
        # Combine all files into one DataFrame
        df = pd.concat(dfs, axis=1)
        
        # First gap-filling:
        df = df.interpolate(method='linear', limit=7).ffill().bfill() # newer pandas allows limit_area='outside' for ffill/bfill, add asap
        
        # Initialize a new container for the inflows matching the simulation window
        data = DataSource._initialize_datetime_df(
            self.simulation.time_start, self.simulation.time_end, freq='1D').tz_localize(None)

        # Loop through inflows
        for inflow in self.simulation.inflow_settings:
            data[inflow['name']] = np.nan # Initialize inflow column to NaN
            factor = inflow['ratio'] # only used for keyword=='flow'

            # Loop through all associated gages
            for n, gage_ID in enumerate(inflow[keyterm[keyword]]):
                gage_ID = gage_ID.replace('I','') # Delete I from IBWC gages
                if '|' not in gage_ID:
                    # If there's only one option, just find column and add data
                    gage_col = [col for col in df.columns if gage_ID in col][0]
                    if n==0:
                        # Replace NaNs with flow data
                        data[inflow['name']] = data[inflow['name']].fillna(df[gage_col])
                    elif n>0 and keyword=='flows':
                        # Sum over inflows
                        data[inflow['name']] += df[gage_col]
                else:
                    # For multiple options, initialize a new container for just that river
                    multiflow = DataSource._initialize_datetime_df(
                        self.simulation.time_start, self.simulation.time_end, freq='1D').tz_localize(None)
                    multiflow[inflow['name']] = np.nan
                    gage_options = gage_ID.split('|') # Find all gage options
                    for gage_option in gage_options:
                        try:
                            # Check for that gage in order of priority. If it exists, fill NaNs
                            gage_col = [col for col in df.columns if gage_option in col][0]
                            multiflow[inflow['name']] = multiflow[inflow['name']].fillna(df[gage_col])
                        except:
                            continue
                    # Once that river has been processed, either fill or add that data to inflow. 
                    if n==0:
                        data[inflow['name']] = data[inflow['name']].fillna(multiflow[inflow['name']])
                    elif n>0 and keyword=='flows':
                        data[inflow['name']] += multiflow[inflow['name']]

            if keyword=='flow':
                # Mutliply each flow by flow factor    
                data[inflow['name']] *= factor
        
        return data

    def build_forecast(self, data):
        """
        Adds forecast portion of the timeseries to each inflow.
        At the moment, just carry present day forward for all data. Update with better approach later.
        """
        return data.ffill()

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

    def generate(self):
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

        hdir = os.path.join(self.simulation._parentdir,'data','HYCOM')
        hycom_files = [os.path.join(hdir,f) for f in os.listdir(hdir)]

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start - pd.Timedelta('1 day')
        end_date = self.simulation.time_start + pd.Timedelta('1 day')

        # Filter only files within valid time range
        hycom_files = [f for f in hycom_files if Ocean.hycom_file_date(f) >= begin_date and Ocean.hycom_file_date(f) <= end_date]

        # Load hycom files to get dimensions
        ds = xr.open_mfdataset(hycom_files)
        # Filter any bad data
        ds = Ocean.clip_hycom_extremes(ds)

        # Get SCHISM node xyz
        lxi = self.simulation.x % 360
        lyi = self.simulation.y
        lzi0 = abs(self.simulation.compute_zcor()).T # Positive convention
        # Find time closest to model start time
        idt = np.argmin(abs(pd.to_datetime(ds['time'], utc=True)-self.simulation.time_start))

        # Get HYCOM node xyz
        sx = np.array(ds['lon'][:]) % 360 # hycom lon
        sy = np.array(ds['lat'][:]) # hycom lat
        sz = np.array(ds['depth'][:]) # hycom depth
        lzi0[lzi0>=sz.max()] = sz.max()-1e-6 # adjust model z-coord to not exceed hycom depth

        # Initialize
        ts_interp = {}
        [exec("ts_interp['{}']=[]".format(i)) for i in vars_schism]
        # Iterate over vertical layers
        for k in np.arange(self.simulation.nvrt):
            lzi = lzi0[k]
            #for each variable
            for m,var_h in enumerate(vars_hycom):
                # Get array of values at time_0 and interpolate
                cv = np.array(ds[var_h][idt,:,:,:])
                layer = Ocean.interp_between_grids(cv,sx,lxi,sy,lyi,sz,lzi,True)
                # Save interpolated layer
                ts_interp[vars_schism[m]].append(layer)

        # Convert to arrays
        for var_s in vars_schism:
            ts_interp[var_s] = np.array(ts_interp[var_s])

        # Lump into node- and element-centered variables
        tr_nd = np.r_[ts_interp['temp'][None,...],ts_interp['salt'][None,...]].T
        tr_el = tr_nd[self.simulation.mesh[:,:3]].mean(axis=1)

        # Create NetCDF
        xrds = xr.Dataset(
            data_vars = {
                'time' : (['one'], np.array([0], dtype=float)),
                'iths' : (['one'], np.array([0], dtype=int)),
                'ifile' : (['one'], np.array([1], dtype=int)),
                'nsteps_from_cold' : (['one'], np.array([0], dtype=int)),
                'idry_e' : (['elem'], np.zeros(self.simulation.ne, dtype=int)),
                'idry_s' : (['side'], np.zeros(self.simulation.ns, dtype=int)),
                'idry' : (['node'], np.zeros(self.simulation.nn, dtype=int)),
                'eta2' : (['node'], np.zeros(self.simulation.nn)),
                'cumsum_eta' : (['node'], np.zeros(self.simulation.nn)),
                'we' : (['elem','nVert'], np.zeros([self.simulation.ne,self.simulation.nvrt])),
                'su2' : (['side','nVert'], np.zeros([self.simulation.ns,self.simulation.nvrt])),
                'sv2' : (['side','nVert'], np.zeros([self.simulation.ns,self.simulation.nvrt])),
                'q2' : (['node','nVert'], np.zeros([self.simulation.nn,self.simulation.nvrt])),
                'xl' : (['node','nVert'], np.zeros([self.simulation.nn,self.simulation.nvrt])),
                'dfv' : (['node','nVert'], np.zeros([self.simulation.nn,self.simulation.nvrt])),
                'dfh' : (['node','nVert'], np.zeros([self.simulation.nn,self.simulation.nvrt])),
                'dfq1' : (['node','nVert'], np.zeros([self.simulation.nn,self.simulation.nvrt])),
                'dfq2' : (['node','nVert'], np.zeros([self.simulation.nn,self.simulation.nvrt])),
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
        if self.simulation.use_hotbase is True:
            xrds = self.update_with_hotbase(xrds)

        # Save to disk in relevant folder
        xrds.to_netcdf(os.path.join(self.simulation._simdir,'hotstart.nc'))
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
        hotbase_file = os.path.join(self.simulation._parentdir,'outputs','2018_sz_40layer.npz')
        # be careful of nan values in hotbase
        try:
            prev_tracers = xr.load_dataset(hotbase_file)
        except:
            prev_tracers = np.load(hotbase_file)

        # Initialize some variables
        mxy = np.c_[prev_tracers['x'], prev_tracers['y']]
        bxy = np.c_[self.simulation.x, self.simulation.y]
        fp = abs(self.simulation.bathy)<=config.hotbase_co_depth

        # Loop through vertical layers
        for k in np.arange(self.simulation.nvrt):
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
            xrds['tr_el'][:,k,0] = self.simulation.interp_node_to_elem(xrds['tr_nd'].values[:,k,0]) # to element
            xrds['tr_el'][:,k,1] = self.simulation.interp_node_to_elem(xrds['tr_nd'].values[:,k,1]) # to element

        xrds['tr_nd0'] = xrds['tr_nd']

        return xrds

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