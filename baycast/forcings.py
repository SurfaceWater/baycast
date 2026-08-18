#!/usr/bin/env python
"""
Python scripts for repackaging forcing data for model boundary conditions.
These objects serve as the bridge between DataSource objects and Simulation objects.
"""
import os
import numpy as np
import pandas as pd
import xarray as xr
import re
import scipy
import glob
import shutil
from . import config
from .data_sources import DataSource, GFS, NARR, GDAS, NAM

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
        # if self.simulation.SED:
            # flags = [[5,5,4,4,3],] # Add bnd flag if SED is active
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
            nobn = int(self.simulation.nobn[ibnd-1]) #number of nodes at this bnd
            fstr = '{} '+'{} '*len(flags[i])+'!ocean\n'
            fid.write(fstr.format(nobn, *flags[i]))

            # Interpolate to boundary
            ap = self.interp_tides_to_bnd(ibnd)

            # Write tidal amp and phase for elevation
            if Z0!=0:
                fid.write('Z0\n')
                [fid.write('{} 0.0\n'.format(Z0)) for i in range(nobn)]
            for m,tname in enumerate(self.simulation.tide_names):  
                fid.write('{}\n'.format(tname.lower()))
                for k in range(nobn):
                    fid.write('{:8.6f} {:.6f}\n'.format(*ap[0,m,k]))

            # Write tidal amp and phase for velocities
            if Z0!=0:
                fid.write('Z0\n')
                [fid.write('0.0 0.0 0.0 0.0\n') for i in range(nobn)]
            for m,tname in enumerate(self.simulation.tide_names): 
                fid.write('{}\n'.format(tname.lower()))
                for k in range(nobn):
                    fid.write('{:8.6f} {:.6f} {:8.6f} {:.6f}\n'.format(*ap[1,m,k],*ap[2,m,k]))

        fid.write('1 !temperature relax\n')
        fid.write('1 !salinity relax\n')
        # if self.simulation.SED:
            # fid.write('0.1 !SED nudge\n')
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
        tdir = os.path.join(self.simulation._datadir,'FES2014','calculate_nodal')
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

        os.system('cd {}; rm tide.in tide_fac.out'.format(tdir))
        
        return nodal, tear

    def get_tide_const(self):
        """
        Read global constants for relevant tidal species to prepare bctides.in
        Called by write_bctides()
        
        Outputs:
            amp (list) : Amplitude constants for each tide species
            freq (list) : Angular frequency of each tide species
        """
        tc = np.load(os.path.join(self.simulation._datadir,'FES2014','tide_fac_const.npz'))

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
        fes = os.path.join(self.simulation._datadir,'FES2014')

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
        
        # Fill the velocity NaNs next to the shoreline with the nearest value
        ap[1:,:,0,:] = ap[1:,:,1,:] # Near Rio Grande
        ap[1:,:,-1,:] = ap[1:,:,-2,:] # Near Florida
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

        self.files = [
            {'filename':'elev2D.th.nc', 'nudging_filename':None, 'vars_hycom':'surf_el', 'vars_schism':'elev'},
            {'filename':'TEM_3D.th.nc', 'nudging_filename':None, 'vars_hycom':'water_temp', 'vars_schism':'temp'},
            {'filename':'SAL_3D.th.nc', 'nudging_filename':None, 'vars_hycom':'salinity', 'vars_schism':'salt'},
            {'filename':'uv3D.th.nc', 'nudging_filename':None, 'vars_hycom':['water_u','water_v'], 'vars_schism':['u','v']},
            {'filename':'TEM_nu.nc', 'nudging_filename':'TEM_nudge', 'vars_hycom':'water_temp', 'vars_schism':'temp'},
            {'filename':'SAL_nu.nc', 'nudging_filename':'SAL_nudge', 'vars_hycom':'salinity', 'vars_schism':'salt'}
        ]

    def __str__(self):
        return 'ocean'

    def generate_file(self, file):
        """
        Function for generating an ocean boundary condition file, as specified by the dictionary in 'file'. Called by generate()
        """
        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start - pd.Timedelta('1 day')
        end_date = self.simulation.time_end # + pd.Timedelta('1 day')
        
        # Get HYCOM node xyz
        sx = np.array(self.ds['lon'][:]) % 360 # hycom lon
        sy = np.array(self.ds['lat'][:]) # hycom lat
        sz = np.array(self.ds['depth'][:]) # hycom depth
        
        print('Generating %s...' % file['filename'])
        # Determine whether this is a boundary or nudging file
        if '_nu' not in file['filename']:
            # Boundary th.nc file
            dti = DataSource._initialize_datetime_df(begin_date, end_date, "3h")
            # Get SCHISM boundary node xyz
            # 2D grid for wse
            lxi0 = self.simulation.x[self.simulation.iobn[0]] % 360
            lyi0 = self.simulation.y[self.simulation.iobn[0]]
            # 3D grid for everything else
            lxi = np.tile(lxi0,[self.simulation.nvrt,1]).T.ravel()
            lyi = np.tile(lyi0,[self.simulation.nvrt,1]).T.ravel()
            lzi = abs(self.simulation.compute_zcor()[self.simulation.iobn[0]].ravel())
        else:
            # Nudging nu.nc file
            dti = DataSource._initialize_datetime_df(begin_date, end_date, "1D")
            self.simulation.read_gr3(file['nudging_filename'])
            bind = np.unique(self.simulation.mesh[
                self.simulation.interp_node_to_elem(getattr(self.simulation,file['nudging_filename']))!=0,:])
            bind = bind[bind>=0] # any node with nudging coeff > 0
            # Get SCHISM nudging-zone node xyz
            lxi0 = self.simulation.x[bind] % 360
            lyi0 = self.simulation.y[bind]
            lxi = np.tile(lxi0,[self.simulation.nvrt,1]).T.ravel()
            lyi = np.tile(lyi0,[self.simulation.nvrt,1]).T.ravel()
            lzi = abs(self.simulation.compute_zcor()[bind].ravel())
        lzi[lzi>=sz.max()] = sz.max()-1e-6 # adjust model z-coord to not exceed hycom depth
        
        # Variables which go in that file
        vars_h = file['vars_hycom']
        vars_s = file['vars_schism']
        if isinstance(vars_h,str):
            vars_h = [vars_h]
            vars_s = [vars_s]
        # Initialize for storage
        ts_interp = {'time':[]}
        for v in vars_s:
            ts_interp[v] = []
        # Get the name of the time variable, which can vary
        time_name = self.ds[vars_h[0]].dims[0]
        # Get datetimes for that variable in UTC
        hycom_times = pd.to_datetime(self.ds[time_name], utc=True)

        # for each time
        for target_time in dti.index:
            # Find the time index in the HYCOM data
            tt = int(np.abs(hycom_times - target_time).total_seconds().argmin())
            # local compute
            local = []
            ok = True
            err = None

            # for each variable in that filename
            for sk,var_h in enumerate(vars_h):
                try:
                    # Grab data for that time
                    cv = np.array(self.ds[var_h][tt])
                    if vars_s[sk]=='elev':
                        # If 2D, ignore z
                        bc_t = self.interp_between_grids(
                            cv,sx,lxi0,sy,lyi0)
                    else:
                        # If 3D, include z
                        bc_t = self.interp_between_grids(
                            cv,sx,lxi,sy,lyi,sz,lzi)
                        # Note that lzi variable is different for nu and th files
                    local.append(bc_t)
                except Exception as e:
                    ok = False
                    err = e
                    break
            if not ok:
                print(f"HYCOM interp failed at {target_time} (tt={tt}, hycom={hycom_times[tt]}): {err}")
                continue
            ts_interp['time'].append(tt)
            for sk, vname in enumerate(vars_s):
                ts_interp[vname].append(local[sk])

        # Convert all variables to arrays
        for v in ts_interp.keys():
            ts_interp[v]=np.array(ts_interp[v])

        # Convert times to epoch
        ts_interp['time'] = DataSource._to_float(
            hycom_times[ts_interp['time']], dti.index[0])
        
        # Remove duplicate times if they exist 
        t = ts_interp['time']
        _, unique_idx = np.unique(t, return_index=True)

        # preserve order
        unique_idx = np.sort(unique_idx)

        ts_interp['time'] = t[unique_idx]
        for v in vars_s:
            ts_interp[v] = ts_interp[v][unique_idx]

        # Interp in time if any data was missing
        if len(ts_interp['time'])!=len(dti):
            eval_time = DataSource._to_float(dti.index,dti.index[0])
            for v in vars_s:
                ts_interp[v] = scipy.interpolate.interp1d(
                    ts_interp['time'], ts_interp[v], axis=0,
                    bounds_error=False,
                    fill_value=(ts_interp[v][0], ts_interp[v][-1,])
                    )(eval_time)
            ts_interp['time'] = eval_time

        for v in vars_s:
            # Low-pass filter the data
            ts_interp[v] = self._lpfilt(ts_interp[v],
                (dti.index[1]-dti.index[0]).seconds/86400)
            # Reshape the data
            if (v!='elev') and ('_nu' not in file['filename']):
                ts_interp[v]=ts_interp[v].reshape([
                    len(dti),int(self.simulation.nobn[0]),int(self.simulation.nvrt)])
            elif '_nu' in file['filename']:
                ts_interp[v]=ts_interp[v].reshape([
                    len(dti),len(bind),int(self.simulation.nvrt)])

        # Package dataset into appropriate shapes for NetCDF
        if 'elev' in file['filename']:
            time_series = ts_interp['elev'][...,None,None] + config.boundary_wse_offset
        elif 'uv' in file['filename']:
            time_series = np.c_[ts_interp['u'][...,None],ts_interp['v'][...,None]]
        else:
            time_series = ts_interp[vars_s[0]][...,None]

        # Create NetCDF file according to conventions
        if '_nu' not in file['filename']:
            # Boundary th.nc file
            xrds = xr.Dataset(
                coords = {'time' : (['time'], ts_interp['time'])},
                data_vars = {
                    'time_step' : (['one'], np.array([10800.])),
                    'time_series' : (['time','nOpenBndNodes',
                                      'nLevels','nComponents'], time_series)
                }
            )
            xrds['time_series'].attrs = {'variable': file['filename'].split('.')[0]}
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
            xrds['tracer_concentration'].attrs = {'variable': file['filename'].split('.')[0]}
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
        xrds.to_netcdf(os.path.join(self.simulation._simdir,file['filename']))
        return

    def generate(self, filter_nan=True):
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
        from concurrent.futures import ThreadPoolExecutor

        hdir = os.path.join(self.simulation._datadir,'HYCOM','*.nc')
        hycom_files = glob.glob(hdir)
        hycom_files = [h for h in hycom_files if '_r' not in h]

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start - pd.Timedelta('1 day')
        end_date = self.simulation.time_end # + pd.Timedelta('1 day')

        # Filter only files within valid time range
        hycom_files = [f for f in hycom_files if self.hycom_file_date(f) >= begin_date and self.hycom_file_date(f) <= end_date]

        # Load hycom files to get dimensions
        # TO-DO: This command won't work well at HYCOM version breaks, fix later with loop
        print('Loading HYCOM data...')
        try:
            self.ds = xr.open_mfdataset(hycom_files, data_vars='minimal', preprocess=self._drop_excess_coords)
        except:
            self.ds = self._read_broken_hycoms(hycom_files, True)

        # Filter any bad data
        self.ds = self.clip_hycom_extremes(self.ds)

        # Use ThreadPoolExecutor to parallelize across variables
        with ThreadPoolExecutor(max_workers=6) as executor:
            executor.map(self.generate_file, self.files)
        return

    @staticmethod
    def _drop_excess_coords(ds):
        """Preprocessing function for loading HYCOM data"""
        try:
            vars_to_drop = [v for v in ds.variables if re.match(r"time\d*_run", v)]
            ds = ds.drop_vars(vars_to_drop, errors="ignore")
        except:
            pass
        return ds

    @staticmethod
    def clip_hycom_extremes(ds):
        """
        Screen extreme values in hycom files. Specifically enforces a valid
        range for temperature [0,40], salinity [0,40], wse [-2,2], and
        velocities [-15,15]. Preserves NaNs to interpolate out later.

        Inputs
            ds (xarray.DataSet) : Merged HYCOM simulation data
        Outputs
            ds (xarray.DataSet) : The same dataset, but values outside valid
                range have been removed.
        """
        # Define valid min/max for each variable
        variable_bounds = {
            'water_temp' : [0,40],
            'salinity' : [0,40],
            'surf_el' : [-2,2],
            'water_u' : [-15,15],
            'water_v' : [-15,15]
        }
        
        # xarray.where() returns the array unchanged where condition is true, and elsewhere sets to specified value
        # Each of these is stuck in try/except in case that variable is absent
        for variable in variable_bounds.keys():
            try:
                # In order to prevent any discontinuities, retain NaNs and interpolate later
                nan_mask = ds[variable].where(ds[variable].isnull(), 0)
                # Enforce minimum bound
                ds[variable] = ds[variable].where(
                    ds[variable] > variable_bounds[variable][0], np.nan)
                # Enforce maximum bound
                ds[variable] = ds[variable].where(
                    ds[variable] < variable_bounds[variable][1], np.nan)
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
    def interp_between_grids(cv,sx,lxi,sy,lyi,sz=None,lzi=None,filter_nan=True):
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

    def _lpfilt(self,data,delta_t,cutoff_f=0.5):
        """
        low pass filter for 1D (data[time]) or nD (data[time,...]) array along the first dimension
        Function copied directly from pylib package.
        Note: there is no phase shift for this LP-filter
        
        **Inputs**
            data (np.ndarray) : The timeseries data to be filtered
            delta_t (float) : The temporal frequency of the input data in days
                (e.g. 3-hourly is 0.125, daily is 1)
            cutoff_f (float) : Cutoff frequency for the filter
        **Outputs**
            Filtered timeseries data in a numpy ndarray
        """
        from scipy.fftpack import fft, ifft

        ds=data.shape
        #fft original data
        mdata=data.mean(axis=0)[None,...]
        #print(data.shape,mdata.shape)
        data-=mdata
        fdata=fft(data,axis=0)

        #design filter
        N=ds[0]
        filt=np.ones(N)
        k=int(np.floor(cutoff_f*N*delta_t))
        filt[k]=0.715
        filt[k+1]=0.24
        filt[k+2]=0.024
        filt[k+3:N-(k+4)]=0.0
        filt[N-(k+4)]=0.024
        filt[N-(k+3)]=0.24
        filt[N-(k+2)]=0.715

        #expand dimension of filt
        filt=(np.ones([*np.ones(data.ndim).astype('int')])*filt).T
        #remove high freqs
        fdata *= filt
        #lp results
        lfdata=np.real(ifft(fdata,axis=0))+mdata
        return lfdata
    
    def _read_broken_hycoms(self, hycom_files, delete_bad = True):
        """
        Load HYCOM files sequentially.
        Only to be used as a back-up if open_mfdataset fails
        Inputs:
            hycom_files : (list) hycom_file paths
            delete_bad : (bool) if true will remove bad hycom from disk
        """
        print('WARNING: Some issue with loading hycom files, will try sequential loading')
        
        good_ds = None
        for f in sorted(hycom_files):
            try:
                with xr.open_dataset(f) as ds_raw:
                    ds_i = self._drop_excess_coords(ds_raw)
                
                tdim = [d for d in ds_i.dims][["time" in d.lower() for d in ds_i.dims].index(True)]
                
                out_of_range = bool(np.any([
                    pd.to_datetime(ds_i[tdim].values.min(), utc = True) < self.simulation.time_start - pd.to_timedelta('3 days'),
                    pd.to_datetime(ds_i[tdim].values.max(), utc = True) > self.simulation.time_end + pd.to_timedelta('3 days')
                ]))

                if out_of_range:
                    raise ValueError("File date range is out of sim window")
                
                if good_ds is None:
                    good_ds = ds_i
                    continue

                good_ds = xr.combine_by_coords([good_ds, ds_i],
                                            compat = 'no_conflicts',
                                            data_vars='minimal',
                                            combine_attrs='drop_conflicts'
                                            )
            except Exception as e:
                print(f"Bad hycom file for {f}: {e}")
                if delete_bad:
                    try:
                        os.remove(f)
                        print('Deleted file...')
                    except:
                        print('unable to delete file...')

        if good_ds is None:
            raise RuntimeError('No HYCOM files were able to be read')
        return good_ds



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
        self._update_priority()

    def __str__(self):
        return 'met'

    def generate(self):
        """
        Batch function to generate all meteorology sflux files.

        Inputs:
            None, but relies on the existence of up-to-date meteorology data in
            the forcings folder.
        Outputs:
            Saves to disk the NetCDF files in the sflux folder in the format
            expected by SCHISM.
        """
        self._update_priority()
        try:
            self.reformat_ncep('GFS')
        except:
            pass
        try:
            self.reformat_ncep('NAM')
        except:
            pass
        try:
            self.reformat_narr()
        except:
            pass
        files = glob.glob(os.path.join(self.simulation._datadir,'*','sflux*.nc'))
        for src in files:
            shutil.copy2(src, os.path.join(self.simulation._simdir,'sflux'))
        return

    def _update_priority(self):
        """
        Function checks data directory to make sure source priority is up-to-date
        """
        self.met_priority = {'GFS':1,'NAM':1,'NARR':1}
        ncep_files = '-'.join(glob.glob(os.path.join(self.simulation._datadir,'NCEP','*met*.nc')))
        narr_files = glob.glob(os.path.join(self.simulation._datadir,'NARR','*met*.nc'))
        if any([s in ncep_files for s in ['GFS','NAM']]) and (len(narr_files)>0):
            self.met_priority['NARR'] = 2
        elif (len(narr_files)==0) and all([s in ncep_files for s in ['GFS','NAM']]):
            self.met_priority['NAM'] = 2
        return

    def reformat_ncep(self, source='GFS'):
        """
        Batch function for finding downloaded GFS/GDAS/NAM data and reformatting it to SCHISM expectations
        """
        self._update_priority()
        filenames_raw = sorted(glob.glob(os.path.join(self.simulation._datadir,'NCEP',source+'_met*.nc')))
        for n, filename_raw in enumerate(filenames_raw):
            # Open file and reformat variables
            met = xr.open_dataset(filename_raw)
            if source == 'GFS':
                lat = np.tile(met['latitude'], (len(met['longitude']), 1)).transpose(1,0)
                lon = np.tile(met['longitude'] - 360, (len(met['latitude']), 1))
            elif source == 'NAM':
                lat = met['lat'].values
                lon = met['lon'].values

            # Define filename
            basename = 'sflux_{type}_{pri}.{n}.nc'
            filename = os.path.join(self.simulation._datadir,'NCEP',basename)

            # Reformat files to SCHISM expectations
            try:
                met_air = self._reformat_air_ncep(met, lat, lon)
                met_air.to_netcdf(filename.format(
                    type='air', pri=self.met_priority[source], n=str(n+1).zfill(4)), unlimited_dims='time')
            except:
                self.missing_air = True
            try:
                met_prc = self._reformat_prc_ncep(met, lat, lon)
                met_prc.to_netcdf(filename.format(
                    type='prc', pri=self.met_priority[source], n=str(n+1).zfill(4)), unlimited_dims='time')
            except:
                self.missing_prc = True
            try:
                met_rad = self._reformat_rad_ncep(met, lat, lon)
                met_rad.to_netcdf(filename.format(
                    type='rad', pri=self.met_priority[source], n=str(n+1).zfill(4)), unlimited_dims='time')
            except:
                self.missing_rad = True
        return

    def reformat_narr(self):
        """
        Batch function for finding downloaded NARR data and reformatting it to SCHISM expectations
        """
        self._update_priority()

        # run to check all files in batch:
        NARR_dir = os.path.join(self.simulation._datadir,'NARR')
        required_vars = {
            'uwind', 'vwind', 'prmsl', 'stmp', 'spfh',
            'dswrf', 'dlwrf', 'prate'
        }

        fname_re = re.compile(
            r"NARR_(?P<var>\w+)_(?P<start>\d{8})_(?P<end>\d{8})\.nc"
        )
        
        groups = {}   # {(start, end): {var: filename}}

        for fname in glob.glob(os.path.join(NARR_dir, "NARR_*.nc")):
            base = os.path.basename(fname)
            m = fname_re.match(base)
            if not m:
                continue

            var   = m.group("var")
            start = m.group("start")
            end   = m.group("end")

            key = (start, end)
            if key not in groups:
                groups[key] = {}

            groups[key][var] = fname

        #sanity check:
        for (start, end), block in groups.items():
            missing = required_vars - set(block.keys())
            if missing:
                raise RuntimeError(
                    f"Missing forcing variables for {start}-{end}: {sorted(missing)}"
                )
            

        group_windows = sorted(groups.keys())
        self.narrfiles = {var: [groups[gw][var] for gw in group_windows] for var in groups[group_windows[0]].keys()}
    
        # Reformat files to SCHISM expectations
        self._reformat_air_narr()
        self._reformat_prc_narr()
        self._reformat_rad_narr()
        return

    def _reformat_air_ncep(self, met, lat, lon):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "air" file, containing wind velocity, pressure, and temperature.
        """
        time_name = met['uwind'].dims[0]
        base_date = np.array([
            int(met[time_name][0].dt.year),
            int(met[time_name][0].dt.month),
            int(met[time_name][0].dt.day),
            int(met[time_name][0].dt.hour)
        ], dtype=np.int64)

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
            'title': 'NCEP Meteorology Input File for TWDB SCHISM',
            'intitution': 'U.S. National Weather Service',
            'source': 'NCEP Forecast',
            'creator_name': 'Kyle Wright',
            'creator_email': 'Kyle.Wright at twdb.texas.gov',
            'Conventions': 'CF-1.10, ACDD-1.3',
            'summary': 'Reformatted NCEP wind file for SCHISM simulation',
            'keywords': 'meteorology, winds, model, forecast',
            'license': 'Freely Distributed'
        })
        return met_air

    def _reformat_prc_ncep(self, met, lat, lon):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "prc" file, containing precipitation flux.
        """
        time_name = met['prate'].dims[0]
        base_date = np.array([
            int(met[time_name][0].dt.year),
            int(met[time_name][0].dt.month),
            int(met[time_name][0].dt.day),
            int(met[time_name][0].dt.hour)
        ], dtype=np.int64)
        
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
            'title': 'NCEP Meteorology Input File for TWDB SCHISM',
            'intitution': 'U.S. National Weather Service',
            'source': 'NCEP Forecast',
            'creator_name': 'Kyle Wright',
            'creator_email': 'Kyle.Wright at twdb.texas.gov',
            'Conventions': 'CF-1.10, ACDD-1.3',
            'summary': 'Reformatted NCEP precipitation file for SCHISM simulation',
            'keywords': 'meteorology, winds, model, forecast',
            'license': 'Freely Distributed'
        })
        return met_prc

    def _reformat_rad_ncep(self, met, lat, lon):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "rad" file, containing downward radiation.
        """
        time_name = met['dswrf'].dims[0]
        base_date = np.array([
            int(met[time_name][0].dt.year),
            int(met[time_name][0].dt.month),
            int(met[time_name][0].dt.day),
            int(met[time_name][0].dt.hour)
        ], dtype=np.int64)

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
            'title': 'NCEP Meteorology Input File for TWDB SCHISM',
            'intitution': 'U.S. National Weather Service',
            'source': 'NCEP Forecast',
            'creator_name': 'Kyle Wright',
            'creator_email': 'Kyle.Wright at twdb.texas.gov',
            'Conventions': 'CF-1.10, ACDD-1.3',
            'summary': 'Reformatted NCEP radiation file for SCHISM simulation',
            'keywords': 'meteorology, winds, model, forecast',
            'license': 'Freely Distributed'
        })
        return met_rad

    def _reformat_air_narr(self):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "air" file, containing wind velocity, pressure, and temperature.
        """

        basename = 'sflux_air_{pri}.000{n}.nc'
        filename = os.path.join(self.simulation._datadir,'NARR',basename)

        for n in range(len(self.narrfiles['uwind'])):

            met_uwind = xr.open_dataset(self.narrfiles['uwind'][n])
            met_vwind = xr.open_dataset(self.narrfiles['vwind'][n])
            met_prmsl = xr.open_dataset(self.narrfiles['prmsl'][n])
            met_stmp = xr.open_dataset(self.narrfiles['stmp'][n])
            met_spfh = xr.open_dataset(self.narrfiles['spfh'][n])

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
            # met_air.attrs = met_uwind.attrs
            met_air.attrs = {
                'title': 'NARR Meteorology Input File for TWDB SCHISM',
                'intitution': 'NOAA PSL',
                'source': 'NARR',
                'creator_name': 'Kyle Wright',
                'creator_email': 'Kyle.Wright at twdb.texas.gov',
                'Conventions': 'CF-1.10, ACDD-1.3',
                'summary': 'Reformatted NARR wind file for SCHISM simulation',
                'keywords': 'meteorology, winds, model, forecast, humidity, pressure, temperature',
                'license': 'Freely Distributed'
            }

            met_air.to_netcdf(filename.format(n=n+1,pri=self.met_priority['NARR']), unlimited_dims='time')
        return

    def _reformat_prc_narr(self):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "prc" files, containing precipitation flux.
        """
        basename = 'sflux_prc_{pri}.000{n}.nc'
        filename = os.path.join(self.simulation._datadir,'NARR',basename)

        for n in range(len(self.narrfiles['prate'])):
            met = xr.open_dataset(self.narrfiles['prate'][n])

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
            # met_prc.attrs = met.attrs
            met_prc.attrs = {
                'title': 'NARR Rainfall Input File for TWDB SCHISM',
                'intitution': 'NOAA PSL',
                'source': 'NARR',
                'creator_name': 'Kyle Wright',
                'creator_email': 'Kyle.Wright at twdb.texas.gov',
                'Conventions': 'CF-1.10, ACDD-1.3',
                'summary': 'Reformatted NARR rainfall file for SCHISM simulation',
                'keywords': 'meteorology, winds, model, forecast, precipitation',
                'license': 'Freely Distributed'
            }

            met_prc.to_netcdf(filename.format(n=n+1, pri=self.met_priority['NARR']), unlimited_dims='time')
        return

    def _reformat_rad_narr(self):
        """
        Reformats NetCDF file into the conventions expected by SCHISM.
        This function handles the "rad" file, containing downward radiation.
        """
        files_dlwrf = glob.glob(os.path.join(self.simulation._datadir,'NARR','NARR_dlwrf*.nc'))
        files_dswrf = glob.glob(os.path.join(self.simulation._datadir,'NARR','NARR_dswrf*.nc'))

        basename = 'sflux_rad_{pri}.000{n}.nc'
        filename = os.path.join(self.simulation._datadir,'NARR',basename)

        for n in range(len(self.narrfiles['dlwrf'])):
            met_dlwrf = xr.open_dataset(self.narrfiles['dlwrf'][n])
            met_dswrf = xr.open_dataset(self.narrfiles['dswrf'][n])

            met_rad = xr.Dataset(
                coords={
                    'time' : ((met_dlwrf['time'] - met_dlwrf['time'][0]) / pd.Timedelta("1 day")).values
                },
                data_vars = {
                    'lon' : (['ny_grid','nx_grid'], met_dlwrf['lon'].values),
                    'lat' : (['ny_grid','nx_grid'], met_dlwrf['lat'].values),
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
            # met_rad.attrs = met_dlwrf.attrs
            met_rad.attrs = {
                'title': 'NARR Radiation Input File for TWDB SCHISM',
                'intitution': 'NOAA PSL',
                'source': 'NARR',
                'creator_name': 'Kyle Wright',
                'creator_email': 'Kyle.Wright at twdb.texas.gov',
                'Conventions': 'CF-1.10, ACDD-1.3',
                'summary': 'Reformatted NARR radiation file for SCHISM simulation',
                'keywords': 'meteorology, winds, model, forecast, radiation',
                'license': 'Freely Distributed'
            }

            met_rad.to_netcdf(filename.format(n=n+1,pri=self.met_priority['NARR']), unlimited_dims='time')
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
        Function to generate inflow source.nc files. Data pre-processed
        from USGS, NOAA, and IBWC.

        Parameters
        ----------
            None, but relies on the existence of up-to-date discharge
            and temperature data in the forcings folder.
        Outputs:
            Saves to disk the NetCDF files named "source.nc" in the
            format expected by SCHISM.
        """
        # Do pre-processing for flow and temp
        self.build_baseline('flow')
        self.build_baseline('temp')
        flows = self.build_hindcast('flow')
        temps = self.build_hindcast('temp')
        if (
            self.simulation.simulation_mode == 'forecast'
            and self.simulation.use_streamflow_forecast
        ):
            flows = self.build_forecast(flows)
            temps = self.build_forecast(temps)
        # Final gap-filling
        flows = flows.ffill().bfill()
        flows[flows<0] = 0 # Make sure there are no negative inflows
        temps = temps.ffill().bfill()
        temps = temps.fillna(np.nanmean(temps.values))
        # Build sinks from analytic expressions
        sinks = self.build_sinks()

        # build salinity to include 0s OR preset salinity values
        salinity = np.zeros(temps.shape)
        for i, inflow in enumerate(self.simulation.inflow_settings):
            if 'salinity' in inflow:
                salinity[:, i] = inflow['salinity']

        # Reshape temps to add salinity=0 everywhere
        msource = np.stack([temps.to_numpy(), salinity], axis =1)

        # Locate the element index nearest to the inflow
        coords = [[i['lon'], i['lat']] for i in self.simulation.inflow_settings]
        source_ele = self.simulation.nearest_elem(coords)
        coords = [[i['lon'], i['lat']] for i in self.simulation.outflow_settings]
        sink_ele = self.simulation.nearest_elem(coords)

        # Create NetCDF file and add attributes
        xrds = xr.Dataset(
            coords = {
                'time_vsource' : (['time_vsource'],
                                  np.arange(len(flows))),
                'time_msource' : (['time_msource'],
                                  np.arange(len(flows))),
                'time_vsink' : (['time_vsink'],
                                  np.arange(len(sinks)))},
            data_vars = {
                'source_elem' : (['nsources'],
                                 np.array(source_ele, dtype=int)+1),
                'sink_elem' : (['nsinks'],
                                 np.array(sink_ele, dtype=int)+1),
                'vsource' : (['time_vsource','nsources'],
                             flows.to_numpy()),
                'msource' : (['time_msource','ntracers','nsources'],
                             msource),
                'vsink' : (['time_vsink','nsinks'],
                           sinks.to_numpy()),
                'time_step_msource' : (['one'], np.array([86400.])),
                'time_step_vsource' : (['one'], np.array([86400.])),
                'time_step_vsink' : (['one'], np.array([86400.]))
            }
        )
        xrds['time_vsource'].attrs = {
            'standard_name': 'time',
            'long_name': 'time',
            'units': 'days since {t}'.format(
            t=self.simulation.time_start.strftime('%Y-%m-%dT%H:%M:%SZ')
            ),
            'coverage_content_type': 'coordinate',
            'calendar': 'standard',
            'axis': 'T'
        }
        xrds['time_msource'].attrs = xrds['time_vsource'].attrs
        xrds['time_vsink'].attrs = xrds['time_vsource'].attrs
        xrds['source_elem'].attrs = {
            'long_name': 'source element index',
            'units': 'index_start_1'
        }
        xrds['sink_elem'].attrs = {
            'long_name': 'sink element index',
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
        xrds['vsink'].attrs = {
            'standard_name': 'water_volume_transport_in_river_channel',
            'long_name': 'sink discharge',
            'units': 'm^3/s',
            'coverage_content_type': 'physicalMeasurement',
            'coordinates': 'time sink_elem',
            'type' : 'data'
        }
        xrds['time_step_vsource'].attrs = {
            'long_name': 'time step in seconds'
        }
        xrds['time_step_msource'].attrs = xrds['time_step_vsource'].attrs
        xrds['time_step_vsink'].attrs = xrds['time_step_vsource'].attrs
        xrds.attrs = {
            'file_format' : 'NETCDF4',
            'dimname' : list(xrds.dims),
            'dims' : [xrds.dims[d] for d in xrds.dims],
            'vars' : list(xrds.data_vars),
            'title': 'SCHISM boundary condition file',
            'intitution': 'Texas Water Development Board',
            'source': 'USGS, NOAA, IBWC, TWDB',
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
        xrds.to_netcdf(
            os.path.join(self.simulation._simdir,'source.nc')
        )
        return

    def sort_gage_IDs(self, key='gage_IDs'):
        """
        Sort through all inflows to find the observation stations at
        which we need to download a given data type, as specified by the
        inflows key name.
        
        Parameters
        ----------
        key (str)
            Key of the 'inflows' dictionary through which to search.
            Options are currently 'gage_IDs' and 'temp_IDs'
        **Outputs**
            Three lists of station IDs in the order (IDs_NOAA, IDs_USGS,
            IDs_IBWC)
        """
        IDs_noaa = [] # Initialize lists
        IDs_usgs = []
        IDs_ibwc = []

        for inflow in self.simulation.inflow_settings:
            if inflow[key] is None:
                continue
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

    def sort_NWM_IDs(self):
        """
        Sort through all inflows to find the National Water Model COMIDs
        at which we need to download discharge forecasts.
        
        **Outputs**
            List of COMIDs
        """
        IDs_nwm = []
        for inflow in self.simulation.inflow_settings:
            if inflow['nwm_IDs'] is None:
                continue
            for gage_ID in inflow['nwm_IDs']:
                IDs_nwm.extend([gage_ID])
        IDs_nwm = sorted(list(set(IDs_nwm)))
        IDs_nwm = [int(i) for i in IDs_nwm]
        return IDs_nwm

    def build_hindcast(self, keyword='flow'):
        """
        Sorts through the downloaded data for streamflow/temperature and
        creates a timeseries for each inflow point. Returns a cleaned
        pandas dataframe with data for all hindcast days and NaNs for
        all forecast days.
        
        Parameters
        ----------
        keyword (str)
            Either 'flow' or 'temp'; specifies which data type to use
        **Outputs**
            Pandas dataframe containing cleaned hindcast data, with one
            column for each inflow
        """
        keyterm = {'flow':'gage_IDs','temp':'temp_IDs'}
        if getattr(self,keyword+'_baseline',None) is None:
            raise ValueError("No baseline attribute found, run 'build_baseline' first")

        dfs = []
        # Use glob to find all files with 'flow' in the filename
        files = glob.glob(os.path.join(
            self.simulation._datadir,'OBS','*%s*.csv' % keyword)
        )
        for file_path in files:
            dfs.append(pd.read_csv(file_path, index_col='datetime',
                       parse_dates=True))
        # Combine all files into one DataFrame
        df = pd.concat(dfs, axis=1)
        
        # First gap-filling:
        df = df.interpolate(method='linear', limit=7).bfill(limit_area='outside')
        
        # Initialize a new container for the inflows matching the simulation window
        data = DataSource._initialize_datetime_df(
            self.simulation.time_start, self.simulation.time_end, freq='1D'
        ).tz_localize(None)

        # Loop through inflows
        for inflow in self.simulation.inflow_settings:

            if inflow[keyterm[keyword]] is None:
                # Inflow is based on analytic expression, call lambda function
                data[inflow['name']] = [inflow[keyword](day) for day in data.index]
                continue

            data[inflow['name']] = np.nan # Initialize inflow column to NaN
            factor = inflow['ratio'] # only used for keyword=='flow'

            # Loop through all associated gages
            for n, gage_ID in enumerate(inflow[keyterm[keyword]]):
                gage_ID = gage_ID.replace('I','') # Delete I from IBWC gages
                if '|' not in gage_ID:
                    if n==0:
                        try:
                            # If there's only one option, just find column and add data
                            gage_col = [col for col in df.columns if gage_ID in col][0]
                            # Replace NaNs with flow data
                            data[inflow['name']] = data[inflow['name']].fillna(df[gage_col])
                        except:
                            # If no data is available at that gage, use baseline
                            print('No data available for gage %s. Trying baseline.' % gage_ID)
                            try:
                                # Replace NaNs with baseline data
                                data[inflow['name']] = data[inflow['name']].fillna(
                                    getattr(self,keyword+'_baseline',None)[gage_ID])
                            except:
                                print('No baseline available for gage %s.' % gage_ID)
                                continue
                    elif n>0 and keyword=='flow':
                        try:
                            # Sum over inflows
                            gage_col = [col for col in df.columns if gage_ID in col][0]
                            
                            # added to account for completely empty gage
                            if data[inflow['name']].isnull().all():
                                data[inflow['name']] = df[gage_col]
                                # THIS WILL ONLY USE ONE GAGE RATHER THAN SUMMING
                                # but it only hits this if a gage is empty AND there is no baseline
                            else:
                                data[inflow['name']] += df[gage_col]
                            
                            # pre-fix
                            #data[inflow['name']] += df[gage_col]
                        except:
                            # If no data is available at that gage, use baseline
                            print('No data available for gage %s. Trying baseline.' % gage_ID)
                            try:
                                # Add the baseline as a placeholder
                                data[inflow['name']] += self.flow_baseline[gage_ID]
                            except:
                                print('No baseline available for gage %s.' % gage_ID)
                                continue
                else:
                    # For multiple options, initialize a new container for just that river
                    multiflow = DataSource._initialize_datetime_df(
                        self.simulation.time_start, self.simulation.time_now, freq='1D'
                    ).tz_localize(None)
                    multiflow[inflow['name']] = np.nan
                    gage_options = gage_ID.split('|') # Find all gage options
                    for gage_option in gage_options:
                        try:
                            # Check for that gage in order of priority. If it exists, fill NaNs
                            gage_col = [col for col in df.columns if gage_option in col][0]
                            multiflow[inflow['name']] = multiflow[inflow['name']].fillna(df[gage_col])
                        except:
                            continue
                    # After checking all options, try to fill any remaining NaNs in multiflow with best baseline
                    try:
                        multiflow[inflow['name']] = multiflow[inflow['name']].fillna(
                            getattr(self,keyword+'_baseline',None)[gage_options[0]])
                    except:
                        pass
                    # Once that river has been processed, either fill or add that data to inflow. 
                    if n==0:
                        data[inflow['name']] = data[inflow['name']].fillna(multiflow[inflow['name']])
                    elif n>0 and keyword=='flow':
                        data[inflow['name']] += multiflow[inflow['name']]

            if keyword=='flow':
                # Mutliply each flow by flow factor    
                data[inflow['name']] *= factor
        
        return data

    def build_sinks(self):
        """
        Sorts through the equations for outflows/diversions and
        creates a timeseries for each outflow point. Returns a cleaned
        pandas dataframe with data for all simulation days
        
        Parameters
        ----------
        **Outputs**
            Pandas dataframe containing cleaned hindcast data, with one
            column for each inflow
        """
        # Initialize a new container for the inflows matching the simulation window
        data = DataSource._initialize_datetime_df(
            self.simulation.time_start, self.simulation.time_end, freq='1D'
        ).tz_localize(None)

        # Loop through outflow
        for outflow in self.simulation.outflow_settings:
            # Inflow is based on analytic expression, call lambda function
            data[outflow['name']] = [outflow['flow'](day) for day in data.index]

        return data

    def build_forecast(self, data):
        """
        Adds forecast portion of the timeseries to each inflow. Returns
        a cleaned pandas dataframe with data for all forecast days

        Parameters
        ----------
        data (pandas dataframe)
            Cleaned hindcast data to update with forecast
        **Outputs**
            Pandas dataframe containing cleaned hindcast and forecast data
        """
        dfs = []
        file = glob.glob(os.path.join(
            self.simulation._datadir,'NWM','*flow*.csv'))[0]
        df = pd.read_csv(file, index_col='datetime',
                         parse_dates=True)

        # Loop through inflows
        for inflow in self.simulation.inflow_settings:
            if inflow['nwm_IDs'] is None:
                # skip inflows without nwm forecasts
                continue

            # Loop through all associated streams 
            for n, stream_ID in enumerate(inflow['nwm_IDs']):
                # Enforce max allowed forecast
                df[stream_ID] = df[stream_ID].clip(lower = 0, upper = inflow['nwm_max'])
                if n==0:
                    flow_forecast = df[stream_ID]
                elif n>0:
                    flow_forecast += df[stream_ID]
            # Replace NaNs with flow forecasts
            data[inflow['name']] = data[inflow['name']].fillna(flow_forecast)

            if 'nwm_ratio' not in inflow:
                continue
            elif inflow['nwm_ratio']:
                # If key exists and is true, scale forecast by flow ratio
                data[inflow['name']] *= inflow['ratio']

        return data.ffill()

    def build_baseline(self, keyword='flow', window_size=62):
        """
        Function builds a 'baseline' DataFrame, which contains the
        historical monthly average for that gage (post-processed with a
        rolling average window of size 'window_size' days to smooth out
        month-to-month variability)
        
        Parameters
        ----------
        keyword (str)
            'flow' or 'temp', datatype for which to build baseline
            window_size (int) : Number of days used in moving-average
            filter
        **Outputs**
            pandas.DataFrame containing the dates of the simulation with
            baseline data for each gage for which we have monthly data
            is saved as an attribute of this Fluvial object.
        """
        # Load monthly data
        avg_monthly = pd.read_csv(os.path.join(self.simulation._datadir,'avg_monthly_%s.csv' % keyword), index_col=0)
        # Expand monthly dataframe into daily
        expanded_monthly = DataSource._initialize_datetime_df(
            self.simulation.time_start - pd.to_timedelta('15 days'),
            self.simulation.time_end + pd.to_timedelta('15 days'),
            '1D').tz_localize(None)
        # Extract month from date
        expanded_monthly['month'] = expanded_monthly.index.month
        # Fill missing values using monthly_df
        for gage in avg_monthly.columns:
            expanded_monthly[gage] = expanded_monthly.apply(
                lambda row: avg_monthly.loc[row['month'], gage], axis=1)
        # Get rid of month column
        expanded_monthly = expanded_monthly.drop('month', axis=1)
        # Apply 1-month rolling average to smooth out curve
        expanded_monthly = expanded_monthly.rolling(
            window_size, center=True, min_periods=1).mean()
        # Save to attribute
        setattr(self, keyword+'_baseline', expanded_monthly)
        return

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

    def update(self):
        """
        Function finds the appropriate hotstart file on disk from a previous
        run and copies it to the input directory
        """
        # Determine filename based on start date
        hot_filename = 'hotstart_%s.nc' % self.simulation.time_start.strftime('%Y%m%d')
        # Locate the most recent file with that name on disk
        hot_output_path = sorted(glob.glob(os.path.join(
            self.simulation._parentdir,'outputs','Hotstart_Collection',hot_filename)))[-1]
        # Path to the hotstart file in the input directory
        hot_input_path = os.path.join(self.simulation._simdir,'hotstart.nc')
        try:
            os.remove(hot_input_path)
        except:
            pass
        # Copy desired hotstart file to input directory and rename it
        shutil.copy2(hot_output_path, hot_input_path)
        return

    def generate(self):
        """
        Function creates an initialization file used to "hot start" tracers
        in the model. Currently interpolates from HYCOM
        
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

        hdir = os.path.join(self.simulation._datadir,'HYCOM','*.nc')
        hycom_files = glob.glob(hdir)
        hycom_files = [h for h in hycom_files if '_r' not in h]

        # Figure out date range for which we want data, add 1-day buffer
        begin_date = self.simulation.time_start - pd.Timedelta('1 day')
        end_date = self.simulation.time_start + pd.Timedelta('1 day')

        # Filter only files within valid time range
        hycom_files = [f for f in hycom_files if Ocean.hycom_file_date(f) >= begin_date and Ocean.hycom_file_date(f) <= end_date]

        # Load hycom files to get dimensions
        ds = xr.open_mfdataset(hycom_files, data_vars='minimal', preprocess=Ocean._drop_excess_coords)
        # Filter any bad data
        ds = Ocean.clip_hycom_extremes(ds)

        # Get SCHISM node xyz
        lxi = self.simulation.x % 360
        lyi = self.simulation.y
        lzi0 = abs(self.simulation.compute_zcor()).T # Positive convention
        # Find time closest to model start time
        idt = np.argmin(abs(pd.to_datetime(ds['time_3hr'], utc=True)-self.simulation.time_start))

        # Get HYCOM node xyz
        sx = np.array(ds['lon'][:]) % 360 # hycom lon
        sy = np.array(ds['lat'][:]) # hycom lat
        sz = np.array(ds['depth'][:]) # hycom depth
        lzi0[lzi0>=sz.max()] = sz.max()-1e-6 # adjust model z-coord to not exceed hycom depth

        # Initialize
        ts_interp = {}
        for v in vars_schism:
            ts_interp[v]=[]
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

    @staticmethod
    def read_local_to_global(fname):
        """
        For a given local_to_global file (full path given in fname), read local to global mapping
        """
        # Read source file and break into lines
        fid = open(fname,'r')
        lines = fid.readlines()
        fid.close()

        # Get element mapping
        n = 2 # Helper index
        nResident_elem = int(lines[n].split()[0])
        elem_local, elem_global = np.array(
            [i.split() for i in lines[n+1:(n+1+nResident_elem)]]
        ).astype('int').T - 1

        # Get node mapping
        n += nResident_elem+1 # Adjust index
        nResident_node = int(lines[n].split()[0])
        node_local, node_global = np.array(
            [i.split() for i in lines[n+1:(n+1+nResident_node)]]
        ).astype('int').T - 1

        # Get side mapping
        n += nResident_node+1 # Adjust index
        nResident_side = int(lines[n].split()[0])
        side_local, side_global = np.array(
            [i.split() for i in lines[n+1:(n+1+nResident_side)]]
        ).astype('int').T - 1

        return elem_local, elem_global, node_local, node_global, side_local, side_global

    def merge_hotstart_files(self, folder, delete_old=True):
        """
        Merge the partitioned hotstart files from a previous run in a specified folder
        """
        # Determine number of independent hotstart timesteps
        files = glob.glob(os.path.join(folder,'hotstart_0*_*.nc'))
        tsteps = list(set([f.split('_')[-1][:-3] for f in files]))
        # Grab files for mapping local partitions to global indices
        l2g_files = sorted(glob.glob(os.path.join(folder,'local_to_global_*')))

        for tstep in tsteps:
            # Hotstart files at that timestep
            hot_files_tstep = sorted(glob.glob(os.path.join(folder,'hotstart_*_{}.nc'.format(tstep))))

            # Create empty NetCDF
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
                    'tr_el' : (['elem','nVert','ntracers'], np.zeros([self.simulation.ne,self.simulation.nvrt,2])),
                    'tr_nd' : (['node','nVert','ntracers'], np.zeros([self.simulation.nn,self.simulation.nvrt,2])),
                    'tr_nd0' : (['node','nVert','ntracers'], np.zeros([self.simulation.nn,self.simulation.nvrt,2]))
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
                'source': 'SCHISM',
                'creator_name': 'Kyle Wright',
                'creator_email': 'Kyle.Wright at twdb.texas.gov',
                'Conventions': 'Not CF Compliant',
                'summary': 'hotstart file for initializing TWDB SCHISM model',
                'history': 'Data saved from previous model run',
                'references': 'https://schism-dev.github.io/schism/master/index.html',
                'keywords': 'SCHISM, hydrodynamic model, coastal, estuary, Texas',
                'license': 'Freely Distributed'
            }
            
            # Loop through individual files and fill global file with local partition data
            for nproc in range(len(hot_files_tstep)):
                # Mapping from local to global:
                fname = l2g_files[nproc]
                elem_loc, elem_glob, node_loc, node_glob, side_loc, side_glob = self.read_local_to_global(fname)
                # Load local file:
                hot_file = xr.open_dataset(hot_files_tstep[nproc])

                if nproc == 0:
                    # Update single-valued variables once
                    for key in ['time','ifile','nsteps_from_cold']:
                        xrds[key].values = hot_file[key].values
                    xrds['iths'].values = hot_file['it'].values

                # Update element-centered data
                for key in ['idry_e','we','tr_el']:
                    xrds[key].values[elem_glob] = hot_file[key].values[elem_loc]

                # Update node-centered data
                for key in ['idry','eta2','cumsum_eta','q2','xl','dfv','dfh','dfq1','dfq2','tr_nd','tr_nd0']:
                    xrds[key].values[node_glob] = hot_file[key].values[node_loc]

                # Update side-centered data
                for key in ['idry_s','su2','sv2']:
                    xrds[key].values[side_glob] = hot_file[key].values[side_loc]

            # Save result in folder
            nhot = int(tstep)*self.simulation.timestep/86400
            dt = pd.to_timedelta(nhot,'days') + self.simulation.time_start
            xrds.to_netcdf(os.path.join(folder,'hotstart_{}.nc'.format(dt.strftime('%Y%m%d'))))
            del xrds, hot_file
            # Optionally delete the individual partitions
            if delete_old:
                [os.remove(f) for f in hot_files_tstep]
        # Lastly optionally delete local to global
        if delete_old:
            [os.remove(f) for f in l2g_files]
        return
