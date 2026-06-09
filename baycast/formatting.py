#!/usr/bin/env python
"""
Script houses the base IO_GEOM class for schism formatting and legacy BAYCAST tools
"""
import os
import glob
import numpy as np
import xarray as xr
import shutil
import pandas as pd
import scipy
# import shapely
from . import config
from . import forcings
from .data_sources import DataSource
import subprocess

class IO_GEOM():
    """
    Abstract base class housing all attributes/methods associated with reading/writing
    input or output files associates with SCHISM, as well as basic
    model/mesh geometry
    """
    def __init__(self):
        """
        Initializes an IO_GEOM object
        """
        self.read_gr3() # Load horizontal mesh, coordinates needed for data download
        self.read_vgrid() # Load vertical mesh, needed for BC interpolation
        z = self.compute_zcor() # Compute vertical coordinates
        
        self._outdir = os.path.join(config._parentdir,'outputs',
            self.time_start.strftime('%Y%m%d')+'_'+self.time_end.strftime('%Y%m%d'))

    #------------------------------------------------------------------------------
    # Input File Manipulation
    #------------------------------------------------------------------------------
    def _substitute_text(self, path, search_text, replace_text):
        """
        Load file at path, replace search_text (str) with replace_text (str).
        
        **Inputs**
            path (str) : Path to the file in which we are updating text
            search_text (str) : Text to replace
            replace_text (str) : Text which is getting replaced
        **Outputs**
            Updates on disk the file located at path
        """
        # Opening our text file in read only mode using the open() function
        with open(path, 'r') as file:
            # Reading the content of the file and storing in a new variable
            data = file.read()
            # Searching and replacing using the replace() function
            data = data.replace(search_text, replace_text)
        # Opening our text file in write only mode to write the replaced content
        with open(path, 'w') as file:
            # Writing the replaced data in our text file
            file.write(data)
        return

    def _refresh_param(self):
        """
        Generate new parameter file from param_template
        """
        # Initialize and refresh input file
        self.param_file = os.path.join(self._simdir,'param.nml')
        shutil.copy2(self.param_file.replace('.nml','_template.nml'), self.param_file)
        return

    def _insert_param(self):
        """
        Function inserts simulation date information into input file.
        Updates flags __STARTYEAR__, __STARTMONTH__, __STARTDAY__, __RNDAY__
        """
        # Find each string and replace it with simulation date
        self._substitute_text(self.param_file, '__STARTYEAR__',
            self.time_start.strftime('%Y'))
        self._substitute_text(self.param_file, '__STARTMONTH__',
            self.time_start.strftime('%m').lstrip('0'))
        self._substitute_text(self.param_file, '__STARTDAY__',
            self.time_start.strftime('%d').lstrip('0'))
        self._substitute_text(self.param_file, '__RNDAY__',
            str(self.duration.days))
        self._substitute_text(self.param_file, '__DT__',
            str(self.timestep))
        self._substitute_text(self.param_file, '__NSPOOL__',
            str(self.nspool))
        self._substitute_text(self.param_file, '__IHFSKIP__',
            str(self.ihfskip))
        self._substitute_text(self.param_file, '__NHOT__',
            str(int(self.write_hotstart)))
        self._substitute_text(self.param_file, '__NHOTWRITE__',
            str(self.nhot_write))
        return

    def _clear_forcings(self):
        """
        Helper function to empty the data directories of old data
        """
        # temporary safety moment
        default_dir = os.path.join(self._parentdir, 'data')
        if default_dir != self._datadir:
            print('Unable to clear forcings if _parentdir != _datadir -- this is a safety step that I made to prevent accidentally deleting data elsewhere')
            print('If you saw that warning, you might be up to something strange! Continuing without deleting forcings')
            return
        
        # Delete forcings
        forcing_files = []
        forcing_files.extend(glob.glob(os.path.join(self._datadir,'OBS','*.csv')))
        forcing_files.extend(glob.glob(os.path.join(self._datadir,'NCEP','*.nc')))
        forcing_files.extend(glob.glob(os.path.join(self._datadir,'NARR','*.nc')))
        # forcing_files.extend(glob.glob(os.path.join(self._datadir, 'HYCOM','*.nc')))
        
        # Find each file and try removing it
        for f in forcing_files:
            try:
                os.remove(f)
            except:
                pass
        return

    def _clear_sflux(self):
        """
        Helper function to delete the sflux files from a previous run
        """
        sflux_files = glob.glob(os.path.join(self._simdir,'sflux','sflux*.nc'))
        # Find each file and try removing it
        for f in sflux_files:
            try:
                os.remove(f)
            except:
                pass
        return

    def initialize_dir(self, clear_forcings=True):
        """
        Initialization function to begin the model run with a fresh data directory
        """
        self._refresh_param() # Generate a new parameter file
        self._insert_param() # ...and add the settings information
        
        if clear_forcings:
            self._clear_forcings() # Delete old forcings
            self._clear_sflux() # Delete old sflux
        
        # Create new outputs folder
        os.makedirs(os.path.join(self._simdir,'outputs'), exist_ok=True)
        return

    def initialize_output_dir(self):
        """
        Creates output and validation folder corresponding to simulation dates.
        This folder will store all simulation outputs.
        """
        # Move outputs into storage
        shutil.move(os.path.join(self._simdir,'outputs'), self._outdir)
        # Create validation folder in that directory
        self._validation_dir = os.path.join(self._outdir,'validation')
        os.makedirs(self._validation_dir, exist_ok=True)
        
        extra_files = glob.glob(os.path.join(self._outdir,'max*000*'))
        extra_files.extend(glob.glob(os.path.join(self._outdir,'nonfatal*')))
        [os.remove(f) for f in extra_files] # Delete individual files
        return

    #------------------------------------------------------------------------------
    # Model geometery operations
    #------------------------------------------------------------------------------
    def read_gr3(self, variable='bathy'):
        """
        Function for reading in horizontal grid from a .gr3 file. Should work for
        any .gr3, but optimized for hgrid.gr3. 
        
        Adapted from pylib
        
        Inputs
            variable (str) : Variable to read
        Outputs (attributes)
            ne (int) : Number of elements
            nn (int) : Number of nodes (Note: In pylib, variable is named "np")
            x (array) : Longitude or Easting coordinates
            y (array) : Latitude or Northing coordinates
            {variable} (array) : Values at each node. If reading hgrid, these values are bathymetric
                bed elevations (in the positive upwards convention, i.e. relative to datum)
            i34 (array) : Indicates which elements are triangles (3) or quads (4)
            mesh (array) : Mesh connectivity. Triangular cells have a filler value of -2 
                in the last column. (Note: In pylib, variable is named "elnode")
            trimesh (array) : Pseudo-triangular mesh computed from actual mixed mesh
            nob (int) : Number of open boundaries
            nobn (array) : Number of open boundary nodes
            iobn (nested array) : Indices of open boundary nodes
            nlb (int) : Number of land boundaries
            nlbn (array) : Number of land boundary node
            ilbn (nested array) : Indices of land boundary nodes
        """
        # Determine which file to read
        if variable=='bathy':
            fname = os.path.join(self._simdir,'hgrid.gr3')
        else:
            fname = os.path.join(self._simdir,variable+'.gr3')
        
        # Read source file and break into lines
        fid = open(fname,'r')
        lines = fid.readlines()
        fid.close()

        # Read number of elements and nodes from header line 2
        self.ne,self.nn = [*np.array(lines[1].split()[0:2]).astype('int')]
        
        # Read node coordinates and values
        self.x,self.y,value = np.array(
            [i.split()[1:4] for i in lines[2:(2+self.nn)]]
        ).astype('float').T
        
        if variable=='bathy':
            # Convert from "depth" format to elevation
            self.bathy = -1*value
        else:
            # Save as attribute of the same name
            exec('self.{}=value'.format(variable))

        # Read mesh connectivity and determine shape of each element
        fdata = [i.strip().split() for i in lines[(2+self.nn):(2+self.nn+self.ne)]]
        fdata = np.array([i if len(i)==6 else [*i,'-1'] for i in fdata]).astype('int')
        self.mesh = fdata[:,2:]-1 # Subtract 1 to correct for 0-indexing
        self.i34 = fdata[:,1]
        fdata = None
        
        # Create pseudo-triangular mesh from mixed mesh for plotting
        fp4 = (self.i34==4)
        self.trimesh = np.r_[self.mesh[:,:3],np.c_[self.mesh[fp4,0],self.mesh[fp4,2:]]]

        # Compute number of sides
        self.compute_side()
        
        # Stop reading file if there is nothing beyond the mesh
        if len(lines) < (4+self.nn+self.ne):
            return
        # If there are more lines, this must be hgrid.
        
        # Read open boundary info
        n = 2+self.nn+self.ne # Helper index
        self.nob = int(lines[n].strip().split()[0])
        n += 2 # Increment
        self.nobn = [] # Initialize
        self.iobn = [] # Initialize
        # Loop through the number of open boundaries
        for i in np.arange(self.nob):
            self.nobn.append(int(lines[n].strip().split()[0]))
            self.iobn.append(np.array(
                [int(lines[n+1+k].strip().split()[0])-1 for k in np.arange(self.nobn[-1])]
            ))
            n += 1+self.nobn[-1] # Increment
        # Convert to arrays
        self.nobn = np.array(self.nobn)
        if len(self.iobn)==1:
            self.iobn = np.array(self.iobn, dtype='int')
        else:
            self.iobn = np.array(self.iobn, dtype='O')

        # Read land boundary info
        self.nlb = int(lines[n].strip().split()[0])
        n += 2 # Increment
        self.nlbn = [] # Initialize
        self.ilbn = [] # Initialize
        self.island = [] # Initialize
        # Loop through number of land boundaries
        for i in np.arange(self.nlb):
            sline = lines[n].split('=')[0].split()
            self.nlbn.append(int(sline[0]))
            self.ilbn.append(np.array(
                [int(lines[n+1+k].strip().split()[0])-1 for k in np.arange(self.nlbn[-1])]
            ))
            n += 1+self.nlbn[-1] # Increment
            # Add boundary type info
            ibtype = 0
            if len(sline)==2:
                ibtype = int(sline[1])
            if self.ilbn[-1][0]==self.ilbn[-1][-1]:
                ibtype = 1
            self.island.append(ibtype)
        # Convert to arrays
        self.island = np.array(self.island)
        self.nlbn = np.array(self.nlbn)
        if len(self.ilbn)==1:
            self.ilbn = np.array(self.ilbn,dtype='int')
        else:
            self.ilbn = np.array(self.ilbn,dtype='O')
        return
    
    def read_vgrid(self):
        """
        Function for reading in vertical grid from a vgrid.in file.
        
        Adapted from pylib
        
        Inputs
            None, finds appropriate file corresponding to mesh version
        Outputs (attributes)
            nn (int) : Number of nodes
            nvrt (int) : Number of vertical layers
            kbp (int array) : Appears to indicate number of artificial "layers"
            sigma (float array) : Vertical mesh coordinates, normalized to the
                range [0,-1], where -1 is the bed elevation and 0 is the wse
        """
        fname = os.path.join(self._simdir,'vgrid.in')
        # Read source file and break into lines
        fid = open(fname,'r')
        lines = fid.readlines()
        fid.close()

        # First number indicates whether this an LSC^2 grid (1) or a sigma grid (2)
        # Function assumes an LSC^2 grid
        # self.ivcor = int(lines[0].strip().split()[0])

        # Number of vertical layers:
        self.nvrt = int(lines[1].strip().split()[0])

        # Mesh data begins after line 2
        lines = lines[2:]
        sline = np.array(lines[0].split()).astype('int')
        self.kbp = sline-1
        self.nn = len(sline) # Number of nodes
        # Actual vertical mesh information:
        self.sigma = np.array([i.split()[1:] for i in lines[1:]]).T.astype('float')
        # Set fill values to -1
        self.sigma[self.sigma<-1] = -1
        return

    def compute_zcor(self, wse=0):
        """
        Function to compute the z-coordinate of each 3D node from the vertical
        sigma grid and bathymetry/water surface elevation information.
        
        Adapted from pylib
        
        Inputs
            wse (float or array) : Water surface elevation
        Outputs
            zcor (float array) : Z-coordinate of each node in the 3D mesh
        """
        if getattr(self,'bathy',None) is None:
            self.read_gr3('bathy')
        if getattr(self,'sigma',None) is None:
            self.read_vgrid() 
        if not hasattr(wse,'__len__'):
            wse = np.ones(self.nn)*wse

        # thickness of water column
        depth = wse - self.bathy
        depth[depth<0] = 0

        # Scale by sigma grid and offset by wse
        zcor = depth[:,None]*self.sigma + wse[:,None]
        if all(wse==0):
            self.z0 = zcor
        return zcor
    
    def elem2tri(self, data):
        """
        Take an element-centered data array and transform it to align with pseudo-triangular mesh
        """
        return np.r_[data, data[self.i34==4]]
    
    def tri2elem(self, data):
        """
        Take a pseudo-triangular-element-centered data array and transform it to align with actual mesh
        Note that this is currently done in the "simple" way; data from the second triangle inside each
        quad is ignored.
        """
        quad_count = sum(self.i34==4)
        return data[:-1*quad_count]
    
    def compute_side(self):
        """
        Compute 'side' information of schism's hgrid. Not entirely clear what that means.
        Adapted from pylib, appears to be needed for setting dimensions of netcdf files
        
        Outputs (attributes)
            ns : Number of sides (?)
        """
        # Find triangular elements
        fp3 = (self.i34==3)
        # For all triangles, copy last index to first index
        mesh = np.copy(self.mesh)
        mesh[fp3,-1] = mesh[fp3,0]
        
        # Initialize
        sis = []
        sie = []
        
        # Do some clever reorganization of indices
        for i in np.arange(4):
            sis.append(np.c_[mesh[:,(i+1)%4],
                             mesh[:,(i+2)%4]])
            sie.append(np.arange(self.ne))
        sie = np.array(sie).T.ravel()
        sis = np.array(sis).transpose([1,0,2]).reshape([len(sie),2])
        fpn = np.diff(sis,axis=1)[:,0]
        sis = sis[fpn!=0]
        sie = sie[fpn!=0]

        # Sort sides
        usis = np.sort(sis,axis=1).T
        usis,sind,sindr = np.unique(usis[0]+1j*usis[1],
                                    return_index=True,
                                    return_inverse=True)
        self.ns = len(sind)
        return

    def interp_node_to_elem(self, value=None):
        """
        Interpolate node values to element values. Converts bathy by default.
        Adapted from pylib.
        
        Inputs:
            value (array, optional) : Node-centered array to convert to elements
        Outputs:
            Numpy array of element-centered values
        """
        if value is None:
            value = self.bathy # Use bathy by default
        
        # Do some dimension sorting
        dms = [*value.shape]
        ip = dms.index(self.nn)
        idm = np.arange(len(dms))
        dms[ip] = self.ne
        
        if len(dms)>1:
            idm[0] = ip
            idm[ip] = 0
            dms[0] = dms[ip]
            dms[ip] = dms[0]
        
        # Reorient the data and avg over nodes around each element
        fp3 = self.i34==3
        fp4 = ~fp3
        value = value.transpose(idm)
        value_elem = np.zeros(dms)
        value_elem[fp3] = value[self.mesh[fp3,:3]].mean(axis=1)
        value_elem[fp4] = value[self.mesh[fp4]].mean(axis=1)
        
        return value_elem.transpose(idm)

    def subset_mesh(self, left=None, right=None, bottom=None, top=None, bbox=None, in_subset=None):
        """
        Function for cropping the mesh into a subset region of the domain. Region can be
        specified using either the coordinates of a bounding box (individually or combined) or
        by supplying a boolean array indicating which nodes in the original mesh are 'inside'
        the subset mesh (which can allow for cropping to arbitrary shapes).
        
        **Inputs**
            left, right, bottom, top (float) : Degree coordinates defining the bounding box,
                in longitude/latitude.
            bbox (list) : A list containing the same variables as [left, right, bottom, top].
            in_subset (array) : A boolean or binary array indicating which nodes are 'inside'
                of the subset mesh. Array length = number of nodes (used to index x,y).
        **Outputs**
            Longitude (x) coordinates of the subset mesh.
            Latitude (y) coodinates of the subset mesh.
            Connectivity array of the subset mesh.
            Old indices of each node in the subset mesh, which can be used as an index to map
                other variables from the full-size model domain to the subset mesh.
        """
        # If working from a bbox, create index array
        if bbox is not None:
            (left, right, bottom, top) = bbox
        if left is not None:
            in_subset = np.ones_like(self.x, dtype=int)==1
            in_subset[self.x < left] = False
            in_subset[self.x > right] = False
            in_subset[self.y < bottom] = False
            in_subset[self.y > top] = False
        else:
            # Otherwise, assume it has already been specified
            in_subset = np.array(in_subset, dtype=bool)
        
        # Find coordinates of the nodes inside of the subset
        x_sub = self.x[in_subset]
        y_sub = self.y[in_subset]
        indices = np.array([i for i, value in enumerate(in_subset) if in_subset[i]], dtype=int)
        
        # Loop through old mesh and keep all triangles that are strictly inside the subset
        mesh_sub = []
        for n, row in enumerate(self.trimesh):
            if np.all(np.isin(row, indices)):
                mesh_sub.append(row.tolist())
        mesh_sub = np.array(mesh_sub)

        # Reindex the subset mesh to the new, valid indices of the subset
        old_index = np.arange(len(in_subset), dtype=int)[in_subset]
        new_index = np.cumsum(in_subset)-1
        for i in range(len(in_subset)):
            mesh_sub[mesh_sub==i] = new_index[i]

        return x_sub, y_sub, mesh_sub, old_index

    def get_bbox(self, buffer=0):
        """
        Helper function returns the model bounding box.
        
        **Inputs**
            buffer (float) : Optional buffer distance (in degrees) with which
                to expand the bounding box in all directions
        **Outputs**
            Bounding box in the order (left, right, bottom, top), in degrees
        """
        # Determine bounding box including buffer
        left = min(self.x)-buffer
        right = max(self.x)+buffer
        bottom = min(self.y)-buffer
        top = max(self.y)+buffer
        return left, right, bottom, top

    def interp_from_mesh(self, coordinates, data=None, **kwargs):
        """
        Function for interpolating data from the model mesh to arbitrary coordinates.
        Data array is optional, kwargs are passed to self.find_outputs
        
        **Inputs**
            coordinates (list or tuple) : Coordinates at which to interpolate;
                accepts single (x,y) or many [(x1,y1),(x2,y2)]
            data (array or None) : Data array from which to interpolate
        **Outputs**
            values (np.ndarray) : Array of interpolated values, same length as coordinates
        """
        import matplotlib
        
        # Grab relevant data variable at specified time
        if data is None:
            data = self.find_outputs(**kwargs)

        # Build interpolation function
        triang = matplotlib.tri.Triangulation(self.x, self.y, self.trimesh)
        tri_interp = matplotlib.tri.LinearTriInterpolator(triang, data)
        
        # Process coordinate information
        try:
            # This will work if more than one coordinate is provided
            x = np.array([c[0] for c in coordinates])
            y = np.array([c[1] for c in coordinates])
        except:
            # Otherwise, this is just a single coordinate
            x = coordinates[0]
            y = coordinates[1]

        # Interpolate
        values = tri_interp(x, y)
        return values

    def interp_to_raster(self, key=None, dataframe=None,
                         input_locations=None, input_values=None,
                         cellsize=30, n_nearest=5, power=4,
                         offsets=None, buffer=1):
        """
        Function for interpolating data from arbitrary coordinates to the model mesh.
        Not yet updated.
        
        Simple wrapper function that applies inverse-path-distance-weighted
        interpolation to model geometry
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

    def nearest_node(self, coordinates):
        """
        Function returns the node ID nearest to the query coordinates.
        NOTE that node ID is returned in PYTHON INDEX, i.e. starting from 0!
        
        **Inputs**
            coordinates (list or tuple) : Coordinates at which to find nearest
                nodes; accepts single (x,y) or many [(x1,y1),(x2,y2)]
        **Outputs**
            idx (list or int) : Node indices (in Python convention!) nearest
                to input coordinates; returns list if multiple coordinates are
                provided, returns int if only one is provided.
            Also saves the mesh STRtree to 'ndtree' attribute to speed up new queries
        """
        import shapely
        from shapely.geometry import Point

        # Make sure node locations exist
        if getattr(self,'x',None) is None:
            self.read_gr3()
        
        # Generate STRtree for querying points (if it doesn't already exist)
        if getattr(self,'ndtree',None) is None:
            self.ndtree = shapely.STRtree([Point(x, self.y[n]) for n, x in enumerate(self.x)])

        # Convert coordinates to shapely 'Point' objects
        try:
            # This will work if more than one coordinate is provided
            pcoord = [Point(c[0], c[1]) for c in coordinates]
            # Find node indices
            idx = self.ndtree.nearest(pcoord).tolist()
        except:
            # Otherwise, this is just a single coordinate
            pcoord = Point(coordinates[0], coordinates[1])
            # Find node indices
            idx = self.ndtree.nearest(pcoord)

        return idx

    def nearest_elem(self, coordinates):
        """
        Function returns the element ID nearest to the query coordinates.
        NOTE that element ID is returned in PYTHON INDEX, i.e. starting from 0!
        
        **Inputs**
            coordinates (list or tuple) : Coordinates at which to find nearest
                elements; accepts single (x,y) or many [(x1,y1),(x2,y2)]
        **Outputs**
            idx (list or int) : Element indices (in Python convention!) nearest
                to input coordinates; returns list if multiple coordinates are
                provided, returns int if only one is provided.
            Also saves the mesh STRtree to 'ndtree_elem' attribute to speed up new queries
        """
        import shapely
        from shapely.geometry import Point

        # Make sure node locations exist
        if getattr(self,'x',None) is None:
            self.read_gr3()
        
        # Find centroid x,y of elements
        elem_x = self.interp_node_to_elem(self.x)
        elem_y = self.interp_node_to_elem(self.y)
        
        # Generate STRtree for querying points (if it doesn't already exist)
        if getattr(self,'ndtree_elem',None) is None:
            self.ndtree_elem = shapely.STRtree([Point(x, elem_y[n]) for n, x in enumerate(elem_x)])

        # Convert coordinates to shapely 'Point' objects
        try:
            # This will work if more than one coordinate is provided
            pcoord = [Point(c[0], c[1]) for c in coordinates]
            # Find node indices
            idx = self.ndtree_elem.nearest(pcoord).tolist()
        except:
            # Otherwise, this is just a single coordinate
            pcoord = Point(coordinates[0], coordinates[1])
            # Find node indices
            idx = self.ndtree_elem.nearest(pcoord)

        return idx

    #------------------------------------------------------------------------------
    # Output file manipulation
    #------------------------------------------------------------------------------
    def write_hydro_2D_surf(self, folder):
        """
        Function for reformatting SCHISM outputs for the hydrodynamic 2D surface product.
        Product contains water velocity surface layers, water surface and bathymetric
        elevations, node coordinates, and a pseudo-triangular mesh topology (nv) for plotting.

        Filename format: hydro_2D_surf_YYYYmmdd.nc

        For more information on metadata conventions used, see:
        http://cfconventions.org/
        https://wiki.esipfed.org/Attribute_Convention_for_Data_Discovery_1-3

        **Inputs**
            folder (str) : Path to folder containing SCHISM files to reformat
        **Outputs**
            Saves in folder one reformatted data product for each day.
        """
        # Locations of relevant raw SCHISM output files
        uvel_files = sorted(glob.glob(os.path.join(folder,'horizontalVelX_*.nc')))
        vvel_files = sorted(glob.glob(os.path.join(folder,'horizontalVelY_*.nc')))
        wse_files = sorted(glob.glob(os.path.join(folder,'out2d_*.nc')))
        # Read those output files as chunked xarray datasets
        uvel = xr.open_mfdataset(uvel_files, decode_times=True)
        vvel = xr.open_mfdataset(vvel_files, decode_times=True)
        wse = xr.open_mfdataset(wse_files, decode_times=True)

        # Create boundaries variable as part of the expected GNOME output
        bnd = []
        for n, lbn in enumerate(self.ilbn):
            lbn = np.append(lbn, lbn[0]) # Reconnect first to last
            for i in range(len(lbn)-1):
                # Add segment
                bnd.append([lbn[i]+1, lbn[i+1]+1, n, 0])
            # If this is the big boundary, add the ocean boundary too
            if n==0:
                # Same process, but for obn
                obn = np.append(self.iobn[0], self.iobn[0][0])
                for i in range(len(obn)-1):
                    bnd.append([obn[i]+1, obn[i+1]+1, n, 1])
        # Each row of this array will look like [node_1, node_2, boundary_ID, 0]
        bnd = np.array(bnd)

        # Loop through each day (after the first day) and save new daily product
        days = DataSource._initialize_datetime_df(
            self.time_start, self.time_end, '1D').index[1:].tz_localize(None)
        for n, day in enumerate(days[:-1]):
            try:
                time_nday_start = day # Include midnight
                time_nday_end = days[n+1] # Stop before following midnight

                # Array indices of data belonging to that day
                inday_idx = (uvel['time'].values >= time_nday_start) & (uvel['time'].values < time_nday_end)

                # For CF-compliance, need time as integers
                time_asfloat = (DataSource._to_float(
                    pd.to_datetime(uvel['time'].values[inday_idx]),
                    time_nday_start)/3600).astype(int)

                xrds = xr.Dataset(
                    coords={
                        'lat' : (['node'], self.y.astype(np.float32)),
                        'lon' : (['node'], self.x.astype(np.float32)),
                        'time' : (['time'], time_asfloat)
                    },
                    data_vars = {
                        'u' : (['time','node'], uvel['horizontalVelX'][inday_idx,:,-1].values),
                        'v' : (['time','node'], vvel['horizontalVelY'][inday_idx,:,-1].values),
                        'wse' : (['time','node'], wse['elevation'][inday_idx,:].values),
                        'bathy' : (['node'], self.bathy.astype(np.float32)),
                        'bnd' : (['nbnd','four'], bnd),
                        'nv' : (['three','elem_3'], self.trimesh.T+1)
                    }
                )

                # To make the file CF-compliant, add a bunch of metadata for each variable
                xrds['time'].attrs = {
                    'standard_name': 'time',
                    'long_name': 'time',
                    'units': 'hours since {t}'.format(t=time_nday_start.strftime('%Y-%m-%dT%H:%M:%SZ')),
                    'coverage_content_type': 'coordinate',
                    'calendar': 'standard',
                    'axis': 'T'
                }
                xrds['lat'].attrs = {
                    'standard_name': 'latitude',
                    'long_name': 'nodal latitude in degrees north',
                    'units': 'degrees_north',
                    'coverage_content_type': 'coordinate',
                    'axis': 'Y'
                }
                xrds['lon'].attrs = {
                    'standard_name': 'longitude',
                    'long_name': 'nodal longitude in degrees east',
                    'units': 'degrees_east',
                    'coverage_content_type': 'coordinate',
                    'axis': 'X'
                }
                xrds['nv'].attrs = {
                    'long_name': 'nodes surrounding triangular pseudo-element',
                    'units': 'index_start_1',
                    'note' : 'pseudo-triangular mesh for plotting; original mesh is mixed tri/quad'
                }
                xrds['u'].attrs = {
                    'standard_name': 'eastward_sea_surface_velocity',
                    'long_name': 'eastward water surface velocity',
                    'units': 'm/s',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon',
                    'type' : 'data',
                    'location' : 'node'
                }
                xrds['v'].attrs = {
                    'standard_name': 'northward_sea_surface_velocity',
                    'long_name': 'northward water surface velocity',
                    'units': 'm/s',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon',
                    'type' : 'data',
                    'location' : 'node'
                }
                xrds['wse'].attrs = {
                    'standard_name': 'sea_surface_height_above_mean_sea_level',
                    'long_name': 'water surface elevation',
                    'units': 'meters',
                    'positive': 'up',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon',
                    'type' : 'data',
                    'location' : 'node'
                }
                xrds['bathy'].attrs = {
                    'standard_name': 'sea_floor_height_above_mean_sea_level',
                    'long_name': 'bed elevation',
                    'units': 'meters',
                    'positive': 'up',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'lat lon',
                    'type' : 'data',
                    'location' : 'node'
                }
                xrds['bnd'].attrs = {
                    'long_name': 'boundary segment node list',
                    'units': 'index_start_1'
                }

                # Add global attributes
                xrds.attrs = {
                    'title': 'TEXAS BAYCAST Hydrodynamic 2D Surface Product',
                    'institution': 'Texas Water Development Board',
                    'contact_email': "coastal-data at twdb.texas.gov",
                    'source': 'SCHISM',
                    'creator_name': 'Kyle Wright',
                    'maintainer_name': 'Alex Barth',
                    'maintainer_email': 'Alex.Barth at twdb.texas.gov',
                    'file_type': 'FEM',
                    'Conventions': 'CF-1.10, ACDD-1.3',
                    'grid_type': 'Triangular',
                    'horizontal_datum': 'WGS84',
                    'vertical_datum': config.datum,
                    'model_version': config.model_version,
                    'summary': 'Water velocities and elevation',
                    'history': "On %s, data was reformatted from " % self.time_now.strftime('%Y-%m-%d') +
                               "native SCHISM output files using the 'baycast' code package.",
                    'comment': "Simulation was run on %s to simulate the time range from %s to %s." \
                               % (self.time_now.strftime('%Y-%m-%d'), self.time_start, self.time_end),
                    'references': 'www.twdb.texas.gov/surfacewater/bays/oil_spill/index.asp, '+
                                  'www.twdb.texas.gov/surfacewater/bays/models/index.asp',
                    'keywords': 'Texas, SCHISM, BAYCAST, hydrodynamic model, coastal, estuary, currents',
                    'license': 'Freely Distributed',
                    'simulation_time_start': self.time_start.strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'simulation_time_end': self.time_end.strftime('%Y-%m-%dT%H:%M:%SZ')
                }

                # Define product name with date
                filename = 'hydro_2D_surf_%s.nc' % time_nday_start.strftime('%Y%m%d')
                filename = os.path.join(folder,filename)

                # Add zlib compression for storage savings
                comp = dict(zlib=True, complevel=5)
                encoding = {var: comp for var in xrds.data_vars}
                xrds.to_netcdf(filename, encoding=encoding) # Save
            except:
                pass
        return

    def write_chem_2D_surf(self, folder):
        """
        Function for reformatting SCHISM outputs for the chemistry 2D surface product.
        Product contains salinity and temperature surface layers, along with node coordinates
        and pseudo-triangular mesh topology (nv) for plotting.
        
        Filename format: chem_2D_surf_YYYYmmdd.nc
        
        For more information on metadata conventions used, see:
        http://cfconventions.org/
        https://wiki.esipfed.org/Attribute_Convention_for_Data_Discovery_1-3
        
        **Inputs**
            folder (str) : Path to folder containing SCHISM files to reformat
        **Outputs**
            Saves in folder one reformatted data product for each day.
        """
        # Locations of relevant raw SCHISM output files
        salt_files = sorted(glob.glob(os.path.join(folder,'salinity_*.nc')))
        temp_files = sorted(glob.glob(os.path.join(folder,'temperature_*.nc')))
        # Read those output files as chunked xarray datasets
        salt = xr.open_mfdataset(salt_files, decode_times=True)
        temp = xr.open_mfdataset(temp_files, decode_times=True)

        # Loop through each day (after the first day) and save new daily product
        days = DataSource._initialize_datetime_df(self.time_start, self.time_end, '1D').index[1:].tz_localize(None)
        for n, day in enumerate(days[:-1]):
            try:
                time_nday_start = day # Include midnight
                time_nday_end = days[n+1] # Stop before following midnight

                # Array indices of data belonging to that day
                inday_idx = (salt['time'].values >= time_nday_start) & (salt['time'].values < time_nday_end)

                # For CF-compliance, need time as integers
                time_asfloat = (DataSource._to_float(
                    pd.to_datetime(salt['time'].values[inday_idx]),
                    time_nday_start)/3600).astype(int)

                # Create dataset with just the surface layers of salinity and temperature
                xrds = xr.Dataset(
                    coords={
                        'lat' : (['node'], self.y.astype(np.float32)),
                        'lon' : (['node'], self.x.astype(np.float32)),
                        'time' : (['time'], time_asfloat)
                    },
                    data_vars = {
                        'salinity' : (['time','node'], salt['salinity'][inday_idx,:,-1].values),
                        'temperature' : (['time','node'], temp['temperature'][inday_idx,:,-1].values),
                        'nv' : (['three','elem_3'], self.trimesh.T+1)
                    }
                )

                # To make the file CF-compliant, add a bunch of metadata for each variable
                xrds['time'].attrs = {
                    'standard_name': 'time',
                    'long_name': 'time',
                    'units': 'hours since {t}'.format(t=time_nday_start.strftime('%Y-%m-%dT%H:%M:%SZ')),
                    'coverage_content_type': 'coordinate',
                    'calendar': 'standard',
                    'axis': 'T'
                }
                xrds['lat'].attrs = {
                    'standard_name': 'latitude',
                    'long_name': 'nodal latitude in degrees north',
                    'units': 'degrees_north',
                    'coverage_content_type': 'coordinate',
                    'axis': 'Y'
                }
                xrds['lon'].attrs = {
                    'standard_name': 'longitude',
                    'long_name': 'nodal longitude in degrees east',
                    'units': 'degrees_east',
                    'coverage_content_type': 'coordinate',
                    'axis': 'X'
                }
                xrds['nv'].attrs = {
                    'long_name': 'nodes surrounding triangular element',
                    'units': 'index_start_1',
                    'note' : 'pseudo-triangular mesh for plotting; original mesh is mixed tri/quad'
                }
                xrds['salinity'].attrs = {
                    'standard_name': 'sea_surface_salinity',
                    'long_name': 'surface salinity in parts-per-thousand',
                    'units': '0.001',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon',
                    'type' : 'data',
                    'location' : 'station_node'
                }
                xrds['temperature'].attrs = {
                    'standard_name': 'sea_surface_temperature',
                    'long_name': 'surface temperature in degrees Celcius',
                    'units': 'degrees_C',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon',
                    'type' : 'data',
                    'location' : 'node'
                }
                # Add global attributes
                xrds.attrs = {
                    'title': 'TEXAS BAYCAST Chemistry 3D Product',
                    'institution': 'Texas Water Development Board',
                    'contact_email': "coastal-data at twdb.texas.gov",
                    'source': 'SCHISM',
                    'creator_name': 'Kyle Wright',
                    'maintainer_name': 'Alex Barth',
                    'maintainer_email': 'Alex.Barth at twdb.texas.gov',
                    'file_type': 'FEM',
                    'Conventions': 'CF-1.10, ACDD-1.3',
                    'grid_type': 'Triangular',
                    'horizontal_datum': 'WGS84',
                    'vertical_datum': config.datum,
                    'model_version': config.model_version,
                    'summary': 'Surface salinity and temperature',
                    'history': "On %s, data was reformatted from " % self.time_now.strftime('%Y-%m-%d') +
                               "native SCHISM output files using the 'baycast' code package.",
                    'comment': "Simulation was run on %s to simulate the time range from %s to %s." \
                               % (self.time_now.strftime('%Y-%m-%d'), self.time_start, self.time_end),
                    'references': 'www.twdb.texas.gov/surfacewater/bays/oil_spill/index.asp, '+
                                  'www.twdb.texas.gov/surfacewater/bays/models/index.asp',
                    'keywords': 'Texas, SCHISM, BAYCAST, hydrodynamic model, coastal, estuary, currents',
                    'license': 'Freely Distributed',
                    'simulation_time_start': self.time_start.strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'simulation_time_end': self.time_end.strftime('%Y-%m-%dT%H:%M:%SZ')
                }

                # Define product name with date
                filename = 'chem_2D_surf_%s.nc' % time_nday_start.strftime('%Y%m%d')
                filename = os.path.join(folder,filename)

                # Add zlib compression for storage savings
                comp = dict(zlib=True, complevel=5)
                encoding = {var: comp for var in xrds.data_vars}
                xrds.to_netcdf(filename, encoding=encoding) # Save
            except:
                pass
        return

    def _depth_average(self, data, idx=None):
        """
        Helper function calculates the depth-average of a data array
        Assumes last axis of the data array is the vertical layers
        """
        try:
            # Remove any nans in data
            data = np.array(data)
            data[np.isnan(data)] = 0
            # Use trapezoidal rule over sigma for weighted average
            depth_int_data = np.trapezoid(data, self.sigma, axis=-1)
        except:
            # Remove any nans in data
            data = np.array(data)
            data[np.isnan(data)] = 0
            # Use trapezoidal rule over sigma for weighted average
            depth_int_data = np.trapezoid(data, self.sigma[idx], axis=-1)
        return depth_int_data.astype(np.float32)

    def write_hydro_2D_depth(self, folder):
        """
        Function for reformatting SCHISM outputs for the hydrodynamic 2D depth-averaged
        product. Product contains water velocity, water surface and bathymetric
        elevations, node coordinates, and a pseudo-triangular mesh topology (nv) for plotting.

        Filename format: hydro_2D_depth_YYYYmmdd.nc
        
        For more information on metadata conventions used, see:
        http://cfconventions.org/
        https://wiki.esipfed.org/Attribute_Convention_for_Data_Discovery_1-3

        **Inputs**
            folder (str) : Path to folder containing SCHISM files to reformat
        **Outputs**
            Saves in folder one reformatted data product for each day.
        """
        # Locations of relevant raw SCHISM output files
        uvel_files = sorted(glob.glob(os.path.join(folder,'horizontalVelX_*.nc')))
        vvel_files = sorted(glob.glob(os.path.join(folder,'horizontalVelY_*.nc')))
        wse_files = sorted(glob.glob(os.path.join(folder,'out2d_*.nc')))
        # Read those output files as chunked xarray datasets
        uvel = xr.open_mfdataset(uvel_files, decode_times=True)
        vvel = xr.open_mfdataset(vvel_files, decode_times=True)
        wse = xr.open_mfdataset(wse_files, decode_times=True)

        # Create boundaries variable as part of the expected GNOME output
        bnd = []
        for n, lbn in enumerate(self.ilbn):
            lbn = np.append(lbn, lbn[0]) # Reconnect first to last
            for i in range(len(lbn)-1):
                # Add segment
                bnd.append([lbn[i]+1, lbn[i+1]+1, n, 0])
            # If this is the big boundary, add the ocean boundary too
            if n==0:
                # Same process, but for obn
                obn = np.append(self.iobn[0], self.iobn[0][0])
                for i in range(len(obn)-1):
                    bnd.append([obn[i]+1, obn[i+1]+1, n, 1])
        # Each row of this array will look like [node_1, node_2, boundary_ID, 0]
        bnd = np.array(bnd)

        # Loop through each day (after the first day) and save new daily product
        days = DataSource._initialize_datetime_df(
            self.time_start, self.time_end, '1D').index[1:].tz_localize(None)
        for n, day in enumerate(days[:-1]):
            try:
                time_nday_start = day # Include midnight
                time_nday_end = days[n+1] # Stop before following midnight

                # Array indices of data belonging to that day
                inday_idx = (uvel['time'].values >= time_nday_start) & (uvel['time'].values < time_nday_end)

                # For CF-compliance, need time as integers
                time_asfloat = (DataSource._to_float(
                    pd.to_datetime(uvel['time'].values[inday_idx]),
                    time_nday_start)/3600).astype(int)

                xrds = xr.Dataset(
                    coords={
                        'lat' : (['node'], self.y.astype(np.float32)),
                        'lon' : (['node'], self.x.astype(np.float32)),
                        'time' : (['time'], time_asfloat)
                    },
                    data_vars = {
                        'u' : (['time','node'], self._depth_average(
                            uvel['horizontalVelX'][inday_idx,:,:].values)),
                        'v' : (['time','node'], self._depth_average(
                            vvel['horizontalVelY'][inday_idx,:,:].values)),
                        'wse' : (['time','node'], wse['elevation'][inday_idx,:].values),
                        'bathy' : (['node'], self.bathy.astype(np.float32)),
                        'bnd' : (['nbnd','four'], bnd),
                        'nv' : (['three','elem_3'], self.trimesh.T+1)
                    }
                )

                # To make the file CF-compliant, add a bunch of metadata for each variable
                xrds['time'].attrs = {
                    'standard_name': 'time',
                    'long_name': 'time',
                    'units': 'hours since {t}'.format(t=time_nday_start.strftime('%Y-%m-%dT%H:%M:%SZ')),
                    'coverage_content_type': 'coordinate',
                    'calendar': 'standard',
                    'axis': 'T'
                }
                xrds['lat'].attrs = {
                    'standard_name': 'latitude',
                    'long_name': 'nodal latitude in degrees north',
                    'units': 'degrees_north',
                    'coverage_content_type': 'coordinate',
                    'axis': 'Y'
                }
                xrds['lon'].attrs = {
                    'standard_name': 'longitude',
                    'long_name': 'nodal longitude in degrees east',
                    'units': 'degrees_east',
                    'coverage_content_type': 'coordinate',
                    'axis': 'X'
                }
                xrds['nv'].attrs = {
                    'long_name': 'nodes surrounding triangular element',
                    'units': 'index_start_1',
                    'note' : 'pseudo-triangular mesh for plotting; original mesh is mixed tri/quad'
                }
                xrds['u'].attrs = {
                    'standard_name': 'eastward_sea_water_velocity',
                    'long_name': 'depth-averaged eastward water velocity',
                    'units': 'm/s',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon',
                    'type' : 'data',
                    'location' : 'node'
                }
                xrds['v'].attrs = {
                    'standard_name': 'northward_sea_water_velocity',
                    'long_name': 'depth-averaged northward water velocity',
                    'units': 'm/s',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon',
                    'type' : 'data',
                    'location' : 'node'
                }
                xrds['wse'].attrs = {
                    'standard_name': 'sea_surface_height_above_mean_sea_level',
                    'long_name': 'water surface elevation',
                    'units': 'meters',
                    'positive': 'up',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon',
                    'type' : 'data',
                    'location' : 'node'
                }
                xrds['bathy'].attrs = {
                    'standard_name': 'sea_floor_height_above_mean_sea_level',
                    'long_name': 'bed elevation',
                    'units': 'meters',
                    'positive': 'up',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'lat lon',
                    'type' : 'data',
                    'location' : 'node'
                }
                xrds['bnd'].attrs = {
                    'long_name': 'boundary segment node list',
                    'units': 'index_start_1'
                }

                # Add global attributes
                xrds.attrs = {
                    'title': 'TEXAS BAYCAST Chemistry 3D Product',
                    'institution': 'Texas Water Development Board',
                    'contact_email': "coastal-data at twdb.texas.gov",
                    'source': 'SCHISM',
                    'creator_name': 'Kyle Wright',
                    'maintainer_name': 'Alex Barth',
                    'maintainer_email': 'Alex.Barth at twdb.texas.gov',
                    'file_type': 'FEM',
                    'Conventions': 'CF-1.10, ACDD-1.3',
                    'grid_type': 'Triangular',
                    'horizontal_datum': 'WGS84',
                    'vertical_datum': config.datum,
                    'model_version': config.model_version,
                    'summary': 'Water velocities and elevation',
                    'history': "On %s, data was reformatted from " % self.time_now.strftime('%Y-%m-%d') +
                               "native SCHISM output files using the 'baycast' code package.",
                    'comment': "Simulation was run on %s to simulate the time range from %s to %s." \
                               % (self.time_now.strftime('%Y-%m-%d'), self.time_start, self.time_end),
                    'references': 'www.twdb.texas.gov/surfacewater/bays/oil_spill/index.asp, '+
                                  'www.twdb.texas.gov/surfacewater/bays/models/index.asp',
                    'keywords': 'Texas, SCHISM, BAYCAST, hydrodynamic model, coastal, estuary, currents',
                    'license': 'Freely Distributed',
                    'simulation_time_start': self.time_start.strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'simulation_time_end': self.time_end.strftime('%Y-%m-%dT%H:%M:%SZ')
                }

                # Define product name with date
                filename = 'hydro_2D_depth_%s.nc' % time_nday_start.strftime('%Y%m%d')
                filename = os.path.join(folder,filename)

                # Add zlib compression for storage savings
                comp = dict(zlib=True, complevel=5)
                encoding = {var: comp for var in xrds.data_vars}
                xrds.to_netcdf(filename, encoding=encoding) # Save
            except:
                pass
        return

    def write_chem_2D_depth(self, folder):
        """
        Function for reformatting SCHISM outputs for the chemistry 2D depth-averaged product.
        Product contains salinity and temperature, along with node coordinates
        and pseudo-triangular mesh topology (nv) for plotting.
        
        Filename format: chem_2D_depth_YYYYmmdd.nc
        
        For more information on metadata conventions used, see:
        http://cfconventions.org/
        https://wiki.esipfed.org/Attribute_Convention_for_Data_Discovery_1-3
        
        **Inputs**
            folder (str) : Path to folder containing SCHISM files to reformat
        **Outputs**
            Saves in folder one reformatted data product for each day.
        """
        # Locations of relevant raw SCHISM output files
        salt_files = sorted(glob.glob(os.path.join(folder,'salinity_*.nc')))
        temp_files = sorted(glob.glob(os.path.join(folder,'temperature_*.nc')))
        # Read those output files as chunked xarray datasets
        salt = xr.open_mfdataset(salt_files, decode_times=True)
        temp = xr.open_mfdataset(temp_files, decode_times=True)

        # Loop through each day (after the first day) and save new daily product
        days = DataSource._initialize_datetime_df(
            self.time_start, self.time_end, '1D').index[1:].tz_localize(None)
        for n, day in enumerate(days[:-1]):
            try:
                time_nday_start = day # Include midnight
                time_nday_end = days[n+1] # Stop before following midnight

                # Array indices of data belonging to that day
                inday_idx = (salt['time'].values >= time_nday_start) & (salt['time'].values < time_nday_end)

                # For CF-compliance, need time as integers
                time_asfloat = (DataSource._to_float(
                    pd.to_datetime(salt['time'].values[inday_idx]),
                    time_nday_start)/3600).astype(int)

                # Create dataset with just the surface layers of salinity and temperature
                xrds = xr.Dataset(
                    coords={
                        'lat' : (['node'], self.y.astype(np.float32)),
                        'lon' : (['node'], self.x.astype(np.float32)),
                        'time' : (['time'], time_asfloat)
                    },
                    data_vars = {
                        'salinity' : (['time','node'], self._depth_average(
                            salt['salinity'][inday_idx,:,:].values)),
                        'temperature' : (['time','node'], self._depth_average(
                            temp['temperature'][inday_idx,:,:].values)),
                        'nv' : (['three','elem_3'], self.trimesh.T+1)
                    }
                )

                # To make the file CF-compliant, add a bunch of metadata for each variable
                xrds['time'].attrs = {
                    'standard_name': 'time',
                    'long_name': 'time',
                    'units': 'hours since {t}'.format(t=time_nday_start.strftime('%Y-%m-%dT%H:%M:%SZ')),
                    'coverage_content_type': 'coordinate',
                    'calendar': 'standard',
                    'axis': 'T'
                }
                xrds['lat'].attrs = {
                    'standard_name': 'latitude',
                    'long_name': 'nodal latitude in degrees north',
                    'units': 'degrees_north',
                    'coverage_content_type': 'coordinate',
                    'axis': 'Y'
                }
                xrds['lon'].attrs = {
                    'standard_name': 'longitude',
                    'long_name': 'nodal longitude in degrees east',
                    'units': 'degrees_east',
                    'coverage_content_type': 'coordinate',
                    'axis': 'X'
                }
                xrds['nv'].attrs = {
                    'long_name': 'nodes surrounding triangular element',
                    'units': 'index_start_1',
                    'note' : 'pseudo-triangular mesh for plotting; original mesh is mixed tri/quad'
                }
                xrds['salinity'].attrs = {
                    'standard_name': 'sea_water_salinity',
                    'long_name': 'depth-averaged salinity in parts-per-thousand',
                    'units': '0.001',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon',
                    'type' : 'data',
                    'location' : 'station_node'
                }
                xrds['temperature'].attrs = {
                    'standard_name': 'sea_water_temperature',
                    'long_name': 'depth-averaged temperature in degrees Celcius',
                    'units': 'degrees_C',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon',
                    'type' : 'data',
                    'location' : 'node'
                }
                # Add global attributes
                xrds.attrs = {
                    'title': 'TEXAS BAYCAST Chemistry 3D Product',
                    'institution': 'Texas Water Development Board',
                    'contact_email': "coastal-data at twdb.texas.gov",
                    'source': 'SCHISM',
                    'creator_name': 'Kyle Wright',
                    'maintainer_name': 'Alex Barth',
                    'maintainer_email': 'Alex.Barth at twdb.texas.gov',
                    'file_type': 'FEM',
                    'Conventions': 'CF-1.10, ACDD-1.3',
                    'grid_type': 'Triangular',
                    'horizontal_datum': 'WGS84',
                    'vertical_datum': config.datum,
                    'model_version': config.model_version,
                    'summary': 'Surface salinity and temperature',
                    'history': "On %s, data was reformatted from " % self.time_now.strftime('%Y-%m-%d') +
                               "native SCHISM output files using the 'baycast' code package.",
                    'comment': "Simulation was run on %s to simulate the time range from %s to %s." \
                               % (self.time_now.strftime('%Y-%m-%d'), self.time_start, self.time_end),
                    'references': 'www.twdb.texas.gov/surfacewater/bays/oil_spill/index.asp, '+
                                  'www.twdb.texas.gov/surfacewater/bays/models/index.asp',
                    'keywords': 'Texas, SCHISM, BAYCAST, hydrodynamic model, coastal, estuary, currents',
                    'license': 'Freely Distributed',
                    'simulation_time_start': self.time_start.strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'simulation_time_end': self.time_end.strftime('%Y-%m-%dT%H:%M:%SZ')
                }

                # Define product name with date
                filename = 'chem_2D_depth_%s.nc' % time_nday_start.strftime('%Y%m%d')
                filename = os.path.join(folder,filename)

                # Add zlib compression for storage savings
                comp = dict(zlib=True, complevel=5)
                encoding = {var: comp for var in xrds.data_vars}
                xrds.to_netcdf(filename, encoding=encoding) # Save
            except:
                pass
        return

    def write_hydro_3D(self, folder):
        """
        Function for reformatting SCHISM outputs for the hydrodynamic 3D product.
        Product contains water velocity 3D layers, along with the mesh,
        node coordinates, and sigma levels (plus water surface and bathymetric elevations
        for working out the z-coordinates of each sigma layer)

        Filename format: hydro_3D_YYYYmmdd.nc
        
        For more information on metadata conventions used, see:
        http://cfconventions.org/
        https://wiki.esipfed.org/Attribute_Convention_for_Data_Discovery_1-3

        **Inputs**
            folder (str) : Path to folder containing SCHISM files to reformat
        **Outputs**
            Saves in folder one reformatted data product for each day.
        """
        # Locations of relevant raw SCHISM output files
        uvel_files = sorted(glob.glob(os.path.join(folder,'horizontalVelX_*.nc')))
        vvel_files = sorted(glob.glob(os.path.join(folder,'horizontalVelY_*.nc')))
        wvel_files = sorted(glob.glob(os.path.join(folder,'verticalVelocity_*.nc')))
        wse_files = sorted(glob.glob(os.path.join(folder,'out2d_*.nc')))
        # Read those output files as chunked xarray datasets
        uvel = xr.open_mfdataset(uvel_files, decode_times=True)
        vvel = xr.open_mfdataset(vvel_files, decode_times=True)
        wvel = xr.open_mfdataset(wvel_files, decode_times=True)
        wse = xr.open_mfdataset(wse_files, decode_times=True)

        # Loop through each day (after the first day) and save new daily product
        days = DataSource._initialize_datetime_df(self.time_start, self.time_end, '1D').index[1:].tz_localize(None)
        for n, day in enumerate(days[:-1]):
            # try:
            time_nday_start = day # Include midnight
            time_nday_end = days[n+1] # Stop before following midnight

            # Array indices of data belonging to that day
            inday_idx = (uvel['time'].values >= time_nday_start) & (uvel['time'].values < time_nday_end)

            # For CF-compliance, need time as integers
            time_asfloat = (DataSource._to_float(
                pd.to_datetime(uvel['time'].values[inday_idx]),
                time_nday_start)/3600).astype(int)

            # Create dataset with full 3D arrays of salinity and temperature
            xrds = xr.Dataset(
                coords={
                    'lat' : (['node'], self.y.astype(np.float32)),
                    'lon' : (['node'], self.x.astype(np.float32)),
                    'sigma' : (['node','nvrt'], self.sigma.astype(np.float32)),
                    'time' : (['time'], time_asfloat)
                },
                data_vars = {
                    'u' : (['time','node','nvrt'], uvel['horizontalVelX'][inday_idx,:,:].values),
                    'v' : (['time','node','nvrt'], vvel['horizontalVelY'][inday_idx,:,:].values),
                    'w' : (['time','node','nvrt'], wvel['verticalVelocity'][inday_idx,:,:].values),
                    'wse' : (['time','node'], wse['elevation'][inday_idx,:].values),
                    'bathy' : (['node'], self.bathy.astype(np.float32)),
                    'mesh' : (['four','elem'], self.mesh.T+1)
                }
            )

            # To make the file CF-compliant, add a bunch of metadata for each variable
            xrds['time'].attrs = {
                'standard_name': 'time',
                'long_name': 'time',
                'units': 'hours since {t}'.format(t=time_nday_start.strftime('%Y-%m-%dT%H:%M:%SZ')),
                'coverage_content_type': 'coordinate',
                'calendar': 'standard',
                'axis': 'T'
            }
            xrds['lat'].attrs = {
                'standard_name': 'latitude',
                'long_name': 'nodal latitude in degrees north',
                'units': 'degrees_north',
                'coverage_content_type': 'coordinate',
                'axis': 'Y'
            }
            xrds['lon'].attrs = {
                'standard_name': 'longitude',
                'long_name': 'nodal longitude in degrees east',
                'units': 'degrees_east',
                'coverage_content_type': 'coordinate',
                'axis': 'X'
            }
            xrds['sigma'].attrs = {
                'standard_name': 'ocean_sigma_coordinate',
                'long_name': 'stretched vertical coordinate',
                'units': '1',
                'positive': 'up',
                'coverage_content_type': 'coordinate',
                'axis': 'Z'
            }
            xrds['mesh'].attrs = {
                'long_name': 'nodes surrounding triangular element',
                'units': 'index_start_1',
                'note' : 'triangular elements use -1 filler value'
            }
            xrds['u'].attrs = {
                'standard_name': 'eastward_sea_water_velocity',
                'long_name': 'eastward water velocity',
                'units': 'm/s',
                'coverage_content_type': 'modelResult',
                'coordinates': 'time lat lon sigma',
                'type' : 'data',
                'location' : 'node'
            }
            xrds['v'].attrs = {
                'standard_name': 'northward_sea_water_velocity',
                'long_name': 'northward water velocity',
                'units': 'm/s',
                'coverage_content_type': 'modelResult',
                'coordinates': 'time lat lon sigma',
                'type' : 'data',
                'location' : 'node'
            }
            xrds['w'].attrs = {
                'standard_name': 'upward_sea_water_velocity',
                'long_name': 'vertical upward water velocity',
                'units': 'm/s',
                'positive': 'up',
                'coverage_content_type': 'modelResult',
                'coordinates': 'time lat lon sigma',
                'type' : 'data',
                'location' : 'node'
            }
            xrds['wse'].attrs = {
                'standard_name': 'sea_surface_height_above_mean_sea_level',
                'long_name': 'water surface elevation',
                'units': 'meters',
                'positive': 'up',
                'coverage_content_type': 'modelResult',
                'coordinates': 'time lat lon',
                'type' : 'data',
                'location' : 'node'
            }
            xrds['bathy'].attrs = {
                'standard_name': 'sea_floor_height_above_mean_sea_level',
                'long_name': 'bed elevation',
                'units': 'meters',
                'positive': 'up',
                'coverage_content_type': 'modelResult',
                'coordinates': 'lat lon',
                'type' : 'data',
                'location' : 'node'
            }

            # Add global attributes
            xrds.attrs = {
                'title': 'TEXAS BAYCAST Chemistry 3D Product',
                'institution': 'Texas Water Development Board',
                'contact_email': "coastal-data at twdb.texas.gov",
                'source': 'SCHISM',
                'creator_name': 'Kyle Wright',
                'maintainer_name': 'Alex Barth',
                'maintainer_email': 'Alex.Barth at twdb.texas.gov',
                'file_type': 'FEM',
                'Conventions': 'CF-1.10, ACDD-1.3',
                'grid_type': 'Mixed Triangular/Quad',
                'horizontal_datum': 'WGS84',
                'vertical_datum': config.datum,
                'model_version': config.model_version,
                'summary': 'Water velocities and elevation',
                'history': "On %s, data was reformatted from " % self.time_now.strftime('%Y-%m-%d') +
                           "native SCHISM output files using the 'baycast' code package.",
                'comment': "Simulation was run on %s to simulate the time range from %s to %s." \
                           % (self.time_now.strftime('%Y-%m-%d'), self.time_start, self.time_end),
                'references': 'www.twdb.texas.gov/surfacewater/bays/oil_spill/index.asp, '+
                              'www.twdb.texas.gov/surfacewater/bays/models/index.asp',
                'keywords': 'Texas, SCHISM, BAYCAST, hydrodynamic model, coastal, estuary, currents',
                'license': 'Freely Distributed',
                'simulation_time_start': self.time_start.strftime('%Y-%m-%dT%H:%M:%SZ'),
                'simulation_time_end': self.time_end.strftime('%Y-%m-%dT%H:%M:%SZ')
            }

            # Define product name with date
            filename = 'hydro_3D_%s.nc' % time_nday_start.strftime('%Y%m%d')
            filename = os.path.join(folder,filename)

            # Add zlib compression for storage savings
            comp = dict(zlib=True, complevel=5)
            encoding = {var: comp for var in xrds.data_vars}
            xrds.to_netcdf(filename, encoding=encoding) # Save
            # except:
                # pass
        return

    def write_chem_3D(self, folder):
        """
        Function for reformatting SCHISM outputs for the chemistry 3D product.
        Product contains salinity and temperature 3D layers, along with the mesh,
        node coordinates, and sigma levels (plus water surface and bathymetric elevations
        for working out the z-coordinates of each sigma layer)

        Filename format: chem_3D_YYYYmmdd.nc

        For more information on metadata conventions used, see:
        http://cfconventions.org/
        https://wiki.esipfed.org/Attribute_Convention_for_Data_Discovery_1-3

        **Inputs**
            folder (str) : Path to folder containing SCHISM files to reformat
        **Outputs**
            Saves in folder one reformatted data product for each day.
        """
        # Locations of relevant raw SCHISM output files
        salt_files = sorted(glob.glob(os.path.join(folder,'salinity_*.nc')))
        temp_files = sorted(glob.glob(os.path.join(folder,'temperature_*.nc')))
        wse_files = sorted(glob.glob(os.path.join(folder,'out2d_*.nc')))
        # Read those output files as chunked xarray datasets
        salt = xr.open_mfdataset(salt_files, decode_times=True)
        temp = xr.open_mfdataset(temp_files, decode_times=True)
        wse = xr.open_mfdataset(wse_files, decode_times=True)

        # Loop through each day (after the first day) and save new daily product
        days = DataSource._initialize_datetime_df(
            self.time_start, self.time_end, '1D').index[1:].tz_localize(None)
        for n, day in enumerate(days[:-1]):
            try:
                time_nday_start = day # Include midnight
                time_nday_end = days[n+1] # Stop before following midnight

                # Array indices of data belonging to that day
                inday_idx = (salt['time'].values >= time_nday_start) & (salt['time'].values < time_nday_end)

                # For CF-compliance, need time as integers
                time_asfloat = (DataSource._to_float(
                    pd.to_datetime(salt['time'].values[inday_idx]),
                    time_nday_start)/3600).astype(int)

                # Create dataset with full 3D arrays of salinity and temperature
                xrds = xr.Dataset(
                    coords={
                        'lat' : (['node'], self.y.astype(np.float32)),
                        'lon' : (['node'], self.x.astype(np.float32)),
                        'sigma' : (['node','nvrt'], self.sigma.astype(np.float32)),
                        'time' : (['time'], time_asfloat)
                    },
                    data_vars = {
                        'salinity' : (['time','node','nvrt'], salt['salinity'][inday_idx,:,:].values),
                        'temperature' : (['time','node','nvrt'], temp['temperature'][inday_idx,:,:].values),
                        'wse' : (['time','node'], wse['elevation'][inday_idx,:].values),
                        'bathy' : (['node'], self.bathy.astype(np.float32)),
                        'mesh' : (['four','elem'], self.mesh.T+1)
                    }
                )

                # To make the file CF-compliant, add a bunch of metadata for each variable
                xrds['time'].attrs = {
                    'standard_name': 'time',
                    'long_name': 'time',
                    'units': 'hours since {t}'.format(t=time_nday_start.strftime('%Y-%m-%dT%H:%M:%SZ')),
                    'coverage_content_type': 'coordinate',
                    'calendar': 'standard',
                    'axis': 'T'
                }
                xrds['lat'].attrs = {
                    'standard_name': 'latitude',
                    'long_name': 'nodal latitude in degrees north',
                    'units': 'degrees_north',
                    'coverage_content_type': 'coordinate',
                    'axis': 'Y'
                }
                xrds['lon'].attrs = {
                    'standard_name': 'longitude',
                    'long_name': 'nodal longitude in degrees east',
                    'units': 'degrees_east',
                    'coverage_content_type': 'coordinate',
                    'axis': 'X'
                }
                xrds['sigma'].attrs = {
                    'standard_name': 'ocean_sigma_coordinate',
                    'long_name': 'stretched vertical coordinate',
                    'units': '1',
                    'positive': 'up',
                    'coverage_content_type': 'coordinate',
                    'axis': 'Z'
                }
                xrds['mesh'].attrs = {
                    'long_name': 'nodes surrounding triangular element',
                    'units': 'index_start_1',
                    'note' : 'triangular elements use -1 filler value'
                }
                xrds['salinity'].attrs = {
                    'standard_name': 'sea_water_salinity',
                    'long_name': 'water salinity in parts-per-thousand',
                    'units': '0.001',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon sigma',
                    'type' : 'data',
                    'location' : 'station_node'
                }
                xrds['temperature'].attrs = {
                    'standard_name': 'sea_water_temperature',
                    'long_name': 'water temperature in degrees Celcius',
                    'units': 'degrees_C',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon sigma',
                    'type' : 'data',
                    'location' : 'node'
                }
                xrds['wse'].attrs = {
                    'standard_name': 'sea_surface_height_above_mean_sea_level',
                    'long_name': 'water surface elevation',
                    'units': 'meters',
                    'positive': 'up',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'time lat lon',
                    'type' : 'data',
                    'location' : 'node'
                }
                xrds['bathy'].attrs = {
                    'standard_name': 'sea_floor_height_above_mean_sea_level',
                    'long_name': 'bed elevation',
                    'units': 'meters',
                    'positive': 'up',
                    'coverage_content_type': 'modelResult',
                    'coordinates': 'lat lon',
                    'type' : 'data',
                    'location' : 'node'
                }

                # Add global attributes
                xrds.attrs = {
                    'title': 'TEXAS BAYCAST Chemistry 3D Product',
                    'institution': 'Texas Water Development Board',
                    'contact_email': "coastal-data at twdb.texas.gov",
                    'source': 'SCHISM',
                    'creator_name': 'Kyle Wright',
                    'maintainer_name': 'Alex Barth',
                    'maintainer_email': 'Alex.Barth at twdb.texas.gov',
                    'file_type': 'FEM',
                    'Conventions': 'CF-1.10, ACDD-1.3',
                    'grid_type': 'Mixed Triangular/Quad',
                    'horizontal_datum': 'WGS84',
                    'vertical_datum': config.datum,
                    'summary': 'Salinity and temperature',
                    'history': "On %s, data was reformatted from " % self.time_now.strftime('%Y-%m-%d') +
                               "native SCHISM output files using the 'baycast' code package.",
                    'comment': "Simulation was run on %s to simulate the time range from %s to %s." \
                               % (self.time_now.strftime('%Y-%m-%d'), self.time_start, self.time_end),
                    'references': 'www.twdb.texas.gov/surfacewater/bays/oil_spill/index.asp, '+
                                  'www.twdb.texas.gov/surfacewater/bays/models/index.asp',
                    'keywords': 'Texas, SCHISM, BAYCAST, hydrodynamic model, coastal, estuary, currents',
                    'license': 'Freely Distributed',
                    'simulation_time_start': self.time_start.strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'simulation_time_end': self.time_end.strftime('%Y-%m-%dT%H:%M:%SZ')
                }

                # Define product name with date
                filename = 'chem_3D_%s.nc' % time_nday_start.strftime('%Y%m%d')
                filename = os.path.join(folder,filename)

                # Add zlib compression for storage savings
                comp = dict(zlib=True, complevel=5)
                encoding = {var: comp for var in xrds.data_vars}
                xrds.to_netcdf(filename, encoding=encoding) # Save
            except:
                pass
        return

    def write_recent(self):
        """
        Generates 'recent' files for surface and depth products for oil spill
        """
        products = ['surf','depth']
        basepath = os.path.join(self._parentdir,'outputs','Best_Collection','hydro_2D_{prod}*0*.nc')

        for prod in products:
            # Grab 10 most recent output files (i.e. 10 days)
            path = basepath.format(prod=prod)
            files = sorted(glob.glob(path))[-10:]
            xrds = xr.open_mfdataset(files, data_vars='minimal') # Combine
            xrds.to_netcdf(path.replace('*0*','_recent')) # Save
        return

    @staticmethod
    def _output_file_date(filename):
        """Function returns the date of a BAYCAST output file product"""
        filename = os.path.basename(filename)
        datestr = filename.split('_')[-1].split('.')[0]
        date = pd.to_datetime(datestr, format='%Y%m%d', utc=True)
        return date

    def load_outputs(self, folder=None, product='_3D_', date_start=None, date_end=None):
        """
        Function reads model outputs into an 'outputs' attribute using
        xarray/dask. The full dataset is not necessarily read into working memory.
        
        **Inputs**
            folder (str) : Path to output files, presumably the same as self._outdir.
            product (str) : Speficially loads output products containing product
                keyword in the filename. By default merges all 3D products.
            date_start (str or datetime) : If given, only reads files dated after
                specified date.
            date_end (str or datetime) : If given, only reads files dated before
                specified date.
        **Outputs**
            Saves xarray multi-file dataset into self.outputs attribute.
        """
        if folder is None:
            folder = self._outdir
        outfiles = glob.glob(os.path.join(folder,'*.nc'))
        outfiles = [f for f in outfiles if product in os.path.basename(f)]

        # Filter by requested dates
        if date_start is not None:
            date_start = pd.to_datetime(date_start, utc=True)
            outfiles = [f for f in outfiles if self._output_file_date(f)>=date_start]
        if date_end is not None:
            date_end = pd.to_datetime(date_end, utc=True)
            outfiles = [f for f in outfiles if self._output_file_date(f)<=date_end]

        self.outputs = xr.open_mfdataset(outfiles, data_vars='minimal')
        return

    def find_outputs(self, variable, tind=-1, time=None, vlayer=-1, depth_avg=False):
        """
        Convenience function for locating the requested data product.

        **Inputs**
            variable (str) : The data variable to be displayed. String should match one
                of the keys in the 'display_settings' attribute. 
            tind (int) : Index of the time axis to be displayed (default = last). If 'time'
                is specified, 'tind' is ignored.
            time (str) : Specific time in UTC to be displayed; format should match expectations
                of pandas.to_datetime, preferably '%Y-%m-%d %H:%M:%S'. Nearest time value returned,
                there is no interpolation performed. If specified, 'tind' is ignored.
            vlayer (int) : Index (0-46) of the vertical layer to be displayed (default = surface).
                If 'depth_avg' is True, 'vlayer' is ignored.
            depth_avg (bool) : If true, displays the depth-averaged value of the specified
                variable instead of just one layer (default = False).
        **Outputs**
            Returns the appropriate slice/transformation of the self.outputs array
        """
        # If specified time is given, find the nearest slice in the data array. 
        if time is not None:
            tind = int(np.argmin(abs(pd.to_datetime(self.outputs['time']) - pd.to_datetime(time))))

        # Find the appropriate time slice, vlayer, or depth-average
        if variable == 'bathy':
            data = self.bathy
        elif variable == 'wse':
            data = self.outputs[variable][tind,:]
        elif variable == 'currents':
            if depth_avg is True:
                data = self._depth_average(np.hypot(self.outputs['u'][tind,:,:], self.outputs['v'][tind,:,:]))
            else:
                data = np.hypot(self.outputs['u'][tind,:,vlayer], self.outputs['v'][tind,:,vlayer])
        else:
            if depth_avg is True:
                data = self._depth_average(self.outputs[variable][tind,:,:])
            else:
                data = self.outputs[variable][tind,:,vlayer]
        return data
