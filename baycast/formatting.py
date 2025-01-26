#!/usr/bin/env python
"""
Script houses the base FixedWidth class for txblend formatting
"""
import os
import numpy as np
import xarray as xr
import shutil
import pandas as pd
from . import config
from . import forcings
from .data_sources import DataSource

class SCHISM():
    """
    Abstract base class housing all attributes/methods associated with reading/writing
    input or output files associates with SCHISM, as well as basic
    model/mesh geometry
    """
    def __init__(self,
                 mesh_version=None):
        """
        Initializes a SCHISM object
        
        **Inputs**
            None yet
        """
        return
    
    # Input File Manipulation
    def copy_inputs(self):
        """Generate blank new input file from input_template"""
        # Copy files from model version into a new model folder
        #shutil.copy(self.input_template, self.input_file)
        return

    def substitute_text(self, path, search_text, replace_text):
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

    # Geometry
    def compute_boundaries(self):
        """
        Function returns a nested list of nodes belonging to a boundary polygon.
        Currently pretty convoluted, but it works, and it's more complete/reliable
        than just reading the SPECIFIED NORMAL or SET DEPTH NODE from the input.

        **Inputs**  
            Imlicitly depends on mesh information from self.load_mesh(). Tries to run
            that function if mesh information is unavailable.
        **Outputs**
            Creates new attribute 'boundaries' containing a nested list of boundary
            node IDs (in Python convention, starting from 0) broken up by segments.
            e.g. [[node IDs for polygon 1],[node IDs for polygon 2]]
        """
        # Need mesh information, load if it isn't available:
        if getattr(self,'triang',None) is None:
            self.load_mesh()
        # This section locates triangle edges that are along the mesh boundary
        boundaries = []
        # Loop through triangles
        for i in range(len(self.triang.triangles)):
            for j in range(3):
                if self.triang.neighbors[i,j] < 0:
                    # Triangle edge (i,j) has no neighbor so is a boundary edge
                    boundaries.append((self.triang.triangles[i,j],
                                       self.triang.triangles[i,(j+1)%3]))
        # This section sorts those boundary nodes in order
        ordered_boundaries = [boundaries[0]] # Initialize with first boundary
        while len(ordered_boundaries) < len(boundaries):
            # Trying to find boundary that connects to most recent one in ordered list
            b1 = ordered_boundaries[-1]
            searching_flag = True
            # Look for connecting boundary in original list
            for b2 in boundaries:
                # If we find it and it's not the original boundary, save it
                if b2[0] == b1[1] and b2 not in ordered_boundaries:
                    searching_flag = False
                    ordered_boundaries.append(b2)
                    break
            # If searching flag still true after list is over, we've finished with that boundary polygon
            if searching_flag is True:
                for b2 in boundaries:
                    # Find the first new boundary not yet included and begin process again
                    if b2 not in ordered_boundaries:
                        ordered_boundaries.append(b2)
                        break
        # This section breaks up that ordered list into separate boundary polygons
        boundaries = [] # Re-initialize this
        this_segment = [] # Initialize
        for bo in ordered_boundaries:
            if len(this_segment) == 0:
                this_segment.append(bo)
            else:
                # Check and see if this is part of the same segment
                if bo[0] == this_segment[-1][1]:
                    # If so, save to this segment
                    this_segment.append(bo)
                else:
                    # If not, start a new segment
                    verts = [t[0] for t in this_segment]
                    # Also add last index and re-add first index to close loop
                    verts.extend([this_segment[-1][1], verts[0]])
                    boundaries.append(verts)
                    this_segment = []
        # Repeat this section outside the loop to save the last segment
        verts = [t[0] for t in this_segment]
        verts.extend([this_segment[-1][1], verts[0]])
        boundaries.append(verts)
        # Lastly, move largest 'main' boundary to index 0 for accessibility
        seg_size = np.array([len(b) for b in boundaries])
        largest_boundary = np.where(seg_size==max(seg_size))[0][0]
        boundaries.insert(0, boundaries.pop(largest_boundary))
        
        # End result is a nested list of boundary polygons
        self.boundaries = boundaries
        return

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
            self.load_nodes()
        
        # Generate STRtree for querying points (if it doesn't already exist)
        if getattr(self,'ndtree',None) is None:
            self.ndtree = shapely.STRtree([Point(x, self.y[n]) for n, x in enumerate(self.x)])

        # Convert coordinates to shapely 'Point' objects
        try:
            # This will work if more than one coordinate is provided
            pcoord = [Point(c[0], c[1]) for c in coordinates]
            # Find node indices
            idx = self.ndtree.nearest(pcoord).tolist()
        except IndexError:
            # Otherwise, this is just a single coordinate
            pcoord = Point(coordinates[0], coordinates[1])
            # Find node indices
            idx = self.ndtree.nearest(pcoord)

        return idx

    # Output File Manipulation
    def output_to_netcdf(self, metric=True):
        """
        Function reformats flow variables from self.output into a CF-compliant
        NetCDF file on disk. Function implictly requires that user has already run
        load_nodes, _mesh, _boundaries, _bathy, and obviously _outputs
        
        For more information on metadata conventions used, see:
        http://cfconventions.org/cf-conventions/cf-conventions.html
        https://cfconventions.org/Data/cf-standard-names/current/build/cf-standard-name-table.html
        https://wiki.esipfed.org/Attribute_Convention_for_Data_Discovery_1-3
        
        **Inputs**
            metric (bool) : If true, data variables are converted to metric units
        **Outputs**
            Saves a NetCDF file named 'currents.nc' in bay directory
        """
        import xarray as xr
        import utm
        
        # Create boundaries variable as part of the expected GNOME output
        bnd = []
        for n, segment in enumerate(self.boundaries):
            for i in range(len(segment)-1):
                bnd.append([segment[i]+1, segment[i+1]+1, n, 0])
        # Each row of this array will look like [node_1, node_2, boundary_ID, 0]
        bnd = np.array(bnd)
        # TO-DO: Last digit delineates land (0) or water (1) boundary, currently (incorrectly) assumes all land boundaries

        # Get lat,lon coordinates from UTM x,y
        latitude, longitude = utm.to_latlon(self.x, self.y, self.UTM_zone, northern=True)
        
        # Output filename
        try:
            outfile = os.path.join(self._localdir,'currents.nc')
        except:
            outfile = 'currents.nc'
        
        # Convert data to metric if bool is true
        if metric:
            units_factor = 0.3048 # convert ft to m, or f/s to m/s
            length_unit = 'm'
        else:
            units_factor = 1
            length_unit = 'ft'
        
        # Create xarray dataset, populate it with data variables
        xrds = xr.Dataset(
            coords={
                'lat' : (['node'], latitude),
                'lon' : (['node'], longitude),
                'x' : (['node'], self.x),
                'y' : (['node'], self.y),
                'time' : [int(t) for t in self.output['time']]
            },
            data_vars = {
                'u' : (['time','node'], self.output['uvel']*units_factor),
                'v' : (['time','node'], self.output['vvel']*units_factor),
                'depth' : (['time','node'], self.output['depth']*units_factor),
                'wse' : (['time','node'], self.output['wse']*units_factor),
                'bathy': (['node'], self.bathy*units_factor),
                'bnd' : (['nbnd','four'], bnd),
                'nv': (['three', 'ele'], self.triangles.T+1)
            }
        )
        
        # To make the file CF-compliant, add a bunch of metadata for each variable
        xrds['time'].attrs = {
            'standard_name': 'time',
            'long_name': 'time',
            'units': 'hours since {t}'.format(t=self.time_begin.strftime('%Y-%m-%dT%H:%M:%SZ')),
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
        xrds['x'].attrs = {
            'standard_name': 'projection_x_coordinate',
            'long_name': 'Easting',
            'units': 'm',
            'coverage_content_type': 'coordinate',
            'UTM_zone' : self.UTM_zone,
            'axis': 'X'
        }
        xrds['y'].attrs = {
            'standard_name': 'projection_y_coordinate',
            'long_name': 'Northing',
            'units': 'm',
            'coverage_content_type': 'coordinate',
            'UTM_zone' : self.UTM_zone,
            'axis': 'Y'
        }
        xrds['u'].attrs = {
            'standard_name': 'eastward_sea_water_velocity',
            'long_name': 'depth-averaged eastward water velocity',
            'units': '%s/s' % length_unit,
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data',
            'mesh' : str(self.bay),
            'location' : 'node'
        }
        xrds['v'].attrs = {
            'standard_name': 'northward_sea_water_velocity',
            'long_name': 'depth-averaged northward water velocity',
            'units': '%s/s' % length_unit,
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data',
            'mesh' : str(self.bay),
            'location' : 'node'
        }
        xrds['depth'].attrs = {
            'standard_name': 'depth',
            'long_name': 'depth',
            'units': length_unit,
            'positive': 'down',
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data',
            'mesh' : str(self.bay),
            'location' : 'node'
        }
        xrds['wse'].attrs = {
            'standard_name': 'sea_surface_height_above_mean_sea_level',
            'long_name': 'water surface elevation',
            'units': length_unit,
            'positive': 'up',
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data',
            'mesh' : str(self.bay),
            'location' : 'node'
        }
        xrds['bathy'].attrs = {
            'standard_name': 'sea_floor_depth_below_mean_sea_level',
            'long_name': 'bed elevation',
            'units': length_unit,
            'positive': 'up',
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data',
            'mesh' : str(self.bay),
            'location' : 'node'
        }
        xrds['bnd'].attrs = {
            'long_name': 'boundary segment node list',
            'units': 'index_start_1'
        }
        xrds['nv'].attrs = {
            'long_name': 'nodes surrounding element',
            'units': 'index_start_1',
        }

        # Add global attributes
        xrds.attrs = {
            'title': 'TXBLEND simulation of %s' % self.system,
            'intitution': 'Texas Water Development Board',
            'source': 'TXBLEND version %s' % self.txb_version,
            'creator_name': 'Kyle Wright',
            'creator_email': 'Kyle.Wright at twdb.texas.gov',
            'file_type': 'FEM',
            'Conventions': 'CF-1.10, ACDD-1.3',
            'grid_type': 'Triangular',
            'horizontal_datum': 'WGS84',
            'vertical_datum': config.datum,
            'mesh': str(self.bay),
            'summary': 'Hydrodynamic results from TXBLEND used for ' +
                       'simulating oil spill trajectories in GNOME',
            'history': "On %s, data was reformatted from " % self.time_now.strftime('%Y-%m-%d') +
                       "'output1' text file into NetCDF file using XArray in Python using "+
                       "the 'coastal-spill' code package.",
            'comment': "Simulation was run on %s to simulate the time range from %s to %s." \
                       % (self.time_now.strftime('%Y-%m-%d'), self.time_begin, self.time_end),
            'references': 'www.twdb.texas.gov/surfacewater/bays/oil_spill/index.asp, '+
                          'www.twdb.texas.gov/surfacewater/bays/models/index.asp',
            'keywords': 'TXBLEND, hydrodynamic model, coastal, estuary, Texas, currents',
            'license': 'Freely Distributed',
            'simulation_time_begin': self.time_begin.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'simulation_time_end': self.time_end.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'tide_settings': str(self.tide_settings),
            'wind_settings': str(self.wind_settings),
            'inflow_settings': str(self.inflow_settings)
        }
        
        # Save to disk in relevant folder
        xrds.to_netcdf(outfile, unlimited_dims='time')
        return

    def backup_files(self):
        """
        Function for creating zip output files in the GNOME directory. Will created
        (at most) two files: one containing the 'currents.nc' and 'input' files for
        this bay, and the other containing today's forcing information, if that file
        doesn't already exist.
        """
        import shutil
        import zipfile

        # Filename for zip file for this bay
        if self.simulation_mode == 'forecast':
            archive_name = '.'.join([self.bay, self.time_now.strftime('%Y%m.%d'), 'zip'])
        else:
            archive_name = '.'.join([self.bay,
                self.time_begin.strftime('%Y%m.%d')+'-'+self.time_end.strftime('%Y%m.%d'), 'zip'])
        archive_path = os.path.join(config._gnomedir, archive_name)

        # Create zip archive and add files to it
        with zipfile.ZipFile(archive_path, 'w',
                             compression=zipfile.ZIP_DEFLATED,
                             compresslevel=9) as zf:
            # Zip currents file
            zf.write(os.path.join(self._localdir,'currents.nc'), arcname='currents.nc')
            # Zip input file in case we ever want to re-run it
            zf.write(os.path.join(self._localdir,'input'), arcname='input')
            if self.verbose:
                print('Backup currents file created in GNOME directory')

        # Also zip up the forcings folder if that doesn't exist yet
        if self.simulation_mode == 'forecast':
            archive_name = '.'.join(['Forcings', self.time_now.strftime('%Y%m.%d')])
        else:
            archive_name = '.'.join(['Forcings',
                self.time_begin.strftime('%Y%m.%d')+'-'+self.time_end.strftime('%Y%m.%d')])
        archive_path = os.path.join(config._gnomedir, archive_name)

        if not os.path.exists(archive_path+'.zip'):
            # Use shutil to zip entire folder
            fname = shutil.make_archive(archive_path, 'zip', self._datadir)
            if self.verbose:
                    print('Backup forcings file created in GNOME directory')
        return