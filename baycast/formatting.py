#!/usr/bin/env python
"""
Script houses the base FixedWidth class for txblend formatting
"""
import os
import numpy as np
import shutil
import pandas as pd
from . import config
from . import forcings
from .data_sources import DataSource

class FixedWidth():
    """
    Abstract base class housing all attributes/methods associated with reading/writing
    fixed-width input or output files associates with TxBLEND, as well as basic
    model/mesh geometry
    """
    def __init__(self,
                 input_template=None):
        """
        Initializes a FixedWidth object
        
        **Inputs**
            input_template (str) : Path to an input template file. Details on
                preparing this file are provided in the documentation.
        """
        self.input_template = input_template
    
    def refresh_input(self):
        """Generate blank new input file from input_template"""
        # Initialize and refresh input file
        self.input_file = self.input_template.replace('_template','')
        shutil.copy(self.input_template, self.input_file)
        return

    def substitute_text(self, path, search_text, replace_text):
        """
        Load file at path, replace search_text (str) with replace_text (str).
        Used by all the insert_*() functions to fill in the TxBLEND input. 
        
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

    def insert_dates(self):
        """
        Function inserts simulation date information into input file.
        Updates flags __STARTDATE__, __ENDDATE__, __SIMDAYS__, __SIMHRS__,
        __SIMMONTHS__, __DELT__, __NOUT__, __ITMAX__, __NFRST__
        """
        # Insert timestep information (10 characters each)
        self.substitute_text(self.input_file, "__DELT__",
                             '{:10.1f}'.format(self.model_timestep))
        self.substitute_text(self.input_file, "__NOUT__",
                             '{:10.0f}'.format(self.iter_between_saves))

        # Determine simulation start date
        try:
            time_begin = self.time_begin.strftime('%-m,%-d,%Y')
            time_end = self.time_end.strftime('%-m,%-d,%Y')
        except ValueError:
            # Command depends on OS, this one is for Windows
            time_begin = self.time_begin.strftime('%#m,%#d,%Y')
            time_end = self.time_end.strftime('%#m,%#d,%Y')
        # Insert into input file
        self.substitute_text(self.input_file, "__STARTDATE__", time_begin)
        self.substitute_text(self.input_file, "__ENDDATE__", time_end)
        
        # Determine number of simulation days
        target_dates = DataSource._initialize_datetime_df(
            self.time_begin, self.time_end, "1d").index.tolist()
        simulation_days = len(target_dates) # Total number of days 
        # Insert into input file
        self.substitute_text(self.input_file, "__SIMDAYS__", str(simulation_days))

        # Determine number of simulation hours
        simulation_hours = simulation_days*24
        # Insert into input file (10 characters, 1 decimal)
        self.substitute_text(self.input_file, "__SIMHRS__",
                             '{:10.1f}'.format(simulation_hours))
        
        # Determine number of simulation months
        dti = DataSource._initialize_datetime_df(self.time_begin, self.time_end, "d")
        # Messy line that finds each unique "end of month" for simulation dates:
        target_months = dti.index.to_period('M').to_timestamp('M').drop_duplicates().tolist()
        simulation_months = len(target_months) # Total number of months 
        # Insert into input file
        self.substitute_text(self.input_file, "__SIMMONTHS__", str(simulation_months))

        # Determine maximum iterations
        itmax = simulation_hours*3600/self.model_timestep
        if self.iter_start_save > itmax:
            self.iter_start_save = 1 # Reduce iter_start_save if incompatible w/ itmax
        # Insert iteration settings (10 characters each)
        self.substitute_text(self.input_file, "__ITMAX__",
                             '{:10.0f}'.format(itmax))
        self.substitute_text(self.input_file, "__NFRST__",
                             '{:10.0f}'.format(self.iter_start_save))
        return

    def insert_discharge(self, output=False):
        """
        Function inserts discharge data into TxBLEND input file, or optionally just
        returns formatted text. The text "__QDATA__" will be found in
        self.input_file and replaced with properly formatted discharge data.
        
        **Optional Inputs**
            output (bool) : If True, function will only return formatted discharge
                string, leaving input_file unmodified.
        """
        # Suppress timezone warning from pandas
        import warnings
        warnings.filterwarnings("ignore", category=UserWarning)

        # Define some string formats
        header_each_Q = "**** Daily Stream Flows ({inflow_type})**** \n* Surface Inflows:  {ID} \n*\n**"
        month_title_str = "{year} {mm}  {dd}"
        Qmonth_str = "{month_title}\n{ID}{mon}1 {Qval_L1}\n{ID}{mon}2 {Qval_L2}\n{ID}{mon}3 {Qval_L3}"
        # Dict maps between 'vary' types we use and those used in input file
        inflow_types = {'Daily':'Varying','Monthly':'Monthly Val', 'Constant':'Constant'}

        # Determine number of simulation months
        dti = DataSource._initialize_datetime_df(self.time_begin, self.time_end, "d")
        # Messy line that finds each unique "end of month" for simulation dates:
        target_months = dti.index.to_period('M').to_timestamp('M').drop_duplicates().tolist()
        simulation_months = len(target_months) # Total number of months 

        discharge_body = [] # Initialize

        # Loop through inflows:
        for flow in self.inflows:
            # Create header for this inflow
            header = header_each_Q.format(inflow_type=inflow_types[flow.vary], ID=flow.ID)
            # Format inflow ID for Qmonth_str
            ID = '{:5.0f}'.format(int(flow.ID))
            # Add header for this inflow to the inflow_body
            inflow_body = [header]

            # loop through months
            for month in target_months:
                # List of days in this month:
                days_in_month = np.arange(1, month.day+1)
                # Need two different string formats for month
                mm = '{:2.0f}'.format(month.month) # for title, 2 characters
                mon = '{:7.0f}'.format(month.month) # for body, 7 characters
                # Format month title
                month_title = month_title_str.format(year=month.year, mm=mm, dd=month.day)

                # Get discharge value for each day
                Qvals = [flow.Q(month.year,month.month,d) for d in days_in_month]
                # Convert data into strings in appropriate format
                # Each number becomes right-aligned string with 5 characters w/ 2 decimals, then
                # join turns list of strings into one string with one space between each
                Qvals = [f'{num:5.0f}' for num in Qvals]
                Qval_L1 = ' '.join(Qvals[:10]) # For line 1
                Qval_L2 = ' '.join(Qvals[10:20]) # For line 2
                Qval_L3 = ' '.join(Qvals[20:]) # For line 3

                # Combine it all into one full month of data
                Q_month = Qmonth_str.format(month_title=month_title,
                                            ID=ID, mon=mon, Qval_L1=Qval_L1,
                                            Qval_L2=Qval_L2, Qval_L3=Qval_L3)

                inflow_body.append(Q_month) # Append this month of data

            # Combine everything for this inflow
            full_inflow = '\n'.join(inflow_body) # one string with line break between each
            discharge_body.append(full_inflow) # append to discharge_body

        discharge_data = '\n'.join(discharge_body)

        if output is False:
            # Insert into input file
            self.substitute_text(self.input_file, "__QDATA__", discharge_data)
            return
        else:
            return discharge_data

    def insert_tide(self, output=False):
        """
        Function inserts tide data into TxBLEND input file, or optionally just
        returns formatted text. The text "__TIDEDATA__" will be found in
        self.input_file and replaced with properly formatted tide data.
        
        **Optional Inputs**
            output (bool) : If True, function will only return formatted tide
                string, leaving input_file unmodified.
        """
        # String format for each day of tide data in input file
        tidebody_str = " {mm} {dd} {wse_string}  {year}"
        
        # Determine dates for which to add winds
        target_dates = DataSource._initialize_datetime_df(
            self.time_begin, self.time_end, "1d").index.tolist()
        simulation_days = len(target_dates) # Total number of days 
        # Array of hour values each day, need 2-hourly:
        hour_delta = np.arange(0, 24, 2) # = [0,2,4,6,8,10,12,14,16,18,20,22]
        
        tidebody = [] # Initialize
        for day in target_dates:
            # We want to sample every two hours
            times = day + pd.to_timedelta(hour_delta, 'H')
            # Grab the tidal elevation at each target time
            wse = [self.tides.wse(t.year,t.month,t.day,t.hour) for t in times]
            # Convert data into strings in appropriate format
            # Each number becomes right-aligned string with 5 characters w/ 2 decimals, then
            # join turns list of strings into one string with one space between each
            wse_string = ' '.join([f'{num:5.2f}' for num in wse])
            # Format date without any leading zeros
            mm = '{:2.0f}'.format(day.month)
            dd = '{:2.0f}'.format(day.day)

            # Combine into chunk of text for this day
            tideline = tidebody_str.format(mm=mm, dd=dd,
                                           wse_string=wse_string,
                                           year=day.year)
            tidebody.append(tideline) # Append this day of data

        # Combine all lines into full tide body
        tidedata = '\n'.join(tidebody) # one string with line break between each

        if output is False:
            # Insert into input file
            self.substitute_text(self.input_file, "__TIDEDATA__", tidedata)
            return
        else:
            return tidedata

    def insert_wind(self, output=False):
        """
        Function inserts wind data into TxBLEND input file, or optionally just
        returns formatted text. The text "__WINDDATA__" will be found in
        self.input_file and replaced with properly formatted wind data.
        
        **Optional Inputs**
            output (bool) : If True, function will only return formatted wind
                string, leaving input_file unmodified.
        """
        # String format for each day of wind data in input file
        windbody_str = "{mmddyy} wvel:  {wvel_string}\n       wdir:  {wdir_string}"
        
        # Determine dates for which to add winds
        target_dates = DataSource._initialize_datetime_df(
            self.time_begin, self.time_end, "1d").index.tolist()
        simulation_days = len(target_dates) # Total number of days 
        # Array of hour values each day, need 3-hourly:
        hour_delta = np.arange(0, 24, 3) # = [0,3,6,9,12,15,18,21]
        
        windbody = [] # Initialize
        for day in target_dates:
            # We want to sample every three hours
            times = day + pd.to_timedelta(hour_delta, 'H')
            # Grab the wind velocity and direction at each target time
            wvel = [self.winds.spd(t.year,t.month,t.day,t.hour) for t in times]
            wdir = [self.winds.dir(t.year,t.month,t.day,t.hour) for t in times]
            # Convert data into strings in appropriate format
            # Each number becomes right-aligned string with 5 characters w/ 1 decimal, then
            # join turns list of strings into one string with one space between each
            wvel_string = ' '.join([f'{num:5.1f}' for num in wvel])
            wdir_string = ' '.join([f'{num:5.1f}' for num in wdir])

            # Combine into chunk of text for this day
            windline = windbody_str.format(mmddyy=day.strftime('%m%d%y'),
                                           wvel_string=wvel_string,
                                           wdir_string=wdir_string)
            windbody.append(windline) # Append this day of data

        # Combine all lines into full wind body
        winddata = '\n'.join(windbody) # one string with line break between each

        if output is False:
            # Insert into input file
            self.substitute_text(self.input_file, "__WINDDATA__", winddata)
            return
        else:
            return winddata

    def load_nodes(self, input_path=None):
        """
        Function reads the node locations from a TxBLEND input file
        
        **Optional Inputs**
            input_path (str) : Path to a TxBLEND input file from which to load
                node information. Defaults to using self.input_template
        **Outputs**
            Creates two new attributes 'x' and 'y' containing node locations
            in whatever coordinate system the model uses, usually UTM
        """
        # Open input template
        if input_path is None:
            input_path = getattr(self,'input_template',None)
        input_file = open(input_path)
        # Initialize
        x = []
        y = []
        location_flag = False
        # Loop through lines in input
        for line in input_file:
            # Node list starts with these words
            if 'NODAL LOCATION' in line:
                location_flag = True
                # Skip title line
                continue
            if location_flag is True:
                if '*' in line:
                # If we've hit this, the list is over
                    break
                # Record the locations
                line_data = line.split()
                x.extend([float(line_data[1])])
                y.extend([float(line_data[2])])
        # Convert to arrays
        self.x = np.array(x)
        self.y = np.array(y)
        return

    def load_mesh(self, input_path=None):
        """
        Function reads the mesh triangulation from a TxBLEND input file.
        NOTE: Node indices get converted from 1-indexed (for TxBLEND) to
        0-indexed (for Python). 
        
        **Optional Inputs**
            input_path (str) : Path to a TxBLEND input file from which to load
                mesh information. Defaults to using self.input_template
            Implicitly depends on node information from self.load_nodes()
        **Outputs**
            Creates two new attributes: 'triangles' contains the mesh information,
            and 'triang' contains a matplotlib Triangulation object for plotting
        """
        # Open input template
        if input_path is None:
            input_path = getattr(self,'input_template',None)
        input_file = open(input_path)
        # Initialize
        triangles = []
        mesh_flag = False
        # Loop through lines in input
        for line in input_file:
            # Mesh list starts with these words
            if 'INCIDENCE LISTS' in line:
                mesh_flag = True
                # Skip title line
                continue
            if mesh_flag is True:
                if '*' in line:
                # If we've hit this, the list is over
                    break
                # Record the mesh info
                line_data = line.split()[1:]
                line_data = [int(n) for n in line_data]
                triangles.append(line_data[0:3])
        # Convert to array, subtract 1 to convert to Python index notation
        self.triangles = np.array(triangles)-1
        # Need node information to generate triang, make sure it exists
        if getattr(self,'x',None) is None:
            self.load_nodes(input_path)
        # If node info available, initialize triangulation object as well
        import matplotlib.tri as tri
        self.triang = tri.Triangulation(self.x, self.y, self.triangles)
        return

    def load_bathy(self, input_path=None):
        """
        Function reads the bathymetry values from a TxBLEND input file.
        Converts from native TxBLEND convention ('feet below MSL') to normal
        positive convention ('feet above MSL').
        
        **Optional Inputs**
            input_path (str) : Path to a TxBLEND input file from which to load
                bathy information. Defaults to using self.input_template
        **Outputs**
            Creates new 'bathy' attribute containing bed elevations at each node
        """
        # Open input template
        if input_path is None:
            input_path = getattr(self,'input_template',None)
        input_file = open(input_path)
        # Initialize
        z = []
        bathy_flag = False
        # Loop through lines in input
        for line in input_file:
            # Bathy list starts with these words
            if 'BATHYMETRIES' in line:
                bathy_flag = True
                # Skip title line
                continue
            if bathy_flag is True:
                if '*' in line:
                # If we've hit this, the list is over
                    break
                # Record the bathy
                line_data = line.split()
                z.extend([float(line_data[-1])])
        # Convert to array, set negative
        self.bathy = -1*np.array(z)
        return

    def load_outputs(self, output_path=None):
        """
        Function to read and parse a TxBLEND "output1" file.
        Saves all the data inside self.output dictionary.
        
        **Optional Inputs**
            output_path (str) : Path to a TxBLEND output file from which to load
                hydrodynamic information. If not provided, looks for 'output1'
                file in same folder as self.input
        **Outputs**
            Creates new attribute 'output', which is a dictionary containing the
            time-series for each hydrodynamic variable. Includes:
                - 'time' (elapsed time at each timestep, in hours)
                - 'wse' (water surface elevation)
                - 'uvel' (water velocity in the x-direction)
                - 'vvel' (water velocity in the y-direction)
                - 'vel' (total water velocity magnitude)
                - 'depth' (water depth, i.e. 'wse' minus 'bathy')
        """
        # Initialize lists
        time = []
        wse = []
        uvel = []
        vvel = []

        # Open file
        if output_path is None:
            output_path = self.input_template.replace(
                os.path.basename(self.input_template),'output1'
            )
        output = open(output_path)

        # Initialize flags
        results_flag = False # Shows if we have reached results section
        wse_flag = False # Shows if we're in section with WSE data
        uvel_flag = False # Shows if we're in section with UVEL data
        vvel_flag = False # Shows if we're in section with VVEL data
        line_offset = 0 # Counter for skipping specific number of lines

        # Loop through lines of output file
        for line in output:
            # First three IFs make sure we only grab data from a specific section of the file
            # Check to see if we've reached results section yet
            if 'COMPUTED RESULTS' in line:
                results_flag = True
                line_offset = 3
            # Skip this line if we haven't reached results
            if results_flag is False:
                continue
            # Signals the end of results
            if 'EXECUTION TERMINATED' in line:
                break
            
            # These five IFs are used to determine WHICH data we're recording
            # Check for specific data headers
            if 'ELAPSED TIME' in line:
                time.append(float(line.split()[2]))
                line_offset = 9
            if 'SURFACE ELEVATION' in line:
                # Signals beginning of WSE section
                wse_flag = True
                wse_timestep = []
                line_offset = 5
            if 'EASTWARD VELOCITY' in line:
                # Signals end of WSE section, beginning of UVEL section
                wse_flag = False
                wse.append(wse_timestep)
                uvel_flag = True
                uvel_timestep = []
                line_offset = 5
            if 'NORTHWARD VELOCITY' in line:
                # Signals end of UVEL section, beginning of VVEL section
                uvel_flag = False
                uvel.append(uvel_timestep)
                vvel_flag = True
                vvel_timestep = []
                line_offset = 5
            if 'CONCENTRATION' in line:
                # Signals end of VVEL section
                vvel_flag = False
                vvel.append(vvel_timestep)
            
            # Skip the first 5 lines after we find any title term
            if line_offset > 0:
                line_offset -= 1
                continue

            # Skip this line if it's empty, no data to save here
            if not line.strip():
                continue

            # Actually save data
            if wse_flag is True:
                line_data = line.split()[1::2]
                line_data = [float(n) for n in line_data]
                wse_timestep.extend(line_data)
            elif uvel_flag is True:
                line_data = line.split()[1::2]
                line_data = [float(n) for n in line_data]
                uvel_timestep.extend(line_data)
            elif vvel_flag is True:
                line_data = line.split()[1::2]
                line_data = [float(n) for n in line_data]
                vvel_timestep.extend(line_data)

        # Convert to arrays, save into self
        self.output = {}
        self.output['time'] = np.array(time)
        self.output['wse'] = np.array(wse)
        self.output['uvel'] = np.array(uvel)
        self.output['vvel'] = np.array(vvel)
        self.output['vel'] = np.sqrt(np.array(uvel)**2 + np.array(vvel)**2)
        if getattr(self,'bathy',None) is not None:
            self.output['depth'] = self.output['wse'] - self.bathy
        else:
            try:
                self.load_bathy()
                self.output['depth'] = self.output['wse'] - self.bathy
            except:
                pass
        return

    def load_outflw1(self, output_path=None):
        """
        Function to read and parse a TxBLEND "outflw1" file.
        Saves all the data inside self.outflw dictionary.
        
        **Optional Inputs**
            output_path (str) : Path to a TxBLEND outflw file from which to load
                hydrodynamic information. If not provided, looks for 'outflw1'
                file in same folder as self.input
        **Outputs**
            Creates new attribute 'outflw', which is a dictionary containing the
            time-series for each hydrodynamic variable. Includes:
                - 'node' (node ID for each variable, 0-indexed)
                - 'time' (datetime in UTC of each timestep)
                - 'wse' (water surface elevation)
                - 'uvel' (water velocity in the x-direction)
                - 'vvel' (water velocity in the y-direction)
                - 'vel' (total water velocity magnitude)
                - 'depth' (water depth, i.e. 'wse' minus 'bathy')
                - 'angle' (velocity angle, w/ N="from" 0deg, E="from" 90deg)
                - 'sal' (salinity concentration)
        """
        from tqdm import tqdm
        
        # Open file
        if output_path is None:
            output_path = self.input_template.replace(
                os.path.basename(self.input_template),'outflw1'
            )
        outflw_file = open(output_path)
        
        # Initialize some lists
        time = []
        node = []
        wse = []
        depth = []
        vel = []
        angle = []
        sal = []
        
        # Year will get iterated, so substract one to intiialize it
        year = (self.time_begin + pd.Timedelta("6 hours")).year - 1
        nodes_recorded = False # initialize flag

        # Loop through lines in input
        for n, line in enumerate(tqdm(outflw_file)):
            if n <= 3:
                continue
            # Skip this line if it's empty, no data to save here
            if not line.strip():
                # Empty line also indicates the next line's time will be new
                newtime = True
                continue
            
            # Split up the line
            line_data = line.split()
            
            # If this is a new time, do some data management
            if newtime:
                # Unless this is the first time, we should now save last timestep into full lists
                try:
                    # Will only succeed if these variables exist
                    wse.append(wse_timestep)
                    depth.append(depth_timestep)
                    vel.append(vel_timestep)
                    angle.append(angle_timestep)
                    sal.append(sal_timestep)
                    # If we've reached this, we can stop trying to record nodes
                    nodes_recorded = True
                except NameError:
                    # Occurs on first timestep, ignore error
                    pass
                
                # Initialize lists for variables at this timestep
                wse_timestep = []
                depth_timestep = []
                vel_timestep = []
                angle_timestep = []
                sal_timestep = []
                
                # Parse date info
                month = float(line_data[0])
                day = float(line_data[1])
                hour = float(line_data[2])

                # Increment the year every January 1st at midnight
                if month==1 and day==1 and hour==0:
                    year += 1

                # Convert to datetime and UTC
                t = pd.to_datetime({'year': [year],
                                    'month': [month],
                                    'day': [day],
                                    'hour': [hour]},
                                   utc=True) - pd.Timedelta("6 hours")

                time.extend([str(t.values[0])])
                newtime = False
            
            # Record data for this timestep
            wse_timestep.extend([float(line_data[5])])
            depth_timestep.extend([float(line_data[6])])
            vel_timestep.extend([float(line_data[7])])
            # Check length of list, bc 'angle' might have gotten split in two
            if len(line_data) == 10:
                angle_timestep.extend([float(line_data[8][2:])]) # Filter out cardinal direction 
                sal_timestep.extend([float(line_data[9])])
            else:
                angle_timestep.extend([float(line_data[9])])
                sal_timestep.extend([float(line_data[10])])
            
            if not nodes_recorded:
                # If this is first timestep, record node IDs
                # Subtract 1 for Python indexing
                node.extend([float(line_data[3])-1])
        
        # Repeat this part to get the last timestep
        wse.append(wse_timestep)
        depth.append(depth_timestep)
        vel.append(vel_timestep)
        angle.append(angle_timestep)
        sal.append(sal_timestep)
        
        # Save variables for good
        self.outflw1 = {}
        self.outflw1['node'] = np.array(node)
        self.outflw1['datetime'] = pd.to_datetime(np.array(time))
        self.outflw1['time'] = np.array(
            (self.outflw1['datetime'] - self.outflw1['datetime'][0]) / pd.Timedelta('1 hour'), dtype=int
        )
        self.outflw1['wse'] = np.array(wse)
        self.outflw1['depth'] = np.array(depth)
        self.outflw1['vel'] = np.array(vel)
        self.outflw1['angle'] = np.array(angle)
        self.outflw1['uvel'] = -1*np.sin(np.radians(self.outflw1['angle']))*self.outflw1['vel']
        self.outflw1['vvel'] = -1*np.cos(np.radians(self.outflw1['angle']))*self.outflw1['vel']
        self.outflw1['salinity'] = np.array(sal)
        return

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

    def nearest_check_node(self, coordinates):
        """
        Function returns the "check node" ID nearest to the query coordinates.
        Requires that "load_outflw1" has already been run, which is how we
        locate the check nodes.
        NOTE that node ID is returned in PYTHON INDEX, i.e. starting from 0!

        **Inputs**
            coordinates (list or tuple) : Coordinates at which to find nearest
                check nodes; accepts single (x,y) or many [(x1,y1),(x2,y2)]
        **Outputs**
            idx (list or int) : Node indices (in Python convention!) nearest
                to input coordinates; returns list if multiple coordinates are
                provided, returns int if only one is provided.
            Also saves the STRtree to 'ndtree_check' attribute to speed up new queries
        """
        import shapely
        from shapely.geometry import Point
        
        # Make sure node locations exist
        if getattr(self,'outflw1',None) is None:
            raise ValueError("outflw1 attribute unavailable, try running load_outflw1() first")

        xc = [self.x[int(n)] for n in self.outflw1['node']]
        yc = [self.y[int(n)] for n in self.outflw1['node']]

        # Generate STRtree for querying points (if it doesn't already exist)
        if getattr(self,'ndtree_check',None) is None:
            self.ndtree_check = shapely.STRtree([Point(x, yc[n]) for n, x in enumerate(xc)])

        # Convert coordinates to shapely 'Point' objects
        try:
            # This will work if more than one coordinate is provided
            pcoord = [Point(c[0], c[1]) for c in coordinates]
            # Find node indices
            ind = self.ndtree_check.nearest(pcoord).tolist()
            idx = [int(self.outflw1['node'][i]) for i in ind]
        except IndexError:
            # Otherwise, this is just a single coordinate
            pcoord = Point(coordinates[0], coordinates[1])
            # Find node indices
            ind = self.ndtree_check.nearest(pcoord)
            idx = int(self.outflw1['node'][ind])

        return idx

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

    def outflw1_to_netcdf(self, metric=True):
        """
        Function reformats flow variables from self.outflw1 into a CF-compliant
        NetCDF file on disk. Function implictly requires that user has already run
        load_nodes, _mesh, _boundaries, _bathy, and obviously _outlfw1
        
        For more information on metadata conventions used, see:
        http://cfconventions.org/cf-conventions/cf-conventions.html
        https://cfconventions.org/Data/cf-standard-names/current/build/cf-standard-name-table.html
        https://wiki.esipfed.org/Attribute_Convention_for_Data_Discovery_1-3
        
        **Inputs**
            metric (bool) : If true, data variables are converted to metric units
        **Outputs**
            Saves a NetCDF file named 'stations.nc' in bay directory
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
            outfile = os.path.join(self._localdir,'stations.nc')
        except:
            outfile = 'stations.nc'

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
                'lon' : (['node'], longitude+360),
                'x' : (['node'], self.x),
                'y' : (['node'], self.y),
                'station_node' : [int(n+1) for n in self.outflw1['node']],
                'time' : [int(t) for t in self.outflw1['time']]
            },
            data_vars = {
                'u' : (['time','station_node'], self.outflw1['uvel']*units_factor),
                'v' : (['time','station_node'], self.outflw1['vvel']*units_factor),
                'depth' : (['time','station_node'], self.outflw1['depth']*units_factor),
                'wse' : (['time','station_node'], self.outflw1['wse']*units_factor),
                'salinity' : (['time','station_node'], self.outflw1['salinity']),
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
        xrds['station_node'].attrs = {
            'standard_name': 'station_node',
            'long_name': 'node index of each station',
            'units': 'index_start_1'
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
            'location' : 'station_node'
        }
        xrds['v'].attrs = {
            'standard_name': 'northward_sea_water_velocity',
            'long_name': 'depth-averaged northward water velocity',
            'units': '%s/s' % length_unit,
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data',
            'mesh' : str(self.bay),
            'location' : 'station_node'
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
            'location' : 'station_node'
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
            'location' : 'station_node'
        }
        xrds['salinity'].attrs = {
            'standard_name': 'sea_water_salinity',
            'long_name': 'depth-averaged salinity in parts-per-thousand',
            'units': '0.001',
            'coverage_content_type': 'modelResult',
            'coordinates': 'time lat lon',
            'type' : 'data',
            'mesh' : str(self.bay),
            'location' : 'station_node'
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
            'creator_name': 'Melissa Lupher, Kyle Wright',
            'creator_email': 'Melissa.Lupher at twdb.texas.gov, Kyle.Wright at twdb.texas.gov',
            'file_type': 'FEM',
            'Conventions': 'CF-1.10, ACDD-1.3',
            'grid_type': 'Triangular',
            'horizontal_datum': 'WGS84',
            'vertical_datum': config.datum,
            'mesh': str(self.bay)+'_Yearly',
            'summary': 'Hydrodynamic results from TXBLEND annual model',
            'history': "On %s, data was reformatted from " % self.time_now.strftime('%Y-%m-%d') +
                       "'outflw1' text file into NetCDF file using XArray in Python using "+
                       "the 'coastal-spill' code package.",
            'comment': "Simulation was run on %s to simulate the time range from %s to %s." \
                       % (self.time_now.strftime('%Y-%m-%d'), self.time_begin, self.time_end),
            'references': 'www.twdb.texas.gov/surfacewater/bays/models/index.asp',
            'keywords': 'TXBLEND, hydrodynamic model, coastal, estuary, Texas, currents',
            'license': 'Freely Distributed',
            'simulation_time_begin': self.time_begin.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'simulation_time_end': self.time_end.strftime('%Y-%m-%dT%H:%M:%SZ')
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