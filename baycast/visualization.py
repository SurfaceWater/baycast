#!/usr/bin/env python
"""
Script houses the abstract base class for all visualization
"""
import os
import glob
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import cmocean
# import colorcet as cc
from . import forcings
from .data_sources import DataSource
from . import config


class Visualization():
    """
    Abstract base class for all plotting and visualization functions
    """
    def __init__(self):
        """
        Abstract base class for all plotting and visualization functions
        """
        self.display_settings = config.display_settings
        self.bound_texas = [-97.85, -93.5, 25.8, 30.2]
        self.bound_sab = [-94.2, -93.6, 29.5, 30.2]
        self.bound_galv = [-95.3, -94.3, 28.95, 29.95]
        self.bound_mat = [-96.75, -95.6, 28.2, 28.9]
        self.bound_san = [-97, -96.25, 28.05, 28.7]
        self.bound_ara = [-97.3, -96.8, 27.77, 28.3]
        self.bound_corp = [-97.6, -96.85, 27.55, 28.05]
        self.bound_ulm = [-97.82, -97.1, 26.9, 27.75]
        self.bound_llm = [-97.55, -97.05, 25.9, 26.85]

    def show(self, crop=None, colorbar=False, loc='lower right', log=False):
        """
        Function creates a nice-looking plot showing the model bathymetry and mesh,
        good base-map for plotting things like gages/stations. Relies on model
        geometry information from input, will attempt to load them if they don't
        already exist as attributes.
        
        **Optional Inputs**
            crop (list or None) : Optionally crop the image to the given extent
            colorbar (bool) : Only plots a colorbar if True
            loc (str) : Inset location where to plot a colorbar, for options
                see docs for mpl_toolkits.axes_grid1.inset_locator.inset_axes()
        **Outputs**
            Creates a nice-looking plot showing model bathymetry and mesh
        """
        import warnings # Suppress MaskedArray warning
        warnings.filterwarnings("ignore", category=UserWarning)

        # Generate hillshade using helper function
        shaded = self._hillshade()

        # Generate plot
        if len(plt.get_fignums()) < 1:
            # Create new figure axes if none are open
            fig, ax = plt.subplots(1, 1, figsize=(15, 15), dpi=300)
        else:
            ax = plt.gca()  # Otherwise grab existing
        
        # Plot bathy
        if log is False:
            bth = ax.tripcolor(self.x, self.y, self.trimesh, self.bathy, cmap='cmo.deep_r',
                               shading='gouraud', vmin=-25, vmax=0, zorder=2)
        else:
            bth = ax.tripcolor(self.x, self.y, self.trimesh, np.log(-1*self.bathy),
                               cmap='cmo.deep', shading='gouraud', zorder=2)
        
        # Plot hillshade
        if crop is not None and (crop!=self.bound_texas):
            shd = ax.tripcolor(self.x, self.y, self.trimesh, shaded.data, zorder=3,
                               vmin=np.nanpercentile(shaded, 10), 
                               vmax=np.nanpercentile(shaded, 85), 
                               cmap='Greys', alpha=0.25)
        else:
            shd = ax.tripcolor(self.x, self.y, self.trimesh, shaded.data, zorder=3,
                               cmap='Greys', alpha=0.25)

        plt.axis('scaled') # Scale axes equally
        ax.set_facecolor('whitesmoke') # Add subtle background hue
        if crop is not None:
            plt.axis(crop)

        # Plot model boundaries
        ax = self.show_boundaries(ax)

        # Generate a small colorbar inset for the bathy
        if colorbar:
            self.show_colorbar(ax, bth, loc)
        return ax

    def _hillshade(self, azimuth=315, angle_altitude=45):
        """
        Function for computing hillshade on an unstructured mesh.
        For nice-looking plots, layer it on top other variables with an alpha=0.5.
        
        Function adapted (and modified to work on an unstructured mesh) from here:
        https://www.neonscience.org/resources/learning-hub/tutorials/create-hillshade-py
        
        **Inputs**
            Simulation (obj) : Simulation object; bathy gr3 must be loaded.
            azimuth (float, optional) : Azimuth of the light source, in degrees
            angle_altitude (float, optional) : Angle altitude of the light source,
                in degrees
        **Outputs**
            shaded (np.ndarray) : Hillshade array of shape (1, number of nodes)
        """
        azimuth = 360-azimuth+90

        # Corrects for vertical-to-horizontal scale difference and adds ledge to land boundaries
        modified_bathy = self.bathy*1e-5
        for bound in self.ilbn:
            modified_bathy[bound] = 1e-5

        # Create interpolation function to get the gradient of the bathymetry
        triang = matplotlib.tri.Triangulation(self.x, self.y, self.trimesh)
        tri_interp = matplotlib.tri.LinearTriInterpolator(triang, modified_bathy)

        # Find centroid coordinates of the elements
        ele_x = (self.x[self.trimesh[:,0]] + self.x[self.trimesh[:,1]] + self.x[self.trimesh[:,2]])/3
        ele_y = (self.y[self.trimesh[:,0]] + self.y[self.trimesh[:,1]] + self.y[self.trimesh[:,2]])/3

        # Compute gradient in each element
        dzdx, dzdy = tri_interp.gradient(ele_x, ele_y)
        slope = np.arctan(np.sqrt(dzdx**2 + dzdy**2))

        # Determine aspect, with several conditionals
        aspect = np.zeros_like(dzdx)
        aspect[dzdx!=0] = np.arctan2(dzdy, -dzdx)[dzdx!=0]
        aspect[aspect<0] += 2*np.pi
        aspect[(dzdx==0)&(dzdy>0)] = np.pi/2
        aspect[(dzdx==0)&(dzdy<0)] = np.pi*2 - np.pi/2

        # Other variables
        azimuthrad = azimuth*np.pi/180
        altituderad = angle_altitude*np.pi/180

        # Compute hillshade
        shaded = ((np.cos(altituderad)*np.cos(slope)) + \
            (np.sin(altituderad)*np.sin(slope)*np.cos(azimuthrad - aspect)))
        return shaded

    def show_boundaries(self, ax=None, fmtcd='-k', linewidth=1.5, alpha=0.9, zorder=1):
        """
        Helper function for plotting the boundaries of the model mesh
        """
        if ax is None:
            # Generate plot
            if len(plt.get_fignums()) < 1:
                # Create new figure axes if none are open
                fig, ax = plt.subplots(1, 1, figsize=(15, 15), dpi=300)
            else:
                ax = plt.gca()  # Otherwise grab existing
                
        # Plot model boundaries
        for n, bound in enumerate(self.ilbn):
            if n==0:
                bound = np.array(bound.tolist() + self.iobn[0].tolist())
            ax.plot(self.x[bound], self.y[bound], fmtcd, linewidth=linewidth, alpha=alpha, zorder=zorder)
            ax.plot([self.x[bound[-1]],self.x[bound[0]]],
                    [self.y[bound[-1]],self.y[bound[0]]],
                    fmtcd, linewidth=linewidth, alpha=alpha, zorder=zorder)
        return ax

    def show_quiver(self, ax=None, variable=None, crop=[-97.85,-93.5,25.8,30.2],
                    space_factor=40, scale=22, width=0.002, headwidth=4,
                    pivot='tail', alpha=0.8, **kwargs):
        """
        Function that adds a pre-styled velocity quiver plot to a figure

        **Inputs**
            ax (matplotlib.pyplot figure axes) : Axes on which to add quiver plot, optional
            variable (str) : Variable name for the plot, which is used to make sure the styled
                is consistent with the display_settings for that variable, optional
            crop (list) : Axis extents to crop the image, optional
            space_factor (int) : Controls the spacing of the quivers, roughly the number
                of quivers that will be shown along the x-axis (larger value = more quivers)
            Other parameters are all inputs to matplotlib.pyplot.quiver(), see documentation
                for that function for details. Any additional kwargs passed to quiver().
        **Outputs**
            Displays the requested quiver data and returns the matplotlib.pyplot.axes object.
        """
        if ax is None:
            # Generate plot
            if len(plt.get_fignums()) < 1:
                # Create new figure axes if none are open
                fig, ax = plt.subplots(1, 1, figsize=(15, 15), dpi=300)
            else:
                ax = plt.gca()  # Otherwise grab existing
        
        # Determine quiver placement
        if crop is None:
            crop = self.get_bbox()
        spacing = (crop[1]-crop[0])/space_factor
        x = np.arange(crop[0], crop[1]+spacing, spacing)
        y = np.arange(crop[2], crop[3]+spacing, spacing)
        X, Y = np.meshgrid(x, y)
        XY = np.array([X.ravel(), Y.ravel()]).T

        # Determine quiver magnitude
        U = self.interp_from_mesh(XY, variable='u').data
        V = self.interp_from_mesh(XY, variable='v').data
        
        # Styling is optionally dependent on whether the variable is specified
        try:
            quiv_cmap = self.display_settings[variable]['quiv_cmap']
            qmin = self.display_settings[variable]['qmin']
            qmax = self.display_settings[variable]['qmax']
            # Scale the colors based on the variable
            C = np.clip(self.interp_from_mesh(XY, variable=variable).data, qmin, qmax)
        except:
            quiv_cmap = None
            C = None
        
        # Display quiver plot
        quiv = ax.quiver(X, Y, U, V, C, cmap=quiv_cmap, zorder=3, scale=scale,
            width=width, headwidth=headwidth, pivot=pivot, alpha=alpha, **kwargs)
        return ax

    def show_outputs(self, variable, tind=-1, time=None,
                     vlayer=-1, depth_avg=False, crop=[-97.85,-93.5,25.8,30.2],
                     show_quiver=False, **kwargs):
        """
        Function that standardizes the process of displaying model outputs using the
        pre-defined display settings for each variable type. Requires model outputs
        to have been loaded into the 'self.outputs' attribute (self.load_outputs)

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
            crop (list or None) : Optionally crop the image to the given extent (default = Texas).
        **Outputs**
            Displays the requested model data and returns the matplotlib.pyplot.axes object.
        """
        # Grab the relevant data product at the specified time/layer/etc
        data = self.find_outputs(variable, tind, time, vlayer, depth_avg)

        # Generate plot
        if len(plt.get_fignums()) < 1:
            # Create new figure axes if none are open
            fig, ax = plt.subplots(1, 1, figsize=(10, 10), dpi=300)
        else:
            ax = plt.gca()  # Otherwise grab existing

        # Display the data
        bth = ax.tripcolor(
            self.x, self.y, self.trimesh, data, zorder=2, shading='gouraud',
            vmin=self.display_settings[variable]['vmin'], 
            vmax=self.display_settings[variable]['vmax'], 
            cmap=self.display_settings[variable]['cmap'])

        # Apply figure settings
        plt.axis('scaled')
        if crop is not None:
            plt.axis(crop)
        ax.set_facecolor(self.display_settings[variable]['facecolor'])
        self.show_colorbar(ax, bth, **kwargs)
        if self.display_settings[variable]['show_bnd']:
            ax = self.show_boundaries(ax, alpha=self.display_settings[variable]['bnd_alpha'])
        if show_quiver is True:
            ax = self.show_quiver(variable=variable)

        # Generate an appropriate title for the image
        titlestr = self._create_title(variable, tind, vlayer, depth_avg)
        title = ax.set_title(titlestr)
        return ax

    def _create_title(self, variable, tind, vlayer, depth_avg):
        """
        Convenience function for creating an appropriate title for output maps.

        **Inputs**
            variable (str) : The data variable to be displayed. String should match one
                of the keys in the 'display_settings' attribute. 
            tind (int) : Index of the time axis to be displayed (default = last). If 'time'
                is specified, 'tind' is ignored.
            vlayer (int) : Index (0-46) of the vertical layer to be displayed (default = surface).
                If 'depth_avg' is True, 'vlayer' is ignored.
            depth_avg (bool) : If true, displays the depth-averaged value of the specified
                variable instead of just one layer (default = False).
        **Outputs**
            Returns an appropriate title string
        """
        # Base str to be filled with details
        titlestr = r'{label}{qualifier} [{units}]{time}'

        timestr = ' ({time} UTC)'.format(time=self.outputs['time'][tind].dt.strftime('%Y-%m-%d-H%H').values)
        if variable == 'bathy':
            qualifier = ''
            timestr = ''
        elif variable == 'wse':
            qualifier = ''
        elif depth_avg is True:
            qualifier = ', Depth Averaged'
        elif (vlayer % 47 == 46):
            qualifier = ', Surface'
        else:
            qualifier = ', Layer %s ' % (vlayer % 47)

        titlestr = titlestr.format(
            label = self.display_settings[variable]['label'],
            qualifier = qualifier,
            units = self.display_settings[variable]['units'],
            time = timestr)
        return titlestr

    def animate_outputs(self, variable, folder, gif_filename=None, interval=3, **kwargs):
        """
        Method for looping through model outputs and generating a GIF animation.
        Any additional settings for self.show_outputs or self.create_gif can be
        passed to those functions as kwargs.

        **Inputs**
            variable (str) : The data variable to be animated. String should match one
                of the keys in the 'display_settings' attribute. 
            folder (str) : Path to the folder in which to save output images
            gif_filename (str) : Filename for the animation. If not specified, file will
                have the same name as the input variable.
            interval (int) : Step interval of the output images. Since the outputs are
                generally saved every 2-hours, the default interval of 3 will generate
                one image every 6 hours. 
        **Outputs**
            Saves a GIF in the specified folder.
        """
        os.makedirs(folder, exist_ok=True) # create directory
        digits = len(str(len(self.outputs['time'])))

        # Loop through the time axis at the specified interval
        for tind in range(0,len(self.outputs['time']), interval):
            # Create an image at that timestep
            ax = self.show_outputs(variable, tind, **kwargs)
            # Save the image
            outfile = os.path.join(folder,'%s_%s.png' % (variable, str(tind).zfill(digits)))
            plt.savefig(outfile, bbox_inches='tight')
            plt.close('all')

        if gif_filename is None:
            gif_filename = variable+'.gif'
        # Generate GIF
        self.create_gif(gif_filename, os.path.join(folder,'%s_*.png' % variable), **kwargs)
        return

    def create_gif(self, gif_filename, glob_str, duration=200,
                   delete_files=False, engine='pillow', **kwargs):
        """
        Method for creating animated GIF images from a stack of model output images.

        **Inputs**
            gif_filename (str) : The filename of the output GIF. Automatically saved in
                same folder as input images
            glob_str (str) : String identifying the path to the input images, in a 
                format appropriate for glob (i.e. wildcards are allowed)
            duration (float) : Duration time (in milliseconds) for each frame in the animation.
                Recommended values are around 100-300. 
            delete_files (bool) : If true, the input images will be deleted after the image is
                generated (default = False)
            engine (str) : Either 'pillow' or 'imageio'; specifies which approach to use for
                GIF creation. 'pillow' discretizes the colors in a way that better preserves
                the full colorbar, but creates a contour-like effect over the image; 'imageio'
                creates a smoother image, but often creates the illusion of an unstable colorbar.
        **Outputs**
            Saves a GIF in the same folder as the input images.
        """
        image_filenames = sorted(glob.glob(glob_str))
        gif_filename = os.path.join(os.path.dirname(image_filenames[0]), gif_filename)

        if engine=='pillow':
            import PIL
            images = [PIL.Image.open(im) for im in image_filenames]
            images[0].save(gif_filename,
                   save_all=True, append_images=images[1:], 
                   duration=duration, loop=0)
        elif engine=='imageio':
            import imageio
            with imageio.get_writer(gif_filename, duration=duration/1000) as writer:
                for filename in image_filenames:
                    image = imageio.imread(filename)
                    writer.append_data(image)
        else:
            raise ValueError("Engine not recognized. Options are 'pillow' and 'imageio'")
        if delete_files:
            [os.remove(f) for f in image_filenames]
        return

    def plot_validation_1D(self, obs_t, obs_y, mod_t, mod_y,
                           source=None, ID=None, variable=None, ylabel=None, 
                           display=False, save=True, crop_to_overlap=False):
        """
        Function for generating standard validation plots comparing observed and modeled data
        """
        fig = plt.figure(figsize=(15,5), dpi=200)
        # Observed (under some miscellaneous parameter code)
        plt.plot(obs_t, obs_y, 'k', label='Observations')
        plt.plot(mod_t, mod_y, 'r', label='Modeled', alpha=0.9)
        if crop_to_overlap:
            # Crop figure to region with overlapping data/model
            plt.xlim([obs_y.first_valid_index(),
                      obs_y.last_valid_index()])
        else:
            # Show full model simulation window
            plt.xlim([self.time_start, self.time_end])
        plt.legend(loc='upper left')
        try:
            # Add some details/formatting
            plt.title('%s ID %s' % (source, ID))
            plt.ylabel(ylabel)
        except:
            pass
        # Optionally save to disk or display plot
        if save:
            outfile = os.path.join(self._validation_dir, '%s_%s_%s_%s.jpeg' % (
                variable, source, ID, self.time_now.strftime('%Y%m%d')))
            plt.savefig(outfile, bbox_inches='tight')
        if not display:
            plt.close(fig)
        return

    def plot_validation_2D(self, obs_t, obs_x, obs_y, upper_x, upper_y,
                           lower_x, lower_y, mod_t, mod_x, mod_y,
                           source='NOAA', ID=None, variable='cur',
                           display=False, save=True, crop_to_overlap=False):
        """
        Function for generating standard validation plots comparing observed and modeled data
        """
        fig, ax = plt.subplots(2,1, figsize=(15,9), dpi=200, sharex=True)
        fig.subplots_adjust(hspace=0)
        # Plot x-direction
        ax[0].plot(obs_t, obs_x, 'k-', label='Observed Mean') # Observed
        ax[0].fill_between(obs_t, lower_x, upper_x, color='silver', label='Observed Min/Max')
        ax[0].plot(mod_t, mod_x, 'r', label='Modeled', alpha=0.9) # Modeled
        # Plot y-direction
        ax[1].plot(obs_t, obs_y, 'k-', label='Observations') # Observed
        ax[1].fill_between(obs_t, lower_y, upper_y, color='silver')
        ax[1].plot(mod_t, mod_y, 'r', label='Modeled', alpha=0.9) # Modeled
        if crop_to_overlap:
            # Crop figure to region with overlapping data/model
            ax[0].set_xlim([obs_y.first_valid_index(),
                            obs_y.last_valid_index()])
        else:
            # Show full model simulation window
            ax[0].set_xlim([self.time_start, self.time_end])
        # Set some intuitive limits on the y axes
        ymax = max([obs_x.max(), obs_y.max(), np.max(mod_x), np.max(mod_y)])+0.2
        ymin = min([obs_x.min(), obs_y.min(), np.min(mod_x), np.min(mod_y)])-0.2
        ax[0].set_ylim([ymin, ymax])
        ax[1].set_ylim([ymin, ymax])
        # Add some details/formatting
        ax[0].legend(loc='upper left')
        ax[0].set_ylabel('Water Velocity, X-Direction [m/s]')
        ax[1].set_ylabel('Water Velocity, Y-Direction [m/s]')
        try:
            ax[0].set_title('%s ID %s' % (source, ID))
        except:
            pass
        # Optionally save to disk or display plot
        if save:
            outfile = os.path.join(self._validation_dir, '%s_%s_%s_%s.jpeg' % (
                variable, source, ID, self.time_now.strftime('%Y%m%d')))
            plt.savefig(outfile, bbox_inches='tight')
        if not display:
            plt.close(fig)
        return

    def _plot_station(self, ax, x=None, y=None, lat=None, lon=None,
                      text=None, color='r', marker='o'):
        """
        Helper function for displaying a gage/station location.
        """
        if (x is None) or (y is None):
            x = lon
            y = lat
        # Find nearest node to station in the mesh
        idx = self.nearest_node([x, y])
        # Plot station
        ax.plot(x, y, marker, color=color, markeredgecolor='k')
        # Show arrow from station to associated node
        ax.arrow(x, y, self.x[idx]-x, self.y[idx]-y)
        if text is not None:
            ax.text(x, y+1000, text, fontsize='xx-small', ha='center')
        return ax

    def show_stations(self, source, IDs, ax=None, save=True, **kwargs):
        """
        Function for displaying a station location and the
        corresponding cell index location.
        
        **Inputs**
            source (obj) : DataSource object for the corresponding
                agency (NOAA, USGS, WDFT)
            IDs (list) : Station IDs as strings
        """
        # Find figure axes on which to plot
        if ax is None:
            # Create new figure axes if none are open
            ax = self.show()

        for ID in IDs:
            # Get coordinates and plot
            lat, lon = source.get_station_coordinates(ID)
            # try:
            ax = self._plot_station(ax, lat=lat, lon=lon, text=ID, **kwargs)
            # except:
                # print('Failed to plot station %s' % ID)

        # Optionally save to disk or display plot
        if save:
            outfile = os.path.join(self._validation_dir, 'gage_locations.jpeg')
            plt.savefig(outfile, bbox_inches='tight')
        return ax

    def show_interp_raster(self, output, grid, cmap=None, vmin=None,
                         vmax=None, loc='lower right'):
        """
        NOTE: Function not yet updated for SCHISM
        
        Function plots an output from interp_to_raster
        """
        # Create fig
        fig = plt.figure(figsize=(12,12), dpi=300)
        # Show interpolated raster
        im = plt.imshow(output, cmap=cmap, extent=grid.extent,
                        vmax=vmax, vmin=vmin)
        # Add domain boundaries
        for bound in self.boundaries:
            plt.plot(self.x[bound], self.y[bound], '-k', linewidth=1, alpha=0.5)

        plt.axis('scaled') # Scale axes equally
        ax = plt.gca()
        ax.set_facecolor('whitesmoke') # Add subtle background hue

        # Generate a small colorbar inset
        self.show_colorbar(ax, im, loc)
        return ax

    def show_colorbar(self, ax, mappable, loc='upper left', **kwargs):
        """
        Helper function to add an inset colorbar
        """
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        
        # Generate a small colorbar inset
        if 'right' in loc:
            axins1 = inset_axes(ax, width="3%", height="20%",
                                loc=loc, borderpad = 1)
            cbar = plt.colorbar(mappable, cax=axins1)
            cbar.ax.yaxis.set_ticks_position('left')
            cbar.ax.yaxis.set_label_position('left')
        else:
            axins1 = inset_axes(ax, width="3%", height="20%",
                                loc=loc, borderpad = 1)
            cbar = plt.colorbar(mappable, cax=axins1)
        return

    def show_performance_xcov(self, save=True, display=True):
        """
        NOTE: Function not yet updated for SCHISM
        
        Generates an interpolated map of covariance everywhere
        in the simulation domain, indicator of model quality
        after adusting for vertical bias and lag time.
        """
        import colorcet as cc
        
        # Grab values and locations
        input_values = self.performance_wse['peak_xcov'].to_numpy()
        idx = self.performance_wse['idx_nearest'].to_numpy().astype(int)
        input_locations = np.array([self.x[idx], self.y[idx]]).T
        offsets = self.performance_wse['dist_nearest'].to_numpy()
        if len(input_values) < 5:
            n_nearest = len(input_values)
        else:
            n_nearest = 5

        # Do interpolation
        output, grid = self.interp_to_raster(
            input_locations=input_locations,
            input_values=input_values,
            n_nearest=n_nearest,
            offsets=offsets
        )
        
        # Aesthetic settings
        cmap = cc.cm.CET_I1_r
        loc = getattr(self,'legend_loc','lower right')
        vmax = 1
        vmin = 0.6
        
        # Generate image
        ax = self.show_interp_raster(output, grid, cmap=cmap,
                                   vmax=vmax, vmin=vmin, loc=loc)
        ax.scatter([x[0] for x in input_locations],
                   [y[1] for y in input_locations], 
                   c=np.array(input_values), vmax=vmax, vmin=vmin,
                   cmap=cmap, edgecolors='k', zorder=2, s=80)
        ax.set_title('Model-Observation Covariance, %s' % self.system)

        # Optionally save to disk or display plot
        outfile = os.path.join(self._validation_dir, 'Covariance.jpeg')
        if save:
            plt.savefig(outfile, bbox_inches='tight')
        if not display:
            plt.close('all')
        return ax

    def show_performance_lag(self, save=True, display=True, draw_contours=False):
        """
        NOTE: Function not yet updated for SCHISM
        
        Generates an interpolated map of lag time everywhere
        in the simulation domain, indicates how far off in
        time the model results likely are with respect to reality.
        """
        import cmocean

        # Only use locations with reliable covariance
        subset = self.performance_wse[self.performance_wse['peak_xcov']>0.6]
        input_values = subset['time_lag'].to_numpy()/60.
        idx = subset['idx_nearest'].to_numpy().astype(int)
        input_locations = np.array([self.x[idx], self.y[idx]]).T
        offsets = subset['dist_nearest'].to_numpy()
        if len(input_values) < 5:
            n_nearest = len(input_values)
        else:
            n_nearest = 5

        # Do interpolation
        output, grid = self.interp_to_raster(
            input_locations=input_locations,
            input_values=input_values,
            n_nearest=n_nearest,
            offsets=offsets
        )
        
        # Following section crops the colorbar but keeps color divergence at 0
        vmax = np.nanpercentile(output, 99.5)
        vmin = np.nanpercentile(output, 0.5)
        mag = max([abs(vmax), abs(vmin)])
        per = (1 - (vmax - vmin)/(2*mag))*100
        if abs(vmax) > abs(vmin):
            which = 'min'
        else:
            which = 'max'
        try:
            cmap = cmocean.tools.crop_by_percent(cmocean.cm.tarn_r, per, which=which)
        except AssertionError:
            cmap = 'cmo.tarn_r'
            vmax = mag
            vmin = -1*mag
        loc = getattr(self,'legend_loc','lower right') # Legend location

        # Generate image
        ax = self.show_interp_raster(output, grid, cmap=cmap,
                                   vmax=vmax, vmin=vmin, loc=loc)
        ax.scatter([x[0] for x in input_locations],
                   [y[1] for y in input_locations], 
                   c=np.array(input_values), vmax=mag, vmin=-1*mag,
                   cmap='cmo.tarn_r', edgecolors='k', zorder=2, s=80)
        ax.set_title('Estimated Model Lag Time (Hours), %s' % self.system)
        
        if draw_contours:
            # Construct the target x,y grid using the domain bbox and cellsize
            nx = int(np.ceil((grid.bbox[1]-grid.bbox[0])/grid.cellsize)+1)
            xvect = np.linspace(grid.bbox[0],
                                grid.bbox[0]+grid.cellsize*(nx-1), nx)
            ny = int(np.ceil((grid.bbox[3]-grid.bbox[2])/grid.cellsize)+1)
            yvect = np.linspace(grid.bbox[2],
                                grid.bbox[2]+grid.cellsize*(ny-1), ny)
            gridX, gridY = np.meshgrid(xvect, yvect)
            CS = ax.contour(gridX, np.flipud(gridY), output,
                np.concatenate((np.arange(-4,0,0.5),np.arange(0.5,4,0.5))),
                colors='k', negative_linestyles='solid')
            ax.clabel(CS, fontsize=9, inline=True)

        # Optionally save to disk or display plot
        outfile = os.path.join(self._validation_dir, 'LagTime.jpeg')
        if save:
            plt.savefig(outfile, bbox_inches='tight')
        if not display:
            plt.close('all')
        return ax

    def show_performance_bias(self, save=True, display=True):
        """
        NOTE: Function not yet updated for SCHISM
        
        Generates an interpolated map of vertical bias everywhere
        in the simulation domain, indicates average water surface
        elevation error in the model.
        """
        import cmocean

        # Only use locations with reliable covariance
        subset = self.performance_wse[self.performance_wse['datum']!='relative']
        input_values = subset['bias'].to_numpy()*12
        idx = subset['idx_nearest'].to_numpy().astype(int)
        input_locations = np.array([self.x[idx], self.y[idx]]).T
        offsets = subset['dist_nearest'].to_numpy()
        if len(input_values) < 5:
            n_nearest = len(input_values)
        else:
            n_nearest = 5

        # Do interpolation
        output, grid = self.interp_to_raster(
            input_locations=input_locations,
            input_values=input_values,
            n_nearest=n_nearest,
            offsets=offsets
        )
        
        # Aesthetic settings
        cmap = 'cmo.amp'
        loc = getattr(self,'legend_loc','lower right')
        vmax = None
        vmin = 0

        # Generate image
        ax = self.show_interp_raster(output, grid, cmap=cmap,
                                   vmax=vmax, vmin=vmin, loc=loc)
        ax.scatter([x[0] for x in input_locations],
                   [y[1] for y in input_locations], 
                   c=np.array(input_values), vmax=vmax, vmin=vmin,
                   cmap=cmap, edgecolors='k', zorder=2, s=80)
        ax.set_title('Model-Observation Vertical Bias (Inches), %s' % self.system)

        # Optionally save to disk or display plot
        outfile = os.path.join(self._validation_dir, 'Bias.jpeg')
        if save:
            plt.savefig(outfile, bbox_inches='tight')
        if not display:
            plt.close('all')
        return ax

    def compare_current_directions(self):
        """
        NOTE: Function not yet updated for SCHISM
        
        Function plots a windrose diagram for observed and modeled currents,
        overlaid on top of a map of the model. Requires "windrose" package.
        """
        import utm
        import noaa_coops as nc
        import windrose
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes

        # Determine model bounding box
        left, right, bottom, top = self.get_bbox(UTM=False)

        # Find all tidal stations inside that bounding box
        IDs = forcings.get_NOAA_stations_from_bbox([bottom, top], [left, right], 'currents')

        # Create basemap
        main_ax = self.show()

        for ID in IDs:
            try:
                st = nc.Station(ID) # Connect to station

                # Get station x,y coodinates in UTM from station lat,lon
                stx, sty, _, _ = utm.from_latlon(st.lat_lon['lat'], st.lat_lon['lon'],
                                                 force_zone_number=self.UTM_zone, force_zone_letter='N')
                idx = self.nearest_node([stx, sty]) # Find nearest model node

                # Download currents data for that station
                cur = txblend.forcings.get_NOAA_currents(self, [ID])
                if len(cur) < 100:
                    continue
                
                # Convert from u/v to dir/speed
                cd = (np.degrees(np.arctan2(cur[ID+'_u_avg'].to_numpy(),
                                    cur[ID+'_v_avg'].to_numpy()))) % 360
                cs = np.sqrt(cur[ID+'_v_avg'].to_numpy()**2 + cur[ID+'_u_avg'].to_numpy()**2)

                md = (np.degrees(np.arctan2(self.output['uvel'][:,idx],
                                            self.output['vvel'][:,idx]))) % 360
                ms = np.sqrt(self.output['uvel'][:,idx]**2 + self.output['vvel'][:,idx]**2)

                # Inset axe with size relative to main axe
                height = 8000 # height of windrose in meters
                cur_ax = inset_axes(
                    main_ax,
                    width="100%",  # size in % of bbox
                    height="100%",  # size in % of bbox
                    loc="center", 
                    bbox_to_anchor=(
                        stx - height / 2,
                        sty - height / 2,
                        height,
                        height,
                    ),
                    bbox_transform=main_ax.transData,
                    axes_class=windrose.WindroseAxes,
                )

                # Actually plot windrose
                cur_ax.bar(cd, cs, normed=True, bins=1,
                           colors='k', opening=1, nsector=16)
                cur_ax.bar(md, ms, normed=True, bins=1, colors='r',
                           opening=0.8, nsector=16, alpha=0.7, edgecolor='white')
                cur_ax.axis('off')
            except:
                # Skip stations that fail for any reason
                continue
        return

    def generate_interactive_mesh(self):
        """
        Generate an interactive html map of the model mesh with folium.
        Used to create the 'Mesh Viewer' page on the model website.
        
        NOTE: Requires installation of 'folium' package, which is not
        included in requirements.txt
        """
        import folium

        cmap = plt.get_cmap('cmo.deep')
        m = folium.Map(location=(28.7, -93.4), zoom_start=7, tiles='Esri.WorldTopoMap')

        # Plot model boundaries
        for n, bound in enumerate(self.ilbn):
            if n==0:
                bound = np.array(bound.tolist() + self.iobn[0].tolist())
            coord = np.array([self.y[bound], self.x[bound]]).T.tolist()
            folium.Polygon(coord, smooth_factor=0, color='black', weight=1.5, opacity=0.9).add_to(m)

        # Generate a colored polygon for every element in the mesh
        for n, ele in enumerate(self.mesh):
            if self.i34[n]==3:
                px = [self.x[ele[0]], self.x[ele[1]], self.x[ele[2]]]
                py = [self.y[ele[0]], self.y[ele[1]], self.y[ele[2]]]
            else:
                px = [self.x[ele[0]], self.x[ele[1]], self.x[ele[2]], self.x[ele[3]]]
                py = [self.y[ele[0]], self.y[ele[1]], self.y[ele[2]], self.y[ele[3]]]

            bath = np.log(-1*np.mean([self.bathy[ele[0]], self.bathy[ele[1]], self.bathy[ele[2]]]))/np.log(-1*np.min(self.bathy))
            c = matplotlib.colors.to_hex(cmap(bath))

            coord = np.array([py, px]).T.tolist()
            folium.Polygon(coord, smooth_factor=0, color='black', weight=0.5, opacity=0.2, fill_color=c, fill_opacity=1).add_to(m)

        # Save to disk
        m.save("mesh_log.html")
        return