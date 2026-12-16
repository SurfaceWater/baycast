# Version 1.3.2
Minor update to improve SCHISM numerical stability and address tsunami-like instabilities in inland waters, based on recommendations from Dr. Jiabi Du.

### Minor Changes:
- Increased thetai from 0.6 to 1.0 to improve numerical stability and reduce spurious oscillations.
- Reduced rmaxvel from 10.0 to 4.0 to help address unrealistic velocity-related behavior.
- Both parameter changes were recommended by Dr. Jiabi Du to address tsunami-like numerical instabilities in inland waters.

### Validation:
- Completed a seven-day SCHISM simulation using identical forcing inputs, initial conditions, model grids, and executable as operational BAYCAST.
- Successfully completed all 4,032 computational timesteps without reported fatal errors.
- Verified all 36 standardized daily NetCDF products.
- Compared water levels, currents, salinity, and temperature against operational BAYCAST. Overall differences were small, with some larger localized differences.

### Update Author
- Dr. Seyi Ajayi

# Version 1.3.1
Several minor updates

### Minor Changes:
- removed pandas inplace syntax for modern version
- added new shapiro filter directly from Jiabi Du
- generalized forcing for meteorology and HYCOM handling
- Added ability to have non-freshwater inputs, specifically for Barney Reservoir Return Flow
    - this was added a permenant flow update
- Added ability to modify config in single runs without modifying the config list for scenario applications


### Bug Fixes:
- expanded logic for HYCOM preprocessing in forcings set ups

### Update Author
- Dr. Alex Barth

# Version 1.3.0
Major update!

### Core changes
- Implemented a new vertical grid to reduce layers in shallow regions. No change to horizontal grid
- Switched run directory with 270e
- 3D products will no longer be backwards compatible with BAYCAST<1.3.0, however 2D products will still function due to consistent hgrid.

### Minor Changes
- change syntax for numpy and pandas to allow for compatibility with numpy >2.4 and pandas > 2.2
    - specific synatx for pd.date_range hourly frequency to 'h' rather than "H" (pandas officially depreciated in 2.2.0 FEB 2025)
    - reformated int(self.nobn) to avoid array-indexing issues with newer numpys
    - Should maintain backwards compatibility to numpy 2.2 and pandas 2.0
- updated attributes for current contact information
- Added changelog! (note that previous logged changes were guessed by Alex)


### Bug fixes
- implemented a solution to avoid non-monotic errors in reading HYCOM files
    - This should resolve new-years eve/day bug and faulty problems from single bad HYCOM days.
    - Also includes a check to see if faulty HYCOMs are way outside simulation window (this was something I ran into)

### Update author:
- Dr. Alex Barth

# Version 1.2.0
Major update!
Last major change from Dr. Kyle Wright

### Core Changes
- Addition of National Water Model for streamflow forecast
- Updates to several inflow parameters

### Minor Changes
- Update numpy requirement to >2.2
- Update 

### Update author:
Dr. Kyle Wright

# Version 1.1.2:

### Core Changes:
- Inflow improvements tgargeted near Port Isabel
- New Horizontal datum (moved run270b22 to run270d). There will be no backwards compatilbity to 1.0

### Minor Changes:
- Current validation improvement
- New horiz

### Update author:
Dr. Kyle Wright