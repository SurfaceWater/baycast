#!/usr/bin/env python
"""
Script houses global settings for daily simulations.
"""
import os
#---------------------------------------
# Miscellaneous
#---------------------------------------
_parentdir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
_simdir = os.path.join(_parentdir,'run270d')
model_version = '1.1.2'
verbose = False

#----------------------------------------
# Timekeeping
#----------------------------------------
# Can either specify BOTH hindcast and forecast length OR BOTH start time and duration
hindcast_length = '2 days' # Simulation hindcast days (str) e.g. '7 days' (past 7 days), or None
forecast_length = '7 days' # Simulation forecast days (str) e.g. '5 days' (today + next 4 days), or None
time_start = None # '2025-07-28 00:00:00' # UTC start time (str, %Y-%m-%d %H:%M:%S) e.g. '2022-01-01 00:00:00', or None
time_end = None # '2025-08-05 00:00:00' # UTC start time (str, %Y-%m-%d %H:%M:%S) e.g. '2022-01-01 00:00:00', or None
duration = None # Total simulation length (str) e.g. '35 days', or None
# If two of start/end/duration are specified, default hindcast/forecast length are ignored
timestep = 150 # Model timestep in seconds (default 150)
nspool = 48 # Save data into output file every N timesteps (48*150 = save data every 2 hours)
ihfskip = 576 # Save new output file every N timesteps (576*150 = new NetCDF file every day)
write_hotstart = True # Whether to write new hotstart files
nhot_write = 576 # Save new hotstart file every N timesteps (576*150 = new hotstart file every day)

#---------------------------------------
# Environmental
#---------------------------------------
datum = 'NAPGD2022' # Elevations natively in NAVD88
validation_datum = 'MSL' # Elevations validated in MSL
units = 'metric' # Options are english and metric
tide_names = ['O1','K1','Q1','P1','M2','S2','K2','N2']
tide_co_depth = 50 # Cut-off depth for applying tide potential
boundary_wse_offset = 0.29 # Constant elevation to be added to water surf elev at BC
hotstart_from_HYCOM = False # Whether to generate a new hotstart file from scratch
use_hotbase = False # Whether to initialize hotstart from previous run
hotbase_co_depth = 20 # Cut-off depth for initializing with hotbase from previous run
prefer_filtered_Q = True # Prefer "tidally filtered" discharge from USGS if available?
download_attempts = 5 # Number of attempts to download environmental files before failing
# met_priority = {'NAM':2,'GFS':3,'NARR':4} # Priority level for each meteorology, higher # == higher priority

inflow_settings = [
    {
    'name':"Alabama/Tombigbee Rivers",
    'type':'gage',
    'gage_IDs':['02428400','02469761'],
    'temp_IDs':['8737048'], # 8 digits is USGS, 7 is NOAA
    'lat':31.11879700,
    'lon':-87.94832800,
    'ratio':1
    },{
    'name':"Pascagoula River",  # Added KW
    'type':'gage',
    'gage_IDs':['02479310'],
    'temp_IDs':['8741533'],
    'lat':30.360576,
    'lon':-88.603835,
    'ratio':1
    },{
    'name':"Pearl River",
    'type':'gage',
    'gage_IDs':['02489500'],
    'temp_IDs':['8747437'],
    'lat':30.25871500,
    'lon':-89.63235300,
    'ratio':1
    },{
    'name':"Mississippi River",
    'type':'gage',
    'gage_IDs':['07374000'],
    'temp_IDs':['07374000'],
    'lat':29.99528700,
    'lon':-90.44824400,
    'ratio':1
    },{
    'name':"Atchafalaya River",
    'type':'gage',
    'gage_IDs':['07381490'],
    'temp_IDs':['07381600'],
    'lat':30.11408700,
    'lon':-91.47813900,
    'ratio':1
    },{
    'name':"Calcasieu River",
    'type':'gage',
    'gage_IDs':['08015500'],
    'temp_IDs':['8767961'],
    'lat':30.26250600,
    'lon':-93.20753500,
    'ratio':1
    },{
    'name':"Sabine River",
    'type':'gage',
    'gage_IDs':['08030500|08028500'],
    'temp_IDs':['8770475'],
    'lat':30.164511,
    'lon':-93.702374,
    'ratio':0.25
    },{
    'name':"Cow Bayou", # Added KW
    'type':'gage',
    'gage_IDs':['08031000'],
    'temp_IDs':['8770475'],
    'lat':30.086403,
    'lon':-93.850015,
    'ratio':1
    },{
    'name':"Neches",
    'type':'gage',
    'gage_IDs':['08041780|08041000'],
    'temp_IDs':['8770475'],
    'lat':30.161005,
    'lon':-94.115292,
    'ratio':0.25
    },{
    'name':"Taylor Bayou",  # Added KW
    'type':'gage',
    'gage_IDs':['08041700'],
    'temp_IDs':['8770475'],
    'lat':29.891741,
    'lon':-94.066272,
    'ratio':0.75,
    'notes':"Approximated from neighboring Pine Island Bayou"
    },{
    'name':"West Fork Double Bayou", # Not present in rivers.bp
    'type':'gage',
    'gage_IDs':['08042558'],
    'temp_IDs':['08067252'], # temp use Wallisville
    'lat':29.687351,
    'lon':-94.665716,
    'ratio':1.5,
    'notes': "Scaled up to account for ungaged East Fork"
    },{
    'name':"Trinity River",
    'type':'gage',
    'gage_IDs':['08067252|08067250|08067000'], # Added redundancy
    'temp_IDs':['08067252|08067000'],
    'lat':29.87971100,
    'lon':-94.74161800,
    'ratio':0.7,
    'notes':"10-30% of Trinity flow exits from floodplain [Tull et al]"
    },{
    'name':"Trinity Floodplain", # Not present in rivers.bp
    'type':'gage',
    'gage_IDs':['08067252|08067250|08067000'],
    'temp_IDs':['08067252|08067000'],
    'lat':29.870763,
    'lon':-94.785713,
    'ratio':0.3,
    'notes':"10-30% of Trinity flow exits from floodplain [Tull et al]"
    },{
    'name':"Cedar Bayou", # Not present in rivers.bp
    'type':'gage',
    'gage_IDs':['08067500'],
    'temp_IDs':['08067252'],
    'lat':29.755041,
    'lon':-94.923755,
    'ratio':1.5,
    'notes':"Scaled up, gage only captures about half the watershed"
    },{
    'name':"Goose Creek", # Not present in rivers.bp
    'type':'gage',
    'gage_IDs':['08067525'],
    'temp_IDs':['08067252'],
    'lat':29.747875,
    'lon':-94.982571,
    'ratio':1
    },{
    'name':"San Jancinto River",
    'type':'gage',
    'gage_IDs':['08072050'], # Changed source
    'temp_IDs':['8770777'],
    'lat':29.92645800,
    'lon':-95.12321600,
    'ratio':1
    },{
    'name':"Greens Bayou", # Not present in rivers.bp
    'type':'gage',
    'gage_IDs':['08076000'],
    'temp_IDs':['8770777'],
    'lat':29.768991,
    'lon':-95.189872,
    'ratio':1
    },{
    'name':"Hunting Bayou",  # Added KW
    'type':'gage',
    'gage_IDs':['08075770'],
    'temp_IDs':['8770777'],
    'lat':29.739739,
    'lon':-95.214882,
    'ratio':1
    },{
    'name':"Buffalo/Whiteoak Bayou", # Added Whiteoak
    'type':'gage',
    'gage_IDs':['08073700|08073600','08074500'],
    'temp_IDs':['8770777'],
    'lat':29.751795,
    'lon':-95.289293,
    'ratio':1,
    'notes':"08074000 ignored due to persistent data issues"
    },{
    'name':"Brays Bayou",
    'type':'gage',
    'gage_IDs':['08075000'],
    'temp_IDs':['8770777'],
    'lat':29.726778,
    'lon':-95.276987,
    'ratio':1
    },{
    'name':"Sims Bayou", # Not present in rivers.bp
    'type':'gage',
    'gage_IDs':['08075400','08075605'],
    'temp_IDs':['8770777'],
    'lat':29.684474,
    'lon':-95.266671,
    'ratio':1,
    'notes':"Added Berry Bayou"
    },{
    'name':"Vince Bayou",  # Added KW
    'type':'gage',
    'gage_IDs':['08075730'],
    'temp_IDs':['8770777'],
    'lat':29.724300,
    'lon':-95.224025,
    'ratio':1
    },{
    'name':"Clear Creek",
    'type':'gage',
    'gage_IDs':['08076997'],
    'temp_IDs':['8771013'],
    'lat':29.50949900,
    'lon':-95.11498300,
    'ratio':1
    },{
    'name':"Dickinson Bayou",
    'type':'gage',
    'gage_IDs':['08076997'],
    'temp_IDs':['8771013'],
    'lat':29.45543800,
    'lon':-95.05954700,
    'ratio':0.5,
    'notes':"Approximated from Clear Creek gage. In txblend this input was 67% of Clear Creek"
    },{
    'name':"Chocolate/Mustang Bayou",
    'type':'gage',
    'gage_IDs':['08078000'],
    'temp_IDs':['8771972'],
    'lat':29.27199100,
    'lon':-95.23287000,
    'ratio':1.25,
    'notes':"Scaled up to account for ungaged Mustang"
    },{
    'name':"Bastrop/Austin Bayou",  # Added KW
    'type':'gage',
    'gage_IDs':['08078000'],
    'temp_IDs':['8771972'],
    'lat':29.114337,
    'lon':-95.372426,
    'ratio':1,
    'notes':"Assume similar outflow to Chocolate Bayou"
    },{
    'name':"Oyster Creek",  # Added KW
    'type':'gage',
    'gage_IDs':['08116650'],
    'temp_IDs':['8772471'],
    'lat':29.040769,
    'lon':-95.370646,
    'ratio':0.04,
    'notes':"Approximated from Brazos river based on temporary gage data from 2017-2021"
    },{
    'name':"Brazos River",
    'type':'gage',
    'gage_IDs':['08116650|08114000'],
    'temp_IDs':['8772471|08117300'],
    'lat':29.04000600,
    'lon':-95.54428900,
    'ratio':1
    },{
    'name':"San Bernard River",
    'type':'gage',
    'gage_IDs':['08117705'],
    'temp_IDs':['8773146'],
    'lat':28.96112000,
    'lon':-95.56183400,
    'ratio':1
    },{
    'name':"Cedar Lake Creek",  # Added KW
    'type':'gage',
    'gage_IDs':['08117705'],
    'temp_IDs':['8773146'],
    'lat':28.829647,
    'lon':-95.563575,
    'ratio':0.1,
    'notes':"Approximated from San Bernard based on watershed area"
    },{
    'name':"Caney Creek",
    'type':'gage',
    'gage_IDs':['08117855'],
    'temp_IDs':['8773146'],
    'lat':28.830051,
    'lon':-95.669998,
    'ratio':1.5, # Increased KW
    'notes':"Switched to Caney Creek gage, scaled up to add flow from Linnville Bayou. Can also be approximated as ~33% of San Bernard"
    },{
    'name':"Colorado River",
    'type':'gage',
    'gage_IDs':['08162501|08162500|08162000'],
    'temp_IDs':['8773146'],
    'lat':28.87200700,
    'lon':-96.04285200,
    'ratio':1
    },{
    'name':"Tres Palacios River",
    'type':'gage',
    'gage_IDs':['08162600'],
    'temp_IDs':['8773146'],
    'lat':28.82233800,
    'lon':-96.14812000,
    'ratio':1
    },{
    'name':"Carancahua Creek",
    'type':'gage',
    'gage_IDs':['08162600'],
    'temp_IDs':['8773146'],
    'lat':28.78435500,
    'lon':-96.41713900,
    'ratio':1,
    'notes':"Assumed to be roughly equal to neighboring Tres Palacios based on watershed area"
    },{
    'name':"Lavaca River",
    'type':'gage',
    'gage_IDs':['08164000'],
    'temp_IDs':['8773259'],
    'lat':28.87785000,
    'lon':-96.57796600,
    'ratio':2,
    'notes':"Doubled to account for Lake Texana outflow"
    },{
    'name':"Garcitas Creek",  # Added KW
    'type':'gage',
    'gage_IDs':['08164600'],
    'temp_IDs':['8773259'],
    'lat':28.789544,
    'lon':-96.695973,
    'ratio':2,
    'notes':"Doubled to account for missing Arenosa Creek"
    },{
    'name':"Placedo Creek",  # Added KW
    'type':'gage',
    'gage_IDs':['08164800'],
    'temp_IDs':['8773259'],
    'lat':28.705286,
    'lon':-96.698995,
    'ratio':1
    },{
    'name':"Guadalupe/San Antonio Rivers",
    'type':'gage',
    'gage_IDs':['08188810|08188800'], # Removed 08188060, strangely far upstream
    'temp_IDs':['08188500|8773037'],
    'lat':28.507125,
    'lon':-96.890402,
    'ratio':1
    },{
    'name':"Saint Charles Bay Inflows",  # Added KW
    'type':'gage',
    'gage_IDs':['08189200'],
    'temp_IDs':['8774770|08188500'],
    'lat':28.269495,
    'lon':-96.914733,
    'ratio':1,
    'notes':"Assumed equal to neighboring Copano Creek"
    },{
    'name':"Copano Creek",  # Added KW
    'type':'gage',
    'gage_IDs':['08189200'],
    'temp_IDs':['8774770|08188500'],
    'lat':28.202862,
    'lon':-97.017343,
    'ratio':1
    },{
    'name':"Mission River",
    'type':'gage',
    'gage_IDs':['08189500'],
    'temp_IDs':['8774770|08188500'],
    'lat':28.19087700,
    'lon':-97.19998500,
    'ratio':1
    },{
    'name':"Aransas River",
    'type':'gage',
    'gage_IDs':['08189700'],
    'temp_IDs':['8774770|08188500'],
    'lat':28.09909400,
    'lon':-97.28822700,
    'ratio':1.15,
    'notes':"Scaled up slightly to account for Chiltipin Creek Watershed"
    },{
    'name':"Nueces River",
    'type':'gage',
    'gage_IDs':['08211500|08211200'],
    'temp_IDs':['08211200|08211502'],
    'lat':27.87239400,
    'lon':-97.61220400,
    'ratio':1
    },{
    'name':"Oso Creek",  # Added KW
    'type':'gage',
    'gage_IDs':['08211520'],
    'temp_IDs':['08211200|08211502'],
    'lat':27.636985,
    'lon':-97.377514,
    'ratio':1
    },{
    'name':"Petronila Creek",
    'type':'gage',
    'gage_IDs':['08212820'],
    'temp_IDs':['8776604'],
    'lat':27.523016,
    'lon':-97.525740,
    'ratio':1
    },{
    'name':"San Fernando/Tranquitas Creeks",
    'type':'gage',
    'gage_IDs':['08211900','08212300','08212400'],
    'temp_IDs':['8776604'],
    'lat':27.40569200,
    'lon':-97.78286400,
    'ratio':1,
    'notes':"Los Olmos is also added to this inflow as a proxy for Gertrudis/Jaboncillos"
    },{
    'name':"Los Olmos Creek",
    'type':'gage',
    'gage_IDs':['08212400'],
    'temp_IDs':['8776604'],
    'lat':27.273561,
    'lon':-97.795990,
    'ratio':1
    },{
    'name':"Arroyo Colorado/North Floodway",  # Added KW
    'type':'gage',
    'gage_IDs':['I08470400','I08470200'], # IBWC gages
    'temp_IDs':['08470500|8776604'],
    'lat':26.198947,
    'lon':-97.598775,
    'ratio':2
    },{
    'name':"Rancho Viejo Floodway",  # Added KW
    'type':'gage',
    'gage_IDs':['08474110'],
    'temp_IDs':['08470500|8776604'],
    'lat':25.999205,
    'lon':-97.294817,
    'ratio':1,
    'notes':"Drainage from Cameron County canals in Brownsville"
    },{
    'name':"North Main Drain",  # Added KW
    'type':'gage',
    'gage_IDs':['08474108|08474095','08474300'],
    'temp_IDs':['08470500|8776604'],
    'lat':25.959080,
    'lon':-97.375144,
    'ratio':1,
    'notes':"Drainage from North/Old Main Drains in Boca Chica"
    },{
    'name':"Rio Grande",
    'type':'gage',
    'gage_IDs':['I08475000'], # IBWC gage
    'temp_IDs':['08473575|08470500|8776604'],
    'lat':25.936475,
    'lon':-97.289999,
    'ratio':1
    }
]

display_settings = {
    'bathy' : {
        'cmap':'cmo.deep_r', 'vmin':-25, 'vmax':0, 'facecolor':'whitesmoke',
        'show_bnd':True, 'bnd_alpha':1, 'label':'Bathymetry Elevation', 'units':'m NAVD88'},
    'salinity' : {
        'cmap':'cmo.haline', 'vmin':0, 'vmax':36, 'facecolor':'whitesmoke',
        'show_bnd':True, 'bnd_alpha':1, 'label':'Salinity', 'units':'ppt',
        'quiv_cmap':'viridis_r', 'qmin':10, 'qmax':36},
    'temperature' : {
        'cmap':'RdBu_r', 'vmin':10, 'vmax':32, 'facecolor':'slategrey',
        'show_bnd':True, 'bnd_alpha':1, 'label':'Water Temperature', 'units':r'$^\circ C$',
        'quiv_cmap':'RdBu_r', 'qmin':10, 'qmax':32},
    'wse' : {
        'cmap':'cmo.ice', 'vmin':-0.4, 'vmax':0.6, 'facecolor':'gainsboro',
        'show_bnd':True, 'bnd_alpha':1, 'label':'Water Surface Elevation', 'units':'m NAVD88',
        'quiv_cmap':'cmo.ice_r', 'qmin':-0.4, 'qmax':0.6},
    'currents' : {
        'cmap':'magma', 'vmin':0, 'vmax':0.75, 'facecolor':'gainsboro',
        'show_bnd':False, 'bnd_alpha':1, 'label':'Current Speed', 'units':'m/s',
        'quiv_cmap':'binary', 'qmin':0.2, 'qmax':0.75},
    'w' : {
        'cmap':'seismic', 'vmin':-1e-3, 'vmax':1e-3, 'facecolor':'gainsboro',
        'show_bnd':True, 'bnd_alpha':0.2, 'label':'Vertical Velocity', 'units':'m/s'},
    'u' : {
        'cmap':'seismic', 'vmin':-0.75, 'vmax':0.75, 'facecolor':'silver',
        'show_bnd':True, 'bnd_alpha':1, 'label':'Eastward (X) Velocity', 'units':'m/s'},
    'v' : {
        'cmap':'seismic', 'vmin':-0.75, 'vmax':0.75, 'facecolor':'silver',
        'show_bnd':True, 'bnd_alpha':1, 'label':'Northward (Y) Velocity', 'units':'m/s'}
}

#---------------------------------------
# Validation
#---------------------------------------
# List of water level gages to exclude from validation due to known obstructions:
exclude_gages = ['08211500','08162506','08188590','08077658','08030520',
                 '8775238','8775270','8775351','8775421','8776687',
                 '8770590','8773156','8773963','08177520','08474115']
