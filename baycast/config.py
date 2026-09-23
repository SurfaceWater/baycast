#!/usr/bin/env python
"""
Script houses global settings for daily simulations.
"""
import os
import numpy as np
#---------------------------------------
# Miscellaneous
#---------------------------------------
_parentdir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
_datadir = os.path.join(_parentdir, 'data')
_simdir = os.path.join(_parentdir,'run270e')
model_version = '1.3.1'
verbose = False
schism_exe = 'pschism_Ferrari_EVAP_VL.cad100e5' # Compiled executable name for schism
num_partitions = 50 # Number of partitions for parallel run
num_scribes = 8 # Number of scribes for parallel run

#----------------------------------------
# Timekeeping
#----------------------------------------
# Can either specify BOTH hindcast and forecast length OR BOTH start time and duration
hindcast_length = '2 days' # Simulation hindcast days (str) e.g. '7 days' (past 7 days), or None
forecast_length = '5 days' # Simulation forecast days (str) e.g. '5 days' (today + next 4 days), or None
time_start = None # '2025-07-28 00:00:00' # UTC start time (str, %Y-%m-%d %H:%M:%S) e.g. '2022-01-01 00:00:00', or None
time_end = None # '2025-08-05 00:00:00' # UTC end time (str, %Y-%m-%d %H:%M:%S) e.g. '2022-01-01 00:00:00', or None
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
use_streamflow_forecast = True # Either False (constant) or True (use NWM forecasts)
download_attempts = 5 # Number of attempts to download environmental files before failing

# Recognizable key:value pairs for an inflow/outflow:
# 'name': (str) river name
# 'type': (str) 'gage' or 'equation'
# 'gage_IDs': (list of str or None) USGS or IBWC gage IDs. separate list items are summed, and backup gages can be specified with "|" operator. e.g. ['ID1|ID2','ID3'] = (ID1 or ID2) + ID3
# 'temp_IDs': (list of str) NOAA or USGS gage IDs. allows for backups
# 'nwm_IDs': (list of str or None) NWM stream IDs. allows for sums
# 'nwm_max': (float or None) maximum allowed NWM streamflow
# 'flow': (lambda function with "date" variable) analytical function for 'equation' inflows
# 'ratio: (float) scaling factor for gaged inflows
# 'nwm_ratio': (bool) controls whether flow ratio is applied to NWM flow
# 'lat': (float) latitude of inflow
# 'lon': (float) longitude of inflow
# 'notes': (str) extra information
# Note that IBWC gage IDs are specified with a leading "I" to differentiate them from USGS IDs

inflow_settings = [
    {
    'name':"Alabama/Tombigbee Rivers",
    'type':'gage',
    'gage_IDs':['02428400','02469761'],
    'temp_IDs':['8737048'], # 8 digits is USGS, 7 is NOAA
    'nwm_IDs':['18239647','18548516'],
    'nwm_max':11525,
    'lat':31.11879700,
    'lon':-87.94832800,
    'ratio':1
    },{
    'name':"Pascagoula River",  # Added KW
    'type':'gage',
    'gage_IDs':['02479310'],
    'temp_IDs':['8741533'],
    'nwm_IDs':['18121240'],
    'nwm_max':2116,
    'lat':30.360576,
    'lon':-88.603835,
    'ratio':1
    },{
    'name':"Pearl River",
    'type':'gage',
    'gage_IDs':['02489500'],
    'temp_IDs':['8747437'],
    'nwm_IDs':['15708443'],
    'nwm_max':2292,
    'lat':30.25871500,
    'lon':-89.63235300,
    'ratio':1
    },{
    'name':"Mississippi River",
    'type':'gage',
    'gage_IDs':['07374000'],
    'temp_IDs':['07374000'],
    'nwm_IDs':None,#['19088319'],
    'nwm_max':38228,
    'lat':29.99528700,
    'lon':-90.44824400,
    'ratio':1,
    'notes':"NWM ignored for now due to bad partitioning of Mississippi/Atchafalaya"
    },{
    'name':"Atchafalaya River",
    'type':'gage',
    'gage_IDs':['07381490'],
    'temp_IDs':['07381600'],
    'nwm_IDs':None,#['15169531'],
    'nwm_max':17273,
    'lat':30.11408700,
    'lon':-91.47813900,
    'ratio':1,
    'notes':"NWM ignored for now due to bad partitioning of Mississippi/Atchafalaya"
    },{
    'name':"Calcasieu River",
    'type':'gage',
    'gage_IDs':['08015500'],
    'temp_IDs':['8767961'],
    'nwm_IDs':['15085965'],
    'nwm_max':1317,
    'lat':30.26250600,
    'lon':-93.20753500,
    'ratio':1
    },{
    'name':"Sabine River",
    'type':'gage',
    'gage_IDs':['08030500|08028500'],
    'temp_IDs':['8770475'],
    'nwm_IDs':['8332528'],
    'nwm_max':2287,
    'lat':30.164511,
    'lon':-93.702374,
    'ratio':1
    },{
    'name':"Cow Bayou", # Added KW
    'type':'gage',
    'gage_IDs':['08031000'],
    'temp_IDs':['8770475'],
    'nwm_IDs':['8331928'],
    'nwm_max':67,
    'lat':30.086403,
    'lon':-93.850015,
    'ratio':1
    },{
    'name':"Entergy Powerplant Return", # Added by KW in v1.2.0
    'type':'equation',
    'gage_IDs':None,
    'flow': lambda date : 2.45*np.sin(np.pi*((date.dayofyear/365)*12+1)/6 + 4.3)+61.31,
    'temp_IDs':['8770475'],
    'nwm_IDs':None,
    'nwm_max':None,
    'lat':30.018579,
    'lon':-93.881759,
    'ratio':1,
    'notes':"Equation based on diversion/return data from 2015-2023 for NPDES #6696"
    },{
    'name':"Neches",
    'type':'gage',
    'gage_IDs':['08041780|08041000'],
    'temp_IDs':['8770475'],
    'nwm_IDs':['1114345'],
    'nwm_max':1678,
    'lat':30.161005,
    'lon':-94.115292,
    'ratio':1
    },{
    'name':"Taylor Bayou",  # Added KW
    'type':'gage',
    'gage_IDs':['08041700'],
    'temp_IDs':['8770475'],
    'nwm_IDs':['1479711'],
    'nwm_max':272,
    'lat':29.891741,
    'lon':-94.066272,
    'ratio':0.75,
    'notes':"Approximated from neighboring Pine Island Bayou. NWM from intersection of Taylor/Hillebrandt Bayous."
    },{
    'name':"West Fork Double Bayou", # Not present in rivers.bp
    'type':'gage',
    'gage_IDs':['08042558'],
    'temp_IDs':['08067252'], # temp use Wallisville
    'nwm_IDs':['1523673','1523679'],
    'nwm_max':26,
    'lat':29.687351,
    'lon':-94.665716,
    'ratio':1.5,
    'notes': "Scaled up to account for ungaged East Fork. NWM directly adds East Fork at terminus."
    },{
    'name':"Trinity River",
    'type':'gage',
    'gage_IDs':['08067000|08067252|08067250'], # Primary changed to Liberty
    'temp_IDs':['08067252|08067000'],
    'nwm_IDs':['1513385'],
    'nwm_max':1618,
    'nwm_ratio':True,
    'lat':29.87971100,
    'lon':-94.74161800,
    'ratio':0.7,
    'notes':"10-30% of Trinity flow exits from floodplain [Tull et al]"
    },{
    'name':"Trinity Floodplain", # Not present in rivers.bp
    'type':'gage',
    'gage_IDs':['08067000|08067252|08067250'], # Primary changed to Liberty
    'temp_IDs':['08067252|08067000'],
    'nwm_IDs':['1513385'],
    'nwm_max':694,
    'nwm_ratio':True,
    'lat':29.870763,
    'lon':-94.785713,
    'ratio':0.3,
    'notes':"10-30% of Trinity flow exits from floodplain [Tull et al]"
    },{
    'name':"Cedar Bayou", # Not present in rivers.bp
    'type':'gage',
    'gage_IDs':['08067500'],
    'temp_IDs':['08067252'],
    'nwm_IDs':['1559020'],
    'nwm_max':116,
    'lat':29.755041,
    'lon':-94.923755,
    'ratio':1.5,
    'notes':"Scaled up, gage only captures about half the watershed. NWM from further downstream."
    },{
    'name':"Cedar Bayou Powerplant Return", # Added by KW in v1.2.0
    'type':'equation',
    'gage_IDs':None,
    'flow': lambda date : 19.5*np.sin(np.pi*((date.dayofyear/365)*12+1)/6 + 4.04)+33.17,
    'temp_IDs':['08067252'],
    'nwm_IDs':None,
    'nwm_max':None,
    'lat':29.755664,
    'lon':-94.817960,
    'ratio':1,
    'notes':"Equation based on diversion/return data from 2015-2023 for NPDES #6459"
    },{
    'name':"Goose Creek", # Not present in rivers.bp
    'type':'gage',
    'gage_IDs':['08067525'],
    'temp_IDs':['08067252'],
    'nwm_IDs':['1558800'],
    'nwm_max':14,
    'lat':29.747875,
    'lon':-94.982571,
    'ratio':1
    },{
    'name':"San Jancinto River",
    'type':'gage',
    'gage_IDs':['08072050'], # Changed source
    'temp_IDs':['8770777'],
    'nwm_IDs':None,#['1440433'],
    'nwm_max':595,
    'lat':29.92645800,
    'lon':-95.12321600,
    'ratio':1,
    'notes':"NWM ignored for now due to disagreement with gage data"
    },{
    'name':"Greens Bayou", # Not present in rivers.bp
    'type':'gage',
    'gage_IDs':['08076000'],
    'temp_IDs':['8770777'],
    'nwm_IDs':['1440183'],
    'nwm_max':106,
    'lat':29.768991,
    'lon':-95.189872,
    'ratio':1
    },{
    'name':"Hunting Bayou",  # Added KW
    'type':'gage',
    'gage_IDs':['08075770'],
    'temp_IDs':['8770777'],
    'nwm_IDs':['1440277'],
    'nwm_max':28,
    'lat':29.739739,
    'lon':-95.214882,
    'ratio':1
    },{
    'name':"Buffalo/Whiteoak Bayou", # Added Whiteoak
    'type':'gage',
    'gage_IDs':['08073700|08073600','08074500'],
    'temp_IDs':['8770777'],
    'nwm_IDs':['1439377','1440291'],
    'nwm_max':231,
    'lat':29.751795,
    'lon':-95.289293,
    'ratio':1,
    'notes':"08074000 ignored due to persistent data issues"
    },{
    'name':"Harris County Wastewater Plant Discharge", # Added by KW in v1.2.0
    'type':'equation',
    'gage_IDs':None,
    'flow': lambda date : 6.43, # approximately constant
    'temp_IDs':['8770777'],
    'nwm_IDs':None,
    'nwm_max':None,
    'lat':29.754280,
    'lon':-95.299083,
    'ratio':1,
    'notes':"Constant Q based on diversion/return data from 2015-2023 for NPDES #96172"
    },{
    'name':"Brays Bayou",
    'type':'gage',
    'gage_IDs':['08075000'],
    'temp_IDs':['8770777'],
    'nwm_IDs':['1440385'],
    'nwm_max':199,
    'lat':29.726778,
    'lon':-95.276987,
    'ratio':1
    },{
    'name':"Sims Bayou", # Not present in rivers.bp
    'type':'gage',
    'gage_IDs':['08075400','08075605'],
    'temp_IDs':['8770777'],
    'nwm_IDs':['1439761'],
    'nwm_max':43,
    'lat':29.684474,
    'lon':-95.266671,
    'ratio':1,
    'notes':"Added Berry Bayou"
    },{
    'name':"Vince Bayou",  # Added KW
    'type':'gage',
    'gage_IDs':['08075730'],
    'temp_IDs':['8770777'],
    'nwm_IDs':['1440389'],
    'nwm_max':19,
    'lat':29.724300,
    'lon':-95.224025,
    'ratio':1
    },{
    'name':"Clear Creek",
    'type':'gage',
    'gage_IDs':['08076997'],
    'temp_IDs':['8771013'],
    'nwm_IDs':['1563092'],
    'nwm_max':21,
    'lat':29.509499,
    'lon':-95.114983,
    'ratio':1
    },{
    'name':"Dickinson Bayou",
    'type':'gage',
    'gage_IDs':['08076997'],
    'temp_IDs':['8771013'],
    'nwm_IDs':['1564530'],
    'nwm_max':11,
    'lat':29.455438,
    'lon':-95.059547,
    'ratio':0.5,
    'notes':"Approximated from Clear Creek gage. In txblend this input was 67% of Clear Creek. NWM from terminus of Dickinson Bayou."
    },{
    'name':"Galveston Wastewater Plant Discharge", # Added by KW in v1.2.0
    'type':'equation',
    'gage_IDs':None,
    'flow': lambda date : 0.4, # approximately constant
    'temp_IDs':['8771450'],
    'nwm_IDs':None,
    'nwm_max':None,
    'lat':29.299630,
    'lon':-94.829272,
    'ratio':1,
    'notes':"Constant Q based on diversion/return data from 2015-2023 for NPDES #47309"
    },{
    'name':"Chocolate/Mustang Bayou",
    'type':'gage',
    'gage_IDs':['08078000'],
    'temp_IDs':['8771972'],
    'nwm_IDs':['1566732','1566732'],
    'nwm_max':116,
    'lat':29.271991,
    'lon':-95.23287,
    'ratio':1.25,
    'notes':"Scaled up to account for ungaged Mustang. NWM further downstream, directly adds Mustang."
    },{
    'name':"Bastrop/Austin Bayou",  # Added KW
    'type':'gage',
    'gage_IDs':['08078000'],
    'temp_IDs':['8771972'],
    'nwm_IDs':['1574726'],
    'nwm_max':93,
    'lat':29.114337,  
    'lon':-95.372426,
    'ratio':1,
    'notes':"Assume similar outflow to Chocolate Bayou. NWM from terminus of Bastrop Bayou."
    },{
    'name':"Oyster Creek",  # Added KW
    'type':'gage',
    'gage_IDs':['08116650'],
    'temp_IDs':['8772471'],
    'nwm_IDs':['1576350'],
    'nwm_max':88,
    'lat':29.040769,
    'lon':-95.370646,
    'ratio':0.04,
    'notes':"Approximated from Brazos river based on temporary gage data from UH Clear Lake for 2017-2021. NWM from Oyster Creek terminus, estimated NWM max qualitatively verified with historical data."
    },{
    'name':"Brazos River",
    'type':'gage',
    'gage_IDs':['08116650|08114000'],
    'temp_IDs':['8772471|08117300'],
    'nwm_IDs':['3124642'],
    'nwm_max':2190,
    'lat':29.04000600,
    'lon':-95.54428900,
    'ratio':1
    },{
    'name':"San Bernard River",
    'type':'gage',
    'gage_IDs':['08117705'],
    'temp_IDs':['8773146'],
    'nwm_IDs':['1607586'],
    'nwm_max':202,
    'lat':28.96112000,
    'lon':-95.56183400,
    'ratio':1
    },{
    'name':"Cedar Lake Creek",  # Added KW
    'type':'gage',
    'gage_IDs':['08117705'],
    'temp_IDs':['8773146'],
    'nwm_IDs':['1607586'],
    'nwm_max':20,
    'lat':28.829647,
    'lon':-95.563575,
    'ratio':0.1,
    'notes':"Approximated from San Bernard based on watershed area"
    },{
    'name':"Caney Creek",
    'type':'gage',
    'gage_IDs':['08117855'],
    'temp_IDs':['8773146'],
    'nwm_IDs':['1612392'],
    'nwm_max':48,
    'lat':28.830051,
    'lon':-95.669998,
    'ratio':2, # Increased KW
    'notes':"Switched to Caney Creek gage, scaled up to add flow from Linnville Bayou. Can also be approximated as ~33% of San Bernard"
    },{
    'name':"Live Oak Bayou", # Added KW in v1.2.0
    'type':'gage',
    'gage_IDs':['08117855'],
    'temp_IDs':['8773146'],
    'nwm_IDs':['1615536'],
    'nwm_max':12,
    'lat':28.750221,
    'lon':-95.767401,
    'ratio':0.5,
    'notes':"Approximated from neighboring Caney Creek watershed based on similar watershed area"
    },{
    'name':"Colorado River",
    'type':'gage',
    'gage_IDs':['08162501|08162500|08162000'],
    'temp_IDs':['8773146'],
    'nwm_IDs':['3766334'],
    'nwm_max':656,
    'lat':28.87200700,
    'lon':-96.04285200,
    'ratio':1,
    'notes':"NWM from downstream near GIWW"
    },{
    'name':"Tres Palacios River",
    'type':'gage',
    'gage_IDs':['08162600'],
    'temp_IDs':['8773146'],
    'nwm_IDs':['9355362'],
    'nwm_max':165,
    'lat':28.82233800,
    'lon':-96.14812000,
    'ratio':1
    },{
    'name':"Carancahua Creek",
    'type':'gage',
    'gage_IDs':['08162600'],
    'temp_IDs':['8773146'],
    'nwm_IDs':['9356680'],
    'nwm_max':165,
    'lat':28.78435500,
    'lon':-96.41713900,
    'ratio':1,
    'notes':"Assumed to be roughly equal to neighboring Tres Palacios based on watershed area. NWM from Carancahua"
    },{
    'name':"Lavaca River",
    'type':'gage',
    'gage_IDs':['08164000'],
    'temp_IDs':['8773259'],
    'nwm_IDs':['7843181'],
    'nwm_max':1062,
    'lat':28.87785000,
    'lon':-96.57796600,
    'ratio':2,
    'notes':"Doubled to account for Lake Texana outflow. NWM from downstream of confluence"
    },{
    'name':"Garcitas Creek",  # Added KW
    'type':'gage',
    'gage_IDs':['08164600'],
    'temp_IDs':['8773259'],
    'nwm_IDs':['9350061'],
    'nwm_max':201,
    'lat':28.789544,
    'lon':-96.695973,
    'ratio':2,
    'notes':"Doubled to account for missing Arenosa Creek. NWM from downstream of confluence"
    },{
    'name':"Placedo Creek",  # Added KW
    'type':'gage',
    'gage_IDs':['08164800'],
    'temp_IDs':['8773259'],
    'nwm_IDs':['9349455'],
    'nwm_max':113,
    'lat':28.705286,
    'lon':-96.698995,
    'ratio':1
    },{
    'name':"Guadalupe/San Antonio Rivers",
    'type':'gage',
    'gage_IDs':['08188810|08188800'], # Removed 08188060, strangely far upstream
    'temp_IDs':['08188500|8773037'],
    'nwm_IDs':['1643099'],
    'nwm_max':104,
    'lat':28.507125,
    'lon':-96.890402,
    'ratio':1
    },{
    'name':"Saint Charles Bay Inflows",  # Added KW
    'type':'gage',
    'gage_IDs':['08189200'],
    'temp_IDs':['8774770|08188500'],
    'nwm_IDs':['3159657'],
    'nwm_max':50,
    'lat':28.269495,
    'lon':-96.914733,
    'ratio':1,
    'notes':"Assumed equal to neighboring Copano Creek"
    },{
    'name':"Copano Creek",  # Added KW
    'type':'gage',
    'gage_IDs':['08189200'],
    'temp_IDs':['8774770|08188500'],
    'nwm_IDs':['3159657'],
    'nwm_max':50,
    'lat':28.202862,
    'lon':-97.017343,
    'ratio':1
    },{
    'name':"Mission River",
    'type':'gage',
    'gage_IDs':['08189500'],
    'temp_IDs':['8774770|08188500'],
    'nwm_IDs':['5289461'],
    'nwm_max':262,
    'lat':28.19087700,
    'lon':-97.19998500,
    'ratio':1
    },{
    'name':"Aransas River",
    'type':'gage',
    'gage_IDs':['08189700'],
    'temp_IDs':['8774770|08188500'],
    'nwm_IDs':['5298501'],
    'nwm_max':88,
    'lat':28.09909400,
    'lon':-97.28822700,
    'ratio':1.15,
    'notes':"Scaled up slightly to account for Chiltipin Creek Watershed. NWM from downstream at terminus"
    },{
    'name':"Nueces River",
    'type':'gage',
    'gage_IDs':['08211500|08211200'],
    'temp_IDs':['08211200|08211502'],
    'nwm_IDs':['3171902'],
    'nwm_max':392,
    'lat':27.87239400,
    'lon':-97.61220400,
    'ratio':1
    },{
    'name':"Oso Creek",  # Added KW
    'type':'gage',
    'gage_IDs':['08211520'],
    'temp_IDs':['08211200|08211502'],
    'nwm_IDs':['1636035'],
    'nwm_max':60,
    'lat':27.636985,
    'lon':-97.377514,
    'ratio':1
    },{
    'name':"Barney Reservoir Powerplant Return", # Added by KW in v1.2.0
    'type':'equation',
    'gage_IDs':None,
    'flow': lambda date : 6.2*np.sin(np.pi*((date.dayofyear/365)*12+1)/6 + 4.3)+15.86,
    'temp_IDs':['08211200|08211502'],
    'nwm_IDs':None,
    'nwm_max':None,
    'lat':27.627186,
    'lon':-97.347037,
    'ratio':1,
    'notes':"Equation based on diversion/return data from 2015-2023 for NPDES #8826",
    'salinity': 30, #patch fix by AB in v.1.3.1
    },{
    'name':"Petronila Creek",
    'type':'gage',
    'gage_IDs':['08212820'],
    'temp_IDs':['8776604'],
    'nwm_IDs':['1584123'],
    'nwm_max':19,
    'lat':27.523016,   
    'lon':-97.525740,
    'ratio':1
    },{
    'name':"San Fernando/Tranquitas Creeks",
    'type':'gage',
    'gage_IDs':['08211900','08212300','08212400'],
    'temp_IDs':['8776604'],
    'nwm_IDs':['1657153','1587365','1587463'],
    'nwm_max':49,
    'lat':27.40569200,
    'lon':-97.78286400,
    'ratio':1,
    'notes':"Los Olmos is also added to this inflow as a proxy for Gertrudis/Jaboncillos. NWM sums actual streams at terminus"
    },{
    'name':"Los Olmos Creek",
    'type':'gage',
    'gage_IDs':['08212400'],
    'temp_IDs':['8776604'],
    'nwm_IDs':['1585173'],
    'nwm_max':9,
    'lat':27.273561,
    'lon':-97.795990,
    'ratio':1
    },{
    'name':"Arroyo Colorado/North Floodway",  # Added KW
    'type':'gage',
    'gage_IDs':['I08470400','I08470200'], # IBWC gages
    'temp_IDs':['08470500|8776604'],
    'nwm_IDs':['207173'],
    'nwm_max':223,
    'lat':26.198947,
    'lon':-97.598775,
    'ratio':1.5,
    'notes':"NWM from Arroyo Colorado just upstream of bifurcation. Floodway forecast unavailable."
    },{
    'name':"Rancho Viejo Floodway",  # Added KW
    'type':'gage',
    'gage_IDs':['08474110'],
    'temp_IDs':['08470500|8776604'],
    'nwm_IDs':['207765'],
    'nwm_max':2,
    'lat':25.999205,
    'lon':-97.294817,
    'ratio':1,
    'notes':"Drainage from Cameron County canals in Brownsville. NWM from just downstream of floodway."
    },{
    'name':"North Main Drain",  # Added KW
    'type':'gage',
    'gage_IDs':['08474108|08474095','08474300'],
    'temp_IDs':['08470500|8776604'],
    'nwm_IDs':None,
    'nwm_max':None,
    'lat':25.959080,
    'lon':-97.375144,
    'ratio':1,
    'notes':"Drainage from North/Old Main Drains in Boca Chica. NWM does not contain any of the relevant streams."
    },{
    'name':"Rio Grande",
    'type':'gage',
    'gage_IDs':['I08475000'], # IBWC gage
    'temp_IDs':['08473575|08470500|8776604'],
    'nwm_IDs':None,#['626148'],
    'nwm_max':163,
    'lat':25.936475,
    'lon':-97.289999,
    'ratio':1,
    'notes':"NWM ignored for now due to large overestimation relative to IBWC data"
    }
]

outflow_settings = [
    {
    'name':"Entergy Powerplant Diversion", # Added by KW in v1.2.0
    'type':'equation',
    'gage_IDs':None,
    'flow': lambda date : -2.45*np.sin(np.pi*((date.dayofyear/365)*12+1)/6 + 4.3)-61.31,
    'temp_IDs':['8770475'],
    'nwm_IDs':None,
    'nwm_max':None,
    'lat':29.990515,
    'lon':-93.856743,
    'notes':"Equation based on diversion/return data from 2015-2023 for NPDES #6696"
    },{
    'name':"Cedar Bayou Powerplant Diversion", # Added by KW in v1.2.0
    'type':'equation',
    'gage_IDs':None,
    'flow': lambda date : -19.5*np.sin(np.pi*((date.dayofyear/365)*12+1)/6 + 4.04)-33.17,
    'temp_IDs':['08067252'],
    'nwm_IDs':None,
    'nwm_max':None,
    'lat':29.751584,
    'lon':-94.926054,
    'notes':"Equation based on diversion/return data from 2015-2023 for NPDES #6459"
    },{
    'name':"Barney Reservoir Powerplant Diversion", # Added by KW in v1.2.0
    'type':'equation',
    'gage_IDs':None,
    'flow': lambda date : -6.2*np.sin(np.pi*((date.dayofyear/365)*12+1)/6 + 4.3)-15.86,
    'temp_IDs':['08211200|08211502'],
    'nwm_IDs':None,
    'nwm_max':None,
    'lat':27.606295,
    'lon':-97.309768,
    'notes':"Equation based on diversion/return data from 2015-2023 for NPDES #8826"
    }
]

display_settings = {
    'bathy' : {
        'cmap':'cmo.deep_r', 'vmin':-25, 'vmax':0, 'facecolor':'whitesmoke',
        'show_bnd':True, 'bnd_alpha':1, 'label':'Bathymetry Elevation', 'units':'m NAPGD2022'},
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
        'show_bnd':True, 'bnd_alpha':1, 'label':'Water Surface Elevation', 'units':'m MSL',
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
