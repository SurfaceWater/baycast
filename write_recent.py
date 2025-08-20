#!/usr/bin/env python
"""
Script post-processes TEXAS BAYCAST simulation outputs into "recent" file
"""
import xarray as xr
import glob
import os

products = ['surf','depth']
basepath = os.path.join(os.path.realpath(__file__),'outputs','Best_Collection','hydro_2D_{prod}*.nc')

for prod in products:
    # Grab 10 most recent output files (i.e. 10 days)
    path = basepath.format(prod=prod)
    files = glob.glob(path)[-10:]
    xrds = xr.open_mfdataset(files, data_vars='minimal') # Combine
    xrds.to_netcdf(path.replace('*','_recent')) # Save