#!/usr/bin/env python
"""
Script prepares TEXAS BAYCAST simulation
"""
import os
import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
import baycast

#------------------------------------------------------------------------------
# Initialize simulation object
#------------------------------------------------------------------------------
sim = baycast.Simulation(
    time_start = '2025-04-01 00:00:00',
    time_end = '2025-07-01 00:00:00'
)

#------------------------------------------------------------------------------
# Directory management
#------------------------------------------------------------------------------
# sim.initialize_dir(True)

#------------------------------------------------------------------------------
# Download all forcings
#------------------------------------------------------------------------------
# sim.get_forcings()

# _,u,i = sim.fluvial.sort_gage_IDs('gage_IDs')
# baycast.USGS.get_dataset('streamflow', sim, IDs=u)
# baycast.IBWC.get_dataset('streamflow', sim, IDs=i)
# n,u,_ = sim.fluvial.sort_gage_IDs('temp_IDs')
# baycast.NOAA.get_dataset('temperature', sim, IDs=n)
# baycast.USGS.get_dataset('temperature', sim, IDs=u)

# baycast.HYCOM.get_dataset('ocean', sim)

#------------------------------------------------------------------------------
# Prepare model
#------------------------------------------------------------------------------
# sim.preprocess()

sim.meteorology.generate()

#------------------------------------------------------------------------------
# Backup outputs
#------------------------------------------------------------------------------

#------------------------------------------------------------------------------
# Validate model
#------------------------------------------------------------------------------

#------------------------------------------------------------------------------
# Send status email
#------------------------------------------------------------------------------
