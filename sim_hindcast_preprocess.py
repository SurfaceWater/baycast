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
    time_start = '2019-12-02 00:00:00',
    time_end = '2022-01-01 00:00:00',
    nhot_write = 5760
)

#------------------------------------------------------------------------------
# Directory management
#------------------------------------------------------------------------------
sim.initialize_dir(False)
# sim._clear_forcings() # Clear forcings but not sflux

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

# baycast.NARR.get_dataset('meteorology', sim)

# baycast.HYCOM.get_dataset('ocean', sim)

#------------------------------------------------------------------------------
# Prepare model
#------------------------------------------------------------------------------
# sim.preprocess()

sim.tides.generate()
sim.ocean.generate()
sim.fluvial.generate()
# sim.meteorology.generate()
# sim.hotstart.update()