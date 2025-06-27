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

baycast.HYCOM.get_dataset('ocean', sim)

# sim.ocean.generate()