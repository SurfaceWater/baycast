#!/usr/bin/env python
"""Verify NOAA water-level validation uses native-time matching configuration."""
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from baycast.validation import Validation

source = (REPOSITORY_ROOT / "baycast" / "validation.py").read_text()

assert Validation.matching_tolerances["NOAA water level"] == "15min"
assert "tolerance=self.matching_tolerances['NOAA water level']" in source
assert "'component': 'NOAA water level'" in source
assert "'source': 'NOAA'" in source
assert "'matching_method': 'nearest_observation_to_model_time'" in source

noaa_start = source.index("    def validate_wse_NOAA")
noaa_end = source.index("    def validate_wse_USGS")
noaa_block = source[noaa_start:noaa_end]
assert "prepare_1D_timeseries(ID, wse, model_wse)" not in noaa_block
assert "match_observations_to_model_times" in noaa_block

print("PASS: NOAA water-level validation uses 15-minute native-time matching")
