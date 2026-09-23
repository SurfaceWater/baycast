#!/usr/bin/env python
"""Verify WDFT salinity uses native-model-time matching."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baycast.validation import Validation

source = (ROOT / "baycast" / "validation.py").read_text()
start = source.index("    def validate_salinity_WDFT")
block = source[start:]

assert Validation.matching_tolerances["WDFT salinity"] == "60min"
assert "match_observations_to_model_times" in block
assert "prepare_1D_timeseries(ID, sal, model_sal)" not in block
assert "tolerance=self.matching_tolerances['WDFT salinity']" in block
assert "'source': 'WDFT'" in block
assert "'component': 'WDFT salinity'" in block
assert "'variable': 'salinity'" in block
assert "'model_layer': -1" in block
assert "'vertical_method': 'surface_layer'" in block
assert "'included_operational_summary': True" in block

print("PASS: WDFT salinity uses 60-minute native-time matching")
