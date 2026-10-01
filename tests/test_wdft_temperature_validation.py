#!/usr/bin/env python
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baycast.validation import Validation
validation = (ROOT / 'baycast' / 'validation.py').read_text()
simulation = (ROOT / 'baycast' / 'simulation.py').read_text()
forecast = (ROOT / 'sim_forecast_ferrari.py').read_text()
start = validation.index('    def validate_temperature_WDFT')
end = validation.index('    def validate_salinity_WDFT', start)
block = validation[start:end]
assert Validation.matching_tolerances['WDFT temperature'] == '60min'
assert "datatype='temperature'" in block
assert "'temperature', self, IDs=[ID]" in block
assert "self.outputs['temperature'][:, idx, -1]" in block
assert "'parameter_code': 'water_temperature'" in block
assert "'component': 'WDFT temperature'" in block
assert 'match_observations_to_model_times' in block
assert 'self.validate_wse_USGS(**kwargs)' not in simulation
assert "('WDFT temperature', self.validate_temperature_WDFT)" in simulation
assert 'sim.validate_wse_USGS()' not in forecast
assert "('WDFT temperature', sim.validate_temperature_WDFT)" in forecast
assert "('WDFT salinity', sim.validate_salinity_WDFT)" in forecast
print('PASS: WDFT temperature validation uses surface temperature and runs operationally')
