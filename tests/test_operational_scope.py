#!/usr/bin/env python
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
validation=(ROOT/'baycast'/'validation.py').read_text()
driver=(ROOT/'sim_forecast_ferrari.py').read_text()
start=validation.index('    def build_component_summary')
end=validation.index('    def save',start)
summary=validation[start:end]
assert 'USGS relative water level' not in summary
assert "('GCOOS temperature', 'RMSE')" in summary
assert 'sim.validate_wse_USGS()' not in driver
assert "'USGS relative water level': '30min'" not in validation[:validation.index('    def __init__')]
assert 'def validate_wse_USGS' in validation
print('PASS: USGS water level is outside operational validation scope')
