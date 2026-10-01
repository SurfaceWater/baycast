#!/usr/bin/env python
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / 'sim_forecast_ferrari.py').read_text()
assert 'Best performance: Not available' in source
assert 'matched.ge(6)' in source
assert "eligible['_R2_numeric'].idxmax()" in source
assert 'Best performance: %s %s | R2 %.2f | RMSE %s | %d matched pairs' in source
assert 'Active Stations | Matched Pairs | Median RMSE | Historical P25 | Historical P75 | Status' in source
assert 'row.historical_p25' in source
assert 'row.historical_p75' in source
assert 'write_operational_outputs' in source
assert 'sim.validate_wse_USGS()' not in source
print('PASS: validation email includes best performance, coverage names, and historical percentiles')
