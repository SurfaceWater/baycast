#!/usr/bin/env python
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baycast.validation import Stats

stats = Stats()
stats.add_metadata('NOAA_A', {
    'source':'NOAA', 'station_id':'A', 'component':'NOAA water level',
    'matched_count':12, 'RMSE':0.12, 'included_operational_summary':True,
    'status':'complete', 'reason':''
})
stats.add_metadata('USGS:08072000:X', {
    'source':'USGS', 'station_id':'08072000',
    'component':'USGS relative water level', 'matched_count':10, 'RMSE':9.9,
    'included_operational_summary':False,
    'selected_sensor_for_summary':True, 'status':'excluded',
    'reason':'datum_or_variable_comparability'
})
history = pd.DataFrame({
    'component':['NOAA water level'] * 6,
    'median_RMSE':[0.10,0.11,0.12,0.13,0.14,0.15],
})
with tempfile.TemporaryDirectory() as temporary_directory:
    result = stats.write_operational_outputs(
        temporary_directory,
        '2026-09-23',
        historical_summary=history,
        run_metadata={'branch':'update-validation-email','validation_version':'native-time-v1'},
    )
    paths = result['paths']
    for path in paths.values():
        assert path.exists() and path.stat().st_size > 0
    station = pd.read_csv(paths['station_results'])
    component = pd.read_csv(paths['component_summary'])
    failures = pd.read_csv(paths['failures'])
    summary = json.loads(paths['run_summary'].read_text())
    log_text = paths['validation_log'].read_text()
    assert len(station) == 2
    assert component.loc[component['component'].eq('NOAA water level'), 'matched_pairs'].iloc[0] == 12
    assert '08072000' in failures['station_id'].astype(str).str.zfill(8).tolist()
    assert summary['station_record_count'] == 2
    assert summary['failure_or_exclusion_count'] == 1
    assert 'NOAA water level: active=1, pairs=12' in log_text
    print('Created files:')
    for name, path in paths.items():
        print(f'  {name}: {path.name}')
print('PASS: operational validation output files are written correctly')
