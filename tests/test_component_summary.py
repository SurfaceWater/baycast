#!/usr/bin/env python
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baycast.validation import Stats

stats = Stats()
rows = {
    'NOAA_A': {'component':'NOAA water level','station_id':'A','matched_count':10,'RMSE':0.10,'included_operational_summary':True},
    'NOAA_B': {'component':'NOAA water level','station_id':'B','matched_count':20,'RMSE':0.20,'included_operational_summary':True},
    'CUR_1': {'component':'NOAA currents','station_id':'C1','matched_count':6,'speed_RMSE':0.08,'vector_RMSE':0.12,'included_operational_summary':True},
    'GCOOS_TEMP_1': {'component':'GCOOS temperature','station_id':'WT1','matched_count':10,'RMSE':0.70,'included_operational_summary':True},
    'GCOOS_1': {'component':'GCOOS salinity','station_id':'W1','matched_count':12,'RMSE':4.5,'included_operational_summary':True},
}
for record_id, metadata in rows.items():
    stats.add_metadata(record_id, metadata)

history = pd.DataFrame({
    'component': ['NOAA water level'] * 8 + ['NOAA current speed'] * 8 + ['NOAA vector-current error'] * 8 + ['GCOOS temperature'] * 8 + ['GCOOS salinity'] * 8,
    'median_RMSE': [0.12,0.13,0.14,0.15,0.16,0.17,0.18,0.19] + [0.09,0.10,0.11,0.12,0.13,0.14,0.15,0.16] + [0.10,0.11,0.12,0.13,0.14,0.15,0.16,0.17] + [0.50,0.55,0.60,0.65,0.75,0.80,0.85,0.90] + [3.0,3.5,4.0,4.2,4.4,4.6,4.8,5.0]
})
summary = stats.build_component_summary(history)
print(summary.to_string(index=False))
indexed = summary.set_index('component')
assert indexed.at['NOAA water level','active_stations'] == 2
assert indexed.at['NOAA water level','matched_pairs'] == 30
assert np.isclose(indexed.at['NOAA water level','median_RMSE'], 0.15)
assert indexed.at['NOAA water level','status'] == 'Typical'
assert indexed.at['NOAA current speed','status'] == 'Low'
assert indexed.at['NOAA vector-current error','status'] == 'Typical'
assert indexed.at['GCOOS temperature','active_stations'] == 1
assert indexed.at['GCOOS temperature','matched_pairs'] == 10
assert np.isclose(indexed.at['GCOOS temperature','median_RMSE'], 0.70)
assert indexed.at['GCOOS temperature','status'] == 'Typical'
assert indexed.at['GCOOS salinity','status'] == 'Typical'
low, _, _, count = Stats.classify_component_RMSE(1.0, [2,3,4,5,6,7])
assert low == 'Low' and count == 6
no_data, _, _, _ = Stats.classify_component_RMSE(np.nan, [1,2,3,4,5,6])
assert no_data == 'No data'
print('PASS: component summaries and historical RMSE classifications are correct')
