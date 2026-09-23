#!/usr/bin/env python
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baycast.validation import Stats, Validation
model_times = pd.to_datetime(['2026-09-20 00:00:00','2026-09-20 02:00:00','2026-09-20 04:00:00'])
obs_times = pd.to_datetime(['2026-09-20 00:05:00','2026-09-20 01:55:00','2026-09-20 04:20:00'])
model = pd.DataFrame({'ST_u_avg':[1.,2.,3.],'ST_v_avg':[0.,1.,0.]}, index=model_times)
obs = pd.DataFrame({'ST_u_avg':[1.1,1.8,9.],'ST_v_avg':[0.1,1.2,9.],'ST_u_max':[1.5,2.5,10.],'ST_v_max':[0.5,1.5,10.],'ST_u_min':[0.5,1.5,8.],'ST_v_min':[-0.5,0.5,8.],'ST_u_var':[0.1,0.2,0.3],'ST_v_var':[0.1,0.2,0.3]}, index=obs_times)
matched = Stats.match_vector_observations_to_model_times('ST_u_avg','ST_v_avg',obs,model,tolerance='15min',upper_x=obs['ST_u_max'],upper_y=obs['ST_v_max'],lower_x=obs['ST_u_min'],lower_y=obs['ST_v_min'],var_x=obs['ST_u_var'],var_y=obs['ST_v_var'])
assert len(matched) == 2
assert list(matched.index) == list(model_times[:2])
assert np.allclose(matched['time_difference_minutes'], [5.,5.])
assert all(c in matched.columns for c in ['obs','mod','upper','lower','var'])
stats = Stats(); stats.calculate_1D_metrics('ST', matched); stats.calculate_2D_metrics('ST', matched)
assert int(stats.df.at['ST','matched_count']) == 2
assert np.isfinite(stats.df.at['ST','speed_RMSE'])
assert np.isfinite(stats.df.at['ST','vector_RMSE'])
assert Validation.matching_tolerances['NOAA currents'] == '15min'
source = (ROOT/'baycast'/'validation.py').read_text(); block = source[source.index('    def validate_currents_NOAA'):source.index('    def validate_salinity_WDFT')]
assert 'match_vector_observations_to_model_times' in block
assert 'prepare_2D_timeseries(' not in block
assert "'component': 'NOAA currents'" in block
print('PASS: NOAA currents use native-time vector matching with separate speed and vector RMSE')
