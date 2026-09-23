#!/usr/bin/env python
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))
from baycast.validation import Stats

model_times = pd.to_datetime(['2026-09-20 00:00:00','2026-09-20 02:00:00','2026-09-20 04:00:00'])
observation_times = pd.to_datetime(['2026-09-20 00:06:00','2026-09-20 01:54:00','2026-09-20 04:30:00'])
model = pd.DataFrame({'TEST': [1.0, 2.0, 3.0]}, index=model_times)
observations = pd.DataFrame({'TEST': [1.1, 1.9, 9.0]}, index=observation_times)
matched = Stats.match_observations_to_model_times('TEST', observations, model, tolerance='15min')
print(matched)
assert list(matched.index) == list(model_times[:2])
assert np.allclose(matched['obs'], [1.1, 1.9])
assert np.allclose(matched['mod'], [1.0, 2.0])
assert np.allclose(matched['time_difference_minutes'], [6.0, 6.0])
assert model_times[2] not in matched.index
print('PASS: observations match native model times without interpolation')
