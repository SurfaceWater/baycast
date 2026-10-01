#!/usr/bin/env python
"""Regression tests for native-time matching coverage metadata."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from baycast.validation import Stats

model_times = pd.to_datetime([
    "2026-09-20 00:00:00",
    "2026-09-20 02:00:00",
    "2026-09-20 04:00:00",
])
observation_times = pd.to_datetime([
    "2026-09-20 00:06:00",
    "2026-09-20 01:54:00",
    "2026-09-20 04:30:00",
])
model = pd.DataFrame({"TEST": [1.0, 2.0, 3.0]}, index=model_times)
observations = pd.DataFrame({"TEST": [1.1, 1.9, 9.0]}, index=observation_times)

matched = Stats.match_observations_to_model_times(
    "TEST", observations, model, tolerance="15min"
)
stats = Stats()
stats.calculate_1D_metrics("TEST", matched)
result = stats.df.loc["TEST"]

print("n_observed:", int(result["n_observed"]))
print("n_modeled:", int(result["n_modeled"]))
print("matched_count:", int(result["matched_count"]))
print("coverage_fraction:", result["coverage_fraction"])
print("matching_tolerance_minutes:", result["matching_tolerance_minutes"])
print("median_abs_time_difference_minutes:", result["median_abs_time_difference_minutes"])

assert int(result["n_observed"]) == 3
assert int(result["n_modeled"]) == 3
assert int(result["matched_count"]) == 2
assert np.isclose(result["coverage_fraction"], 2.0 / 3.0)
assert np.isclose(result["matching_tolerance_minutes"], 15.0)
assert np.isclose(result["median_abs_time_difference_minutes"], 6.0)
print("PASS: native-time coverage metadata are correct")
