#!/usr/bin/env python
"""Synthetic regression test for BAYCAST validation metric additions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Always import BAYCAST from this repository, not another checkout on PYTHONPATH.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from baycast.validation import Stats


def main():
    times = pd.date_range(
        "2026-09-20 00:00:00",
        periods=3,
        freq="2h",
    )

    test_data = pd.DataFrame(
        {
            "obs_x": [1.0, 2.0, 3.0],
            "obs_y": [0.0, 0.0, 0.0],
            "mod_x": [2.0, 3.0, 4.0],
            "mod_y": [0.0, 0.0, 0.0],
        },
        index=times,
    )

    test_data["obs"] = np.sqrt(
        test_data["obs_x"] ** 2 + test_data["obs_y"] ** 2
    )
    test_data["mod"] = np.sqrt(
        test_data["mod_x"] ** 2 + test_data["mod_y"] ** 2
    )
    test_data["upper"] = test_data["obs"] + 2.0
    test_data["lower"] = test_data["obs"] - 2.0

    stats = Stats()
    stats.calculate_1D_metrics("TEST_CURRENT", test_data)
    stats.calculate_2D_metrics("TEST_CURRENT", test_data)
    result = stats.df.loc["TEST_CURRENT"]

    print("baycast source:", sys.modules["baycast"].__file__)
    print("matched_count:", int(result["matched_count"]))
    print("overlap_start:", result["overlap_start"])
    print("overlap_end:", result["overlap_end"])
    print("RMSE:", result["RMSE"])
    print("speed_RMSE:", result["speed_RMSE"])
    print("vector_RMSE:", result["vector_RMSE"])

    assert REPOSITORY_ROOT in Path(sys.modules["baycast"].__file__).parents
    assert int(result["matched_count"]) == 3
    assert result["overlap_start"] == times[0]
    assert result["overlap_end"] == times[-1]
    assert np.isclose(result["RMSE"], 1.0)
    assert np.isclose(result["speed_RMSE"], 1.0)
    assert np.isclose(result["vector_RMSE"], 1.0)

    print("PASS: match metadata and current RMSE metrics are correct")


if __name__ == "__main__":
    main()
