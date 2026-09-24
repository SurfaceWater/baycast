import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from shapely.geometry import Point

from baycast.data_sources import USGS


class TestUSGSWaterDataForcing(unittest.TestCase):
    def setUp(self):
        self.original_simulation = getattr(USGS, "simulation", None)
        USGS.simulation = SimpleNamespace(
            time_start=pd.Timestamp("2026-09-01 00:00:00"),
            time_end=pd.Timestamp("2026-09-02 00:00:00"),
            time_now=pd.Timestamp("2026-09-02 00:00:00"),
            simulation_mode="hindcast",
            verbose=False,
            _datadir=".",
        )

    def tearDown(self):
        USGS.simulation = self.original_simulation

    @patch("baycast.data_sources.waterdata.get_monitoring_locations")
    def test_station_coordinates_use_shapely_point(self, mock_get_locations):
        station_info = pd.DataFrame(
            {
                "monitoring_location_id": ["USGS-08158000"],
                "geometry": [Point(-97.68005555555555, 30.24613888888889)],
            }
        )
        mock_get_locations.return_value = (station_info, object())

        latitude, longitude = USGS.get_station_coordinates("08158000")

        self.assertAlmostEqual(latitude, 30.24613888888889)
        self.assertAlmostEqual(longitude, -97.68005555555555)
        mock_get_locations.assert_called_once_with(
            monitoring_location_id="USGS-08158000",
            skip_geometry=False,
        )

    @patch("baycast.data_sources.waterdata.get_continuous")
    def test_temperature_uses_first_time_series_only(self, mock_get_continuous):
        times = pd.to_datetime(
            [
                "2026-08-29T00:00:00Z",
                "2026-08-29T12:00:00Z",
                "2026-08-30T00:00:00Z",
                "2026-08-30T12:00:00Z",
            ],
            utc=True,
        )

        first = pd.DataFrame(
            {
                "time_series_id": ["first"] * 4,
                "time": times,
                "value": [30.0, 32.0, 28.0, 30.0],
            }
        )
        second = pd.DataFrame(
            {
                "time_series_id": ["second"] * 4,
                "time": times,
                "value": [10.0, 10.0, 10.0, 10.0],
            }
        )
        mock_get_continuous.return_value = (
            pd.concat([first, second], ignore_index=True),
            object(),
        )

        temperatures = USGS._get_temp(
            IDs=["08067252"],
            save=False,
            output=True,
        )

        self.assertAlmostEqual(
            temperatures.loc[pd.Timestamp("2026-08-29"), "08067252"],
            31.0,
        )
        self.assertAlmostEqual(
            temperatures.loc[pd.Timestamp("2026-08-30"), "08067252"],
            29.0,
        )
        self.assertNotAlmostEqual(
            temperatures.loc[pd.Timestamp("2026-08-29"), "08067252"],
            20.5,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
