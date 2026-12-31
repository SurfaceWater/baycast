"""Offline discovery, screening, reporting and archive regression."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baycast import Simulation, daily_stations

times = pd.date_range('2026-12-19', periods=24, freq='2h')
values = np.arange(len(times), dtype=float)
sim = SimpleNamespace(time_now=pd.Timestamp('2026-12-21', tz='UTC'), bound_texas=(-98, -93, 25, 31),
                      nearest_node=lambda xy: [0], x=[-95], y=[29], bathy=[-2],
                      validate_wse_NOAA=list, validate_currents_NOAA=list,
                      outputs={'time': times, 'wse': np.zeros((24, 1)),
                                   'temperature': values[:, None, None],
                                   'salinity': values[:, None, None]})
roster = ['CBI_130', 'TCOON_031']


def get(url, **params):
    if 'allDatasets' in url:
        text = 'datasetID,minLongitude,minLatitude,maxTime\n,,,UTC\n' + ''.join(
            f'{site},-95,29,2026-12-20T12:00Z\n' for site in roster)
    elif '/info/' in url:
        text = ('Variable Name,Attribute Name,Value\nsea_surface_temperature_1,units,degree_Celsius\n'
                'sea_surface_temp_qc_1_agg,units,1\n')
    elif 'metadata' in url:
        return SimpleNamespace(json=lambda: {'features': [{
            'properties': {'id': 'series', 'monitoring_location_id': 'USGS-08067252',
                            'statistic_id': '00011', 'unit_of_measure': 'ppt', 'end': None,
                            'sublocation_identifier': 'Downstream of Barrier'},
            'geometry': {'coordinates': [-95, 29]}}]})
    elif 'continuous' in url:
        text = pd.DataFrame({'time': times, 'value': values, 'time_series_id': 'series',
                                 'approval_status': 'Provisional', 'qualifier': '', 'unit_of_measure': 'ppt'}).to_csv(index=False)
    else:
        text = 'time,sea_surface_temperature_1,sea_surface_temp_qc_1_agg\nUTC,degree_Celsius,1\n'
        text += ''.join(f'{t},{i+1},{4 if i == 0 else 1}\n' for i, t in enumerate(times))
    return SimpleNamespace(text=text)


with tempfile.TemporaryDirectory() as root, patch.object(daily_stations, 'get', get):
    sim._parentdir = sim._validation_dir = root
    with patch.dict('os.environ', BAYCAST_VALIDATION_ARCHIVE=str(Path(root) / 'test.db')):
        for expected in (1, 2, 1, 2):
            result = Simulation.validate(sim)
            assert all(v is not None for v in result.values()), result
            summary = sim.stats.archive_summary.set_index('component')
            assert summary.at['GCOOS temperature', 'active_stations'] == expected
            assert summary.at['USGS salinity', 'matched_pairs'] == 24
            assert sim.stats.df.at['USGS:series:salinity', 'provisional']
            assert sim.stats.df.at['GCOOS:CBI_130:temperature', 'matched_count'] == 23
            if expected == 1:
                roster.append('TCOON_999')
            else:
                roster.pop()
        with patch.object(daily_stations, 'gcoos', side_effect=TimeoutError('test outage')):
            result = Simulation.validate(sim)
            assert result['GCOOS'] is None and result['USGS salinity']
print('PASS daily discovery, QC, co-location, new and returning stations, partial outage')
