"""Exercise discovery, archived NetCDF matching, gaps, retries and version isolation."""
import sqlite3
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baycast import backfill
from baycast.validation_archive import capture, update

times = pd.date_range('2010-09-02', periods=84, freq='2h')
values = np.arange(len(times), dtype=float)
issue = pd.Timestamp('2026-12-21', tz='UTC')
today = pd.date_range('2026-12-19', periods=24, freq='2h')
frame = pd.DataFrame({'observation_time': today, 'obs': values[:24], 'mod': values[:24]}, index=today)


def stream(station):
    return capture({'component': 'GCOOS temperature', 'source': 'GCOOS',
                    'station_id': station, 'x': -95, 'y': 29}, frame)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    path = root / 'archive.db'
    for d in (0, 1, 2, 4, 5, 6):
        t = times[d*12:(d+1)*12]
        data = xr.Dataset(coords={'time': t, 'lon': ('node', [-95.]), 'lat': ('node', [29.])},
                          attrs={'model_version': 'v1' if d < 5 else 'v2'})
        data['temperature'] = (('time', 'node'), values[d*12:(d+1)*12, None] + 2)
        data['wse'] = (('time', 'node'), np.ones((12, 1)))
        data['bathy'] = ('node', [-2.])
        for product in ('chem', 'hydro'):
            data.to_netcdf(root / f'{product}_2D_surf_{t[0]:%Y%m%d}.nc')
    batches = dict([stream('CBI_101')])
    update(path, batches, issue, 'v1')
    feed = [('temperature', pd.Series(times), pd.Series(values), False)]
    with sqlite3.connect(path) as db, patch.object(backfill.daily_stations, 'observations', return_value=feed):
        for n in [1, 2, 2]:
            assert not backfill.run(db, root, issue)
            assert db.execute("SELECT COUNT(*) FROM scores WHERE issue LIKE '!%'").fetchone()[0] == n*3
            batches.update([stream('CBI_102')])
            summary, _ = update(path, batches, issue, 'v1')
            row = summary.set_index('component').loc['GCOOS temperature']
            assert row.historical_count == 2 and row.historical_median == 2
            assert row.reference_start == '2010-09-02'
        db.execute("UPDATE scores SET rmse=7,issue='2010-09-04' WHERE day='2010-09-02'")
        db.commit()
        assert not backfill.run(db, root, issue, refresh=True)
        summary, _ = update(path, batches, issue, 'v1')
        row = summary.set_index('component').loc['GCOOS temperature']
        assert row.historical_count == 2 and row.historical_median == 4.5
    db.close()
print('PASS full archive, new stations, gaps, version boundaries, retries and live precedence')
