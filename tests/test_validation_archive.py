"""Run with python tests/test_validation_archive.py without loading SCHISM."""
import sqlite3
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'baycast'))
from validation_archive import capture, update


def batch(day, error, name='A', n=12):
    times = pd.date_range(pd.Timestamp(day) - pd.Timedelta('2d'), periods=n, freq='2h')
    x = pd.Series(range(n), index=times)
    df = pd.DataFrame({'obs': x, 'mod': x+error, 'observation_time': times})
    return {('NOAA water level', 'NOAA', name, 'water level'): df}


with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / 'validation.sqlite'
    def run(day, b, version='1'):
        summary, _current = update(path, b, day, version)
        return summary.iloc[0]

    assert run('2026-01-05', {}).status == 'No data'
    assert run('2026-01-05', batch('2026-01-05', 2)).status == 'No history'
    run('2026-01-05', batch('2026-01-05', 3))
    with sqlite3.connect(path) as db:
        assert db.execute('SELECT COUNT(*) FROM matches').fetchone()[0] == 12
    assert run('2026-01-06', batch('2026-01-06', 40)).historical_count == 0
    row = run('2026-01-07', batch('2026-01-07', 4))
    assert row.historical_median == 3 and row.status == 'Short reference'
    assert run('2026-01-07', batch('2026-01-07', 1), '2').historical_count == 0
    changed = run('2026-01-08', batch('2026-01-08', 1, 'B'))
    assert changed.historical_count == 0 and changed.site_changes == '+B, -A'
    assert run('2026-01-09', batch('2026-01-09', 1, n=5)).active_stations == 0
    for day in pd.date_range('2026-02-01', periods=32):
        row = run(day, batch(day, 1, 'C'))
    assert row.status == 'Typical' and row.historical_count == 30
    b = batch('2026-04-01', 0)
    frame = next(iter(b.values())).assign(obs_x=1, obs_y=0, mod_x=-1, mod_y=0)
    k, data = capture({'component': 'NOAA currents', 'station_id': 'test',
                           'source': 'NOAA', 'sensor_depth': 2}, frame)
    summary, current = update(path, {k:data}, '2026-04-01','1')
    assert summary.iloc[2].median_RMSE == 2 and summary.iloc[1].median_RMSE == 0
    # Partial retries preserve omitted streams without counting stale data today.
    day = '2026-05-01'
    run(day, {**batch(day, 1), **batch(day, 3, 'B')})
    retry = run(day, batch(day, 2))
    assert retry.active_stations == 1 and retry.median_RMSE == 2
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM scores WHERE day='2026-04-29'").fetchone()[0] == 2
    day = '2026-05-02'
    partial = batch(day, 2, n=6)
    observations = next(iter(partial.values()))
    observations.iloc[0, 2] -= pd.Timedelta(minutes=6)
    assert run(day, partial).status == 'No data'
print('PASS archive')
