"""Persistent UTC verification windows for the daily forecast driver."""
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = {
    'NOAA water level': ('NOAA water level',),
    'NOAA currents': ('NOAA current speed', 'NOAA vector-current error'),
    'GCOOS temperature': ('GCOOS temperature',),
    'USGS salinity': ('USGS salinity',),
    'GCOOS salinity': ('GCOOS salinity',),
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS stations (
    component TEXT, source TEXT, station TEXT, layer TEXT, lon REAL, lat REAL,
    PRIMARY KEY(component, source, station, layer)
);
CREATE TABLE IF NOT EXISTS replayed (
    component TEXT, source TEXT, station TEXT, layer TEXT, day TEXT, files TEXT,
    PRIMARY KEY(component, source, station, layer, day)
);
CREATE TABLE IF NOT EXISTS matches (
    version TEXT, issue TEXT, component TEXT, source TEXT, station TEXT,
    layer TEXT, model_time TEXT, observation_time TEXT,
    obs REAL, mod REAL, obs_x REAL, obs_y REAL, mod_x REAL, mod_y REAL,
    PRIMARY KEY(version, issue, component, source, station, layer, model_time)
);
CREATE TABLE IF NOT EXISTS scores (
    version TEXT, issue TEXT, day TEXT, metric TEXT, source TEXT,
    station TEXT, layer TEXT, pairs INTEGER, rmse REAL, r2 REAL,
    PRIMARY KEY(version, issue, metric, source, station, layer)
);
CREATE INDEX IF NOT EXISTS score_days ON scores(version, day);
"""


def capture(metadata, matched):
    """Copy at match time because two GCOOS variables can share a record ID."""
    component = metadata.get('component')
    if component not in METRICS or matched.empty:
        return None
    included = metadata.get('included_operational_summary', True)
    if pd.notna(included) and not included:
        return None
    layer = 'surface'
    if component == 'NOAA currents':
        depth = metadata.get('sensor_depth')
        layer = 'depth average' if pd.isna(depth) else f'{depth} m below surface'
    elif component == 'USGS salinity':
        layer = str(metadata['sensor_code'])
    elif component == 'NOAA water level':
        layer = 'water level'
    key = (component, str(metadata['source']), str(metadata['station_id']), layer)
    frame = matched.copy()
    frame.attrs['location'] = (metadata.get('x'), metadata.get('y'))
    return key, frame


def _rows(batches, version, issue, end):
    start = end - pd.Timedelta(days=2)
    pairs, scores = [], []
    for (component, source, station, layer), frame in batches.items():
        vector = component == 'NOAA currents'
        columns = ['obs', 'mod', 'obs_x', 'obs_y', 'mod_x', 'mod_y']
        data = frame.reindex(columns=columns).apply(pd.to_numeric, errors='coerce')
        data['observed'] = pd.to_datetime(frame.observation_time, utc=True)
        data.index = pd.to_datetime(frame.index, utc=True)
        data = data.loc[(data.index >= start) & (data.index < end)
                        & (data.observed >= start) & (data.observed < end)]
        data = data.replace([np.inf, -np.inf], np.nan).dropna(
            subset=columns if vector else columns[:2])
        data = data[~data.index.duplicated(keep='last')]
        for r in data.itertuples():
            pairs.append((version, issue, component, source, station, layer,
                          r.Index.isoformat(), r.observed.isoformat(), *r[1:7]))
        if len(data) < 6:
            continue
        r2 = None
        if data.obs.nunique() > 1 and data['mod'].nunique() > 1:
            r2 = float(data.obs.corr(data['mod']) ** 2)
        errors = [(data.obs - data['mod']) ** 2]
        if vector:
            errors.append((data.obs_x - data.mod_x) ** 2 +
                          (data.obs_y - data.mod_y) ** 2)
        for metric, squared in zip(METRICS[component], errors):
            scores.append((version, issue, str(start.date()), metric, source,
                           station, layer, len(data), float(np.sqrt(squared.mean())), r2))
    return pairs, scores


def _summary(current, past, previous):
    rows = []
    keys = ['source', 'station', 'layer']
    for metric in sum(METRICS.values(), ()):
        active = current[current.metric == metric]
        prior = previous[previous.metric == metric]
        history = past[past.metric == metric].merge(active[keys], on=keys)
        # One score per station and verification day, even with multiple cycles.
        history = history.sort_values('issue').drop_duplicates(['day'] + keys, keep='last')
        # Co-located temperature feeds at Seadrift count as one physical site.
        def sites(frame):
            return frame.station.replace({'CBI_130': 'TCOON_031'})
        by_site = history.groupby(['day', sites(history)]).rmse.median()
        daily = by_site.groupby(level=0).agg(['count', 'median'])
        site_scores = active.groupby(sites(active)).rmse.median()
        values = daily.loc[daily['count'] >= np.ceil(len(site_scores) / 2), 'median']
        q1, median, q3 = values.quantile([.25, .5, .75])
        score = site_scores.median() if len(active) else np.nan
        if not len(active):
            status = 'No data'
        elif not len(values):
            status = 'No history'
        elif len(values) < 30:
            status = 'Short reference'
        else:
            status = 'Low' if score < q1 else 'High' if score > q3 else 'Typical'
        changes = ''
        if len(previous):
            before, after = set(sites(prior)), set(site_scores.index)
            changes = ', '.join(['+' + name for name in sorted(after - before)] +
                                ['-' + name for name in sorted(before - after)])
        rows.append({'component': metric, 'active_stations': len(site_scores), 'site_changes': changes,
                         'matched_pairs': int(active.pairs.sum()), 'median_RMSE': score,
                         'historical_count': len(values), 'historical_p25': q1,
                         'historical_median': median, 'historical_p75': q3, 'status': status,
                         'reference_start': values.index.min() if len(values) else '',
                         'reference_end': str((pd.Timestamp(values.index.max()) +
                                            pd.Timedelta(days=1)).date()) if len(values) else ''})
    return pd.DataFrame(rows)


def update(path, batches, issue_time, model_version):
    """Atomically replace one cycle and compare only earlier, disjoint windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = pd.to_datetime(issue_time, utc=True)
    issue = now.isoformat(timespec='microseconds')
    version = f'{model_version}/native-48h-v1'
    pairs, scores = _rows(batches, version, issue, now.normalize())
    cutoff = str((now.normalize() - pd.Timedelta(days=4)).date())
    with closing(sqlite3.connect(path, timeout=30)) as db, db:
        db.executescript(SCHEMA)
        db.execute('BEGIN IMMEDIATE')
        for key, frame in batches.items():
            xy = frame.attrs.get('location', (None, None))
            if all(pd.notna(value) for value in xy):
                db.execute('INSERT OR REPLACE INTO stations VALUES (?,?,?,?,?,?)',
                           (*key, *map(float, xy)))
        if pairs:
            # A partial retry must not remove a different provider's observations.
            streams = {p[:6] for p in pairs}
            db.executemany(
                'DELETE FROM matches WHERE version=? AND issue=? AND component=? '
                'AND source=? AND station=? AND layer=?', streams)
            db.executemany(
                'DELETE FROM scores WHERE version=? AND issue=? AND metric=? '
                'AND source=? AND station=? AND layer=?',
                [(v, t, metric, src, station, layer)
                 for v, t, component, src, station, layer in streams
                 for metric in METRICS[component]])
            db.executemany('INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)', pairs)
            db.executemany('INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?,?)', scores)
        columns = [r[1] for r in db.execute('PRAGMA table_info(scores)')]
        current = pd.DataFrame(scores, columns=columns)
        past = pd.read_sql_query('SELECT * FROM scores WHERE version=? AND day<=?',
                                 db, params=(version, cutoff))
        yesterday = str((now.normalize() - pd.Timedelta(days=3)).date())
        previous = pd.read_sql_query(
            "SELECT metric, station FROM scores WHERE version=? AND day=? AND issue NOT LIKE '!%'",
            db, params=(version, yesterday))
        return _summary(current, past, previous), current
