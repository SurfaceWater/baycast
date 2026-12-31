"""Replay station history outside the forecast job. Run python -m baycast.backfill --help."""
import argparse
import logging
import os
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xarray as xr

from . import config, daily_stations
from .data_sources import NOAA
from .validation import Stats
from .validation_archive import METRICS, SCHEMA, _rows

DAY = pd.Timedelta(days=1)


def files_for(files, key, day):
    component, _, _, layer = key
    paths = files.get(day, {})
    hydro = paths.get('hydro_2D_surf') or paths.get('hydro_3D') or paths.get('hydro_2D_depth')
    if component == 'NOAA water level':
        return (hydro,)
    if component == 'NOAA currents':
        depth = paths.get('hydro_2D_depth') if layer == 'depth average' else None
        return (depth or paths.get('hydro_3D'),)
    return (paths.get('chem_2D_surf') or paths.get('chem_3D'), hydro)


def sample(ds, key, xy, cache):
    component, _, station, layer = key
    if 'grid' not in cache:
        cache['grid'] = ds.lon.values, ds.lat.values
    lon, lat = cache['grid']
    if xy not in cache:
        distance = np.hypot((lon - xy[0]) * 98000, (lat - xy[1]) * 111000)
        cache[xy] = int(distance.argmin())
    i = cache[xy]
    if component.startswith('NOAA'):
        limit = .01 if component == 'NOAA currents' else .02
        if np.hypot(lon[i] - xy[0], lat[i] - xy[1]) > limit:
            return None
    elif np.hypot((lon[i] - xy[0]) * 98000, (lat[i] - xy[1]) * 111000) > 500:
        return None
    node = ds.isel(node=i)
    index = pd.to_datetime(ds.time.values)
    if component == 'NOAA currents':
        u, v = node.u.values, node.v.values
        if u.ndim == 2:
            sigma = node.sigma.values
            if layer == 'depth average':
                u, v = (np.trapezoid(np.nan_to_num(a), sigma, axis=-1) for a in (u, v))
            else:
                level = float(node.wse.mean())
                z = level + max(level - float(node.bathy), 0) * sigma
                k = np.nanargmin(abs(z + float(layer.split()[0])))
                u, v = u[:, k], v[:, k]
        return pd.DataFrame({station+'_u_avg': u, station+'_v_avg': v}, index=index)
    variable = 'wse' if component == 'NOAA water level' else component.split()[-1]
    values = node[variable].values
    if values.ndim == 2:
        values = values[:, -1]
    if variable != 'wse':
        values = np.where(node.wse.values > node.bathy.values, values, np.nan)
    return pd.DataFrame({station: values}, index=index)


def match(key, model, start, end):
    component, source, station, layer = key
    if source == 'NOAA':
        sim = SimpleNamespace(simulation_mode='hindcast', time_start=start, time_end=end, verbose=False)
        if component == 'NOAA currents':
            obs = NOAA.get_dataset('currents', sim, IDs=[station], save=False, output=True)
            return Stats.match_vector_observations_to_model_times(
                station+'_u_avg', station+'_v_avg', obs, model, '15min')
        obs = NOAA.get_dataset('waterlevels', sim, IDs=[station], save=False, output=True,
                               freq='6 min', fill=False)
        return Stats.match_observations_to_model_times(station, obs, model, '15min')
    sensor = layer if source == 'USGS' else station
    for var, stamps, values, _ in daily_stations.observations(source, sensor, start, end):
        if component == f'{source} {var}':
            obs = daily_stations.hourly(stamps, values, start, end)
            return Stats.match_observations_to_model_times(station, obs.to_frame(station), model, '0min')
    return pd.DataFrame()


def read_day(paths, roster):
    with xr.open_dataset(paths[0]) as ds, xr.open_dataset(paths[-1]) as water:
        version = ds.attrs['model_version']
        if version != water.attrs['model_version']:
            raise ValueError('Different model versions in paired products')
        if len(paths) > 1:
            for name in ('lon', 'lat', 'time'):
                if not np.array_equal(ds[name].values, water[name].values):
                    raise ValueError('Product coordinates or times differ')
            ds = ds.assign(wse=water.wse, bathy=water.bathy)
        cache = {}
        return version, {key: sample(ds, key, xy, cache) for key, xy in roster.items()}


def save(db, key, day, version, frame, stamp):
    component, source, station, layer = key
    issue = '!archive-' + str(day.date())  # Sort before live issues so live scores win.
    version = f'{version}/native-48h-v1'
    _, scores = _rows({key: frame}, version, issue, day + 2 * DAY)
    with db:
        db.executemany('DELETE FROM scores WHERE issue=? AND metric=? AND source=? '
                       'AND station=? AND layer=?',
                       [(issue, m, source, station, layer) for m in METRICS[component]])
        db.executemany('INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?,?)', scores)
        db.execute('INSERT OR REPLACE INTO replayed VALUES (?,?,?,?,?,?)',
                   (*key, str(day.date()), stamp))


def run(db, root, cutoff, refresh=False):
    files = defaultdict(dict)
    for path in sorted(root.rglob('*.nc')):
        product, _, date = path.stem.rpartition('_')
        if product in {'hydro_2D_surf', 'hydro_2D_depth', 'hydro_3D', 'chem_2D_surf', 'chem_3D'}:
            day = pd.to_datetime(date, format='%Y%m%d', errors='coerce', utc=True)
            if day < cutoff:
                files[day][product] = path
    if not files:
        raise ValueError(f'No earlier BAYCAST products under {root}')
    roster = {tuple(r[:4]): tuple(r[4:]) for r in db.execute('SELECT * FROM stations')}
    done = {} if refresh else {tuple(r[:5]): r[5] for r in db.execute('SELECT * FROM replayed')}
    stamps = {p: (str(p), p.stat().st_mtime_ns) for paths in files.values() for p in paths.values()}
    errors = 0
    # Recheck empty periods monthly for late releases without refetching years of gaps daily.
    empty = 'empty-' + cutoff.strftime('%Y-%m') + ':'
    # Bound provider request lengths and carry the following day across block boundaries.
    blocks = defaultdict(list)
    for day in sorted(files, reverse=True):
        if day + DAY in files:
            blocks[day.toordinal() // 24].append(day)
    for days in blocks.values():
        jobs, needed = defaultdict(dict), defaultdict(dict)
        for key, xy in roster.items():
            for day in days:
                paths = [files_for(files, key, d) for d in (day, day + DAY)]
                if not all(all(parts) for parts in paths):
                    continue
                stamp = repr((xy, [stamps[p] for parts in paths for p in parts]))
                if done.get((*key, str(day.date()))) not in (stamp, empty + stamp):
                    jobs[key][day] = stamp
                    for parts in paths:
                        needed[parts][key] = xy
        models = defaultdict(dict)
        for paths, sites in needed.items():
            try:
                version, frames = read_day(paths, sites)
                day = pd.Timestamp(paths[0].stem[-8:], tz='UTC')
                for key, frame in frames.items():
                    if frame is not None:
                        models[key][day] = (version, frame)
            except Exception:
                logging.exception('Could not sample %s', paths)
                errors += 1
        for key, subset in jobs.items():
            try:
                data = models[key]
                if not data:
                    continue
                model = pd.concat([frame for _, frame in data.values()]).sort_index()
                paired = match(key, model, min(data), max(data) + DAY)
                for day, stamp in subset.items():
                    if day not in data or day + DAY not in data:
                        continue
                    version = data[day][0]
                    start = day.tz_localize(None)
                    frame = paired if paired.empty else paired[
                        (paired.index >= start) & (paired.index < start + 2 * DAY)]
                    if version != data[day + DAY][0] or frame.empty or frame.index.normalize().nunique() < 2:
                        with db:
                            db.execute('INSERT OR REPLACE INTO replayed VALUES (?,?,?,?,?,?)',
                                       (*key, str(day.date()), empty + stamp))
                        continue
                    save(db, key, day, version, frame, stamp)
            except Exception:
                logging.exception('Retry pending for %s near %s', key, days[0])
                errors += 1
    print(f'{len(roster)} registered series, {len(files)} archive dates, {errors} errors')
    return errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Directory containing archived NetCDF products')
    parser.add_argument('--refresh', action='store_true', help='Revisit completed windows')
    parser.add_argument('--database', default=os.getenv('BAYCAST_VALIDATION_ARCHIVE',
                        str(Path(config._parentdir) / 'outputs/validation-history.sqlite3')))
    args = parser.parse_args()
    if not Path(args.database).is_file():
        parser.error('Run daily validation first and point --database to its SQLite file.')
    with closing(sqlite3.connect(args.database, timeout=30)) as db:
        db.executescript(SCHEMA)
        raise SystemExit(bool(run(db, args.root, pd.Timestamp.now('UTC').normalize() - 2*DAY, args.refresh)))
