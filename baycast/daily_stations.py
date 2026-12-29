"""Discover Texas surface feeds on every validation run. No static roster."""
from io import StringIO

import numpy as np
import pandas as pd
import requests

from . import config

ERDDAP = 'https://erddap.gcoos.org/erddap/'
USGS = 'https://api.waterdata.usgs.gov/ogcapi/v1/collections/'
FIELDS = {
    'temperature': ('sea_surface_temperature_1', 'sea_surface_temp_qc_1_agg', 'degree_Celsius'),
    'salinity': ('sea_water_practical_salinity_1', 'sal_qc_1_agg', '1e-3'),
}


def get(url, **params):
    try:
        response = requests.get(url, params=params, timeout=(8, 25))
    except (requests.Timeout, requests.ConnectionError):
        response = requests.get(url, params=params, timeout=(8, 25))
    response.raise_for_status()
    return response


def gcoos(start, end, bounds):
    catalog = get(ERDDAP + 'tabledap/allDatasets.csv?datasetID,minLongitude,minLatitude,minTime,maxTime')
    rows = pd.read_csv(StringIO(catalog.text), skiprows=[1])
    for row in rows.dropna(subset=['datasetID', 'maxTime']).itertuples():
        if not row.datasetID.startswith(('TCOON_', 'CBI_', 'UTMSI_')):
            continue
        if pd.to_datetime(row.maxTime, utc=True) < start:
            continue
        yield row.datasetID, row.minLongitude, row.minLatitude, row.datasetID


def usgs(start, end, bounds):
    left, right, bottom, top = bounds
    url = USGS + 'time-series-metadata/items'
    params = {'bbox': f'{left},{bottom},{right},{top}', 'parameter_code': '00480', 'limit': 1000, 'f': 'json'}
    while url:
        page = get(url, **params).json()
        for feature in page['features']:
            p = feature['properties']
            if p['statistic_id'] != '00011' or p['unit_of_measure'] != 'ppt':
                continue
            if p['end'] and pd.to_datetime(p['end'], utc=True) < start:
                continue
            station = p['monitoring_location_id']
            if station == 'USGS-08067252' and p['sublocation_identifier'] != 'Downstream of Barrier':
                continue
            x, y = feature['geometry']['coordinates'][:2]
            yield station, x, y, p['id']
        url = next((a['href'] for a in page.get('links', []) if a['rel'] == 'next'), None)
        params = {}


def observations(source, sensor, start, end):
    first, stop = (d.strftime('%Y-%m-%dT%H:%M:%SZ') for d in (start, end))
    if source == 'USGS':
        response = get(USGS + 'continuous/items', time_series_id=sensor, parameter_code='00480',
                       time=f'{first}/{stop}', limit=50000, f='csv')
        df = pd.read_csv(StringIO(response.text))
        ok = (df.qualifier.isna() & df.approval_status.isin(['Approved', 'Provisional'])
              & df.unit_of_measure.eq('ppt') & df.time_series_id.eq(sensor))
        yield 'salinity', df.time[ok], df.value[ok], bool(df.approval_status[ok].eq('Provisional').any())
        return

    info = pd.read_csv(StringIO(get(ERDDAP + f'info/{sensor}/index.csv').text))
    units = info[info['Attribute Name'] == 'units'].set_index('Variable Name').Value
    fields = {k: (v, q) for k, (v, q, unit) in FIELDS.items()
              if units.get(v) == unit and q in info['Variable Name'].values}
    if not fields:
        raise ValueError('No supported surface variable with QC and expected units')
    columns = ','.join(['time'] + [name for pair in fields.values() for name in pair])
    try:
        response = get(ERDDAP + f'tabledap/{sensor}.csv?{columns}&time>={first}&time<{stop}')
    except requests.HTTPError as error:
        if error.response.status_code == 404 and 'no matching results' in error.response.text.lower():
            return
        raise
    df = pd.read_csv(StringIO(response.text), skiprows=[1])
    for variable, (value, qc) in fields.items():
        ok = df[qc].eq(1)
        yield variable, df.time[ok], df[value][ok], False


def hourly(stamps, values, start, end):
    obs = pd.Series(pd.to_numeric(values, errors='coerce').to_numpy(),
                    index=pd.to_datetime(stamps, utc=True))
    obs = obs[(obs.index >= start) & (obs.index < end)].dropna()
    obs = obs[~obs.index.duplicated()]
    obs = obs.groupby(obs.index.floor('h')).mean()
    obs.index = pd.to_datetime(obs.index, utc=True).tz_localize(None)
    return obs


def validate(sim, source):
    end = pd.to_datetime(sim.time_now, utc=True).normalize()
    start = end - pd.Timedelta(days=2)
    times = pd.to_datetime(sim.outputs['time'], utc=True).tz_localize(None)
    left, right, bottom, top = sim.bound_texas
    discover = gcoos if source == 'GCOOS' else usgs
    accepted = []
    for station, x, y, sensor in discover(end - pd.Timedelta(days=14), end, sim.bound_texas):
        if station in config.exclude_gages or not (left <= x <= right and bottom <= y <= top):
            continue
        try:
            idx = sim.nearest_node([[x, y]])[0]
            if np.hypot((sim.x[idx] - x) * 98000, (sim.y[idx] - y) * 111000) > 500:
                continue
            feeds = list(observations(source, sensor, start, end))
            if not feeds:
                sim.stats.add_metadata(f'{source}:{sensor}', {
                    'source': source, 'station_id': station, 'status': 'no data',
                    'reason': 'No observations in the verification window',
                    'included_operational_summary': False})
            for variable, stamps, values, provisional in feeds:
                key = f'{source}:{sensor}:{variable}'
                obs = hourly(stamps, values, start, end)
                wet = np.asarray(sim.outputs['wse'][:, idx]) > sim.bathy[idx]
                model = np.where(wet, sim.outputs[variable][:, idx, -1], np.nan)
                pairs = sim.stats.match_observations_to_model_times(
                    key, obs.to_frame(key), pd.DataFrame({key: model}, index=times), '0min')
                enough = len(pairs) >= 6
                sim.stats.add_metadata(key, {
                    'source': source, 'station_id': station, 'sensor_code': sensor, 'x': x, 'y': y,
                    'component': f'{source} {variable}', 'variable': variable, 'model_layer': -1,
                    'provisional': provisional, 'included_operational_summary': enough,
                    'status': 'matched' if enough else 'excluded',
                    'reason': '' if enough else 'Fewer than six matched hours'})
                if enough:
                    sim.stats.calculate_1D_metrics(key, pairs)
                    accepted.append(key)
                else:
                    sim.stats.calculate_match_metadata(key, pairs)
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
            sim.stats.add_metadata(f'{source}:{sensor}', {
                'source': source, 'station_id': station, 'status': 'failed', 'reason': str(error),
                'included_operational_summary': False})
    return accepted
