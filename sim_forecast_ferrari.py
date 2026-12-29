#!/usr/bin/env python
"""
Script prepares TEXAS BAYCAST simulation
"""
import os
import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
import baycast
import shutil
import xarray as xr
import glob
import pandas as pd

#------------------------------------------------------------------------------
# Initialize simulation object
#------------------------------------------------------------------------------
sim = baycast.Simulation()

#------------------------------------------------------------------------------
# Directory management
#------------------------------------------------------------------------------
sim.initialize_dir(True)

#------------------------------------------------------------------------------
# Download all forcings
#------------------------------------------------------------------------------
sim.get_forcings()

#_,u,i = sim.fluvial.sort_gage_IDs('gage_IDs')
#baycast.USGS.get_dataset('streamflow', sim, IDs=u)
#baycast.IBWC.get_dataset('streamflow', sim, IDs=i)
#n,u,_ = sim.fluvial.sort_gage_IDs('temp_IDs')
#baycast.NOAA.get_dataset('temperature', sim, IDs=n)
#baycast.USGS.get_dataset('temperature', sim, IDs=u)

#baycast.GFS.get_dataset('meteorology', sim)

#baycast.HYCOM.get_dataset('ocean', sim)

#------------------------------------------------------------------------------
# Prepare model
#------------------------------------------------------------------------------
sim.preprocess()

#------------------------------------------------------------------------------
# Run the model
#------------------------------------------------------------------------------
sim.run()

#------------------------------------------------------------------------------
# Backup outputs
#------------------------------------------------------------------------------
sim.postprocess()

# Copy output products to archive folder
output_files = glob.glob(os.path.join(sim._outdir,'*_*D_*0*.nc'))
dst = os.path.join(sim._parentdir,'outputs','Best_Collection')
for src in output_files:
    shutil.copy2(src, dst)

# Copy hotstart files to collection folder
if sim.hotstart_merge_successful:
    hotstart_files = glob.glob(os.path.join(sim._outdir,'hotstart_*.nc'))
    dst = os.path.join(sim._parentdir,'outputs','Hotstart_Collection')
    for src in hotstart_files:
        shutil.copy2(src, dst)

try:
    sim.write_recent()
except:
    print('Failed to write recent')
    pass

#------------------------------------------------------------------------------
# Validate model
#------------------------------------------------------------------------------
sim.load_outputs()
validation_results = sim.validate()
archive_path = sim.stats.archive_path
archive_summary = sim.stats.archive_summary
archive_error = sim.stats.archive_error
if archive_summary is not None:
    window_scores = sim.stats.window_scores

validation_outputs = sim.stats.write_operational_outputs(
    validation_dir=sim._validation_dir,
    run_date=sim.time_now,
    archive_summary=archive_summary,
    run_metadata={
        'simulation_status': 'COMPLETE',
        'validation_version': 'native-48h-v1' if archive_summary is not None else 'native-time-v1',
        'archive_path': archive_path,
        'archive_error': archive_error,
        'model_version': baycast.__version__,
        'issue_utc': sim.time_now,
        'validation_results': {
            component: ('failed' if station_ids is None else 'complete')
            for component, station_ids in validation_results.items()
        },
    },
)
component_summary = validation_outputs['component_summary']
station_results = validation_outputs['station_results']

#------------------------------------------------------------------------------
# Send status email
#------------------------------------------------------------------------------
try:
    import yagmail

    component_statuses = set(component_summary['status'].astype(str))
    validation_failed = archive_error is not None or any(
        station_ids is None for station_ids in validation_results.values()
    )
    failures = station_results.get('status', pd.Series(dtype=str)).eq('failed').sum()
    if validation_failed or failures:
        overall_status = 'RED'
        validation_status = 'PARTIAL'
    elif component_statuses.intersection({'High', 'No data', 'No history', 'Short reference'}):
        overall_status = 'YELLOW'
        validation_status = 'COMPLETE WITH REVIEW ITEMS'
    else:
        overall_status = 'GREEN'
        validation_status = 'COMPLETE'

    if archive_summary is not None:
        eligible = window_scores[window_scores.metric == 'NOAA water level'].rename(
            columns={'station': 'station_id', 'pairs': 'matched_count', 'r2': 'R2',
                     'rmse': 'RMSE', 'metric': 'component'})
    else:
        eligible = station_results[station_results.get(
            'component', pd.Series('', index=station_results.index)
        ).eq('NOAA water level')].copy()
    included = eligible.get(
        'included_operational_summary',
        pd.Series(True, index=eligible.index),
    ).fillna(True).astype(bool)
    matched = pd.to_numeric(
        eligible.get('matched_count', pd.Series(0, index=eligible.index)),
        errors='coerce',
    ).fillna(0)
    r_squared = pd.to_numeric(
        eligible.get('R2', pd.Series(index=eligible.index, dtype='float64')),
        errors='coerce',
    )
    eligible = eligible[included & matched.ge(6) & r_squared.notna()].copy()
    if eligible.empty:
        best_performance = 'Best performance: Not available'
    else:
        eligible['_R2_numeric'] = pd.to_numeric(eligible['R2'], errors='coerce')
        best_record_id = eligible['_R2_numeric'].idxmax()
        best = eligible.loc[best_record_id]
        component = str(best.get('component', 'Unknown component'))
        station_id = str(best.get('station_id', best_record_id))
        rmse_value = best.get('RMSE', np.nan)
        rmse_unit = 'm'
        rmse_text = (
            'NA' if pd.isna(rmse_value)
            else '%.3f %s' % (rmse_value, rmse_unit)
        )
        best_performance = (
            'Best performance: %s %s | R2 %.2f | RMSE %s | %d matched pairs'
            % (
                component,
                station_id,
                float(best['_R2_numeric']),
                rmse_text,
                int(best.get('matched_count', 0)),
            )
        )

    contents = [
        'BAYCAST VALIDATION: %s' % overall_status,
        'Run: %s' % sim.time_now.strftime('%Y-%m-%d'),
        'Model window: %s to %s UTC' % (
            pd.to_datetime(sim.time_start).strftime('%Y-%m-%d %H:%M'),
            pd.to_datetime(sim.time_end).strftime('%Y-%m-%d %H:%M'),
        ),
        '',
        'Simulation: COMPLETE',
        'Validation: %s' % validation_status,
        best_performance,
        '',
        'Component',
        '  Active Stations | Matched Pairs | Median RMSE | Historical P25 | Historical P75 | Status',
    ]
    units = {
        'NOAA water level': 'm',
        'NOAA current speed': 'm/s',
        'NOAA vector-current error': 'm/s',
        'GCOOS temperature': 'C',
        'GCOOS salinity': 'PSU',
        'USGS salinity': 'ppt (preliminary)',
    }

    if archive_summary is not None:
        contents[-1] = '  Sites | Pairs | RMSE | Prior median | Q1–Q3 | Prior dates UTC | Windows | Status'
    for row in component_summary.itertuples(index=False):
        unit = units.get(row.component, '')
        median_rmse = (
            'NA' if pd.isna(row.median_RMSE)
            else '%.3f %s' % (row.median_RMSE, unit)
        )
        historical_p25 = (
            'NA' if pd.isna(row.historical_p25)
            else '%.3f %s' % (row.historical_p25, unit)
        )
        historical_p75 = (
            'NA' if pd.isna(row.historical_p75)
            else '%.3f %s' % (row.historical_p75, unit)
        )
        if archive_summary is not None:
            prior = ('%.3f %s' % (row.historical_median, unit)
                     if row.historical_count else 'NA')
            dates = (f'{row.reference_start} to {row.reference_end}'
                     if row.historical_count else 'NA')
            contents.extend([row.component,
                f'  {row.active_stations} | {row.matched_pairs} | {median_rmse} | {prior} | '
                f'{historical_p25}–{historical_p75} | {dates} | {row.historical_count} | {row.status}'])
            if row.site_changes:
                contents.append(f'  Sites vs previous day: {row.site_changes}')
            continue
        contents.extend([
            row.component,
            '  %d | %d | %s | %s | %s | %s' % (
                row.active_stations,
                row.matched_pairs,
                median_rmse,
                historical_p25,
                historical_p75,
                row.status,
            ),
        ])

    review_items = []
    if failures:
        review_items.append(f'{failures} station requests failed. See failure report.')
    if station_results.get('provisional', pd.Series(dtype=bool)).eq(True).any():
        review_items.append('USGS salinity includes provisional observations.')
    if archive_error is not None:
        review_items.append('Archive unavailable. Showing current run statistics without history.')
    else:
        end = pd.to_datetime(sim.time_now, utc=True).normalize()
        contents.insert(3, 'Validation dates %s through %s UTC' % (
            (end - pd.Timedelta(days=2)).date(), (end - pd.Timedelta(days=1)).date()))

    for component, station_ids in validation_results.items():
        if station_ids is None:
            review_items.append('%s validation failed.' % component)
    for row in component_summary.itertuples(index=False):
        if row.status in {'High', 'No data', 'No history', 'Short reference'}:
            review_items.append('%s: %s.' % (row.component, row.status))
    if review_items:
        contents.extend(['', 'Review:'])
        contents.extend(['- %s' % item for item in review_items])

    contents.extend(['', 'Details: %s' % sim._validation_dir])

    attachment_paths = [
        'log.txt',
        validation_outputs['paths']['validation_log'],
        validation_outputs['paths']['station_results'],
        validation_outputs['paths']['component_summary'],
        validation_outputs['paths']['failures'],
        validation_outputs['paths']['run_summary'],
    ]
    attachments = [
        str(path) for path in attachment_paths if os.path.exists(path)
    ]

    yag = yagmail.SMTP(
        'txblend.output@gmail.com', oauth2_file='OAuth2.json'
    )
    yag.send(
        to=['seyi.ajayi@twdb.texas.gov',
            'alex.barth@twdb.texas.gov',
            'kim.karimi@twdb.texas.gov',
            ],
        subject='TEXAS BAYCAST | %s | %s' % (
            sim.time_now.strftime('%Y-%m-%d'), overall_status
        ),
        contents='\n'.join(contents),
        attachments=attachments,
    )
except Exception as error:
    print(error)
    print('Email attempt unsuccessful')


#------------------------------------------------------------------------------
# Archive run logs
#------------------------------------------------------------------------------
archive_files = [
    ('log.txt', 'log.txt'),
    (os.path.join(sim._simdir, 'outputs', 'mirror.out'), 'mirror.out'),
    (os.path.join(sim._simdir, 'outputs', 'fatal.error'), 'fatal.error')
]

for src, dst_name in archive_files:
    try:
        if os.path.exists(src):
            shutil.copy2(
                src,
                os.path.join(sim._outdir, dst_name)
            )
            print('Archived {}'.format(dst_name))
    except Exception as e:
        print('Failed to archive {}: {}'.format(src, e))

#------------------------------------------------------------------------------
# Create GIFs
#------------------------------------------------------------------------------
products = ['salinity','currents','temperature','wse']

for product in products:
    folder = os.path.join(sim._outdir, product)
    os.makedirs(folder, exist_ok=True)
    sim.animate_outputs(product, folder, interval=1, engine='pillow', delete_files=True)

image_files = glob.glob(os.path.join(sim._outdir,'*','*.gif'))
dst = os.path.join(sim._parentdir,'outputs','images')
for src in image_files:
    shutil.copy2(src, dst)
