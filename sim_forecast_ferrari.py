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

# Move output products to archive folder
output_files = glob.glob(os.path.join(sim._outdir,'*_*D_*0*.nc'))
dst = os.path.join(sim._parentdir,'outputs','Best_Collection')
os.makedirs(dst, exist_ok=True)

for src in output_files:
    target = os.path.join(dst, os.path.basename(src))
    os.replace(src, target)

# Move hotstart files to collection folder
if sim.hotstart_merge_successful:
    hotstart_files = glob.glob(os.path.join(sim._outdir,'hotstart_*.nc'))
    dst = os.path.join(sim._parentdir,'outputs','Hotstart_Collection')
    os.makedirs(dst, exist_ok=True)

    for src in hotstart_files:
        target = os.path.join(dst, os.path.basename(src))
        os.replace(src, target)

try:
    sim.write_recent()
except:
    print('Failed to write recent')
    pass

#------------------------------------------------------------------------------
# Validate model
#------------------------------------------------------------------------------
sim.load_outputs()
validation_path = os.path.join(
    sim._validation_dir,
    'statistics_%s.csv' % sim.time_now.strftime('%Y%m%d'),
)
sim.stats = baycast.validation.Stats(validation_path)

validation_results = {}
validators = [
    ('NOAA water level', sim.validate_wse_NOAA),
    ('NOAA currents', sim.validate_currents_NOAA),
    ('WDFT temperature', sim.validate_temperature_WDFT),
    ('WDFT salinity', sim.validate_salinity_WDFT),
]
for component, validator in validators:
    try:
        validation_results[component] = validator()
    except Exception as error:
        print('%s validation failed with the following error:' % component)
        print(error)
        validation_results[component] = None

historical_summary_path = os.path.join(
    sim._validation_dir,
    'historical_component_summary_native_time_v1.csv',
)
if os.path.exists(historical_summary_path):
    historical_summary = pd.read_csv(historical_summary_path)
else:
    historical_summary = None

validation_outputs = sim.stats.write_operational_outputs(
    validation_dir=sim._validation_dir,
    run_date=sim.time_now,
    historical_summary=historical_summary,
    run_metadata={
        'simulation_status': 'COMPLETE',
        'validation_version': 'native-time-v1',
        'historical_summary_path': historical_summary_path,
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
    validation_failed = any(
        station_ids is None for station_ids in validation_results.values()
    )
    if validation_failed:
        overall_status = 'RED'
        validation_status = 'PARTIAL'
    elif component_statuses.intersection({'High', 'No data', 'No history'}):
        overall_status = 'YELLOW'
        validation_status = 'COMPLETE WITH REVIEW ITEMS'
    else:
        overall_status = 'GREEN'
        validation_status = 'COMPLETE'

    eligible = station_results.copy()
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
        if component == 'NOAA currents':
            rmse_value = pd.to_numeric(
                pd.Series([best.get('speed_RMSE')]), errors='coerce'
            ).iloc[0]
            rmse_unit = 'm/s'
        else:
            rmse_value = pd.to_numeric(
                pd.Series([best.get('RMSE')]), errors='coerce'
            ).iloc[0]
            rmse_unit = {
                'NOAA water level': 'm',
                'WDFT temperature': 'C',
                'WDFT salinity': 'PSU',
            }.get(component, '')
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
        'WDFT temperature': 'C',
        'WDFT salinity': 'PSU',
    }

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
    for component, station_ids in validation_results.items():
        if station_ids is None:
            review_items.append('%s validation failed.' % component)
    for row in component_summary.itertuples(index=False):
        if row.status in {'High', 'No data', 'No history'}:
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
        to=['seyi.ajayi@twdb.texas.gov'],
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
