# Validation Test Suite

This directory contains regression tests for the native-time operational
validation workflow introduced in the validation modernization update.

The tests are intentionally lightweight and are designed to verify validation
logic, operational outputs, and email-generation behavior without requiring a
full BAYCAST model run.

## Native-Time Matching

### test_native_time_matching.py
Verifies that observations are matched to native model timestamps using the
nearest valid observation within the configured tolerance.

Checks:
- Model timestamps remain unchanged
- Observation matching uses tolerance limits
- Time-difference calculations are correct
- No interpolation is performed

### test_validation_coverage.py
Verifies coverage and matching metadata generated from native-time matching.

Checks:
- n_observed
- n_modeled
- matched_count
- coverage_fraction
- matching_tolerance_minutes
- median_abs_time_difference_minutes

## NOAA Validation

### test_noaa_native_time_validation.py
Verifies NOAA water-level validation uses the native-time matching workflow.

Checks:
- 15-minute matching tolerance
- NOAA metadata assignments
- Native-time matching implementation
- Interpolation-based workflow removal

### test_noaa_currents_native_time.py
Verifies native-time current validation behavior.

Checks:
- Vector-current matching
- 15-minute matching tolerance
- matched_count calculations
- speed_RMSE calculations
- vector_RMSE calculations

## Daily station discovery and history

Run `python tests/test_daily_stations.py` for offline catalog changes, quality flags,
co-located sites, provisional salinity and an outage. Run
`python tests/test_validation_archive.py` for retries, eligibility and history.
The forecast job calls Simulation.validate() once per run. It keeps NOAA levels and
currents, discovers supported GCOOS surface feeds and checks USGS 00480 separately.
Confirm sensor depth, salinity units and shoreline connectivity before rollout.
The 500 m wet-node screen alone cannot detect barriers.

Set BAYCAST_VALIDATION_ARCHIVE to a persistent, writable SQLite path outside
dated run directories. The default is outputs/validation-history.sqlite3.
Use a separate path for replay. Each issue stores two complete UTC days of
matches. A score requires six pairs. Prior windows must end before this window,
match the model and validation version and cover at least half the active sites.
Ratings start at 30 qualifying windows. Older pilot data are not loaded automatically.

## Manual WDFT validation

### test_wdft_temperature_source.py
Verifies WDFT temperature retrieval configuration.

Checks:
- water_temperature parameter usage
- Degrees Celsius units
- Hourly retrieval settings
- Temperature download implementation

### test_wdft_temperature_validation.py
Verifies manual WDFT temperature validation.

Checks:
- Surface-layer temperature extraction
- Native-time matching
- Temperature metadata
- Exclusion from daily validation

### test_wdft_salinity_native_time.py
Verifies WDFT salinity validation uses native-time matching.

Checks:
- 60-minute matching tolerance
- Surface-layer salinity extraction
- Native-time matching implementation
- Operational metadata

## Operational Validation Products

### test_component_summary.py
Verifies component summary statistics and historical classifications.

Checks:
- Active station counts
- Matched pair totals
- Median RMSE calculations
- Historical percentile calculations
- Low / Typical / High classifications

### test_validation_output_writer.py
Verifies operational validation output generation.

Checks:
- Station-results file creation
- Component-summary file creation
- Failure-report creation
- Run-summary creation
- Validation-log creation

### test_validation_email.py
Verifies validation email formatting and content.

Checks:
- Best-performance reporting
- Matched-pair requirements
- Historical percentile reporting
- Component summary formatting
- Operational attachment generation

### test_operational_scope.py
Verifies operational validation scope.

Checks:
- USGS relative water level is excluded from operational validation
- USGS validation functions remain available for manual use
- Operational components match intended scope

## Validation Metrics

### test_validation_metrics.py
Verifies metric calculations used by the validation framework.

Checks:
- RMSE calculations
- Current-speed RMSE calculations
- Vector-current RMSE calculations
- Match metadata generation
- Overlap-period tracking

## Running Tests

Run individual tests:

```bash
python tests/test_native_time_matching.py

### Historical replay for existing and newly matched stations

Run the updated daily driver first. It records coordinates and sensor identities
in SQLite. Schedule the following **separate** command after each forecast using
the same Python environment and BAYCAST_VALIDATION_ARCHIVE. Allow one worker
at a time. Use the actual archive root if it differs from this example.

```sh
python -m baycast.backfill outputs/Best_Collection
```

The worker scans all earlier dated BAYCAST NetCDF files under that directory.
Keep one authoritative product per type and day. It retrieves historical
observations from the source APIs. Surface chemistry requires matching hydro
files for wetness. Currents require depth averages or 3D hydro for a specific
sensor depth. Missing data and incompatible versions cannot form a window.
A first run can take a long time. Records commit per window and subsequent
passes pick up new stations and files. Empty periods retry monthly and errors
retry next run. Use --refresh to revisit completed windows after corrections.

The worker adds scores to the same database. The next report uses only
same-version history and gives live scores priority over reconstructed scores.
Older versions remain available for analysis. Check station relocations,
datum, depth, units and run type before enabling replay. Best_Collection
can include hindcasts and does not measure forecast skill by lead time.
Use a separate archive and database for each distinct verification regime.
