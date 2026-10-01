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

## WDFT Validation

### test_wdft_temperature_source.py
Verifies WDFT temperature retrieval configuration.

Checks:
- water_temperature parameter usage
- Degrees Celsius units
- Hourly retrieval settings
- Temperature download implementation

### test_wdft_temperature_validation.py
Verifies operational WDFT temperature validation.

Checks:
- Surface-layer temperature extraction
- Native-time matching
- Temperature metadata
- Operational validation integration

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
