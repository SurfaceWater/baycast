#!/usr/bin/env python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baycast.data_sources import WDFT

source = (ROOT / "baycast" / "data_sources.py").read_text()
start = source.index("class _WDFT")
block = source[start:]
assert "def _get_temperature(" in block
assert "parameter.get('code') == 'water_temperature'" in block
assert "units != 'C'" in block
assert "binning=hour" in block
assert "WDFT_temp_%s_%s.csv" in block
assert hasattr(WDFT, "_get_temperature")
print("PASS: WDFT temperature retrieval is configured for hourly degrees Celsius data")
