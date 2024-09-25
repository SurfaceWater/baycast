__version__ = "2.1.0"

from .simulation import *
from . import config
# from .formatting import FixedWidth
from . import forcings
from .data_sources import DataSource, NOAA, USGS, NAM, WDFT

from .local_settings import (
    CCBay_settings,
    CopSA_settings,
    Galv_settings,
    Matag_settings,
    Sabine_settings,
    )