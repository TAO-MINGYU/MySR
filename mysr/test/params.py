# Modified from PySR 2.0.0-beta.3 for MySR.
import inspect
import os
import unittest

from mysr import MySRRegressor

DEFAULT_PARAMS = inspect.signature(MySRRegressor.__init__).parameters
DEFAULT_NITERATIONS = DEFAULT_PARAMS["niterations"].default
DEFAULT_POPULATIONS = DEFAULT_PARAMS["populations"].default
DEFAULT_NCYCLES = 380  # MySRCore default for an untimed search.

skip_if_beartype = unittest.skipIf(
    os.environ.get("MYSR_USE_BEARTYPE", "0") == "1",
    "Skipping because beartype would fail test",
)
