# Modified from PySR 2.0.0-beta.3 for MySR.
"""CLI for running MySR's test suite."""

import argparse

from . import *

if __name__ == "__main__":
    # Get args:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "test",
        nargs="*",
        help="DEPRECATED. Use `python -m mysr test [tests...]` instead.",
    )
