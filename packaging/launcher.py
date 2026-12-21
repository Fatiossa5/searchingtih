"""Frozen-app entry point: starts the desktop interface."""

import multiprocessing
import sys

if __name__ == "__main__":
    # The analysis runs in a child process started from this executable; this call turns such a
    # start into that child (and returns at once in the normal application start).
    multiprocessing.freeze_support()

    from searchingtih.gui.app import run_gui

    sys.exit(run_gui())
