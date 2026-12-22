"""Imports the heavy numeric libraries on purpose.

The engine imports scipy and scikit-learn inside the functions that use them, so the desktop window
opens without loading hundreds of library files it does not need. The analysis process calls
:func:`preload_engine` while it waits for a job, and algorithms are timed only after it.
"""

from __future__ import annotations


def preload_engine() -> None:
    """Load every library an analysis may use (only the first call takes time)."""
    import scipy.sparse.csgraph  # noqa: F401, PLC0415
    import scipy.spatial.distance  # noqa: F401, PLC0415
    import scipy.stats  # noqa: F401, PLC0415
    import sklearn.cluster  # noqa: F401, PLC0415
    import sklearn.decomposition  # noqa: F401, PLC0415
    import sklearn.ensemble  # noqa: F401, PLC0415
    import sklearn.manifold  # noqa: F401, PLC0415
    import sklearn.mixture  # noqa: F401, PLC0415
    import sklearn.neighbors  # noqa: F401, PLC0415
