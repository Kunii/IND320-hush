"""``ClampedPath`` must speak the NumPy 2 array protocol without warnings."""

from __future__ import annotations

import warnings

import numpy as np

from src.utils.forecast import ClampedPath


def make_path() -> ClampedPath:
    """A two-step path with known values."""
    return ClampedPath(values=np.array([1.0, 2.0]), clamped_weeks=0)


def test_array_copy_keyword_is_supported() -> None:
    path = make_path()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        copied = np.array(path, copy=True)

    copied[0] = 99.0
    assert path.values[0] == 1.0


def test_asarray_still_reads_the_values() -> None:
    path = make_path()
    values = np.asarray(path)
    assert values.tolist() == [1.0, 2.0]
