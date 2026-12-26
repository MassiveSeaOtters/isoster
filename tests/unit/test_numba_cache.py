"""A cached compiled routine is out of date as soon as any file with compiled code changes."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import isoster
from isoster import numba_kernels, ring_loop
from isoster._numba_cache import COMPILED_SOURCES
from isoster.multiband import numba_kernels_mb, ring_loop_mb

PACKAGE = Path(isoster.__file__).parent


def test_every_file_with_compiled_code_is_listed():
    """A new file that uses numba must be added to ``COMPILED_SOURCES``, and so must the files it compiles from."""
    compiled = {str(path.relative_to(PACKAGE)) for path in PACKAGE.rglob("*.py") if "@njit" in path.read_text()}
    assert compiled <= set(COMPILED_SOURCES)
    if numba_kernels.NUMBA_AVAILABLE:
        for module in (numba_kernels, ring_loop, numba_kernels_mb, ring_loop_mb):
            for routine in vars(module).values():
                if hasattr(routine, "py_func"):
                    source = routine.py_func.__code__.co_filename
                    assert os.path.relpath(source, PACKAGE) in COMPILED_SOURCES, routine


@pytest.mark.skipif(not numba_kernels.NUMBA_AVAILABLE, reason="needs numba")
def test_cached_routines_carry_the_state_of_every_source(tmp_path):
    from numba.core.caching import IndexDataCacheFile

    stamp = tuple(((PACKAGE / name).stat().st_mtime, (PACKAGE / name).stat().st_size) for name in COMPILED_SOURCES)
    n_routines = 0
    for module in (numba_kernels, ring_loop, numba_kernels_mb, ring_loop_mb):
        for routine in vars(module).values():
            if hasattr(getattr(routine, "_cache", None), "_cache_file"):  # some helpers have no cache
                assert routine._cache._cache_file._source_stamp == stamp, routine
                n_routines += 1
    assert n_routines > 50
    # The rule of numba this relies on: an index written under another stamp is not used.
    IndexDataCacheFile(str(tmp_path), "routine", stamp)._save_index({"key": "file"})
    assert IndexDataCacheFile(str(tmp_path), "routine", stamp)._load_index() == {"key": "file"}
    changed = ((0.0, 0), *stamp[1:])
    assert IndexDataCacheFile(str(tmp_path), "routine", changed)._load_index() == {}


_SINGLE_BAND_FIT = """
import numpy as np
import isoster
from isoster.multiband import IsosterConfigMB, fit_image_multiband
y, x = np.mgrid[:101, :101].astype(float)
image = 50.0 * np.exp(-np.hypot(x - 50.0, (y - 50.0) / 0.8) / 9.0)
image += np.random.default_rng(1).normal(0.0, 0.5, image.shape)
start = dict(x0=50.0, y0=50.0, sma0=8.0, maxsma=40.0)
if {multiband_first}:
    config = IsosterConfigMB(bands=["g", "r"], reference_band="g", **start)
    fit_image_multiband([image, 2.0 * image], None, config)
for ring in isoster.fit_image(image, None, start)["isophotes"]:
    print([float(ring[key]).hex() for key in ("x0", "y0", "eps", "pa", "intens", "rms", "a3", "b4")])
"""


@pytest.mark.skipif(not numba_kernels.NUMBA_AVAILABLE, reason="needs numba")
def test_digits_do_not_depend_on_which_kind_of_fit_ran_first(tmp_path):
    """With an empty cache each, a single-band fit alone and one after a multi-band fit agree to the last bit."""
    runs = []
    for multiband_first in (False, True):
        cache = str(tmp_path / str(multiband_first))
        environment = {**os.environ, "NUMBA_CACHE_DIR": cache, "PYTHONPATH": os.pathsep.join(sys.path)}
        script = _SINGLE_BAND_FIT.format(multiband_first=multiband_first)
        # Side by side: each compiles everything it uses.
        runs.append(subprocess.Popen([sys.executable, "-c", script], env=environment, stdout=subprocess.PIPE))
    alone, after_multiband = (run.communicate()[0] for run in runs)
    assert all(run.returncode == 0 for run in runs)
    assert alone.count(b"\n") > 20
    assert alone == after_multiband
