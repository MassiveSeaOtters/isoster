"""Make numba's cache on disk notice a change in any file with compiled code.

numba stores the time and size of the file that defines a compiled routine and compiles the
routine again when they change. A routine it calls in another file is built into it but not
checked: after an edit of ``numba_kernels.py`` alone, the cached loop of ``ring_loop.py``
would go on running the old kernels, without a word. Installing a release rewrites every
file, but a source checkout (an edit, ``git pull``, another branch) changes files one by one.
"""

import os

#: Every file whose code ends up in a compiled routine, relative to the package.
COMPILED_SOURCES = (
    "_shared.py",
    "numba_kernels.py",
    "ring_loop.py",
    os.path.join("multiband", "numba_kernels_mb.py"),
    os.path.join("multiband", "ring_loop_mb.py"),
)


def stamp_all_sources(namespace):
    """Tie the cache of each compiled routine in ``namespace`` to all of :data:`COMPILED_SOURCES`.

    To be called at the end of a module, before anything is compiled, with ``globals()``.
    The stamp is an attribute numba does not document; where a numba version does not have
    it, its own rule stays in force (``tests/unit/test_numba_cache.py`` would then fail).
    """
    package = os.path.dirname(os.path.abspath(__file__))
    try:
        states = [os.stat(os.path.join(package, name)) for name in COMPILED_SOURCES]
    except OSError:  # no source files, as in a frozen application
        return
    stamp = tuple((state.st_mtime, state.st_size) for state in states)
    for routine in list(namespace.values()):
        cache_file = getattr(getattr(routine, "_cache", None), "_cache_file", None)
        if hasattr(cache_file, "_source_stamp"):
            cache_file._source_stamp = stamp
