"""The array library svMorph computes with: JAX or NumPy, chosen when it is imported or later.

svMorph never differentiates anything - the gradients in the SDF kernels are written out by hand -
so JAX is used here as a NumPy that compiles and vectorizes, not as an autodiff system. That makes
the dependency a preference rather than a requirement: everything in ``svmorph.core`` is written
against the names exported here, and runs unchanged on either library.

Where that matters is anywhere JAX cannot go. ``jaxlib`` is XLA, built with Bazel and LLVM for a
handful of platforms; there is no WebAssembly build of it, so in a browser (Pyodide, where 3D
Slicer runs as SlicerWeb) ``import jax`` simply fails, while NumPy and SciPy are there. The same
holds for any environment where a 100 MB wheel for one package is not welcome.

An import starts with JAX where JAX imports and with NumPy where it does not - or with NumPy
anyway, and without importing JAX at all, if ``SVMORPH_BACKEND=numpy`` is in the environment.
:func:`use` changes it afterwards. That is not called from outside svMorph:
:mod:`svmorph.core.backend`, which chooses what computes a stent deployment step, knows the two
libraries as its ``jax`` and ``numpy`` backends and calls it, so there is one place where the
choice is made and one environment variable that makes it.

What is exported, all of it following the library in use, so that a module which did
``from svmorph.numerics import xp`` once computes with whatever was chosen since:

``xp``
    The array module: ``jax.numpy`` or ``numpy``.
``jit``
    ``jax.jit``, or a decorator that returns the function unchanged.
``scan(step, carry, xs)``
    ``jax.lax.scan``, or a Python loop over the leading axis. Used to fold over the segments of a
    stent, which number in the tens: a loop there costs nothing, while the arrays it folds over
    carry every mesh point and stay vectorized in both.
``asarray_np(array)``
    A NumPy array of whatever came back, for handing to VTK or SciPy.
``Array``
    What ``isinstance(value, Array)`` and annotations mean by an array of the library in use.
``use(name)``, ``in_use()``, ``preferred()``, ``available()``
    Choosing the library, asking which is in use, which one is used when nothing is said, and
    which could be.
``HAVE_JAX``
    Whether JAX is the library in use; ``in_use() == "jax"`` says the same.

What is not here is a way of writing into an array: JAX arrays cannot be written to, and what JAX
has in its place (``array.at[index].set(value)``) NumPy has not got, so the kernels build the array
they want from the pieces of the one they have.

Arrays do not follow a change of library: one made by JAX is still a JAX array after
``use("numpy")``. NumPy reads those, so nothing fails, but state that is kept across calls - the
mesh arrays of a deployment in progress - is best built again after a switch.
"""

from __future__ import annotations

import functools as _functools
import importlib.util as _importlib_util
import os as _os

import numpy as _np

__all__ = [
    "HAVE_JAX",
    "LIBRARIES",
    "Array",
    "asarray_np",
    "available",
    "in_use",
    "jit",
    "preferred",
    "scan",
    "use",
    "xp",
]

#: The names use() accepts, in the order they are preferred.
LIBRARIES = ("jax", "numpy")


class _Library:
    """One way of computing: an array module, its array type and the two things NumPy has not got."""

    def __init__(self, name, array_module, array_type, jit, scan):
        self.name = name
        self.xp = array_module
        self.array_type = array_type
        self.jit = jit
        self.scan = scan


def _load_jax() -> _Library:
    import jax
    import jax.numpy as jnp

    def scan(step, carry, xs):
        return jax.lax.scan(step, carry, xs)

    return _Library("jax", jnp, jax.Array, jax.jit, scan)


def _numpy_jit(function, **_options):
    # NumPy has nothing to compile
    return function


def _numpy_scan(step, carry, xs):
    leaves = xs if isinstance(xs, tuple) else (xs,)
    ys = []
    for index in range(len(leaves[0])):
        element = tuple(leaf[index] for leaf in xs) if isinstance(xs, tuple) else xs[index]
        carry, y = step(carry, element)
        ys.append(y)
    if not ys or ys[0] is None:
        return carry, None
    return carry, _np.stack(ys)


def _load_numpy() -> _Library:
    return _Library("numpy", _np, _np.ndarray, _numpy_jit, _numpy_scan)


_LOADERS = {"jax": _load_jax, "numpy": _load_numpy}

# Libraries already loaded, by name, so that switching back and forth imports each one once
_loaded: dict[str, _Library] = {}
_active: _Library | None = None


def available() -> tuple[str, ...]:
    """The libraries that could be chosen here: those that are installed.

    Nothing is imported to find out, so a JAX that is installed but cannot be loaded - in an
    x86_64 Python under Rosetta, say - is still listed, and :func:`use` is what says so.
    """
    try:
        jax_installed = _importlib_util.find_spec("jax") is not None
    except (ImportError, ValueError):  # a module that is half there: None in sys.modules
        jax_installed = False
    return LIBRARIES if jax_installed else ("numpy",)


def preferred() -> str:
    """The library that is used when nothing is said: JAX where it is installed, NumPy otherwise."""
    return available()[0]


def in_use() -> str:
    """The name of the library in use: ``"jax"`` or ``"numpy"``."""
    return _active.name


def use(name: str) -> str:
    """Compute with the library called *name* (``"jax"`` or ``"numpy"``) from here on, and return its name.

    Functions already decorated with :func:`jit`, and modules that imported ``xp``, follow the
    change; arrays made before it do not (see the module docstring).

    :raises ValueError: if *name* is not a library.
    :raises ImportError: if the library cannot be imported here. The one in use is then left as
      it was.
    """
    global _active

    if name not in _LOADERS:
        raise ValueError(f"Unknown svMorph array library {name!r}: expected one of {', '.join(LIBRARIES)}")
    if name not in _loaded:
        _loaded[name] = _LOADERS[name]()
    _active = _loaded[name]
    return _active.name


class _ArrayModule:
    """``jax.numpy`` or ``numpy``, whichever is in use.

    Modules take this once, at import (``from svmorph.numerics import xp as jnp``), so it
    cannot be the array module itself: that would fix the library to whatever was in use when the
    first of them was imported. Looking each name up when it is asked for costs a dictionary
    access against operations that walk a mesh.
    """

    def __getattr__(self, attribute):
        return getattr(_active.xp, attribute)

    def __dir__(self):
        return dir(_active.xp)

    def __repr__(self):
        return f"<svmorph array module: {_active.xp.__name__}>"


xp = _ArrayModule()


class _ArrayType(type):
    def __instancecheck__(cls, instance):
        return isinstance(instance, _active.array_type)


class Array(metaclass=_ArrayType):
    """An array of the library in use: ``jax.Array`` under JAX, ``numpy.ndarray`` under NumPy.

    For annotations and ``isinstance``. Never instantiated.
    """


def jit(function=None, **options):
    """``jax.jit`` under JAX, and the function itself under NumPy.

    The decision is taken when the function is called, not when it is decorated: decorating
    happens once, at import, and the library may be chosen after that. What JAX compiled is kept,
    so switching away and back does not compile again.
    """
    if function is None:
        return lambda inner: jit(inner, **options)

    compiled = {}

    @_functools.wraps(function)
    def dispatch(*args, **kwargs):
        library = _active
        if library.name not in compiled:
            compiled[library.name] = library.jit(function, **options)
        return compiled[library.name](*args, **kwargs)

    return dispatch


def scan(step, carry, xs):
    """Fold *step* over the leading axis of *xs*, as ``jax.lax.scan`` does."""
    return _active.scan(step, carry, xs)


def asarray_np(array) -> _np.ndarray:
    """*array* as a NumPy array, for VTK, SciPy and anything else outside the library."""
    return _np.asarray(array)


def __getattr__(attribute):
    # A module attribute that is computed, because it changes with use()
    if attribute == "HAVE_JAX":
        return _active.name == "jax"
    raise AttributeError(f"module {__name__!r} has no attribute {attribute!r}")


def _use_what_an_import_starts_with() -> None:
    # SVMORPH_BACKEND=numpy starts with NumPy even where JAX is installed, and does not import JAX
    # to find that out: it is how the two are compared against each other in separate processes,
    # and a way out if a JAX release misbehaves. Any other value is svmorph.core.backend's to
    # read - "warp" among them, under which the rest of svMorph computes with what it would have.
    if _os.environ.get("SVMORPH_BACKEND", "").strip().lower() != "numpy":
        try:
            use("jax")
            return
        except ImportError:  # not installed, or installed and unable to load here
            pass
    use("numpy")


_use_what_an_import_starts_with()
