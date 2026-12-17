"""The array library svMorph computes with: JAX, named in this one place.

svMorph never differentiates anything - the gradients in the SDF kernels are written out by hand -
so JAX is used here as a NumPy that compiles and vectorizes, not as an autodiff system. Everything
in ``svmorph.core`` is written against the names exported here and not against ``jax``, so that
what the kernels need of an array library is stated once, and is little: an array module, its
array type, and two things that NumPy's interface has not got (``jit`` and ``scan``).

What is not here is a way of writing into an array: JAX arrays cannot be written to, and what JAX
has in its place (``array.at[index].set(value)``) no other library has, so the kernels build the
array they want from the pieces of the one they have.

``xp``
    The array module: ``jax.numpy``.
``jit``
    ``jax.jit``.
``scan(step, carry, xs)``
    ``jax.lax.scan``. Used to fold over the segments of a stent, which number in the tens, while
    the arrays it folds over carry every mesh point and stay vectorized.
``Array``
    ``jax.Array``, for annotations and ``isinstance``.
"""

from __future__ import annotations

import jax.numpy as xp
from jax import Array, jit
from jax.lax import scan

__all__ = [
    "Array",
    "jit",
    "scan",
    "xp",
]
