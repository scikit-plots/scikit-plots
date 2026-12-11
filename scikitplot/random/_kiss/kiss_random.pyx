# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: embedsignature=True
# cython: binding=True
# distutils: language = c++
# distutils: extra_compile_args = -std=c++11
#
# scikitplot/random/_kiss/kiss_random.pyx

"""
KISS Random Number Generator - NumPy-Compatible Implementation.

This module provides a high-performance, NumPy-compatible random number
generator using the KISS (Keep It Simple, Stupid) algorithm. It implements
the full NumPy Generator/BitGenerator protocol while maintaining the speed
and simplicity of the KISS algorithm.

Key Components:

Kiss32Random, Kiss64Random
    Low-level Cython wrappers around C++ KISS implementation
    (32-bit: ~2^121 period, 64-bit: ~2^250 period)
KissRandom
    Factory function with auto-detection (32/64-bit)
KissSeedSequence
    NumPy SeedSequence compatible entropy management
KissBitGenerator
    NumPy BitGenerator protocol implementation
KissGenerator
    Modern NumPy Generator-style API (recommended)
KissRandomState
    Legacy NumPy RandomState API (backward compatibility)
default_rng()
    Main entry point

Design Philosophy:

The implementation follows a three-layer architecture:

1. **C++ Core (kissrandom.h)**: Pure KISS algorithm implementation
2. **Cython Wrapper (this file)**: Bridges C++ and Python with zero-copy operations
3. **Python API**: NumPy-compatible high-level interface

This design ensures:
- Maximum performance through C++ implementation
- Zero-copy array operations via Cython
- Full NumPy API compatibility
- Thread-safe operations with explicit locking

References
----------
.. [1] Marsaglia, G. (1999). "Random Number Generators."
       Journal of Modern Applied Statistical Methods, 2(1), 2-13.
.. [2] Jones, D. "Good Practice in (Pseudo) Random Number Generation for
       Bioinformatics Applications."
       https://www0.cs.ucl.ac.uk/staff/d.jones/GoodPracticeRNG.pdf
.. [3] NumPy Development Team. "Random Generator."
       https://numpy.org/doc/stable/reference/random/generator.html

Examples
--------
>>> from scikitplot.random import default_rng, kiss_context
>>> rng = default_rng(42)
>>> data = rng.random(1000)

Context manager

>>> with default_rng(42) as rng:
...     data = rng.random(1000)
>>>
>>> with kiss_context(42) as rng:
...     data = rng.random(1000)

Serialization

>>> import pickle
>>> state = pickle.dumps(rng)
>>> restored = pickle.loads(state)

JSON export

>>> import json
>>> json_str = json.dumps(rng.serialize())
>>> restored = KissGenerator.deserialize(json.loads(json_str))
"""

from __future__ import annotations

# ===========================================================================
# Imports
# ===========================================================================

# import os
import sys
# import json
import time
import platform
# import struct
import operator
import struct
import threading
import secrets
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any, Optional, Union  # Mapping  # no-cython-lint

# NumPy integration
import numpy as np
cimport numpy as cnp
from numpy cimport ndarray

# NumPy random C API
from numpy.random cimport bitgen_t
from numpy.random import SeedSequence as NumpySeedSequence

# Type hints
from numpy._typing import (
    # ArrayLike,
    DTypeLike,
    NDArray,
    # _ShapeLike,
)

# Initialize NumPy C API
cnp.import_array()

# Cython-level imports
from libc.stdint cimport uint32_t, uint64_t
from libc.stddef cimport size_t

# from cpython.pycapsule cimport PyCapsule_GetPointer
from cpython.pycapsule cimport PyCapsule_New

# C-level Import C++ classes from our .pxd declarations
from scikitplot.random._kiss.kiss_random cimport CKiss32Random, CKiss64Random

# ===========================================================================
# Unbiased bounded draws (R6-1, F-33)
# ===========================================================================

#: Largest value of the platform's ``size_t``, the type ``index`` returns.
_SIZE_MAX = (1 << (8 * struct.calcsize("N"))) - 1
# C constants the nogil draws compare with (a Python literal is an object).
cdef uint64_t _U32_MAX = 0xFFFFFFFF
cdef uint64_t _U32_COUNT = _U32_MAX + 1


# NumPy's CPU check at import (scikitplot/_core/src/skplt_cpu/skplt_cpu.h):
# a CPU without the build's baseline gets NumPy's RuntimeError instead of a
# SIGILL; the module carries __cpu_baseline__, __cpu_dispatch__,
# __cpu_features__ and __cpu_targets_info__.
cdef extern from "skplt_cpu.h":
    int skplt_cpu_module_init(object module) except -1
import sys as _skplt_cpu_sys  # noqa: E402
skplt_cpu_module_init(_skplt_cpu_sys.modules[__name__])


def _index_bound(n):
    """Return ``n`` as an int for ``index``, or raise as documented (F-34)."""
    if isinstance(n, (bool, np.bool_)):
        raise TypeError("index(n) needs an integer, got bool")
    try:
        bound = operator.index(n)
    except TypeError:
        raise TypeError(
            f"index(n) needs an integer, got {type(n).__name__}"
        ) from None
    if bound < 0:
        raise ValueError(f"index(n) needs n >= 0, got {bound}")
    if bound > _SIZE_MAX:
        raise OverflowError(
            f"index(n) needs n <= {_SIZE_MAX} (the platform's size_t), got {bound}"
        )
    return bound


cdef inline uint64_t _below_64(CKiss64Random* rng, uint64_t n) noexcept nogil:
    """
    Return a uniform draw in ``[0, n)``, ``n >= 1``: rejection, then modulo.

    ``threshold = 2**64 mod n``; a draw below it is rejected, so each of the
    ``n`` residues is reached by exactly ``(2**64 - threshold) / n`` values.
    A draw that is not rejected returns what ``kiss() % n`` returned.
    """
    cdef uint64_t threshold = (<uint64_t>0 - n) % n
    cdef uint64_t value
    while True:
        value = rng.kiss()
        if value >= threshold:
            return value % n


cdef inline uint64_t _below_32(CKiss32Random* rng, uint64_t n) noexcept nogil:
    """
    Return a uniform draw in ``[0, n)``, ``n >= 1``, from a 32-bit generator.

    Up to ``2**32`` the 32-bit rule of :func:`_below_64`; above it, two draws
    (the high word first) make one 64-bit value and the 64-bit rule applies,
    so every index below ``n`` is reached.
    """
    cdef uint32_t small, threshold32, value32
    cdef uint64_t threshold, high, low, value
    if n <= _U32_MAX:
        small = <uint32_t>n
        threshold32 = (<uint32_t>(<uint32_t>0 - small)) % small
        while True:
            value32 = rng.kiss()
            if value32 >= threshold32:
                return value32 % small
    if n == _U32_COUNT:
        return rng.kiss()
    threshold = (<uint64_t>0 - n) % n
    while True:
        high = rng.kiss()
        low = rng.kiss()
        value = (high << 32) | low
        if value >= threshold:
            return value % n


def _below_raw(draw, range_size):
    """Return a uniform int in ``[0, range_size)`` from ``draw() -> uint64``."""
    if range_size > (1 << 64):
        raise ValueError(
            f"a range of {range_size} values exceeds the 2**64 a 64-bit draw "
            "can reach"
        )
    threshold = ((1 << 64) - range_size) % range_size
    while True:
        value = int(draw())
        if value >= threshold:
            return value % range_size


# ===========================================================================
# Module metadata
# ===========================================================================

__version__ = "1.0.0"

__all__ = [
    # Legacy Low-level API RNGs
    "Kiss32Random",
    "Kiss64Random",
    "KissRandom",

    # NumPy ecosystem
    "KissSeedSequence",
    "KissBitGenerator",
    "KissGenerator",
    "KissRandomState",

    # Convenience functions
    "default_rng",
    "kiss_context",

    # KissGenerator Distribution Methods
    "choice",
    "integers",
    "normal",
    "permutation",
    "random",
    "shuffle",
    "uniform",
]

# ===========================================================================
# Constants
# ===========================================================================

DEF SERIALIZATION_VERSION = "0.0.0"

# Default seeds (from C++ header)
DEF KISS32_DEFAULT_SEED = 123456789
DEF KISS64_DEFAULT_SEED = 1234567890987654321

# Conversion constants
DEF UINT64_MAX = 18446744073709551615  # 2^64 - 1
DEF UINT32_MAX = 4294967295  # 2^32 - 1

# ANNOY-RNG-001 (guide 6.15): canonical uint64 -> double in [0, 1).
# Use the top 53 bits and an exact power-of-two scale (2**-53), matching the
# IEEE-754 double mantissa. Dividing by UINT64_MAX/2**64 can round up to exactly
# 1.0 (a maximal draw), violating the documented half-open interval.
DEF KISS_F64_SHIFT = 11              # 64 - 53
DEF KISS_F64_SCALE = 1.1102230246251565e-16   # 2**-53 (exact)

# ===========================================================================
# Utility Functions
# ===========================================================================

def _detect_optimal_bit_width() -> int:
    """
    Detect optimal RNG bit width based on system architecture.

    Returns
    -------
    int
        32 or 64

    Notes
    -----
    - 64-bit systems → 64-bit RNG (better period, performance)
    - 32-bit systems → 32-bit RNG (lower memory, still good quality)

    Examples
    --------
    >>> bit_width = _detect_optimal_bit_width()
    >>> print(bit_width)  # 64 on most modern systems
    64
    """
    # sys.maxsize > 2**32 indicates 64-bit Python
    return 64 if sys.maxsize > 2**32 else 32


cdef inline uint64_t _safe_to_uint64(object value) except? 0:
    """
    Safely convert Python int to uint64 without overflow.

    Parameters
    ----------
    value : int or uint64
        Value to convert

    Returns
    -------
    uint64_t
        Masked to 64 bits

    Notes
    -----
    - Handles arbitrarily large Python integers
    - Masks to 64 bits: value & 0xFFFFFFFFFFFFFFFF
    - Prevents OverflowError for large seeds
    """
    if isinstance(value, int):
        # Mask to 64 bits to prevent overflow
        return <uint64_t>(value & 0xFFFFFFFFFFFFFFFF)
    return <uint64_t>value

cdef inline uint32_t _safe_to_uint32(object value) except? 0:
    """
    Safely convert Python int to uint32 without overflow.

    Parameters
    ----------
    value : int or uint32
        Value to convert

    Returns
    -------
    uint32_t
        Masked to 32 bits

    Notes
    -----
    - Handles large Python integers
    - Masks to 32 bits: value & 0xFFFFFFFF
    """
    if isinstance(value, int):
        return <uint32_t>(value & 0xFFFFFFFF)
    return <uint32_t>value

def _validate_dtype(dtype, allowed_dtypes):
    """
    Validate dtype parameter.

    Parameters
    ----------
    dtype : dtype-like
        Data type to validate
    allowed_dtypes : set of dtype
        Allowed data types

    Returns
    -------
    numpy.dtype
        Normalized dtype

    Raises
    ------
    ValueError
        If dtype not in allowed set
    """
    dtype = np.dtype(dtype)
    if dtype not in allowed_dtypes:
        raise ValueError(
            f"dtype must be one of {allowed_dtypes}, got {dtype}"
        )
    return dtype


def _check_version_compatibility(state_version: str,
                                 current_version: str = SERIALIZATION_VERSION) -> bool:
    """
    Check if serialized state version is compatible with current code.

    Parameters
    ----------
    state_version : str
        Version string from serialized state (e.g., "0.0.0")
    current_version : str, default=SERIALIZATION_VERSION
        Current code version

    Returns
    -------
    bool
        True if compatible, False otherwise

    Raises
    ------
    ValueError
        If version string format is invalid

    Notes
    -----
    - Major version must match (X.x.x compatible with X.y.z only)
    - Minor/patch differences are allowed (forward/backward compatible)
    - Breaking changes only in major versions

    Examples
    --------
    >>> _check_version_compatibility("0.0.0", "0.1.0")
    True
    >>> _check_version_compatibility("0.5.0", "1.0.0")
    False
    """
    try:
        state_major = int(state_version.split(".")[0])
        current_major = int(current_version.split(".")[0])
        return state_major == current_major
    except (ValueError, IndexError, AttributeError) as e:
        raise ValueError(f"Invalid version format: {state_version}") from e


def _validate_state_dict(state: dict, required_keys: set) -> None:
    """
    Validate state dictionary has required keys and correct structure.

    Parameters
    ----------
    state : dict
        State dictionary to validate
    required_keys : set of str
        Required keys that must be present

    Raises
    ------
    TypeError
        If state is not a dict
    ValueError
        If required keys are missing or state is invalid

    Notes
    -----
    - Called by all set_state/deserialize methods
    - Ensures data integrity before restoration
    - Provides clear error messages for debugging

    Examples
    --------
    >>> state = {"seed": 42, "__version__": "0.0.0"}
    >>> _validate_state_dict(state, {"seed"})  # OK
    >>> _validate_state_dict(state, {"seed", "missing"})  # Raises ValueError
    """
    if not isinstance(state, dict):
        raise TypeError(f"State must be dict, got {type(state)}")

    missing = required_keys - set(state.keys())
    if missing:
        raise ValueError(f"State dict missing required keys: {missing}")

    # Validate version if present
    if "__version__" in state:
        if not _check_version_compatibility(state["__version__"]):
            warnings.warn(
                f"State version {state['__version__']} may be incompatible "
                f"with current version {SERIALIZATION_VERSION}. "
                f"Proceeding with caution.",
                UserWarning,
                stacklevel=3
            )


def _add_metadata(state: dict) -> dict:
    """
    Add metadata to state dictionary.

    Parameters
    ----------
    state : dict
        State dictionary

    Returns
    -------
    dict
        State with metadata added

    Notes
    -----
    - Adds: module, version, Python version, NumPy version
    - Useful for debugging version compatibility issues
    - Metadata is optional for deserialization

    Examples
    --------
    >>> state = {"seed": 42}
    >>> state_with_meta = _add_metadata(state)
    >>> print("__version__" in state_with_meta)
    True
    """
    state.setdefault("__version__", SERIALIZATION_VERSION)
    state.setdefault("metadata", {})
    state["metadata"].update({
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
    })
    return state


# ===========================================================================
# KissSeedSequence - NumPy SeedSequence Compatible
# ===========================================================================

class KissSeedSequence:
    """
    Seed sequence compatible with numpy.random.SeedSequence.

    Parameters
    ----------
    entropy : {None, int, sequence of int}, optional
        Entropy source. If None, uses OS randomness.
    spawn_key : tuple of int, default=()
        Spawn key for child sequences
    pool_size : int, default=4
        Pool size (for NumPy compatibility, not used)
    n_children_spawned : int, default=0
        Number of children spawned

    Attributes
    ----------
    entropy : int or None
        Initial entropy value
    spawn_key : tuple of int
        Spawn key tuple
    pool_size : int
        Pool size
    n_children_spawned : int
        Count of spawned children

    Raises
    ------
    ValueError
        If pool_size < 1 or n_children_spawned < 0
    TypeError
        If entropy has invalid type

    See Also
    --------
    Kiss32Random : 32-bit version for smaller datasets
    Kiss64Random : 64-bit version for larger datasets
    KissRandom : Factory function for auto-detecting
    KissBitGenerator : NumPy-compatible bit generator
    KissGenerator : High-level generator using this BitGenerator
    KissRandomState : Inherites from KissGenerator
    default_rng : Convenience function to create generator
    numpy.random.SeedSequence : NumPy's seed sequence implementation

    Notes
    -----
    Simplified implementation of NumPy SeedSequence protocol.
    Compatible but uses simpler mixing algorithm.

    References
    ----------
    .. [1] O'Neill, M.E. (2015). "PCG: A Family of Simple Fast Space-Efficient
           Statistically Good Algorithms for Random Number Generation."
           https://www.pcg-random.org/
    .. [2] NumPy Enhancement Proposal 19: Random Number Generator Policy
           https://numpy.org/neps/nep-0019-rng-policy.html

    Examples
    --------
    >>> seq = KissSeedSequence(42)
    >>> state = seq.generate_state(4, dtype=np.uint32)
    >>> children = seq.spawn(2)
    >>>
    >>> # Serialization
    >>> import pickle
    >>> restored = pickle.loads(pickle.dumps(seq))
    """

    # Class attribute CYTHON_USE_TYPE_SPECS=1
    __module__ = "scikitplot.random"

    def __init__(
        self,
        entropy: int | Sequence[int] | None = None,
        *,
        spawn_key: Sequence[int] = (),
        pool_size: int = 4,
        n_children_spawned: int = 0
    ) -> None:
        """Initialize seed sequence."""
        if pool_size < 1:
            raise ValueError(f"pool_size must be >= 1, got {pool_size}")
        if n_children_spawned < 0:
            raise ValueError(
                f"n_children_spawned must be >= 0, got {n_children_spawned}"
            )

        self.spawn_key = tuple(spawn_key)
        self.pool_size = pool_size
        self.n_children_spawned = n_children_spawned
        # R6-2 (F-35): serialises reading and advancing n_children_spawned.
        self._spawn_lock = threading.RLock()

        # Initialize entropy
        if entropy is None:
            # Use OS entropy (64-bit random value)
            # os.urandom(pool_size * 4)y  # (8 bytes = 64 bits)
            self.entropy = secrets.randbits(64)
        elif isinstance(entropy, int):
            if entropy < 0:
                raise ValueError(f"entropy must be non-negative, got {entropy}")
            # Mask to 64 bits to prevent overflow later
            self.entropy = entropy & 0xFFFFFFFFFFFFFFFF
        elif isinstance(entropy, (list, tuple, Sequence)):
            if not entropy:
                raise ValueError("entropy sequence cannot be empty")
            # Mix sequence into single value
            self.entropy = self._mix_sequence(entropy)
        else:
            raise TypeError(f"entropy must be int, sequence, or None; got {type(entropy)}")

    def _mix_sequence(self, seq: Sequence[int]) -> int:
        """
        Mix sequence of integers into single 64-bit value.

        Parameters
        ----------
        seq : sequence of int
            Values to mix

        Returns
        -------
        int
            Mixed entropy value

        Notes
        -----
        Uses multiplicative congruential mixing with rotation. This is
        simpler than SipHash but sufficient for KISS initialization.
        """
        result = 0
        multiplier = 6364136223846793005

        for i, val in enumerate(seq):
            if not isinstance(val, int) or val < 0:
                raise ValueError(f"all entropy values must be non-negative int, got {val}")
            # Mask to 64 bits
            value = val & 0xFFFFFFFFFFFFFFFF
            # Mix with rotation
            result ^= (value << (i % 64))
            result = (result * multiplier + 1) & 0xFFFFFFFFFFFFFFFF

        return result

    def generate_state(
        self,
        n_words: int,
        dtype: DTypeLike = np.uint32
    ) -> NDArray[np.uint32 | np.uint64]:
        """
        Generate state array for RNG initialization.

        Parameters
        ----------
        n_words : int
            Number of words to generate
        dtype : dtype-like, default=np.uint32
            Output data type (uint32 or uint64)

        Returns
        -------
        ndarray
            State array of requested dtype

        Raises
        ------
        ValueError
            If n_words < 1
            If dtype is not uint32 or uint64

        Notes
        -----
        Generates deterministic state from entropy and spawn_key.
        Uses multiplicative congruential generator for mixing.

        Examples
        --------
        >>> seq = KissSeedSequence(42)
        >>> state = seq.generate_state(4, dtype=np.uint32)
        >>> print(state.shape)
        (4,)
        """
        if n_words < 1:
            raise ValueError(f"n_words must be >= 1, got {n_words}")

        # Validate dtype
        # dtype = np.dtype(dtype)
        # if dtype not in (np.dtype(np.uint32), np.dtype(np.uint64)):
        #     raise ValueError(f"dtype must be uint32 or uint64, got {dtype}")
        dtype = _validate_dtype(
            dtype,
            {np.dtype(np.uint32), np.dtype(np.uint64)}
        )

        # Use Python int arithmetic (prevents overflow)
        state = self.entropy
        multiplier = 6364136223846793005

        # Mix spawn key (pure Python to avoid overflow)
        for key in self.spawn_key:
            state ^= (key & 0xFFFFFFFF)
            state = (state * multiplier + 1) & 0xFFFFFFFFFFFFFFFF

        if dtype == np.uint64:
            # Generate uint64 values
            pool_size_needed = n_words * 2
            pool32 = np.zeros(pool_size_needed, dtype=np.uint32)

            for i in range(pool_size_needed):
                state = (state * multiplier + 1) & 0xFFFFFFFFFFFFFFFF
                pool32[i] = (state >> 32) & 0xFFFFFFFF

            # Combine pairs
            result64 = np.zeros(n_words, dtype=np.uint64)
            for i in range(n_words):
                result64[i] = (
                    (np.uint64(pool32[2*i + 1]) << 32) |
                    np.uint64(pool32[2*i])
                )
            return result64
        else:
            # Generate uint32 values
            pool32 = np.zeros(n_words, dtype=np.uint32)
            for i in range(n_words):
                state = (state * multiplier + 1) & 0xFFFFFFFFFFFFFFFF
                pool32[i] = (state >> 32) & 0xFFFFFFFF
            return pool32

    def spawn(self, n_children: int) -> list:
        """
        Create independent child seed sequences.

        Parameters
        ----------
        n_children : int
            Number of children to spawn

        Returns
        -------
        list of KissSeedSequence
            Independent child sequences

        Raises
        ------
        ValueError
            If n_children < 1

        Notes
        -----
        Each child has a unique spawn_key derived from the parent's spawn_key
        and its position in the child list. This ensures statistical
        independence even with identical entropy.

        The spawn tree structure allows for hierarchical parallelization:
        master → workers → tasks, where each level is independent.

        Examples
        --------
        >>> seq = KissSeedSequence(42)
        >>> children = seq.spawn(3)
        >>> print(len(children))
        3
        """
        if n_children < 1:
            raise ValueError(f"n_children must be >= 1, got {n_children}")

        # Reserve the range under the lock (R6-2): two threads never read the
        # same counter, so no two children share a spawn key. The children
        # are built outside it, from the reserved range.
        with self._spawn_lock:
            first = self.n_children_spawned
            self.n_children_spawned = first + n_children
        return [
            KissSeedSequence(
                entropy=self.entropy,
                spawn_key=self.spawn_key + (first + i,),
                pool_size=self.pool_size,
                n_children_spawned=0,
            )
            for i in range(n_children)
        ]

    # ===================================================================
    # Serialization Support
    # ===================================================================

    def __getstate__(self) -> dict:
        """
        Return state for pickling.

        Returns
        -------
        dict
            State dictionary

        Examples
        --------
        >>> seq = KissSeedSequence(42)
        >>> state = seq.__getstate__()
        >>> print("entropy" in state)
        True
        """
        return self.get_state()

    def __setstate__(self, state: dict) -> None:
        """
        Restore state from pickle.

        Parameters
        ----------
        state : dict
            State from __getstate__

        Examples
        --------
        >>> seq = KissSeedSequence(42)
        >>> state = seq.__getstate__()
        >>> new_seq = KissSeedSequence.__new__(KissSeedSequence)
        >>> new_seq.__setstate__(state)
        """
        _validate_state_dict(state, {"entropy"})
        self.set_state(state)

    def __reduce__(self) -> tuple:
        """
        Return tuple for pickle reconstruction.

        Returns
        -------
        tuple
            (callable, args, state)

        Examples
        --------
        >>> import pickle
        >>> seq = KissSeedSequence(42)
        >>> restored = pickle.loads(pickle.dumps(seq))
        """
        return (
            self.__class__,
            (),
            self.__getstate__(),
        )

    def __reduce_ex__(self, protocol: int) -> tuple:
        """Protocol-specific pickle reduction."""
        return self.__reduce__()

    def get_state(self) -> dict:
        """
        Get current state as dictionary.

        Returns
        -------
        dict
            Complete state dictionary

        Examples
        --------
        >>> seq = KissSeedSequence(42)
        >>> state = seq.get_state()
        >>> print(state["entropy"])
        42
        """
        return {
            "entropy": int(self.entropy),
            "spawn_key": list(self.spawn_key),
            "pool_size": self.pool_size,
            "n_children_spawned": self.n_children_spawned,
            "__version__": SERIALIZATION_VERSION,
        }

    def set_state(self, state: dict) -> None:
        """
        Set state from dictionary.

        Parameters
        ----------
        state : dict
            State from get_state()

        Raises
        ------
        ValueError
            If state is invalid

        Examples
        --------
        >>> seq1 = KissSeedSequence(42)
        >>> state = seq1.get_state()
        >>> seq2 = KissSeedSequence(0)
        >>> seq2.set_state(state)
        >>> print(seq2.entropy == seq1.entropy)
        True
        """
        _validate_state_dict(state, {"entropy"})
        self.entropy = int(state["entropy"]) & 0xFFFFFFFFFFFFFFFF
        self.spawn_key = tuple(state.get("spawn_key", ()))
        self.pool_size = state.get("pool_size", 4)
        self.n_children_spawned = state.get("n_children_spawned", 0)
        if "_spawn_lock" not in self.__dict__:
            # Restored without __init__ (__new__ + __setstate__): the lock is
            # not part of the state.
            self._spawn_lock = threading.RLock()

    def get_params(self, deep: bool = True) -> dict:
        """
        Get parameters (sklearn-style).

        Parameters
        ----------
        deep : bool, default=True
            If True, return params for nested objects

        Returns
        -------
        dict
            Parameter dictionary

        Examples
        --------
        >>> seq = KissSeedSequence(42)
        >>> params = seq.get_params()
        >>> print(params["entropy"])
        42
        """
        return {
            "entropy": int(self.entropy),
            "spawn_key": self.spawn_key,
            "pool_size": self.pool_size,
            "n_children_spawned": self.n_children_spawned,
        }

    def set_params(self, **params):
        """
        Set parameters (sklearn-style).

        Parameters
        ----------
        **params : dict
            Parameters to set

        Returns
        -------
        self
            For method chaining

        Examples
        --------
        >>> seq = KissSeedSequence(42)
        >>> seq.set_params(entropy=123)
        >>> print(seq.entropy)
        123
        """
        for key, value in params.items():
            if key == "entropy":
                self.entropy = int(value) & 0xFFFFFFFFFFFFFFFF
            elif key == "spawn_key":
                self.spawn_key = tuple(value)
            elif key == "pool_size":
                self.pool_size = value
            elif key == "n_children_spawned":
                self.n_children_spawned = value
            else:
                raise ValueError(f"Invalid parameter: {key}")
        return self

    def serialize(self) -> dict:
        """
        Serialize to JSON-compatible dict.

        Returns
        -------
        dict
            JSON-serializable state

        Examples
        --------
        >>> import json
        >>> seq = KissSeedSequence(42)
        >>> data = seq.serialize()
        >>> json_str = json.dumps(data)
        """
        state = self.get_state()
        state["__class__"] = self.__class__.__name__
        state["__module__"] = self.__module__
        return _add_metadata(state)

    @classmethod
    def deserialize(cls, data: dict):
        """
        Deserialize from dictionary.

        Parameters
        ----------
        data : dict
            Serialized state from serialize()

        Returns
        -------
        KissSeedSequence
            Restored instance

        Examples
        --------
        >>> import json
        >>> seq = KissSeedSequence(42)
        >>> json_str = json.dumps(seq.serialize())
        >>> data = json.loads(json_str)
        >>> restored = KissSeedSequence.deserialize(data)
        """
        _validate_state_dict(data, {"entropy"})
        instance = cls.__new__(cls)
        instance.set_state(data)
        return instance

    def to_dict(self) -> dict:
        """Alias for serialize()."""
        return self.serialize()

    @classmethod
    def from_dict(cls, data: dict):
        """Alias for deserialize()."""
        return cls.deserialize(data)

    @property
    def state(self) -> dict:
        """
        Get current state as dictionary.

        Returns
        -------
        dict
            State dictionary with keys:
            - 'entropy': int or None
            - 'spawn_key': tuple of int
            - 'pool_size': int
            - 'n_children_spawned': int

        Notes
        -----
        State can be used for serialization and restoration.

        Examples
        --------
        >>> seq = KissSeedSequence(42)
        >>> state = seq.state
        >>> # Restore with: KissSeedSequence(**state)
        """
        return {
            "entropy": self.entropy,
            "spawn_key": self.spawn_key,
            "pool_size": self.pool_size,
            "n_children_spawned": self.n_children_spawned
        }

    def __repr__(self) -> str:
        return f"{self} at 0x{id(self):X}"

    def __str__(self) -> str:
        return f"{self.__class__.__name__}"


# ===========================================================================
# Low-Level KISS Random (Legacy API with Context Manager Support)
# ===========================================================================
# ===========================================================================
# Kiss32Random - Legacy 32-bit wrapper
# ===========================================================================

cdef class Kiss32Random:
    """
    32-bit KISS RNG with complete serialization support.

    Period: ~2^121 (suitable for <16M data points)

    Parameters
    ----------
    seed : int or None, optional
        Random seed. If None, uses default seed.

    Attributes
    ----------
    default_seed : int
        Default seed value (123456789)
    seed : int
        Current seed (property)
    lock : threading.RLock
        Thread lock (for shared access)

    See Also
    --------
    Kiss64Random : 64-bit version for larger datasets
    KissRandom : Factory function for auto-detecting
    KissSeedSequence : Seed sequence for initialization
    KissBitGenerator : NumPy-compatible bit generator
    KissGenerator : High-level generator using this BitGenerator
    KissRandomState : Inherites from KissGenerator
    default_rng : Convenience function to create generator

    Notes
    -----
    - Period: approximately 2^121
    - Not cryptographically secure
    - Suitable for up to ~2^24 data points
    - For larger datasets, use Kiss64Random
    - Thread-safe via context manager
    - Deterministic: same seed → same sequence
    - Complete pickle/JSON support

    The KISS32 algorithm combines:
    - Linear Congruential Generator (LCG)
    - Xorshift generator
    - Multiply-With-Carry (MWC) generator

    References
    ----------
    .. [1] Marsaglia, G. (1999). "Random Number Generators."

    Examples
    --------
    >>> rng = Kiss32Random(42)
    >>> rng.kiss()  # Random uint32
    >>>
    >>> # Context manager (thread-safe)
    >>> with rng:
    ...     value = rng.kiss()
    >>>
    >>> # Serialization
    >>> import pickle
    >>> restored = pickle.loads(pickle.dumps(rng))
    """

    # Class attribute
    __module__ = "scikitplot.random"
    default_seed = KISS32_DEFAULT_SEED

    # C++ object (stored as pointer)
    cdef CKiss32Random* _rng
    cdef uint32_t _seed
    cdef readonly object lock

    def __cinit__(self, seed: int | None = None):
        """Allocate C++ RNG."""
        cdef uint32_t cseed

        if seed is None:
            cseed = KISS32_DEFAULT_SEED
        else:
            cseed = _safe_to_uint32(seed)

        self._seed = CKiss32Random.normalize_seed(cseed)
        self._rng = new CKiss32Random(self._seed)
        if self._rng is NULL:
            raise MemoryError("Failed to allocate Kiss32Random")

    def __dealloc__(self):
        """C-level destructor (frees C++ object)."""
        if self._rng is not NULL:
            del self._rng
            self._rng = NULL

    def __init__(self, seed: int | None = None):
        """
        Python-level constructor.

        Parameters
        ----------
        seed : int or None
            Initial seed value
        """
        # Initialize lock in __cinit__ to avoid infinite loop
        self.lock = threading.RLock()

    def __repr__(self) -> str:
        """
        Return string representation of Kiss32Random instance.

        Returns
        -------
        str
            String representation showing current seed

        Examples
        --------
        >>> rng = Kiss32Random(42)
        >>> repr(rng)
        'Kiss32Random(seed=42)'
        """
        return f"{self} at 0x{id(self):X}"

    def __str__(self) -> str:
        """
        Return user-friendly string representation.

        Returns
        -------
        str
            String representation
        """
        return f"{self.__class__.__name__}"

    def __enter__(self):
        """Enter context manager (acquire lock)."""
        self.lock.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager (release lock)."""
        self.lock.release()
        return False

    @property
    def seed(self) -> int:
        """
        Get current seed value.

        Returns
        -------
        int
            Current seed

        Examples
        --------
        >>> rng = Kiss32Random(42)
        >>> rng.seed
        42
        """
        return self._seed

    @seed.setter
    def seed(self, value: int) -> None:
        """
        Set new seed and reinitialize generator.

        Parameters
        ----------
        value : int
            New seed value

        Raises
        ------
        ValueError
            If seed out of range
        TypeError
            If seed not an integer

        Examples
        --------
        >>> rng = Kiss32Random()
        >>> rng.seed = 42
        >>> rng.seed
        42
        """
        cdef uint32_t cseed = _safe_to_uint32(value)
        self._seed = CKiss32Random.normalize_seed(cseed)
        with self.lock:
            self._rng.reset(self._seed)

    @staticmethod
    def get_default_seed() -> int:
        """
        Get default seed value.

        Returns
        -------
        int
            Default seed (123456789)

        Examples
        --------
        >>> Kiss32Random.get_default_seed()
        123456789
        """
        return CKiss32Random.get_default_seed()

    @staticmethod
    def normalize_seed(seed: int) -> int:
        """
        Normalize seed to valid non-zero value.

        Parameters
        ----------
        seed : int
            User-provided seed

        Returns
        -------
        int
            Normalized seed (original if non-zero, else default_seed)

        Notes
        -----
        Maps seed==0 to default_seed to avoid degenerate RNG states.

        Examples
        --------
        >>> Kiss32Random.normalize_seed(42)
        42
        >>> Kiss32Random.normalize_seed(0)
        123456789
        """
        if not isinstance(seed, int):
            raise TypeError(f"seed must be int, got {type(seed)}")
        if seed < 0 or seed > UINT32_MAX:
            raise ValueError(
                f"seed must be in [0, {UINT32_MAX}], got {seed}"
            )
        return CKiss32Random.normalize_seed(<uint32_t>seed)

    def reset(self, seed: int) -> None:
        """
        Reset RNG state with new seed.

        Parameters
        ----------
        seed : int
            New seed value

        Raises
        ------
        ValueError
            If seed out of range

        Notes
        -----
        Fully resets all internal state variables.

        Examples
        --------
        >>> rng = Kiss32Random(42)
        >>> values1 = [rng.kiss() for _ in range(5)]
        >>> rng.reset(42)
        >>> values2 = [rng.kiss() for _ in range(5)]
        >>> values1 == values2
        True
        """
        if not isinstance(seed, int):
            raise TypeError(f"seed must be int, got {type(seed)}")
        if seed < 0 or seed > UINT32_MAX:
            raise ValueError(
                f"seed must be in [0, {UINT32_MAX}], got {seed}"
            )

        cdef uint32_t cseed = CKiss32Random.normalize_seed(<uint32_t>seed)
        self._seed = cseed
        with self.lock:
            self._rng.reset(cseed)

    def reset_default(self) -> None:
        """
        Reset to default seed.

        Equivalent to reset(default_seed).

        Examples
        --------
        >>> rng = Kiss32Random()
        >>> rng.reset_default()
        >>> rng.seed == Kiss32Random.default_seed
        True
        """
        self.reset(self.default_seed)

    def set_seed(self, seed: int) -> None:
        """
        Set new seed (alias for reset).

        Parameters
        ----------
        seed : int
            New seed value

        Examples
        --------
        >>> rng = Kiss32Random()
        >>> rng.set_seed(42)
        """
        self.reset(seed)

    # def kiss(self) -> int:
    cpdef uint32_t kiss(self):
        """
        Generate next random 32-bit unsigned integer.

        Returns
        -------
        int
            Random value in [0, 2^32-1]

        Notes
        -----
        This is the core RNG method. Other methods (flip, index) build on it.

        Examples
        --------
        >>> rng = Kiss32Random(42)
        >>> value = rng.kiss()
        >>> 0 <= value < 2**32
        True
        """
        with self.lock:
            return self._rng.kiss()

    # def flip(self) -> int:
    cpdef int flip(self):
        """
        Generate random binary value (0 or 1).

        Returns
        -------
        int
            Either 0 or 1 with equal probability

        Examples
        --------
        >>> rng = Kiss32Random(42)
        >>> rng.flip() in {0, 1}
        True

        Coin flip simulation:

        >>> rng = Kiss32Random(123)
        >>> flips = [rng.flip() for _ in range(1000)]
        >>> abs(sum(flips) - 500) < 50  # Approximately 50% heads
        True
        """
        with self.lock:
            return self._rng.flip()

    # def index(self, n: int) -> int:
    cpdef size_t index(self, object n):
        """
        Generate random index in range [0, n-1].

        Parameters
        ----------
        n : int
            Upper bound (exclusive). Must be >= 0.

        Returns
        -------
        int
            Random integer in [0, n-1], or 0 if n==0

        Raises
        ------
        ValueError
            If n < 0
        TypeError
            If n not an integer
        OverflowError
            If n is larger than the platform's ``size_t``

        Notes
        -----
        - Handles n==0 gracefully (returns 0)
        - Unbiased: a draw below ``2**32 mod n`` is rejected before the
          modulo, so every index is equally likely. For ``n <= 2**32`` a
          seeded stream equals the plain modulo's until the first rejection
          (probability below ``n / 2**32`` per draw); every later output is
          then shifted by one draw.
        - For ``n > 2**32`` two 32-bit draws make one 64-bit value, so every
          index below ``n`` is reachable; such a stream differs from the old
          one, which drew once.
        - ``n`` is any integer except ``bool``.

        Examples
        --------
        >>> rng = Kiss32Random(42)
        >>> idx = rng.index(100)
        >>> 0 <= idx < 100
        True

        Array indexing:

        >>> import numpy as np
        >>> arr = np.arange(100, 200)
        >>> rng = Kiss32Random(42)
        >>> random_element = arr[rng.index(len(arr))]
        """
        cdef uint64_t bound = _index_bound(n)
        if bound == 0:
            return 0
        with self.lock:
            return <size_t>_below_32(self._rng, bound)

    # ===================================================================
    # Serialization Support
    # ===================================================================

    def __getstate__(self):
        """Return state for pickling."""
        return self.get_state()

    def __setstate__(self, state):
        """Restore state from pickle."""
        _validate_state_dict(state, {"seed"})
        self.set_state(state)

    def __reduce__(self):
        """Custom pickle protocol."""
        return (
            self.__class__,
            (int(self._seed),),  # Constructor args
            self.get_state(),  # full state -> __setstate__ resumes (ANNOY-RNG-002, guide 6.16)
        )

    def __reduce_ex__(self, protocol):
        """Protocol-specific pickle."""
        return self.__reduce__()

    def get_state(self):
        """
        Get state dictionary.

        Returns
        -------
        dict
            Complete state

        Examples
        --------
        >>> rng = Kiss32Random(42)
        >>> state = rng.get_state()
        >>> print(state["seed"])
        42
        """
        return {
            "seed": int(self._seed),
            "bit_width": 32,
            "x": int(self._rng.x),
            "y": int(self._rng.y),
            "z": int(self._rng.z),
            "c": int(self._rng.c),
            "__version__": SERIALIZATION_VERSION,
        }

    def set_state(self, state):
        """
        Set state from dictionary.

        Parameters
        ----------
        state : dict
            State from get_state()

        Examples
        --------
        >>> rng1 = Kiss32Random(42)
        >>> state = rng1.get_state()
        >>> rng2 = Kiss32Random(0)
        >>> rng2.set_state(state)
        """
        _validate_state_dict(state, {"seed"})
        self.seed = int(state["seed"])
        # ANNOY-RNG-002 (guide 6.16): restore full continuation state when the
        # words are present; legacy seed-only states fall back to the re-seed.
        if all(k in state for k in ("x", "y", "z", "c")):
            self._rng.x = <uint32_t>(int(state["x"]) & 0xFFFFFFFF)
            self._rng.y = <uint32_t>(int(state["y"]) & 0xFFFFFFFF)
            self._rng.z = <uint32_t>(int(state["z"]) & 0xFFFFFFFF)
            self._rng.c = <uint32_t>(int(state["c"]) & 0xFFFFFFFF)

    def get_params(self, deep=True):
        """
        Get parameters (sklearn-style).

        Parameters
        ----------
        deep : bool, default=True
            Unused, for sklearn compatibility

        Returns
        -------
        dict
            Constructor parameters

        Examples
        --------
        >>> rng = Kiss32Random(42)
        >>> params = rng.get_params()
        >>> print(params)
        {'seed': 42}
        """
        return {"seed": int(self._seed)}

    def set_params(self, **params):
        """
        Set parameters (sklearn-style).

        Parameters
        ----------
        **params : dict
            Parameters to set

        Returns
        -------
        self
            For chaining

        Examples
        --------
        >>> rng = Kiss32Random(42)
        >>> rng.set_params(seed=123)
        >>> print(rng.seed)
        123
        """
        if "seed" in params:
            self.seed = int(params["seed"])
        else:
            for key in params:
                raise ValueError(f"Invalid parameter: {key}")
        return self

    def serialize(self):
        """
        Serialize to JSON-compatible dict.

        Returns
        -------
        dict
            JSON-serializable state

        Examples
        --------
        >>> import json
        >>> rng = Kiss32Random(42)
        >>> data = rng.serialize()
        >>> json_str = json.dumps(data)
        """
        state = self.get_state()
        state["__class__"] = "Kiss32Random"
        state["__module__"] = self.__module__
        return _add_metadata(state)

    @classmethod
    def deserialize(cls, data):
        """
        Deserialize from dict.

        Parameters
        ----------
        data : dict
            Serialized state

        Returns
        -------
        Kiss32Random
            Restored instance

        Examples
        --------
        >>> import json
        >>> rng = Kiss32Random(42)
        >>> json_str = json.dumps(rng.serialize())
        >>> data = json.loads(json_str)
        >>> restored = Kiss32Random.deserialize(data)
        """
        _validate_state_dict(data, {"seed"})
        return cls(seed=int(data["seed"]))

    def to_dict(self):
        """Alias for serialize()."""
        return self.serialize()

    @classmethod
    def from_dict(cls, data):
        """Alias for deserialize()."""
        return cls.deserialize(data)


# ===========================================================================
# Kiss64Random - Legacy 64-bit wrapper
# ===========================================================================

cdef class Kiss64Random:
    """
    Low-level 64-bit KISS RNG with context manager support.

    This class provides direct access to the C++ Kiss64Random implementation.
    For most use cases, prefer KissGenerator or default_rng() instead.
    Period: ~2^250 (suitable for billions of data points)

    Parameters
    ----------
    seed : int or None, default=None
        Initial seed value. If None, uses default seed (1234567890987654321).
        Must be in range [0, 2^64-1].

    Attributes
    ----------
    default_seed : int
        Default seed value (1234567890987654321)
    seed : int
        Current seed value (property, get/set)
    lock : threading.RLock
        Thread lock (for shared access)

    See Also
    --------
    Kiss32Random : 32-bit version for smaller datasets
    KissRandom : Factory function for auto-detecting
    KissSeedSequence : Seed sequence for initialization
    KissBitGenerator : NumPy-compatible bit generator
    KissGenerator : High-level generator using this BitGenerator
    KissRandomState : Inherites from KissGenerator
    default_rng : Convenience function to create generator

    Notes
    -----
    - Period: approximately 2^250
    - Not cryptographically secure
    - Recommended for datasets larger than ~16 million points
    - Slightly slower than Kiss32Random but much longer period
    - Thread-safe via context manager
    - Deterministic: same seed → same sequence
    - Complete pickle/JSON support
    - Preferred for large-scale applications

    Examples
    --------
    >>> rng = Kiss64Random(42)
    >>> rng.kiss()  # Random uint64
    >>>
    >>> # Context manager (thread-safe)
    >>> with rng:
    ...     value = rng.kiss()
    >>>
    >>> # Serialization
    >>> import pickle
    >>> restored = pickle.loads(pickle.dumps(rng))
    """

    # Class attribute
    __module__ = "scikitplot.random"
    default_seed = KISS64_DEFAULT_SEED

    # C++ object (stored as pointer)
    cdef CKiss64Random* _rng
    cdef uint64_t _seed
    cdef readonly object lock

    def __cinit__(self, seed: int | None = None):
        """Allocate C++ RNG. C-level constructor."""
        cdef uint64_t cseed

        if seed is None:
            cseed = KISS32_DEFAULT_SEED
        else:
            cseed = _safe_to_uint64(seed)

        self._seed = CKiss64Random.normalize_seed(cseed)
        self._rng = new CKiss64Random(self._seed)
        if self._rng is NULL:
            raise MemoryError("Failed to allocate Kiss64Random")

    def __dealloc__(self):
        """Free C++ RNG. C-level destructor."""
        if self._rng is not NULL:
            del self._rng
            self._rng = NULL

    def __init__(self, seed: int | None = None):
        """Python-level constructor."""
        # Initialize lock in __cinit__ to avoid infinite loop
        self.lock = threading.RLock()

    def __repr__(self) -> str:
        """Return string representation."""
        return f"{self} at 0x{id(self):X}"

    def __str__(self) -> str:
        """Return user-friendly string representation."""
        return f"{self.__class__.__name__}"

    def __enter__(self):
        """Enter context manager (acquire lock)."""
        self.lock.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager (release lock)."""
        self.lock.release()
        return False

    @property
    def seed(self) -> int:
        """Get current seed value."""
        return self._seed

    @seed.setter
    def seed(self, value: int) -> None:
        """Set new seed and reinitialize generator."""
        cdef uint64_t cseed = _safe_to_uint64(value)
        self._seed = CKiss64Random.normalize_seed(cseed)
        with self.lock:
            self._rng.reset(self._seed)

    @staticmethod
    def get_default_seed() -> int:
        """Get default seed value."""
        return CKiss64Random.get_default_seed()

    @staticmethod
    def normalize_seed(seed: int) -> int:
        """Normalize seed to valid non-zero value."""
        if not isinstance(seed, int):
            raise TypeError(f"seed must be int, got {type(seed)}")
        if seed < 0:
            raise ValueError(f"seed must be non-negative, got {seed}")
        return CKiss64Random.normalize_seed(<uint64_t>(seed & UINT64_MAX))

    def reset(self, seed: int) -> None:
        """Reset RNG state with new seed."""
        if not isinstance(seed, int):
            raise TypeError(f"seed must be int, got {type(seed)}")
        if seed < 0:
            raise ValueError(f"seed must be non-negative, got {seed}")

        cdef uint64_t cseed = CKiss64Random.normalize_seed(
            <uint64_t>(seed & UINT64_MAX)
        )
        self._seed = cseed
        with self.lock:
            self._rng.reset(cseed)

    def reset_default(self) -> None:
        """Reset to default seed."""
        self.reset(self.default_seed)

    def set_seed(self, seed: int) -> None:
        """Set new seed (alias for reset)."""
        self.reset(seed)

    # def kiss(self) -> int:
    cpdef uint64_t kiss(self):
        """
        Generate next random 64-bit unsigned integer.

        Returns
        -------
        int
            Random value in [0, 2^64-1]
        """
        with self.lock:
            return self._rng.kiss()

    # def flip(self) -> int:
    cpdef int flip(self):
        """Generate random binary value (0 or 1)."""
        with self.lock:
            return self._rng.flip()

    # def index(self, n: int) -> int:
    cpdef size_t index(self, object n):
        """
        Generate random index in range [0, n-1].

        Parameters
        ----------
        n : int
            Upper bound (exclusive). Must be >= 0; ``0`` returns 0.

        Returns
        -------
        int

        Raises
        ------
        ValueError
            If n < 0
        TypeError
            If n is not an integer
        OverflowError
            If n is larger than the platform's ``size_t``

        Notes
        -----
        Unbiased: a draw below ``2**64 mod n`` is rejected before the modulo
        (see :meth:`Kiss32Random.index`).
        """
        cdef uint64_t bound = _index_bound(n)
        if bound == 0:
            return 0
        with self.lock:
            return <size_t>_below_64(self._rng, bound)

    # ===================================================================
    # Serialization Support
    # ===================================================================

    def __getstate__(self):
        """Return state for pickling."""
        return self.get_state()

    def __setstate__(self, state):
        """Restore state from pickle."""
        _validate_state_dict(state, {"seed"})
        self.set_state(state)

    def __reduce__(self):
        """Custom pickle protocol."""
        return (
            self.__class__,
            (int(self._seed),),  # Constructor args
            self.get_state(),  # full state -> __setstate__ resumes (ANNOY-RNG-002, guide 6.16)
        )

    def __reduce_ex__(self, protocol):
        """Protocol-specific pickle."""
        return self.__reduce__()

    def get_state(self):
        """
        Get state dictionary.

        Returns
        -------
        dict
            Complete state

        Examples
        --------
        >>> rng = Kiss64Random(42)
        >>> state = rng.get_state()
        >>> print(state["seed"])
        42
        """
        return {
            "seed": int(self._seed),
            "bit_width": 64,
            "x": int(self._rng.x),
            "y": int(self._rng.y),
            "z": int(self._rng.z),
            "c": int(self._rng.c),
            "__version__": SERIALIZATION_VERSION,
        }

    def set_state(self, state):
        """
        Set state from dictionary.

        Parameters
        ----------
        state : dict
            State from get_state()

        Examples
        --------
        >>> rng1 = Kiss64Random(42)
        >>> state = rng1.get_state()
        >>> rng2 = Kiss64Random(0)
        >>> rng2.set_state(state)
        """
        _validate_state_dict(state, {"seed"})
        self.seed = int(state["seed"])
        # ANNOY-RNG-002 (guide 6.16): restore full continuation state when the
        # words are present; legacy seed-only states fall back to the re-seed.
        if all(k in state for k in ("x", "y", "z", "c")):
            self._rng.x = <uint64_t>(int(state["x"]) & 0xFFFFFFFFFFFFFFFF)
            self._rng.y = <uint64_t>(int(state["y"]) & 0xFFFFFFFFFFFFFFFF)
            self._rng.z = <uint64_t>(int(state["z"]) & 0xFFFFFFFFFFFFFFFF)
            self._rng.c = <uint64_t>(int(state["c"]) & 0xFFFFFFFFFFFFFFFF)

    def get_params(self, deep=True):
        """
        Get parameters (sklearn-style).

        Parameters
        ----------
        deep : bool, default=True
            Unused, for sklearn compatibility

        Returns
        -------
        dict
            Constructor parameters

        Examples
        --------
        >>> rng = Kiss64Random(42)
        >>> params = rng.get_params()
        >>> print(params)
        {'seed': 42}
        """
        return {"seed": int(self._seed)}

    def set_params(self, **params):
        """
        Set parameters (sklearn-style).

        Parameters
        ----------
        **params : dict
            Parameters to set

        Returns
        -------
        self
            For chaining

        Examples
        --------
        >>> rng = Kiss64Random(42)
        >>> rng.set_params(seed=123)
        >>> print(rng.seed)
        123
        """
        if "seed" in params:
            self.seed = int(params["seed"])
        else:
            for key in params:
                raise ValueError(f"Invalid parameter: {key}")
        return self

    def serialize(self):
        """
        Serialize to JSON-compatible dict.

        Returns
        -------
        dict
            JSON-serializable state

        Examples
        --------
        >>> import json
        >>> rng = Kiss64Random(42)
        >>> data = rng.serialize()
        >>> json_str = json.dumps(data)
        """
        state = self.get_state()
        state["__class__"] = "Kiss64Random"
        state["__module__"] = self.__module__
        return _add_metadata(state)

    @classmethod
    def deserialize(cls, data):
        """
        Deserialize from dict.

        Parameters
        ----------
        data : dict
            Serialized state

        Returns
        -------
        Kiss64Random
            Restored instance

        Examples
        --------
        >>> import json
        >>> rng = Kiss64Random(42)
        >>> json_str = json.dumps(rng.serialize())
        >>> data = json.loads(json_str)
        >>> restored = Kiss64Random.deserialize(data)
        """
        _validate_state_dict(data, {"seed"})
        return cls(seed=int(data["seed"]))

    def to_dict(self):
        """Alias for serialize()."""
        return self.serialize()

    @classmethod
    def from_dict(cls, data):
        """Alias for deserialize()."""
        return cls.deserialize(data)

# ===========================================================================
# Auto-detecting KissRandom (NEW!)
# ===========================================================================

def KissRandom(seed=None, bit_width=None):
    """
    Factory function for auto-detecting 32-bit vs 64-bit RNG.

    Parameters
    ----------
    seed : int or None, optional
        Random seed
    bit_width : {None, 'auto', 32, 64}, default=None
        Bit width selection:
        - None or 'auto': Auto-detect based on system
        - 32: Force 32-bit
        - 64: Force 64-bit

    Returns
    -------
    Kiss32Random or Kiss64Random
        RNG instance

    See Also
    --------
    Kiss32Random : 32-bit version for smaller datasets
    Kiss64Random : 64-bit version for larger datasets
    KissSeedSequence : Seed sequence for initialization
    KissBitGenerator : NumPy-compatible bit generator
    KissGenerator : High-level generator using this BitGenerator
    KissRandomState : Inherites from KissGenerator
    default_rng : Convenience function to create generator

    Examples
    --------
    >>> rng = KissRandom(42)  # Auto-detect
    >>> rng = KissRandom(42, bit_width=32)  # Force 32-bit
    >>> rng = KissRandom(42, bit_width=64)  # Force 64-bit
    >>> rng = KissRandom(42, bit_width=None)  # Auto-detect
    """
    if bit_width is None or bit_width == "auto":
        bit_width = _detect_optimal_bit_width()
    elif bit_width not in (32, 64):
        raise ValueError(f"bit_width must be None, 'auto', 32, or 64; got {bit_width}")

    if bit_width == 32:
        return Kiss32Random(seed)
    else:
        return Kiss64Random(seed)

# ===========================================================================
# C Type, Callback Functions for NumPy Generator Interface
# ===========================================================================


cdef uint64_t kiss64_next_uint64(void *st) noexcept nogil:
    """C callback for next_uint64 - called by NumPy Generator."""
    cdef CKiss64Random *rng = <CKiss64Random *>st
    return rng.kiss()

cdef uint32_t kiss64_next_uint32(void *st) noexcept nogil:
    """C callback for next_uint32 - called by NumPy Generator."""
    cdef CKiss64Random *rng = <CKiss64Random *>st
    cdef uint64_t val = rng.kiss()
    return <uint32_t>(val >> 32)

cdef double kiss64_next_double(void *st) noexcept nogil:
    """C callback for next_double - called by NumPy Generator.

    Returns a double in the half-open interval [0, 1) using the top 53 bits and
    an exact power-of-two scale (ANNOY-RNG-001, guide 6.15). The old
    ``val / UINT64_MAX`` could return exactly 1.0 for a maximal draw.
    """
    cdef CKiss64Random *rng = <CKiss64Random *>st
    cdef uint64_t val = rng.kiss()
    return <double>(val >> KISS_F64_SHIFT) * KISS_F64_SCALE

cdef uint64_t kiss64_next_raw(void *st) noexcept nogil:
    """C callback for next_raw - called by NumPy Generator."""
    return kiss64_next_uint64(st)

# Similar callbacks for 32-bit
cdef uint64_t kiss32_next_uint64(void *st) noexcept nogil:
    """C callback for next_uint64 from 32-bit RNG."""
    cdef CKiss32Random *rng = <CKiss32Random *>st
    cdef uint64_t high = rng.kiss()
    cdef uint64_t low = rng.kiss()
    return (high << 32) | low

cdef uint32_t kiss32_next_uint32(void *st) noexcept nogil:
    """C callback for next_uint32 from 32-bit RNG."""
    cdef CKiss32Random *rng = <CKiss32Random *>st
    return rng.kiss()

cdef double kiss32_next_double(void *st) noexcept nogil:
    """C callback for next_double from 32-bit RNG."""
    return (<double>kiss32_next_uint32(st)) / (<double>UINT32_MAX)

cdef uint64_t kiss32_next_raw(void *st) noexcept nogil:
    """C callback for next_raw from 32-bit RNG."""
    return kiss32_next_uint64(st)

# ===========================================================================
# KissBitGenerator - NumPy-compatible BitGenerator Protocol
# ===========================================================================

cdef uint64_t kiss_random_raw(void* st) noexcept nogil:
    """
    C callback for NumPy BitGenerator protocol.

    This function is called by NumPy to generate raw random bits.
    """
    cdef CKiss64Random* rng = <CKiss64Random*>st
    return rng.kiss()

cdef class KissBitGenerator:
    """
    NumPy-compatible BitGenerator using KISS algorithm with complete serialization.

    Parameters
    ----------
    seed : {None, int, SeedSequence, KissSeedSequence}, optional, default=None
        Random seed or seed sequence:
        - int: Direct seed value
        - SeedSequence: Use its generated state
        - None: Use OS entropy via secrets.token_bytes()
    bit_width : int, default=None
        Generator bit width (32 or 64)
        - 32: Uses Kiss32Random (faster, period ~2^121)
        - 64: Uses Kiss64Random (slower, period ~2^250)

    Attributes
    ----------
    lock : threading.RLock
        Lock for thread-safe access (NumPy protocol requirement)
    seed_seq : KissSeedSequence
        Underlying seed sequence

    See Also
    --------
    Kiss32Random : 32-bit version for smaller datasets
    Kiss64Random : 64-bit version for larger datasets
    KissRandom : Factory function for auto-detecting
    KissSeedSequence : Seed sequence for initialization
    KissGenerator : High-level generator using this BitGenerator
    KissRandomState : Inherites from KissGenerator
    default_rng : Convenience function to create generator
    numpy.random.BitGenerator : NumPy's BitGenerator base class

    Notes
    -----
    The bit_width parameter determines internal generator:

    - 32: Uses Kiss32Random (faster, period ~2^121)
    - 64: Uses Kiss64Random (slower, period ~2^250)
    - NumPy BitGenerator protocol compatible
    - Thread-safe via lock
    - Complete pickle/JSON support

    For NumPy compatibility, random_raw() always returns uint64 values
    regardless of internal bit width.

    Examples
    --------
    >>> bg = KissBitGenerator(42)
    >>> bg.random_raw()
    >>>
    >>> # NOTE: Due to C API differences, use KissGenerator instead
    >>> # of wrapping in numpy.random.Generator
    >>> gen = KissGenerator(bg)
    >>> gen.random(10)
    >>>
    >>> # Serialization
    >>> import pickle
    >>> restored = pickle.loads(pickle.dumps(bg))
    """

    # Class attribute
    __module__ = "scikitplot.random"

    cdef CKiss32Random* _rng32
    cdef CKiss64Random* _rng
    cdef uint64_t _seed
    cdef readonly object lock
    cdef bitgen_t _bitgen
    cdef int _bit_width
    # Capsule is created once in __init__ and returned on every .capsule access.
    # Lifetime safety: NumPy's Generator holds a Python reference to this
    # KissBitGenerator, which prevents garbage collection while the capsule
    # is live.  The capsule does NOT own _bitgen; the extension-type object does.
    cdef object _capsule

    cdef public object seed_seq  # readonly

    def __cinit__(self):
        """Allocate C++ RNG."""
        self._rng = NULL  # Initialize to NULL first
        self._rng32 = NULL

    def __init__(
        self,
        seed: Optional[Union[int, KissSeedSequence]] = None,
        bit_width: int = None
    ):
        """Initialize the bit generator."""
        # Handle seed types (NumPy-compatible)
        if seed is None:
            # Use OS entropy
            self.seed_seq = KissSeedSequence()
        elif isinstance(seed, int):
            # Create KissSeedSequence from int
            self.seed_seq = KissSeedSequence(seed)
        elif isinstance(seed, KissSeedSequence):
            # Use directly
            self.seed_seq = seed
        elif hasattr(seed, "generate_state"):
            # NumPy SeedSequence or compatible
            self.seed_seq = KissSeedSequence(
                int(seed.entropy) if hasattr(seed, "entropy") else 0
            )
        else:
            raise TypeError(
                f"seed must be None, int, or SeedSequence; got {type(seed)}"
            )

        # Extract seed value (safely)
        cdef uint64_t cseed = _safe_to_uint64(self.seed_seq.entropy)
        self._seed = CKiss64Random.normalize_seed(cseed)

        # Allocate C++ RNG
        self._rng = new CKiss64Random(self._seed)
        if self._rng is NULL:
            raise MemoryError("Failed to allocate Kiss64Random")

        # Create lock
        self.lock = threading.RLock()

        # Setup bitgen_t for NumPy.
        # All four function-pointer slots must be non-NULL.  NumPy's C-level
        # distribution code calls next_uint32 and next_double directly without
        # a null-check — leaving them NULL causes an immediate SIGSEGV.
        self._bitgen.state = <void*>self._rng
        self._bitgen.next_uint64 = &kiss64_next_uint64
        self._bitgen.next_uint32 = &kiss64_next_uint32
        self._bitgen.next_double = &kiss64_next_double
        self._bitgen.next_raw = &kiss64_next_uint64

        # Create the PyCapsule exactly once and store it on the instance.
        # Returning the *same* capsule object on every .capsule access is
        # required: NumPy's Generator compares capsule identity on assignment
        # and some distributions cache the pointer internally.
        self._capsule = PyCapsule_New(
            <void *>&self._bitgen,
            "BitGenerator",
            NULL,
        )

        # Initialize RNG based on bit width
        # if self._bit_width == 32:
        #     state = self.seed_seq.generate_state(1, dtype=np.uint32)
        #     self._rng32 = new CKiss32Random(<uint32_t>state[0])
        #     if self._rng32 == NULL:
        #         raise MemoryError("Failed to allocate Kiss32Random")
        #     # Setup bitgen_t structure for NumPy
        #     self._bitgen.state = <void *>self._rng32
        #     self._bitgen.next_uint64 = &kiss32_next_uint64
        #     self._bitgen.next_uint32 = &kiss32_next_uint32
        #     self._bitgen.next_double = &kiss32_next_double
        #     self._bitgen.next_raw = &kiss32_next_raw

    def __dealloc__(self):
        """Clean up C++ objects."""
        if self._rng != NULL:
            del self._rng
            self._rng = NULL
        if self._rng32 != NULL:
            del self._rng32
            self._rng32 = NULL

    def __repr__(self) -> str:
        return f"{self} at 0x{id(self):X}"

    def __str__(self) -> str:
        return f"{self.__class__.__name__}"

    def __enter__(self):
        """Context manager entry."""
        self.lock.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.lock.release()
        return False

    def random_raw(self, size=None, output=True):
        """
        Generate random uint64 values.

        Parameters
        ----------
        size : int, tuple of ints, or None
            Output shape
        output : bool, default=True
            If True, return values. If False, just advance state.

        Returns
        -------
        int or ndarray
            Random uint64 values

        Examples
        --------
        >>> bg = KissBitGenerator(seed=42)
        >>> bg.random_raw()  # Single value
        <class 'int'>

        >>> bg.random_raw(10)  # 10 values
        >>> bg.random_raw((3, 4))  # 3x4 array
        """
        if size is None:
            if not output:
                with self.lock:
                    self._rng.kiss()
                return None

            with self.lock:
                return self._rng.kiss()

        # Normalize size
        if isinstance(size, int):
            size = (size,)
        elif not isinstance(size, tuple):
            size = tuple(size)

        # Calculate total
        n_total = int(np.prod(size))

        if not output:
            with self.lock:
                for _ in range(n_total):
                    self._rng.kiss()
            return None

        # Allocate and fill
        cdef cnp.ndarray[uint64_t, ndim=1] result = np.empty(n_total, dtype=np.uint64)
        cdef size_t i

        with self.lock:
            for i in range(n_total):
                result[i] = self._rng.kiss()

        return result.reshape(size)

    def spawn(self, n_children: int) -> list[KissBitGenerator]:
        """
        Create independent child BitGenerators (NumPy protocol).

        Parameters
        ----------
        n_children : int
            Number of children to spawn

        Returns
        -------
        list of KissBitGenerator
            Independent bit generators

        Raises
        ------
        ValueError
            If n_children < 1

        Notes
        -----
        This is REQUIRED by NumPy's BitGenerator protocol.
        Each child is statistically independent.

        Examples
        --------
        >>> bg = KissBitGenerator(42)
        >>> children = bg.spawn(3)
        >>> print(len(children))
        3
        >>> # Use in parallel workers
        """
        child_seed_seqs = self.seed_seq.spawn(n_children)
        return [
            KissBitGenerator(seed=child_seq)
            for child_seq in child_seed_seqs
        ]

    @property
    def capsule(self):
        """
        PyCapsule for NumPy C API (BitGenerator protocol requirement).

        Returns
        -------
        PyCapsule
            Wraps the internal ``bitgen_t`` struct pointer under the name
            ``"BitGenerator"``.

        Notes
        -----
        - The same capsule object is returned on every access.  NumPy's
          ``Generator`` caches the pointer; a new capsule per call would
          break pointer identity checks and could expose a dangling pointer
          if the previous capsule were retained after the generator's state
          changed.
        - The capsule does **not** own ``_bitgen``.  The ``KissBitGenerator``
          extension-type object owns it, and Python's reference counting keeps
          the object alive as long as any ``numpy.random.Generator`` built on
          top of it is alive.
        """
        return self._capsule

    # @property
    # def seed_seq(self):
    #     """
    #     Seed sequence used for initialization.
    #
    #     Returns
    #     -------
    #     KissSeedSequence
    #         The seed sequence instance
    #
    #     Notes
    #     -----
    #     This is REQUIRED by NumPy's BitGenerator protocol.
    #     """
    #     return self.seed_seq

    @property
    def state(self) -> dict:
        """Get state dict (NumPy protocol)."""
        return self.get_state()

    @state.setter
    def state(self, value: dict):
        """Set state from dict (NumPy protocol)."""
        self.set_state(value)

    # ===================================================================
    # Serialization Support
    # ===================================================================

    def __getstate__(self):
        """Return state for pickling."""
        return self.get_state()

    def __setstate__(self, state):
        """Restore state from pickle."""
        _validate_state_dict(state, {"seed_sequence", "seed_sequence_state"})
        self.set_state(state)

    def __reduce__(self):
        """
        Custom pickle protocol.

        Returns
        -------
        tuple
            ``(callable, args, state)`` triple consumed by pickle.

        Notes
        -----
        The third element is the full state dict returned by
        ``__getstate__()``.  Returning ``None`` here (the previous behaviour)
        meant ``__setstate__`` was never called, so any values generated after
        construction were silently discarded on unpickling — the restored
        generator always restarted from position 0 for that seed.
        """
        return (
            self.__class__,
            (),               # __init__ is called with no args (seed=None default)
            self.__getstate__(),
        )

    def __reduce_ex__(self, protocol):
        """Protocol-specific pickle."""
        return self.__reduce__()

    def get_state(self):
        """
        Get state dictionary.

        Returns
        -------
        dict
            Complete state

        Examples
        --------
        >>> bg = KissBitGenerator(42)
        >>> state = bg.get_state()
        >>> print("seed_sequence" in state)
        True
        """
        state = {
            "seed_sequence": f"{self.seed_seq.__class__.__name__}",
            "seed_sequence_state": {
                "seed": int(self._seed),
                "seed_seq": self.seed_seq.get_state(),
            },
            "__version__": SERIALIZATION_VERSION,
        }
        # ANNOY-RNG-002 (guide 6.16): capture the live generator words so restore
        # resumes the stream exactly, rather than restarting from the seed.
        if self._bit_width == 32 and self._rng32 is not NULL:
            state["rng_state"] = {
                "bit_width": 32,
                "x": int(self._rng32.x), "y": int(self._rng32.y),
                "z": int(self._rng32.z), "c": int(self._rng32.c),
            }
        elif self._rng is not NULL:
            state["rng_state"] = {
                "bit_width": 64,
                "x": int(self._rng.x), "y": int(self._rng.y),
                "z": int(self._rng.z), "c": int(self._rng.c),
            }
        return state

    def set_state(self, state):
        """
        Set state from dictionary.

        Parameters
        ----------
        state : dict
            State from get_state()

        Examples
        --------
        >>> bg1 = KissBitGenerator(42)
        >>> state = bg1.get_state()
        >>> bg2 = KissBitGenerator(0)
        >>> bg2.set_state(state)
        """
        _validate_state_dict(state, {"seed_sequence", "seed_sequence_state"})

        inner_state = state["seed_sequence_state"]
        seed_value = int(inner_state["seed"])

        # Update seed_seq if present
        if "seed_seq" in inner_state:
            self.seed_seq.set_state(inner_state["seed_seq"])

        # Reset RNG
        cdef uint64_t cseed = _safe_to_uint64(seed_value)
        self._seed = CKiss64Random.normalize_seed(cseed)
        with self.lock:
            self._rng.reset(self._seed)
            # ANNOY-RNG-002 (guide 6.16): restore full continuation words when
            # present; legacy seed-only states keep the re-seed above.
            rng_state = state.get("rng_state")
            if rng_state and all(k in rng_state for k in ("x", "y", "z", "c")):
                if self._bit_width == 32 and self._rng32 is not NULL:
                    self._rng32.x = <uint32_t>(int(rng_state["x"]) & 0xFFFFFFFF)
                    self._rng32.y = <uint32_t>(int(rng_state["y"]) & 0xFFFFFFFF)
                    self._rng32.z = <uint32_t>(int(rng_state["z"]) & 0xFFFFFFFF)
                    self._rng32.c = <uint32_t>(int(rng_state["c"]) & 0xFFFFFFFF)
                elif self._rng is not NULL:
                    self._rng.x = <uint64_t>(int(rng_state["x"]) & 0xFFFFFFFFFFFFFFFF)
                    self._rng.y = <uint64_t>(int(rng_state["y"]) & 0xFFFFFFFFFFFFFFFF)
                    self._rng.z = <uint64_t>(int(rng_state["z"]) & 0xFFFFFFFFFFFFFFFF)
                    self._rng.c = <uint64_t>(int(rng_state["c"]) & 0xFFFFFFFFFFFFFFFF)

    def get_params(self, deep=True):
        """
        Get parameters (sklearn-style).

        Parameters
        ----------
        deep : bool, default=True
            If True, include nested params

        Returns
        -------
        dict
            Parameters

        Examples
        --------
        >>> bg = KissBitGenerator(42)
        >>> params = bg.get_params()
        """
        params = {"seed": int(self._seed)}
        if deep and self.seed_seq is not None:
            params["seed_seq"] = self.seed_seq.get_params(deep=True)
        return params

    def set_params(self, **params):
        """
        Set parameters (sklearn-style).

        Parameters
        ----------
        **params : dict
            Parameters to set

        Returns
        -------
        self

        Examples
        --------
        >>> bg = KissBitGenerator(42)
        >>> bg.set_params(seed=123)
        """
        cdef uint64_t cseed

        if "seed" in params:
            seed_value = int(params["seed"])
            cseed = _safe_to_uint64(seed_value)
            self._seed = CKiss64Random.normalize_seed(cseed)
            with self.lock:
                self._rng.reset(self._seed)

        if "seed_seq" in params and self.seed_seq is not None:
            self.seed_seq.set_params(**params["seed_seq"])

        return self

    def serialize(self):
        """
        Serialize to JSON-compatible dict.

        Returns
        -------
        dict
            JSON-serializable state

        Examples
        --------
        >>> import json
        >>> bg = KissBitGenerator(42)
        >>> data = bg.serialize()
        >>> json_str = json.dumps(data)
        """
        state = self.get_state()
        state["__class__"] = "KissBitGenerator"
        state["__module__"] = self.__module__
        return _add_metadata(state)

    @classmethod
    def deserialize(cls, data):
        """
        Deserialize from dict.

        Parameters
        ----------
        data : dict
            Serialized state

        Returns
        -------
        KissBitGenerator
            Restored instance

        Examples
        --------
        >>> import json
        >>> bg = KissBitGenerator(42)
        >>> json_str = json.dumps(bg.serialize())
        >>> data = json.loads(json_str)
        >>> restored = KissBitGenerator.deserialize(data)
        """
        _validate_state_dict(data, {"seed_sequence", "seed_sequence_state"})

        inner_state = data["seed_sequence_state"]
        seed_value = int(inner_state["seed"])

        # Reconstruct seed_seq if present
        seed_seq = None
        if "seed_seq" in inner_state:
            seed_seq = KissSeedSequence.deserialize(inner_state["seed_seq"])

        instance = cls(seed=seed_value)
        if seed_seq is not None:
            instance.seed_seq = seed_seq

        return instance

    def to_dict(self):
        """Alias for serialize()."""
        return self.serialize()

    @classmethod
    def from_dict(cls, data):
        """Alias for deserialize()."""
        return cls.deserialize(data)

    def _benchmark(self, cnt: int, method: str = "uint64") -> None:
        """
        Run performance benchmark.

        Parameters
        ----------
        cnt : int
            Number of values to generate.  Must be >= 1.
        method : {'uint64', 'uint32', 'double'}, default='uint64'
            Slot to exercise:

            - ``'uint64'`` — Python-visible ``random_raw()`` (measures full
              Python API overhead).
            - ``'uint32'`` — raw C++ ``kiss()`` call (measures core RNG
              throughput with minimal Python overhead).
            - ``'double'`` — ``random_raw()`` followed by float division
              (measures Python API + scalar arithmetic overhead).

        Notes
        -----
        The ``'uint32'`` branch uses a typed ``cdef uint64_t`` local so that
        the C++ return value is **not** boxed into a Python ``int`` object on
        each iteration.  Boxing would (a) measure allocator overhead instead
        of RNG throughput, and (b) trigger a GCC ``-Wstringop-overflow``
        false positive under Python 3.13t's atomic ``Py_INCREF`` expansion.

        Examples
        --------
        >>> bg = KissBitGenerator(42)
        >>> bg._benchmark(1_000_000, method="uint64")
        """
        # cdef declarations must precede all Python executable statements.
        # 'import time' was moved to the module-level imports for this reason.
        # cdef size_t _i
        cdef size_t _cnt = <size_t>cnt
        # Typed sink variable — keeps kiss() results at C level, no boxing.
        cdef uint64_t _val

        if cnt < 1:
            raise ValueError(f"cnt must be >= 1, got {cnt}")

        start = time.perf_counter()

        # int64, uint64, double
        if method in ["uint64", "double"]:
            if method == "uint64":
                # Measures full Python-API round-trip including GIL overhead.
                for _ in range(_cnt):
                    self.random_raw()
            elif method == "double":
                # Measures Python API + float division overhead.
                for _ in range(_cnt):
                    self.random_raw() / (2**64)
        # int32, uint32, float
        elif method in ["uint32", "float"]:
            if method == "uint32":
                # Measures raw C++ RNG throughput.  Result is captured in a typed
                # local so no Python int object is created on the heap.
                with self.lock:
                    for _ in range(_cnt):
                        _val = self._rng.kiss()
            elif method == "float":
                # Measures Python API + float division overhead.
                with self.lock:
                    for _ in range(_cnt):
                        _val = self._rng.kiss() / (2**32)
        else:
            raise ValueError(
                f"method must be 'uint64', 'uint32', 'float', or 'double'; got {method!r}"
            )

        elapsed = time.perf_counter() - start
        print(f"Generated {cnt:,} {method} values in {elapsed:.4f}s")
        print(f"Rate: {cnt / elapsed:,.0f} values/sec")


# ===========================================================================
# High-Level Generator (NumPy-Compatible)
# ===========================================================================

cdef class KissGenerator:
    """
    High-level random number generator using KISS algorithm.

    Provides NumPy-compatible interface for common distributions
    with complete serialization support.
    For advanced distributions, wrap KissBitGenerator in numpy.random.Generator.

    Parameters
    ----------
    bit_generator : {None, int, KissBitGenerator}, optional
        BitGenerator or seed value

    Attributes
    ----------
    bit_generator : KissBitGenerator
        Underlying bit generator

    See Also
    --------
    Kiss32Random : 32-bit version for smaller datasets
    Kiss64Random : 64-bit version for larger datasets
    KissRandom : Factory function for auto-detecting
    KissSeedSequence : Seed sequence for initialization
    KissBitGenerator : NumPy-compatible bit generator
    KissRandomState : Inherites from KissGenerator
    default_rng : Convenience function to create generator
    numpy.random.Generator : NumPy's Generator class

    Notes
    -----
    This is the recommended high-level API for most users.
    Provides methods similar to numpy.random.Generator.

    References
    ----------
    .. [1] NumPy Random Generator API
           https://numpy.org/doc/stable/reference/random/generator.html

    Examples
    --------
    >>> gen = KissGenerator(42)
    >>> gen.random(5)
    >>> gen.integers(0, 100, 10)
    >>> gen.normal(0, 1, 1000)
    >>>
    >>> # Context manager
    >>> with KissGenerator(42) as gen:
    ...     data = gen.random(1000)
    >>>
    >>> # Serialization
    >>> import pickle
    >>> restored = pickle.loads(pickle.dumps(gen))
    """

    # Class attribute
    __module__ = "scikitplot.random"

    cdef public object _bit_generator
    cdef bitgen_t _bitgen
    cdef object lock

    def __init__(self, bit_generator=None):
        """Initialize generator."""
        if bit_generator is None:
            self._bit_generator = KissBitGenerator()
        elif isinstance(bit_generator, int):
            self._bit_generator = KissBitGenerator(seed=bit_generator)
        elif isinstance(bit_generator, KissBitGenerator):
            self._bit_generator = bit_generator
        else:
            raise TypeError(
                f"bit_generator must be None, int, or KissBitGenerator; got {type(bit_generator)}"
            )

        # Create lock
        self.lock = threading.RLock()

    def __repr__(self) -> str:
        return f"{self} at 0x{id(self):X}"

    def __str__(self) -> str:
        # return f'{self.__class__.__name__}({self.bit_generator.__class__.__name__})'
        return f"{self.__class__.__name__}"

    def __enter__(self):
        """Enter context manager (acquire lock)."""
        self.lock.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager (release lock)."""
        self.lock.release()
        return False

    def spawn(self, n_children):
        """
        Create independent child Generators.

        Parameters
        ----------
        n_children : int
            Number of children to spawn

        Returns
        -------
        list of KissGenerator
            Independent generators

        Raises
        ------
        ValueError
            If n_children < 1

        Notes
        -----
        Uses seed sequence spawning to ensure statistical independence.
        Each child generator has its own independent random stream.

        Useful for parallel computation where each worker needs an
        independent RNG.

        See Also
        --------
        KissSeedSequence.spawn : Low-level seed sequence spawning

        Examples
        --------
        >>> gen = KissGenerator()
        >>> children = gen.spawn(4)
        >>> print(len(children))
        3

        Use in parallel computation

        >>> from concurrent.futures import ThreadPoolExecutor
        >>> def worker(gen):
        ...     return gen.random(100).mean()
        >>>
        >>> with ThreadPoolExecutor() as executor:
        ...     results = list(executor.map(worker, children))
        """
        child_bgs = self.bit_generator.spawn(n_children)
        return [KissGenerator(bg) for bg in child_bgs]

    # ===================================================================
    # BitGenerator Management
    # ===================================================================

    @property
    def bit_generator(self):
        """
        Gets the bit generator instance used by the generator

        Returns
        -------
        bit_generator : KissBitGenerator
            The bit generator instance used by the generator

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> bg = gen.get_bit_generator()
        >>> print(type(bg))
        <class 'KissBitGenerator'>
        """
        return self._bit_generator

    @bit_generator.setter
    def bit_generator(self, bit_generator):
        """
        Set new bit generator.

        Parameters
        ----------
        bit_generator : KissBitGenerator
            New bit generator

        Raises
        ------
        TypeError
            If not KissBitGenerator

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> new_bg = KissBitGenerator(123)
        >>> gen.set_bit_generator(new_bg)
        """
        if not isinstance(bit_generator, KissBitGenerator):
            raise TypeError("bit_generator must be KissBitGenerator")
        self._bit_generator = bit_generator

    def get_bit_generator(self):
        """
        Get underlying bit generator.

        Returns
        -------
        KissBitGenerator
            The bit generator

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> bg = gen.get_bit_generator()
        >>> print(type(bg))
        <class 'KissBitGenerator'>
        """
        return self._bit_generator

    def set_bit_generator(self, bit_generator):
        """
        Set new bit generator.

        Parameters
        ----------
        bit_generator : KissBitGenerator
            New bit generator

        Raises
        ------
        TypeError
            If not KissBitGenerator

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> new_bg = KissBitGenerator(123)
        >>> gen.set_bit_generator(new_bg)
        """
        if not isinstance(bit_generator, KissBitGenerator):
            raise TypeError("bit_generator must be KissBitGenerator")
        self._bit_generator = bit_generator

    # ===================================================================
    # Serialization Support
    # ===================================================================

    def __getstate__(self):
        """Return state for pickling."""
        return self.get_state()

    def __setstate__(self, state):
        """Restore state from pickle."""
        _validate_state_dict(state, {"bit_generator_state"})
        self.set_state(state)

    def __reduce__(self):
        """Custom pickle protocol."""
        return (
            self.__class__,
            (),  # No args
            self.__getstate__(),
        )

    def __reduce_ex__(self, protocol):
        """Protocol-specific pickle."""
        return self.__reduce__()

    def get_state(self):
        """
        Get state dictionary.

        Returns
        -------
        dict
            Complete state

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> state = gen.get_state()
        >>> print("bit_generator_state" in state)
        True
        """
        return {
            "bit_generator": f"{self.bit_generator.__class__.__name__}",
            "bit_generator_state": self.bit_generator.get_state(),
            "__version__": SERIALIZATION_VERSION,
        }

    def set_state(self, state):
        """
        Set state from dictionary.

        Parameters
        ----------
        state : dict
            State from get_state()

        Examples
        --------
        >>> gen1 = KissGenerator(42)
        >>> state = gen1.get_state()
        >>> gen2 = KissGenerator(0)
        >>> gen2.set_state(state)
        """
        _validate_state_dict(state, {"bit_generator_state"})
        self.bit_generator.set_state(state["bit_generator_state"])

    def get_params(self, deep=True):
        """
        Get parameters (sklearn-style).

        Parameters
        ----------
        deep : bool, default=True
            If True, include nested params

        Returns
        -------
        dict
            Parameters

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> params = gen.get_params()
        """
        params = {}
        if deep:
            params["bit_generator"] = self.bit_generator.get_params(deep=True)
        return params

    def set_params(self, **params):
        """
        Set parameters (sklearn-style).

        Parameters
        ----------
        **params : dict
            Parameters to set

        Returns
        -------
        self

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> gen.set_params(bit_generator={"seed": 123})
        """
        if "bit_generator" in params:
            self.bit_generator.set_params(**params["bit_generator"])
        return self

    def serialize(self):
        """
        Serialize to JSON-compatible dict.

        Returns
        -------
        dict
            JSON-serializable state

        Examples
        --------
        >>> import json
        >>> gen = KissGenerator(42)
        >>> data = gen.serialize()
        >>> json_str = json.dumps(data)
        """
        state = self.get_state()
        state["__class__"] = "KissGenerator"
        state["__module__"] = self.__module__
        return _add_metadata(state)

    @classmethod
    def deserialize(cls, data):
        """
        Deserialize a KissGenerator from a JSON-compatible dict.

        Parameters
        ----------
        data : dict
            Serialized generator state.

        Returns
        -------
        KissGenerator
            Fully restored generator instance.

        Raises
        ------
        TypeError
            If types are invalid.
        KeyError
            If required fields are missing.
        ValueError
            If state is incompatible or unsupported.

        Examples
        --------
        >>> import json
        >>> gen = KissGenerator(42)
        >>> json_str = json.dumps(gen.serialize())
        >>> data = json.loads(json_str)
        >>> restored = KissGenerator.deserialize(data)
        """
        # ---------- Top-level validation ----------
        if not isinstance(data, dict):
            raise TypeError("Serialized state must be a dict")

        _validate_state_dict(data, {"bit_generator", "bit_generator_state"})

        if data["bit_generator"] != "KissBitGenerator":
            raise ValueError(
                f"Unsupported bit generator '{data['bit_generator']}'"
            )

        bitgen_state = data["bit_generator_state"]
        if not isinstance(bitgen_state, dict):
            raise TypeError("'bit_generator_state' must be a dict")

        _validate_state_dict(
            bitgen_state,
            {"seed_sequence", "seed_sequence_state"}
        )

        # ---------- SeedSequence validation ----------
        if bitgen_state["seed_sequence"] != "KissSeedSequence":
            raise ValueError(
                f"Unsupported seed sequence '{bitgen_state['seed_sequence']}'"
            )

        seed_seq_state = bitgen_state["seed_sequence_state"]
        if not isinstance(seed_seq_state, dict):
            raise TypeError("'seed_sequence_state' must be a dict")

        # ---------- Reconstruct SeedSequence ----------
        # Reconstruct seed_seq if present
        seed_seq = None
        if "seed_seq" in seed_seq_state:
            seed_seq = KissSeedSequence.deserialize(seed_seq_state["seed_seq"])

        # ---------- Reconstruct BitGenerator ----------
        bit_generator = KissBitGenerator(seed_seq)

        # ---------- Reconstruct Generator ----------
        instance = cls(bit_generator)

        return instance

    def to_dict(self):
        """Alias for serialize()."""
        return self.serialize()

    @classmethod
    def from_dict(cls, data):
        """Alias for deserialize()."""
        return cls.deserialize(data)

    # ===================================================================
    # Distribution Methods
    # ===================================================================

    def choice(self, a, size=None, replace=True, p=None):
        """
        Random sample from array.

        Parameters
        ----------
        a : int or array_like
            If int, random sample from np.arange(a)
        size : int or tuple, optional
            Output shape
        replace : bool, default=True
            Whether to sample with replacement
        p : array_like, optional
            Probabilities for each element

        Returns
        -------
        scalar or ndarray
            Random samples

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> gen.choice(10, size=5)
        array([...])
        """
        if isinstance(a, int):
            a = np.arange(a)

        a = np.asarray(a)

        if p is not None:
            p = np.asarray(p) / np.sum(p)
            cum_p = np.cumsum(p)

            if size is None:
                r = self.random()
                return a[np.searchsorted(cum_p, r)]

            if isinstance(size, int):
                size = (size,)

            r_values = self.random(int(np.prod(size)))
            indices = np.searchsorted(cum_p, r_values)
            return a[indices].reshape(size)

        if size is None:
            with self.lock:
                raw = self.bit_generator.random_raw()
                return a[(raw % len(a))]

        if isinstance(size, int):
            size = (size,)

        n = int(np.prod(size))

        if not replace and n > len(a):
            raise ValueError("Cannot sample without replacement: size > population")

        if replace:
            indices = self.integers(0, len(a), size=n)
            return a[indices].reshape(size)
        else:
            indices = np.arange(len(a))
            self.shuffle(indices)
            return a[indices[:n]].reshape(size)

    def integers(self, low, high=None, size=None, dtype=np.int64, endpoint=False):
        """
        Random integers in [low, high) or [low, high].

        Parameters
        ----------
        low : int
            Lowest value (inclusive)
        high : int, optional
            Highest value (exclusive unless endpoint=True)
        size : int or tuple, optional
            Output shape
        dtype : dtype, default=np.int64
            Data type
        endpoint : bool, default=False
            If True, sample from [low, high] instead of [low, high)

        Returns
        -------
        int or ndarray
            Random integers

        Raises
        ------
        TypeError
            If a bound is not an integer (a Python or numpy integer; ``bool``
            is refused, as in ``index``).
        ValueError
            If ``low >= high``, or the range holds more than ``2**64`` values
            (more than one 64-bit draw can reach).

        Notes
        -----
        Unbiased (R6-1): a raw draw below ``2**64 mod (high - low)`` is
        rejected before the modulo. A seeded stream equals the plain modulo's
        until the first rejection (probability below ``(high - low) / 2**64``
        per draw); every later output is then shifted by one draw.

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> gen.integers(0, 10, size=5)
        array([...])
        """
        if high is None:
            low, high = 0, low

        # Exact Python ints: numpy scalars (int64, uint64) would overflow the
        # 2**64 arithmetic of the unbiased draw, and a float bound has no
        # exact integer range.
        try:
            if isinstance(low, (bool, np.bool_)) or isinstance(high, (bool, np.bool_)):
                raise TypeError
            low, high = operator.index(low), operator.index(high)
        except TypeError:
            raise TypeError(
                "integers needs integer bounds, got "
                f"{type(low).__name__} and {type(high).__name__}"
            ) from None

        if endpoint:
            high += 1

        if low >= high:
            raise ValueError(f"low >= high: {low} >= {high}")

        range_size = high - low
        draw = self.bit_generator.random_raw

        if size is None:
            with self.lock:
                # Unbiased (R6-1): rejection before the modulo.
                return low + _below_raw(draw, range_size)

        if isinstance(size, int):
            size = (size,)

        n_total = int(np.prod(size))
        result = np.empty(n_total, dtype=dtype)

        with self.lock:
            for i in range(n_total):
                result[i] = low + _below_raw(draw, range_size)

        return result.reshape(size)

    def normal(self, loc=0.0, scale=1.0, size=None):
        """
        Normal distribution (Box-Muller transform).

        Parameters
        ----------
        loc : float, default=0.0
            Mean
        scale : float, default=1.0
            Standard deviation
        size : int or tuple, optional
            Output shape

        Returns
        -------
        float or ndarray
            Normal samples

        Notes
        -----
        Uses the Box-Muller transform:
            z = sqrt(-2 * log(u1)) * cos(2 * pi * u2)
        where u1, u2 are i.i.d. Uniform(0, 1).

        u1 is clamped away from zero to prevent log(0) = -inf.  Since
        KissBitGenerator.random() maps [0, 2^64-1] onto [0.0, 1.0) and zero
        is a valid raw value, u1 == 0.0 is possible (probability 1/2^64).

        The size != None path is fully vectorized in NumPy's C layer.
        No Python list or scalar boxing is performed, which avoids the
        GCC -Wstringop-overflow false positives triggered by Python 3.13t's
        free-threaded Py_INCREF atomic operations.

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> gen.normal(0, 1, size=1000)
        array([...])
        """
        # Smallest positive normalized float64 — used as log-zero guard.
        # Denormalized minimum (5e-324) is theoretically smaller but
        # normalized (2.225e-308) is safer for reproducibility across
        # platforms that may flush denormals to zero.
        cdef double _tiny = 2.2250738585072014e-308  # np.finfo(np.float64).tiny

        if size is None:
            # Single scalar sample.
            u1 = self.random()
            u2 = self.random()
            # Guard: clamp to avoid log(0) = -inf.
            if u1 == 0.0:
                u1 = _tiny
            z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
            return float(loc + scale * z)

        if isinstance(size, int):
            size = (size,)

        n_total = int(np.prod(size))

        # Fully vectorized Box-Muller.
        #
        # The previous loop-based implementation (samples = []; for ...:
        # samples.extend([z1, z2])) boxed every z1/z2 as a Python float
        # and allocated a Python list per iteration.  Under Python 3.13t
        # free-threaded, each Python object allocation triggers Py_INCREF
        # via atomic ops, which GCC's IPA analysis incorrectly flags as
        # -Wstringop-overflow.
        #
        # By keeping all arithmetic inside NumPy's C layer we:
        #   1. Eliminate all Python scalar boxing.
        #   2. Reduce Python object lifecycle events to two (u1, u2 arrays).
        #   3. Gain significant performance on large size values.
        u1 = self.random(n_total)   # float64 ndarray, shape (n_total,)
        u2 = self.random(n_total)   # float64 ndarray, shape (n_total,)

        # Guard: replace any exact zero with the smallest normal float64.
        # np.maximum with out= is an in-place operation — no copy.
        np.maximum(u1, _tiny, out=u1)

        mag = np.sqrt(-2.0 * np.log(u1))          # magnitude
        angle = 2.0 * np.pi * u2                  # phase
        result = loc + scale * (mag * np.cos(angle))
        return result.reshape(size)

    def permutation(self, x, axis=0):
        """
        Randomly permute sequence or return permuted range.

        Parameters
        ----------
        x : int or array-like
            If int, permute np.arange(x).
            If array-like, permute copy of array.
        axis : int, default=0
            Axis to permute along

        Returns
        -------
        ndarray
            Permuted sequence

        Notes
        -----
        Unlike shuffle(), this returns a permuted copy without
        modifying the input.

        See Also
        --------
        shuffle : In-place shuffle (destructive)
        choice : Random sampling

        Examples
        --------
        >>> gen = KissGenerator()
        >>> gen.permutation(10)  # Permuted [0, 1, ..., 9]
        array([3, 7, 1, 9, 2, 5, 8, 0, 6, 4])
        >>>
        >>> # Permute array (returns copy)
        >>> arr = np.array([1, 2, 3, 4])
        >>> gen.permutation(arr)
        array([3, 1, 4, 2])
        >>> arr  # Original unchanged
        array([1, 2, 3, 4])
        """
        if isinstance(x, int):
            arr = np.arange(x)
        else:
            arr = np.array(x, copy=True)

        self.shuffle(arr, axis=axis)
        return arr

    def random(self, size=None, dtype=np.float64, out=None):
        """
        Random floats in [0, 1).

        Parameters
        ----------
        size : int or tuple, optional
            Output shape
        dtype : dtype, default=np.float64
            Output data type
        out : ndarray, optional
            Output array

        Returns
        -------
        float or ndarray
            Random values

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> gen.random(5)
        array([...])
        """
        # ANNOY-RNG-001 (guide 6.15): canonical [0, 1) conversion via the top
        # mantissa bits and an exact power-of-two scale (never returns 1.0).
        if size is None:
            return (self.bit_generator.random_raw() >> KISS_F64_SHIFT) * KISS_F64_SCALE

        raw = self.bit_generator.random_raw(size)
        dt = np.dtype(dtype)
        if dt == np.float32:
            # top 24 bits (float32 mantissa) * 2**-24
            unit = (raw >> np.uint64(40)).astype(np.float32) * np.float32(2.0 ** -24)
        else:
            unit = (raw >> np.uint64(KISS_F64_SHIFT)).astype(np.float64) * KISS_F64_SCALE
            if dt != np.float64:
                unit = unit.astype(dt)

        if out is None:
            result = unit
        else:
            out[...] = unit
            result = out

        return result

    def shuffle(self, x):
        """
        Shuffle array in-place (Fisher-Yates algorithm).

        Parameters
        ----------
        x : ndarray
            Array to shuffle

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> arr = np.arange(10)
        >>> gen.shuffle(arr)
        >>> print(arr)  # shuffled
        """
        n = len(x)
        with self.lock:
            for i in range(n - 1, 0, -1):
                raw = self.bit_generator.random_raw()
                j = (raw % (i + 1))
                x[i], x[j] = x[j], x[i]

    def uniform(self, low=0.0, high=1.0, size=None):
        """
        Uniform distribution in [low, high).

        Parameters
        ----------
        low : float, default=0.0
            Lower bound (inclusive)
        high : float, default=1.0
            Upper bound (exclusive)
        size : int or tuple, optional
            Output shape

        Returns
        -------
        float or ndarray
            Uniform samples

        Examples
        --------
        >>> gen = KissGenerator(42)
        >>> gen.uniform(0, 10, size=5)
        array([...])
        """
        return low + (high - low) * self.random(size)


# ===========================================================================
# NumPy RandomState Compatible with Complete Serialization
# ===========================================================================

cdef class KissRandomState(KissGenerator):
    """
    NumPy RandomState-compatible interface with complete serialization.

    KissRandomState : Inherites from KissGenerator.
    Provides legacy numpy.random.RandomState API for backward compatibility.

    Parameters
    ----------
    seed : int or None, optional
        Random seed

    Attributes
    ----------
    bit_generator : KissBitGenerator
        Underlying bit generator (via get_bit_generator())

    See Also
    --------
    Kiss32Random : 32-bit version for smaller datasets
    Kiss64Random : 64-bit version for larger datasets
    KissRandom : Factory function for auto-detecting
    KissSeedSequence : Seed sequence for initialization
    KissBitGenerator : NumPy-compatible bit generator
    KissGenerator : High-level generator using this BitGenerator
    default_rng : Convenience function to create generator

    Notes
    -----
    This class provides the same interface as numpy.random.RandomState
    for users who prefer the legacy API. All serialization methods
    are inherited from KissGenerator.

    Examples
    --------
    >>> rs = KissRandomState(42)
    >>> rs.rand(5)  # Like np.random.rand
    >>> rs.randint(0, 100, size=10)  # Like np.random.randint
    >>> rs.randn(5)  # Like np.random.randn
    >>>
    >>> # Set/get bit generator
    >>> bg = rs.get_bit_generator()
    >>> rs.set_bit_generator(KissBitGenerator(123))
    >>>
    >>> # Serialization
    >>> import pickle
    >>> restored = pickle.loads(pickle.dumps(rs))
    """

    # Class attribute
    __module__ = "scikitplot.random"

    cdef object lock

    def __init__(self, seed=None):
        """Initialize RandomState."""
        super().__init__(bit_generator=seed)

        # Create lock
        self.lock = threading.RLock()

    def __repr__(self) -> str:
        return f"{self} at 0x{id(self):X}"

    def __str__(self) -> str:
        # return f'{self.__class__.__name__}({self.bit_generator.__class__.__name__})'
        return f"{self.__class__.__name__}"

    def __enter__(self):
        """Enter context manager (acquire lock)."""
        self.lock.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager (release lock)."""
        self.lock.release()
        return False

    # ===================================================================
    # RandomState-Specific Methods
    # ===================================================================

    def seed(self, seed=None):
        """
        Seed the generator.

        Parameters
        ----------
        seed : int or None, optional
            Random seed

        Examples
        --------
        >>> rs = KissRandomState(42)
        >>> rs.seed(123)  # Re-seed
        """
        if seed is None:
            self.bit_generator = KissBitGenerator()
        else:
            self.bit_generator = KissBitGenerator(seed=seed)

    def rand(self, *args):
        """
        Random values in [0, 1) with given shape.

        Parameters
        ----------
        *args : ints
            Shape dimensions

        Returns
        -------
        ndarray
            Random values

        Examples
        --------
        >>> rs = KissRandomState(42)
        >>> rs.rand(3, 4)  # 3x4 array
        """
        if not args:
            return self.random()
        return self.random(size=args)

    def randn(self, *args):
        """
        Standard normal distribution with given shape.

        Parameters
        ----------
        *args : ints
            Shape dimensions

        Returns
        -------
        ndarray
            Normal samples

        Examples
        --------
        >>> rs = KissRandomState(42)
        >>> rs.randn(3, 4)  # 3x4 array
        """
        if not args:
            return self.normal()
        return self.normal(size=args)

    def randint(self, low, high=None, size=None, dtype=np.int64):
        """
        Random integers in [low, high).

        Parameters
        ----------
        low : int
            Lowest value (inclusive)
        high : int, optional
            Highest value (exclusive)
        size : int or tuple, optional
            Output shape
        dtype : dtype, default=np.int64
            Data type

        Returns
        -------
        int or ndarray
            Random integers

        Raises
        ------
        TypeError
            If a bound is not an integer (or is a ``bool``); array bounds are
            not supported.
        ValueError
            As :meth:`KissGenerator.integers`.

        Examples
        --------
        >>> rs = KissRandomState(42)
        >>> rs.randint(0, 10, size=5)
        """
        return self.integers(low, high, size=size, dtype=dtype)

    def random_sample(self, size=None):
        """Random floats in [0, 1)."""
        return self.random(size=size)

    # (Not Overwrite) Aliases (NumPy RandomState compatibility)
    # random = random_sample
    # sample = random_sample
    # ranf = random_sample


# ===========================================================================
# Convenience Functions
# ===========================================================================

def default_rng(seed=None, bit_width=None):
    """
    Create default KISS random number generator.

    This is the recommended way to create an RNG, matching
    numpy.random.default_rng() signature.

    Parameters
    ----------
    seed : {None, int, KissSeedSequence, KissBitGenerator, KissGenerator, KissRandomState}, optional
        Random seed or generator

    Returns
    -------
    KissGenerator
        Initialized bit generator ready for use
    bit_width : int, default=64
        Generator bit width

    Raises
    ------
    ValueError
        If bit_width not in {32, 64}

    See Also
    --------
    Kiss32Random : 32-bit version for smaller datasets
    Kiss64Random : 64-bit version for larger datasets
    KissRandom : Factory function for auto-detecting
    KissSeedSequence : Seed sequence for initialization
    KissBitGenerator : NumPy-compatible bit generator
    KissGenerator : High-level generator using this BitGenerator
    KissRandomState : Inherites from KissGenerator

    Notes
    -----
    This is the recommended entry point for most users.
    Compatible with numpy.random.default_rng() interface.

    Examples
    --------
    >>> from scikitplot.random import default_rng
    >>>
    >>> rng = default_rng(42)
    >>> rng.random(5)
    >>> rng.integers(0, 100, 10)
    >>> rng.normal(0, 1, 1000)
    >>>
    >>> # Context manager
    >>> with default_rng(42) as rng:
    ...     data = rng.random(1000)
    >>>
    >>> # Serialization
    >>> import pickle
    >>> restored = pickle.loads(pickle.dumps(rng))
    """
    if seed is None or isinstance(seed, int):
        bg = KissBitGenerator(seed=seed)
        return KissGenerator(bg)
    elif isinstance(seed, KissBitGenerator):
        return KissGenerator(seed)
    elif isinstance(seed, KissGenerator):
        return seed
    elif isinstance(seed, KissRandomState):
        return seed
    elif isinstance(seed, (KissSeedSequence, NumpySeedSequence)):
        bg = KissBitGenerator(seed=seed)
        return KissGenerator(bg)
    elif hasattr(seed, "bit_generator"):
        # NumPy Generator-like object
        return KissGenerator(seed.bit_generator)
    else:
        raise TypeError(
            f"seed must be None, int, SeedSequence, BitGenerator, or Generator; got {type(seed)}"
        )

@contextmanager
def kiss_context(seed=None, bit_width=None):
    """
    Context manager for temporary RNG.

    Parameters
    ----------
    seed : int or None
        Random seed
    bit_width : int, default=64
        Generator bit width

    Yields
    ------
    KissGenerator
        Bit generator instance

    See Also
    --------
    Kiss32Random : 32-bit version for smaller datasets
    Kiss64Random : 64-bit version for larger datasets
    KissRandom : Factory function for auto-detecting
    KissSeedSequence : Seed sequence for initialization
    KissBitGenerator : NumPy-compatible bit generator
    KissGenerator : High-level generator using this BitGenerator
    KissRandomState : Inherites from KissGenerator
    default_rng : Convenience function to create generator

    Notes
    -----
    Automatically acquires and releases lock for thread safety.

    Examples
    --------
    >>> # from contextlib import closing
    >>> from scikitplot.random import kiss_context
    >>>
    >>> with kiss_context(42) as rng:
    ...     data = rng.random(1000)
    """
    rng = default_rng(seed)
    with rng:
        yield rng


# ===========================================================================
# (Optionally) Initialize instance and export method
# ===========================================================================

_rng = KissGenerator()

choice = _rng.choice
integers = _rng.integers
normal = _rng.normal
permutation = _rng.permutation
random = _rng.random
shuffle = _rng.shuffle
uniform = _rng.uniform

# ===========================================================================
# (Optionally) Module initialization check
# ===========================================================================

def _verify_numpy_compatibility():
    """
    Verify that NumPy Generator integration works.

    Returns
    -------
    bool
        True if compatible, False otherwise

    Notes
    -----
    This is called automatically on module import to ensure
    everything is working correctly.
    """
    try:
        bg = KissBitGenerator(seed=42)

        # Check required attributes
        required_attrs = ["lock", "capsule", "seed_seq", "state"]
        for attr in required_attrs:
            if not hasattr(bg, attr):
                print(f"Warning: KissBitGenerator missing '{attr}' attribute")
                return False

        # Try creating NumPy Generator
        try:
            gen = np.random.Generator(bg)
            # Try generating some values
            gen.random(5)
            return True
        except AttributeError as e:
            print(f"Warning: NumPy Generator integration failed: {e}")
            return False
    except Exception as e:
        print(f"Warning: Compatibility check failed: {e}")
        return False

# Run compatibility check on import (optional)
# _verify_numpy_compatibility()


# if __name__ == "__main__":
# _ = Kiss32Random()
# _ = Kiss64Random()
# _ = KissRandom()
# KissSeedSequence()
# KissBitGenerator()
# KissGenerator()
# # KissRandomState()
# default_rng()
# kiss_context()


# ===========================================================================
# KissRandomState - NumPy RandomState Compatible
# ===========================================================================

# def set_bit_generator(bitgen: BitGenerator) -> None: ...
#
# def get_bit_generator() -> BitGenerator: ...
#
#
# class RandomState:
#     _bit_generator: BitGenerator
#     def __init__(self, seed: _ArrayLikeInt_co | BitGenerator | None = ...) -> None: ...
#     def __repr__(self) -> str: ...
#     def __str__(self) -> str: ...
#     def __getstate__(self) -> dict[str, Any]: ...
#     def __setstate__(self, state: dict[str, Any]) -> None: ...
#     def __reduce__(self) -> tuple[Callable[[BitGenerator], RandomState], tuple[BitGenerator], dict[str, Any]]: ...  # noqa: E501
#     def seed(self, seed: _ArrayLikeFloat_co | None = None) -> None: ...
#     @overload
#     def get_state(self, legacy: Literal[False] = False) -> dict[str, Any]: ...
#     @overload
#     def get_state(
#         self, legacy: Literal[True] = True
#     ) -> dict[str, Any] | tuple[str, NDArray[uint32], int, int, float]: ...
#     def set_state(
#         self, state: dict[str, Any] | tuple[str, NDArray[uint32], int, int, float]
#     ) -> None: ...
#     @overload
#     def random_sample(self, size: None = None) -> float: ...  # type: ignore[misc]
#     @overload
#     def random_sample(self, size: _ShapeLike) -> NDArray[float64]: ...
#     @overload
#     def random(self, size: None = None) -> float: ...  # type: ignore[misc]
#     @overload
#     def random(self, size: _ShapeLike) -> NDArray[float64]: ...
#     @overload
#     def beta(self, a: float, b: float, size: None = None) -> float: ...  # type: ignore[misc]
#     @overload
#     def beta(
#         self,
#         a: _ArrayLikeFloat_co,
#         b: _ArrayLikeFloat_co,
#         size: _ShapeLike | None = None
#     ) -> NDArray[float64]: ...
#
# _rand: RandomState
#
# beta = _rand.beta
# bytes = _rand.bytes
# choice = _rand.choice
# normal = _rand.normal
# rand = _rand.rand
# randint = _rand.randint
# randn = _rand.randn
# random = _rand.random
# random_integers = _rand.random_integers
# random_sample = _rand.random_sample
# rayleigh = _rand.rayleigh
# seed = _rand.seed
# set_state = _rand.set_state
# shuffle = _rand.shuffle
# uniform = _rand.uniform
# # Two legacy that are trivial wrappers around random_sample
# sample = _rand.random_sample
# ranf = _rand.random_sample
