"""Creating rank-1 datasets the way H5Col creates its columns.

A H5Col column is a rank-1 dataset that grows along its only axis, chunked,
with a user-defined fill value marking a missing row and a filter pipeline of
the producer's choosing. Getting all of that right through h5py takes more care
than it looks. h5py's high-level ``create_dataset`` holds only one compressor and
chooses the filter order itself, so columns are built through the low-level
dataset-creation property list instead; and handing a fixed-length string fill
value to that property list in the obvious way stores a pointer in the file
rather than the characters. :func:`create_column_dataset` does it correctly.

It also applies H5Col's default chunk size. Columns are written once and read
many times, often from object storage, so chunks are deliberately large: fewer
chunks mean less metadata, better compression, and fewer, larger reads. The
target scales with the file's raw-data chunk cache — a bigger cache gives
bigger chunks — within :data:`MIN_CHUNK_BYTES` and :data:`MAX_CHUNK_BYTES`.
:meth:`h5col.Table.create` and :meth:`h5col.Table.add_column` build every
column through this module, and they are the way to add one — a column that a
specification layered on H5Col defines included — since they also record the
column in the table. Call it directly for a growable rank-1 dataset that is
not a column, such as the dataset of a search index.

.. versionadded:: 0.6.0
   Previously internal, in a private module.
"""

from __future__ import annotations

import operator
from typing import Any

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

from .exceptions import FillValueError, SchemaError
from .filters import FilterPipeline
from .strings import FixedString

#: The smallest default chunk, in uncompressed bytes (2 MiB).
MIN_CHUNK_BYTES = 2 << 20

#: The largest default chunk, in uncompressed bytes (8 MiB). That is the size of
#: HDF5's default chunk cache from version 2.0 on, so a reader opening the file
#: with the default cache can still hold a whole chunk in it. (Before 2.0 the
#: default cache was 1 MiB, smaller than any default chunk.)
MAX_CHUNK_BYTES = 8 << 20

#: The share of the file's raw-data chunk cache one default chunk aims for, so
#: that about two chunks of a dataset stay resident at once.
CACHE_FRACTION = 0.5


def _file_chunk_cache_bytes(group: Any) -> int:
    """The file's default raw-data chunk cache size (``rdcc_nbytes``), in bytes.

    Parameters
    ----------
    group:
        Any object in the file of interest. Only its file's access property
        list is read. Anything that fails to yield a cache size — an object
        with no reachable file among them — falls back to
        ``MIN_CHUNK_BYTES``.
    """
    try:
        return int(group.file.id.get_access_plist().get_cache()[2])
    except Exception:
        return MIN_CHUNK_BYTES


def target_chunk_bytes(group: Any, override: int | None = None) -> int:
    """Uncompressed bytes to target for one default chunk.

    An explicit *override* (``Table.create(default_chunk_bytes=...)``) is used as
    given. Otherwise the target is ``CACHE_FRACTION`` of the file's chunk cache,
    clamped to ``[MIN_CHUNK_BYTES, MAX_CHUNK_BYTES]``.

    Parameters
    ----------
    group:
        Any object in the destination file. Only its file's chunk-cache
        setting is read.
    override:
        An explicit target in bytes, used as given (floored at one byte). None
        derives one from the cache.
    """
    if override is not None:
        return max(1, int(override))
    scaled = _file_chunk_cache_bytes(group) * CACHE_FRACTION
    return int(min(MAX_CHUNK_BYTES, max(MIN_CHUNK_BYTES, scaled)))


def default_chunk_len(
    dtype: Any, group: Any, default_chunk_bytes: int | None = None
) -> int:
    """Rows per chunk for a column of *dtype* under the default chunk policy.

    Parameters
    ----------
    dtype:
        The column's datatype, whose itemsize divides the byte target.
    group:
        Any object in the destination file, passed on to
        :func:`target_chunk_bytes`.
    default_chunk_bytes:
        An explicit byte target for one chunk, or None for the default policy.
    """
    itemsize = max(1, int(np.dtype(dtype).itemsize))
    return max(1, target_chunk_bytes(group, default_chunk_bytes) // itemsize)


def _fill_array(fill_value: Any, dtype: Any) -> np.ndarray:
    """The fill value in the form HDF5 stores into a *dtype* dataset correctly.

    Most datatypes take the value as-is. A fixed-length string has to be handed
    over as a *variable*-length string and left for HDF5 to convert when the
    dataset is created, which is what h5py's own high-level creation path does.
    Passing a ``|S`` value straight to ``set_fill_value`` looks like it works
    and does not: h5py builds the HDF5 type from the NumPy dtype and passes the
    buffer through unconverted, so what lands in the file is a pointer rather
    than the characters. h5py pull request 2964 fixes that. This conversion can
    go once H5Col's oldest supported h5py carries the fix.

    Parameters
    ----------
    fill_value:
        The value marking a missing row. A string column's fill is encoded with
        the column's own encoding and measured against its byte budget.
    dtype:
        The column's datatype, which the value has to be storable as.

    Raises
    ------
    OversizedStringError
        If a string column's fill value does not fit the column's width. HDF5
        would otherwise truncate it to fit without saying so.
    FillValueError
        If a string fill contains a NUL byte, or any other fill cannot be
        stored as *dtype* without changing.
    """
    if FixedString.is_fixed_string(dtype):
        text = FixedString.from_dtype(dtype)
        raw = text.encode_scalar(fill_value)
        # The value reaches HDF5 as a C string, which ends at the first NUL, so
        # an embedded one would cut the stored fill short of the characters a
        # row of the same value keeps.
        if b"\x00" in raw.rstrip(b"\x00"):
            raise FillValueError(
                f"string fill value {fill_value!r} contains a NUL byte, and HDF5 "
                "would keep only the part before it"
            )
        return np.array(raw, dtype=h5py.string_dtype(encoding=text.encoding))
    return _exact_fill(fill_value, dtype)


def _exact_fill(fill_value: Any, dtype: np.dtype) -> np.ndarray:
    """*fill_value* as one value of *dtype*, refusing any cast that changes it.

    NumPy's cast is unsafe: an ``int8`` dataset handed 300 gets 44, an integer
    one handed 1.7 gets 1, and a list quietly gives up all but its first
    element. A fill marks a missing row, so a fill that has been changed on the
    way in makes every genuine row holding the changed value read back as
    missing.

    Parameters
    ----------
    fill_value:
        The value asked for.
    dtype:
        The dataset's datatype. An integer has to come through exactly; a float
        may round to the nearest value it can hold but may not overflow to
        infinity; an opaque value has to be exactly as wide as the datatype.

    Raises
    ------
    FillValueError
        If *fill_value* is not a single value, or cannot be stored as *dtype*
        without changing.
    """
    given = np.asarray(fill_value)
    if given.shape != ():
        raise FillValueError(f"a fill value is a single value, got {fill_value!r}")
    try:
        with np.errstate(all="ignore"):
            cast = np.asarray(fill_value, dtype=dtype)
    except (OverflowError, ValueError, TypeError) as exc:
        raise FillValueError(
            f"fill value {fill_value!r} cannot be stored as {dtype}"
        ) from exc
    if dtype.kind in "iu":
        changed = cast.item() != given.item()
    elif dtype.kind == "f":
        changed = (
            given.dtype.kind in "iuf"
            and bool(np.isfinite(given))
            and not bool(np.isfinite(cast))
        )
    elif dtype.kind == "V" and dtype.names is None:
        changed = given.dtype.kind not in "SV" or given.dtype.itemsize != dtype.itemsize
    else:
        changed = False
    if changed:
        raise FillValueError(
            f"fill value {fill_value!r} cannot be stored as {dtype} without "
            f"changing it; it would become {cast.item()!r}"
        )
    return cast


#: One past the largest number an HDF5 size (``hsize_t``) can hold.
_HSIZE_LIMIT = 2**64


def _row_count(value: Any, what: str) -> int:
    """*value* as a whole number of rows, or a SchemaError saying why not.

    Any integer works, a NumPy one included. A bool, a float or a string does
    not, even one that would convert: a float chunk size is far more likely a
    mistake than a request to truncate.

    Parameters
    ----------
    value:
        The number given.
    what:
        The argument's name, for the error message.
    """
    if isinstance(value, bool | np.bool_):
        raise SchemaError(f"{what} must be a whole number of rows, got {value!r}")
    try:
        count = operator.index(value)
    except TypeError:
        raise SchemaError(
            f"{what} must be a whole number of rows, got {value!r}"
        ) from None
    if count >= _HSIZE_LIMIT:
        raise SchemaError(f"{what} of {count} rows is more than HDF5 can describe")
    return count


def create_column_dataset(
    group: Any,
    name: str,
    dtype: Any,
    *,
    chunks: int | tuple[int, ...] | None = None,
    fill_value: Any = None,
    filters: FilterPipeline | None = None,
    initial_len: int = 0,
    default_chunk_bytes: int | None = None,
) -> Any:
    """Create a rank-1 dataset that grows along its only axis, as H5Col makes a column.

    :meth:`h5col.Table.create` and :meth:`h5col.Table.add_column` call it for
    every column, and they are the way to add one: besides creating the
    dataset, they list the column in the table's ``column-order`` and grow it
    to the table's row count. Call this function directly for a growable rank-1
    dataset that is not one of the table's columns, such as the dataset of a
    search index, or a dataset in a group of a layered specification's own.

    It checks nothing about *name*: whether that name is free, or reserved by
    H5Col or by a layered specification the table follows, is the caller's to
    decide (see :func:`h5col.reserved.validate_column_name`).

    ``fill_value=None`` means no user-defined fill (used for boolean columns,
    which H5Col forbids from declaring one).

    Every column, whatever its datatype, is built through the low-level
    dataset-creation property list. That is what lets a column keep the filter
    pipeline it was given: the filters stay in the declared order, each one
    keeps its optional flag, and there is no limit on how many of them a
    pipeline may hold.

    Parameters
    ----------
    group:
        The h5py group to create the dataset in.
    name:
        The dataset's link name within *group*.
    dtype:
        The column's datatype: numeric, the H5Col boolean enum, or a
        fixed-length string — anything :class:`numpy.dtype` accepts, so a
        string such as ``"f4"`` works.
    chunks:
        Rows per chunk, as an int or a 1-tuple. None sizes the chunk by the
        default policy, see :func:`default_chunk_len`.
    fill_value:
        The value marking a missing row, or None for no user-defined fill.
    filters:
        The pipeline to apply, or None for an unfiltered dataset.
    initial_len:
        How many rows to create the dataset with; it grows from there.
    default_chunk_bytes:
        An explicit byte target for one chunk, used only when *chunks* is
        None.

    Raises
    ------
    SchemaError
        If *chunks* is not a positive whole number of rows (as an int or a
        1-tuple), or *initial_len* is not a whole number that is zero or more.
    OversizedStringError
        If a string column's fill value is wider than the column.
    FillValueError
        If *fill_value* is not a single value, or cannot be stored as *dtype*
        without changing: an integer out of range or with a fraction, a float
        that would overflow to infinity, an opaque value of the wrong width, or
        a string containing a NUL byte. NumPy would otherwise convert it
        quietly, and the changed value would then mark genuine rows as missing.
    """
    # Anything np.dtype accepts, so "f4" works as it does for h5py. A dtype
    # carrying h5py's string or enum metadata comes back as the same object.
    dtype = np.dtype(dtype)
    initial = _row_count(initial_len, "initial_len")
    if initial < 0:
        raise SchemaError(f"initial_len must not be negative, got {initial_len}")
    chunk: tuple[int, ...]
    if chunks is None:
        chunk = (default_chunk_len(dtype, group, default_chunk_bytes),)
    else:
        given = tuple(chunks) if isinstance(chunks, tuple | list) else (chunks,)
        chunk = tuple(_row_count(c, "chunks") for c in given)
    if len(chunk) != 1 or chunk[0] < 1:
        raise SchemaError(
            "chunks must be a positive number of rows, as an int or a 1-tuple, "
            f"for a rank-1 dataset; got {chunks!r}"
        )

    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_chunk(chunk)
    if fill_value is not None:
        dcpl.set_fill_value(_fill_array(fill_value, dtype))
    if filters is not None:
        filters.apply(dcpl)  # preserves declared order + per-filter optional flags
    space = h5s.create_simple((initial,), (h5s.UNLIMITED,))
    tid = h5t.py_create(dtype, logical=True)
    h5d.create(group.id, name.encode("utf-8"), tid, space, dcpl=dcpl)
    return group[name]


def extend_to(dataset: Any, new_len: int) -> None:
    """Grow *dataset*'s first dimension to at least *new_len* rows.

    Parameters
    ----------
    dataset:
        A rank-1 dataset that is resizable along axis 0.
    new_len:
        The row count to reach. A dataset already that long is left alone, so
        this never shrinks one.
    """
    if dataset.shape[0] < new_len:
        dataset.resize((new_len,))


__all__ = [
    "CACHE_FRACTION",
    "MAX_CHUNK_BYTES",
    "MIN_CHUNK_BYTES",
    "create_column_dataset",
    "default_chunk_len",
    "extend_to",
    "target_chunk_bytes",
]
