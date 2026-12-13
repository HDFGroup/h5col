"""Internal helpers for reading rows out of a column and preparing rows to write.

Not part of the public API: normalizing a scattered row selection, gathering
those rows chunk by chunk, and turning a producer's values into what a column
of a given datatype stores. Creating datasets is public, in
:mod:`h5col.datasets`, and so are the typed attribute helpers, in
:mod:`h5col.attrs`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .booleans import encode_bool, is_bool_dtype
from .exceptions import SchemaError
from .missing import masked_to_none
from .strings import FixedString


def row_positions(rows: Any, nrows: int, name: str) -> np.ndarray:
    """Normalize a scattered row selection to positions in ``[0, nrows)``.

    Accepts a sequence of integers or a boolean mask with one entry per row.
    A negative position counts back from the end, as it does in a slice, so
    ``-1`` is the last row. Positions may be given in any order and may repeat.

    A boolean mask has to be recognized rather than converted, because casting
    one to an integer dtype turns it into a run of ones and zeros — a silently
    wrong selection rather than an error.

    Parameters
    ----------
    rows:
        A sequence of integer positions, or a boolean mask with one entry per
        row. Positions may be in any order and may repeat.
    nrows:
        The column's row count, which positions are normalized and bounds
        checked against, and which a boolean mask must match in length.
    name:
        The column's name, used only to make the error messages specific.

    Raises
    ------
    IndexError
        If a position is out of range, or a boolean mask is the wrong length.
    TypeError
        If *rows* holds values that are neither integers nor booleans.
    ValueError
        If *rows* is not one-dimensional.
    """
    arr = np.asarray(rows)
    if arr.ndim == 0:
        raise TypeError(
            f"{rows!r} is not a row selection for column {name!r}: use an "
            f"integer, a slice, a sequence of positions, or a boolean mask"
        )
    if arr.ndim != 1:
        raise ValueError(f"rows must be a 1-D sequence, got {arr.ndim}-D")
    if arr.dtype == np.bool_:
        if arr.shape[0] != nrows:
            raise IndexError(
                f"a boolean mask needs one entry per row: got {arr.shape[0]} "
                f"for column {name!r}, which has {nrows} rows"
            )
        return np.flatnonzero(arr).astype(np.int64, copy=False)
    if arr.size == 0:
        # An empty list arrives as float64, so let it through before the dtype
        # check below; there are no positions to validate either way.
        return np.empty(0, dtype=np.int64)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(
            f"row positions must be integers, got dtype {arr.dtype} for column {name!r}"
        )
    idx = arr.astype(np.int64)
    negative = idx < 0
    if negative.any():
        idx[negative] += nrows
    out_of_range = (idx < 0) | (idx >= nrows)
    if out_of_range.any():
        first = int(np.flatnonzero(out_of_range)[0])
        raise IndexError(
            f"row {int(arr[first])} is out of range for column {name!r}, "
            f"which has {nrows} rows"
        )
    return idx


def gather_rows(dataset: Any, rows: np.ndarray, nrows: int) -> np.ndarray:
    """Read *rows* of *dataset* with chunk-aligned, coalesced block reads.

    *rows* must be sorted ascending and within ``[0, nrows)``. Consecutive
    chunks are merged into single contiguous reads, so a selection that lands
    in a few chunks touches only those chunks — the whole point being that a
    compressed column is decompressed chunk by chunk, and the chunks holding
    no wanted row are never fetched at all.

    A contiguous (unchunked) dataset has nothing to coalesce, so it is read
    once and indexed.

    Parameters
    ----------
    dataset:
        The column dataset to read from.
    rows:
        Row positions, ascending and within ``[0, nrows)``. Neither is checked
        here: the caller normalizes with :func:`row_positions` and sorts, then
        restores its own order afterwards.
    nrows:
        The column's row count, which bounds the last block read so the rows
        reserved above it are never touched.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        # Nothing wanted: build the empty result without touching the data.
        return np.empty(0, dtype=dataset.dtype)
    if dataset.chunks is None:
        return dataset[0:nrows][rows]

    # A contiguous ascending run — every full scan, and any candidate set that
    # came out of whole chunks — is just a slice. Reading it directly skips the
    # chunk bookkeeping and, more to the point, the element-by-element copy
    # into `out` that the general path would make for every row.
    lo, hi = int(rows[0]), int(rows[-1])
    if rows.size == hi - lo + 1 and bool(np.all(np.diff(rows) == 1)):
        return dataset[lo : hi + 1]

    chunk_len = int(dataset.chunks[0])
    chunk_ids = np.unique(rows // chunk_len)
    # Merge runs of consecutive chunk ids into one read each.
    breaks = np.flatnonzero(np.diff(chunk_ids) != 1)
    starts = np.concatenate(([0], breaks + 1))
    stops = np.concatenate((breaks + 1, [chunk_ids.size]))

    out: np.ndarray | None = None
    for s, e in zip(starts, stops, strict=True):
        run_lo = int(chunk_ids[s]) * chunk_len
        run_hi = min(nrows, (int(chunk_ids[e - 1]) + 1) * chunk_len)
        block = dataset[run_lo:run_hi]
        if out is None:
            # Take the dtype from what h5py actually returned rather than from
            # dataset.dtype: enum columns (the H5Col boolean) come back as
            # NumPy bool, which is not the on-disk datatype.
            out = np.empty(rows.shape, dtype=block.dtype)
        lo = int(np.searchsorted(rows, run_lo))
        hi = int(np.searchsorted(rows, run_hi))
        out[lo:hi] = block[rows[lo:hi] - run_lo]
    assert out is not None
    return out


def substitute_fill_for_none(dataset: Any, values: Any, name: str) -> Any:
    """Return *values* with every missing element replaced by *dataset*'s fill value.

    H5Col marks a missing row with the column's fill value, so ``None`` in
    append data means "this row is missing" — the same reading list-column
    leaf elements already give it. A masked element of a
    :class:`numpy.ma.MaskedArray` means exactly that too, and is normalized to
    ``None`` first (see :func:`~h5col.missing.masked_to_none`) so both spellings
    take one path. A column that cannot represent a missing row (a boolean,
    which H5Col forbids from declaring a fill, or a foreign column that declares
    none) rejects them instead of coercing.

    Values that cannot hold a ``None`` — anything carrying a non-object dtype,
    such as a typed NumPy array or pandas Series — are returned unchanged, so
    the already-typed fast path is not scanned or copied. Inputs that are not
    sequences are returned as-is for the caller's own 1-D check to reject.

    Parameters
    ----------
    dataset:
        The column dataset, whose fill value stands in for the missing rows.
    values:
        The row values about to be appended.
    name:
        The column's name, used only to make the error messages specific.

    Raises
    ------
    SchemaError
        If *values* holds a missing element and the column declares no fill
        value.
    """
    values = masked_to_none(values)
    kind = getattr(getattr(values, "dtype", None), "kind", None)
    if kind is not None and kind != "O":
        return values
    if isinstance(values, str | bytes | bytearray):
        return values
    try:
        items = list(values)
    except TypeError:
        return values
    if not any(v is None for v in items):
        return items
    if is_bool_dtype(dataset.dtype):
        raise SchemaError(
            f"column {name!r} is boolean and cannot hold a missing (None) row"
        )
    if dataset.id.get_create_plist().fill_value_defined() != 2:
        raise SchemaError(
            f"a missing (None) row in column {name!r} requires the column to "
            "declare a fill value"
        )
    fill = dataset.fillvalue
    return [fill if v is None else v for v in items]


def prepare_column_data(dtype: Any, values: Any) -> np.ndarray:
    """Encode *values* for writing into a column of *dtype*.

    Fixed-length strings are byte-checked (raising rather than truncating),
    booleans are domain-checked, and numeric values are cast to the column dtype.

    Parameters
    ----------
    dtype:
        The column's datatype, which decides which of the three encodings runs.
    values:
        The row values to encode.
    """
    if FixedString.is_fixed_string(dtype):
        return FixedString.from_dtype(dtype).encode(values)
    if is_bool_dtype(dtype):
        return encode_bool(values).astype(np.bool_)
    return np.asarray(values, dtype=dtype)
