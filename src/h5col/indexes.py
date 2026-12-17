"""Search-index engine: validity tokens, ``SEARCH_INDEXES``, and index families.

Like :mod:`h5col.lists`, this engine is file-driven: every operation reads the
structure it needs from the file, so indexes built in one session are
maintainable and queryable after reopening.

Every kind of index is built, maintained and checked the same way, through a
builder (see :mod:`h5col.indexbuilder`) that supplies the content while this
module does the rest. The builders of H5Col's own ``CHUNK_MINMAX``,
``SORTED_ROWS`` and ``BITMAP`` live here, and :func:`index_builder` finds the
one for any kind, including the kinds of a layered specification the table
follows.

The validity-token protocol (spec, "Index validity tokens") is the backbone:

- ``GENERATION`` (table group) identifies the current state of the column data;
  it is created the first time an index is added and incremented by every
  mutation thereafter.
- ``SOURCE_GENERATION`` / ``SOURCE_NROWS`` (each index dataset) name the table
  state the index content was built against. :func:`index_is_valid` is the
  consumer check; a failed check means "treat the index as absent", never an
  error.
- Write ordering keeps every crash state detectable. Mutations gated by the
  ``NROWS`` commit (append) write *future-valued* tokens **before** the index
  content; building or refreshing an index over an already-committed state
  writes content first and current-valued tokens **last**.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import h5py
import numpy as np
from h5py import h5t

from . import layers, references
from .attrs import (
    read_bool_attr,
    read_str_attr,
    read_uint64_attr,
    write_ascii_token_attr,
    write_bool_attr,
    write_uint64_attr,
    write_utf8_attr,
)
from .exceptions import (
    ConformanceError,
    ObjectReferenceError,
    ReservedNameError,
    SchemaError,
)
from .indexbuilder import (
    _BUILD,
    _MAINTAIN,
    _VALIDATE,
    IndexBuilder,
    IndexSite,
    _accompanying_target,
    _layered_builder,
)
from .missing import is_missing
from .ordering import is_orderable, is_spacepad, min_max, normalize_strings
from .reserved import (
    ATTR_CLASS,
    ATTR_DESCRIPTION,
    ATTR_EXHAUSTIVE,
    ATTR_FILL_TAIL_LENGTH,
    ATTR_GENERATION,
    ATTR_KIND,
    ATTR_NAN_TAIL_LENGTH,
    ATTR_NROWS,
    ATTR_ORDERED,
    ATTR_SEARCH_INDEX_LIST,
    ATTR_SOURCE_GENERATION,
    ATTR_SOURCE_NROWS,
    ATTR_VALUES,
    CLASS_LIST_COLUMN,
    GROUP_SEARCH_INDEXES,
    KIND_BITMAP,
    KIND_CHUNK_MINMAX,
    KIND_SORTED_ROWS,
    RESERVED_ATTRIBUTE_NAMES,
    SEARCH_INDEX_KINDS,
    validate_index_dataset_name,
)
from .strings import FixedString

#: Byte target for one chunk of a search-index dataset. Index datasets scale
#: with the source column's *chunk count*, not its row count, so the column
#: chunk policy would waste a mostly-empty multi-MiB chunk here; 64 KiB keeps
#: index datasets compact while still amortizing appends.
INDEX_CHUNK_BYTES = 64 << 10

#: ``CHUNK_MINMAX`` compound fields, in required declaration order.
MINMAX_FIELDS = ("min", "max", "nan_count", "fill_count", "n")

#: H5Col's own kinds that h5col has builders for. The kinds of a layered
#: specification are built through the builders registered for them with
#: :func:`h5col.register_index_builder`.
SUPPORTED_KINDS = frozenset({KIND_CHUNK_MINMAX, KIND_SORTED_ROWS, KIND_BITMAP})


# --------------------------------------------------------------------------- #
# Validity tokens
# --------------------------------------------------------------------------- #
def _scalar_uint64(attrs: Any, name: str) -> int | None:
    """Read attribute *name* if it is a scalar uint64; None otherwise.

    Parameters
    ----------
    attrs:
        The attribute collection to read from — an h5py ``AttributeManager``,
        of a table group or of an index dataset.
    name:
        Name of the attribute. Absent, non-scalar, or not uint64 all give None
        rather than an error, which is what makes this the strict token read.
    """
    if name not in attrs:
        return None
    val = np.asarray(attrs[name])
    if val.shape != () or not (val.dtype.kind == "u" and val.dtype.itemsize == 8):
        return None
    return int(val)


def table_generation(table_group: Any) -> int | None:
    """The table's ``GENERATION``, or None when it carries none.

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    """
    return read_uint64_attr(table_group, ATTR_GENERATION)


def ensure_generation(table_group: Any) -> int:
    """Return the table's ``GENERATION``, creating or repairing it when needed.

    Per the spec, a table acquires ``GENERATION`` the first time a search index
    is built over it ("writing ``GENERATION`` first if the table did not
    previously carry it"); building over an unchanged table is not a mutation,
    so no increment happens here.

    A *missing-with-indexes* or *malformed* ``GENERATION`` (rule-12 violations
    some foreign tool left behind) fails the strict validity check, so every
    token this producer would write against it is dead on arrival. It is
    repaired as scalar uint64 with a value strictly above the old value *and*
    above every index's ``SOURCE_GENERATION`` — a spurious increment is
    explicitly safe (it can only disable indexes, never validate stale ones),
    whereas any reused value could equal some index's token and spuriously
    validate content nobody has verified.

    Parameters
    ----------
    table_group:
        The table's HDF5 group. The attribute is created on it when absent, and
        repaired when malformed.
    """
    gen = _scalar_uint64(table_group.attrs, ATTR_GENERATION)
    if gen is not None:
        return gen
    malformed = ATTR_GENERATION in table_group.attrs
    floor = 0
    if malformed:
        try:
            floor = max(0, int(table_group.attrs[ATTR_GENERATION]))
        except (TypeError, ValueError):
            floor = 0
    indexes_present = search_index_datasets(table_group)
    if not malformed and not indexes_present:
        # A table without indexes acquires GENERATION fresh; no token can
        # reference it yet, so the recommended initial value is safe.
        write_uint64_attr(table_group, ATTR_GENERATION, 0)
        return 0
    for index_ds in indexes_present.values():
        src = _scalar_uint64(index_ds.attrs, ATTR_SOURCE_GENERATION)
        if src is not None and src > floor:
            floor = src
    if malformed:
        del table_group.attrs[ATTR_GENERATION]
    write_uint64_attr(table_group, ATTR_GENERATION, floor + 1)
    return floor + 1


def _carries_leftover_tokens(table_group: Any, generation: int) -> bool:
    """Whether some index carries ``SOURCE_GENERATION = generation + 1``."""
    return any(
        _scalar_uint64(index_ds.attrs, ATTR_SOURCE_GENERATION) == generation + 1
        for index_ds in search_index_datasets(table_group).values()
    )


def mutation_generation(table_group: Any) -> int | None:
    """The pre-mutation ``GENERATION`` (``g_old``) for append/truncate.

    This is step 1 of the mutation protocol. A well-formed token is returned
    as it is, and an absent one gives None: a table that does not carry
    ``GENERATION`` skips the steps that change it.

    Two states are repaired first, because incrementing the token as it stands
    could make an index pass the validity check over content nobody has
    verified:

    - A *malformed* token. Its lenient integer value plus one could equal some
      index's leftover ``SOURCE_GENERATION``. It is repaired through
      :func:`ensure_generation`, which picks a value above every index's token.
    - *Leftover tokens* from an interrupted mutation. A mutation that stopped
      after step 4 leaves the indexes it rebuilt with
      ``SOURCE_GENERATION = g_old + 1``, and the next mutation would commit
      exactly that value. If it also commits the row count those tokens name,
      as a retry of the same append does, the leftovers would pass the check
      whatever content they hold. So ``GENERATION`` is moved two ahead, past
      the leftovers, and flushed, and the check is made again. Like any
      spurious increment, this can only disable indexes, never validate one.

    .. versionchanged:: 0.6.0
       Moves ``GENERATION`` past leftover tokens from an interrupted mutation.

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    """
    gen = _scalar_uint64(table_group.attrs, ATTR_GENERATION)
    if gen is None:
        if ATTR_GENERATION not in table_group.attrs:
            return None
        gen = ensure_generation(table_group)
    moved = False
    while _carries_leftover_tokens(table_group, gen):
        gen += 2
        write_uint64_attr(table_group, ATTR_GENERATION, gen)
        moved = True
    if moved:
        table_group.file.flush()
    return gen


def index_is_valid(index_ds: Any, table_group: Any) -> bool:
    """The consumer validity check for one search-index dataset.

    ``SOURCE_GENERATION == GENERATION AND SOURCE_NROWS == NROWS``, with any
    absent or wrong-datatype token failing the check. A False result means
    "behave as if the index were not present" — it is never an error.

    Parameters
    ----------
    index_ds:
        The search-index dataset carrying the validity tokens.
    table_group:
        The table's HDF5 group, holding the values they are compared against.
    """
    gen = _scalar_uint64(table_group.attrs, ATTR_GENERATION)
    nrows = _scalar_uint64(table_group.attrs, ATTR_NROWS)
    src_gen = _scalar_uint64(index_ds.attrs, ATTR_SOURCE_GENERATION)
    src_nrows = _scalar_uint64(index_ds.attrs, ATTR_SOURCE_NROWS)
    if gen is None or nrows is None or src_gen is None or src_nrows is None:
        return False
    return src_gen == gen and src_nrows == nrows


def _write_tokens(index_ds: Any, generation: int, nrows: int) -> None:
    """Write the two validity tokens onto one search-index dataset.

    Parameters
    ----------
    index_ds:
        The search-index dataset the tokens are written to.
    generation:
        Value for ``SOURCE_GENERATION``. Callers writing after the content pass
        the table's current ``GENERATION``; callers writing future-valued
        tokens ahead of the content pass ``g_old + 1``.
    nrows:
        Value for ``SOURCE_NROWS``: the row count the content describes.
    """
    write_uint64_attr(index_ds, ATTR_SOURCE_GENERATION, generation)
    write_uint64_attr(index_ds, ATTR_SOURCE_NROWS, nrows)


# --------------------------------------------------------------------------- #
# Discovery and linkage
# --------------------------------------------------------------------------- #
def index_kind(index_ds: Any) -> str | None:
    """The dataset's ``KIND`` value, or None when absent or not a scalar string.

    A malformed ``KIND`` (non-string or non-scalar value) yields None so that
    no kind-dispatched code path ever acts on it; ``validate`` flags the
    malformed attribute separately.

    Parameters
    ----------
    index_ds:
        A search-index dataset.
    """
    if ATTR_KIND not in index_ds.attrs:
        return None
    value = index_ds.attrs[ATTR_KIND]
    if isinstance(value, bytes | np.bytes_):
        try:
            return bytes(value).rstrip(b"\x00").decode("utf-8")
        except UnicodeDecodeError:
            return None
    if isinstance(value, str):
        return value
    return None


def search_index_datasets(table_group: Any) -> dict[str, Any]:
    """Every search-index dataset (carries ``KIND``) under ``SEARCH_INDEXES``.

    A ``SEARCH_INDEXES`` child that is not a group (a misuse of the reserved
    name) holds no index datasets; ``validate`` flags it, the consumer paths
    simply see no indexes.

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    """
    si_group = table_group.get(GROUP_SEARCH_INDEXES)
    if si_group is None or not isinstance(si_group, h5py.Group):
        return {}
    return {
        name: obj
        for name, obj in si_group.items()
        if isinstance(obj, h5py.Dataset) and ATTR_KIND in obj.attrs
    }


def column_datasets(table_group: Any) -> dict[str, Any]:
    """Direct-child rank-1 datasets of the table group (the scalar columns).

    Parameters
    ----------
    table_group:
        The table's HDF5 group. List columns are groups and so are not returned.
    """
    return {
        name: obj
        for name, obj in table_group.items()
        if isinstance(obj, h5py.Dataset) and obj.ndim == 1
    }


def list_column_groups(table_group: Any) -> dict[str, Any]:
    """Direct-child groups of the table group that are list columns.

    Direct children only. A group nested inside a list column carries the same
    ``CLASS`` and ``KIND``, but it is part of that column's encoding rather
    than a column of the table.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    """
    return {
        name: obj
        for name, obj in table_group.items()
        if isinstance(obj, h5py.Group)
        and read_str_attr(obj, ATTR_CLASS) == CLASS_LIST_COLUMN
    }


def table_columns(table_group: Any) -> dict[str, Any]:
    """Every column of the table, of either shape, by name.

    The rank-1 column datasets together with the top-level list column groups:
    the objects that may carry ``SEARCH_INDEX_LIST``. Use
    :func:`column_datasets` where only a column dataset will do — anything
    that reads a dtype, a chunk shape or the values themselves.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    """
    return {**column_datasets(table_group), **list_column_groups(table_group)}


def column_index_datasets(table_group: Any, column_ds: Any) -> list[Any]:
    """Resolve the column's ``SEARCH_INDEX_LIST`` references, in order.

    Consumer-lenient: null, dangling, and unlinked references are skipped —
    their indexes are treated as absent, per the spec's tolerance rules —
    while ``validate`` reports them as rule-4 violations. A malformed
    (non-1-D) attribute raises, because no reference can be read from it.

    Parameters
    ----------
    table_group:
        The table's HDF5 group, against which the references are resolved.
    column_ds:
        The column whose ``SEARCH_INDEX_LIST`` is read — a column dataset, or
        a list column group, which may carry the attribute under the
        conditions of :func:`validate_list_column_indexes`. Only the object's
        attributes are read, so either shape works.
    """
    if ATTR_SEARCH_INDEX_LIST not in column_ds.attrs:
        return []
    refs = np.asarray(column_ds.attrs[ATTR_SEARCH_INDEX_LIST])
    if refs.ndim != 1:
        raise ConformanceError(
            f"column {column_ds.name!r} SEARCH_INDEX_LIST must be a 1-D array "
            "of object references"
        )
    out: list[Any] = []
    for ref in refs:
        if references.is_null_ref(ref):
            continue
        try:
            obj = references.resolve(table_group, ref)
        except ObjectReferenceError:
            continue
        if obj.name is None:  # resolves, but the object was unlinked
            continue
        out.append(obj)
    return out


def find_index_column(table_group: Any, index_ds: Any) -> Any | None:
    """The column whose ``SEARCH_INDEX_LIST`` references *index_ds*, or None.

    The column-side attribute is the only linkage the spec defines — index
    datasets carry no back-pointer — so this scans the table's columns. A
    malformed (non-1-D) ``SEARCH_INDEX_LIST`` on some column is skipped, so
    one bad column cannot break lookups for every other column's indexes.

    A list column may carry the attribute too, under the conditions of
    :func:`validate_list_column_indexes`, so the answer is a column dataset or
    a list column group. Callers that go on to read the column's values must
    check which they got.

    An index claimed by more than one column violates the spec's "a single
    search-index dataset MUST NOT cover multiple columns"; there is then no
    correct answer, and silently picking one would make pruning against the
    wrong column's data possible — so this raises instead.

    .. versionchanged:: 0.6.0
       May answer with a list column group, since a list column can now claim
       a search index.

    Parameters
    ----------
    table_group:
        The table's HDF5 group, whose columns are scanned.
    index_ds:
        The search-index dataset to find the owner of.
    """
    claimants: list[Any] = []
    for col_ds in table_columns(table_group).values():
        if ATTR_SEARCH_INDEX_LIST not in col_ds.attrs:
            continue
        refs = np.asarray(col_ds.attrs[ATTR_SEARCH_INDEX_LIST])
        if refs.ndim != 1:
            continue
        for ref in refs:
            if references.is_null_ref(ref):
                continue
            try:
                resolved = references.resolve(table_group, ref)
            except ObjectReferenceError:
                continue
            if resolved.name == index_ds.name:
                claimants.append(col_ds)
                break
    if len(claimants) > 1:
        names = sorted(c.name.rsplit("/", 1)[-1] for c in claimants)
        raise ConformanceError(
            f"search index {index_ds.name!r} is referenced by multiple columns "
            f"{names}; an index dataset must cover exactly one column"
        )
    return claimants[0] if claimants else None


# --------------------------------------------------------------------------- #
# CHUNK_MINMAX: shape and content
# --------------------------------------------------------------------------- #
def source_chunk_len(column_ds: Any, nrows: int) -> int:
    """Rows per chunk of the source column (its full extent when contiguous).

    Parameters
    ----------
    column_ds:
        The column dataset.
    nrows:
        The table's row count, used as the chunk length for a contiguous
        (unchunked) column, which has one notional chunk covering everything.
    """
    if column_ds.chunks is not None:
        return int(column_ds.chunks[0])
    return max(1, nrows)


def data_chunk_count(column_ds: Any, nrows: int) -> int:
    """Chunks of *column_ds* that contain logical-table rows.

    ``ceil(nrows / chunk_len)`` for a chunked column, ``1`` for a contiguous
    column, ``0`` when ``nrows == 0``. Tail-only chunks are not counted.

    Parameters
    ----------
    column_ds:
        The column dataset.
    nrows:
        The table's row count. Chunks holding only reserved rows above it are
        not counted.
    """
    if nrows == 0:
        return 0
    if column_ds.chunks is None:
        return 1
    return math.ceil(nrows / column_ds.chunks[0])


def minmax_dtype(element_dtype: Any) -> np.dtype:
    """The ``CHUNK_MINMAX`` compound dtype for a column of *element_dtype*.

    Parameters
    ----------
    element_dtype:
        The column's element dtype, which the ``min`` and ``max`` fields take.
    """
    return np.dtype(
        [
            ("min", element_dtype),
            ("max", element_dtype),
            ("nan_count", "<u8"),
            ("fill_count", "<u8"),
            ("n", "<u8"),
        ]
    )


def _user_fill(dataset: Any) -> Any | None:
    """The dataset's user-defined fill value, or None when it declares none.

    Parameters
    ----------
    dataset:
        Any HDF5 dataset. Its creation property list is what is consulted, so a
        default (implicit) fill value reads back as None here.
    """
    if dataset.id.get_create_plist().fill_value_defined() == 2:
        return dataset.fillvalue
    return None


def supported_index_dtype(dtype: Any) -> bool:
    """True if this implementation can build its index families over *dtype*.

    A producer subset of :func:`~h5col.ordering.is_orderable`, shared by every
    supported family: the spec also orders variable-length strings and opaque
    values, but this implementation does not build indexes over them (building
    an index is always optional for a producer).

    Parameters
    ----------
    dtype:
        A column's element dtype.
    """
    if not is_orderable(dtype):
        return False
    dt = np.dtype(dtype)
    if h5py.check_string_dtype(dtype) is not None:
        return FixedString.is_fixed_string(dtype)
    return dt.kind in ("i", "u", "f", "b") or h5py.check_enum_dtype(dtype) is not None


#: Backwards-compatible name from sub-phase 4a; the same predicate applies to
#: every family this implementation builds.
supported_minmax_dtype = supported_index_dtype


def compute_chunk_minmax(column_ds: Any, nrows: int) -> np.ndarray:
    """Recompute the ``CHUNK_MINMAX`` entries for rows ``[0, nrows)``.

    Creation, append maintenance, refresh, and deep validation all derive the
    index content from this one function, so they cannot disagree.

    Parameters
    ----------
    column_ds:
        The column dataset to derive the index from.
    nrows:
        The table's row count; rows at or above it are reserved storage and are
        not indexed.
    """
    dtype = column_ds.dtype
    if not supported_index_dtype(dtype):
        raise SchemaError(f"CHUNK_MINMAX is not supported over column dtype {dtype!r}")
    n_chunks = data_chunk_count(column_ds, nrows)
    entries = np.zeros(n_chunks, dtype=minmax_dtype(dtype))
    if n_chunks == 0:
        return entries

    fill = _user_fill(column_ds)
    is_float = np.dtype(dtype).kind == "f"
    is_string = FixedString.is_fixed_string(dtype)
    spacepad = is_spacepad(column_ds) if is_string else False
    chunk_len = source_chunk_len(column_ds, nrows)

    for cid in range(n_chunks):
        start = cid * chunk_len
        stop = min(nrows, start + chunk_len)
        raw = column_ds[start:stop]
        if is_string:
            raw = normalize_strings(raw, spacepad=spacepad)
        n = stop - start

        fill_mask = (
            is_missing(raw, fill) if fill is not None else np.zeros(n, dtype=np.bool_)
        )
        if is_float:
            nan_mask = np.isnan(raw)
            orderable = ~fill_mask & ~nan_mask
            entries[cid]["nan_count"] = int(nan_mask.sum())
        else:
            orderable = ~fill_mask
        entries[cid]["fill_count"] = int(fill_mask.sum())
        entries[cid]["n"] = n

        values = raw[orderable]
        if values.shape[0] > 0:
            vmin, vmax = min_max(values)
        elif fill is not None:
            # Placeholders: no non-missing, orderable element in this chunk.
            # Consumers recognize the state from the counts and must not use
            # these values in pruning decisions.
            vmin = vmax = fill
        else:
            # Only reachable for a float column with no user fill whose chunk
            # is all NaN; there is no fill to use, and nan_count == n already
            # marks the entry as a placeholder.
            vmin = vmax = np.nan
        entries[cid]["min"] = vmin
        entries[cid]["max"] = vmax
    return entries


# --------------------------------------------------------------------------- #
# SORTED_ROWS: content
# --------------------------------------------------------------------------- #
def compute_sorted_rows(column_ds: Any, nrows: int) -> tuple[np.ndarray, int, int]:
    """Recompute the ``SORTED_ROWS`` permutation for rows ``[0, nrows)``.

    Returns ``(permutation, fill_tail_length, nan_tail_length)``. The
    permutation is total and deterministic: the body is sorted under the H5Col
    order with ties broken by increasing row position (a stable argsort over
    rows already in increasing order), followed by the fill tail and then the
    NaN tail, each in increasing row order. A row goes to the NaN tail if its
    value is NaN, and otherwise to the fill tail if it matches a non-NaN fill;
    with a NaN fill every missing row is a NaN row and the fill tail is empty.

    Parameters
    ----------
    column_ds:
        The column dataset to derive the index from.
    nrows:
        The table's row count; rows at or above it are reserved storage and are
        not indexed.
    """
    dtype = column_ds.dtype
    if not supported_index_dtype(dtype):
        raise SchemaError(f"SORTED_ROWS is not supported over column dtype {dtype!r}")

    raw = column_ds[0:nrows]
    if FixedString.is_fixed_string(dtype):
        raw = normalize_strings(raw, spacepad=is_spacepad(column_ds))

    if np.dtype(dtype).kind == "f":
        nan_mask = np.isnan(raw)
    else:
        nan_mask = np.zeros(nrows, dtype=np.bool_)
    fill = _user_fill(column_ds)
    if fill is not None:
        # With a NaN fill, is_missing == nan_mask and the intersection removal
        # leaves the fill tail empty, exactly as the spec requires.
        fill_mask = is_missing(raw, fill) & ~nan_mask
    else:
        fill_mask = np.zeros(nrows, dtype=np.bool_)

    rows = np.arange(nrows, dtype=np.uint64)
    body_mask = ~nan_mask & ~fill_mask
    body_rows = rows[body_mask]
    order = np.argsort(raw[body_mask], kind="stable")
    perm = np.concatenate([body_rows[order], rows[fill_mask], rows[nan_mask]])
    return perm, int(fill_mask.sum()), int(nan_mask.sum())


# --------------------------------------------------------------------------- #
# BITMAP: content
# --------------------------------------------------------------------------- #
def bitmap_bytes(nrows: int) -> int:
    """Bytes per bitmap row for a table of *nrows* (``ceil(nrows / 8)``).

    Parameters
    ----------
    nrows:
        The table's row count, one bit apiece.
    """
    return (nrows + 7) // 8


def bitmap_values_dataset(table_group: Any, index_ds: Any) -> Any | None:
    """Resolve a ``BITMAP`` index's accompanying values dataset, or None.

    Consumer-lenient: a missing, non-scalar, null, dangling, or unlinked
    ``VALUES`` reference — or a target that is not a KIND-less rank-1 dataset
    sitting next to the index under ``SEARCH_INDEXES`` — yields None, making
    the bitmap unusable rather than an error; ``validate`` reports the
    violation separately.

    Parameters
    ----------
    table_group:
        The table's HDF5 group, against which the reference is resolved.
    index_ds:
        The ``BITMAP`` index dataset carrying the ``VALUES`` reference.
    """
    if ATTR_VALUES not in index_ds.attrs:
        return None
    ref = index_ds.attrs[ATTR_VALUES]
    # A scalar object-reference attribute reads back as a bare (non-iterable)
    # h5py Reference; an array-valued attribute is malformed here.
    if not isinstance(ref, h5py.h5r.Reference) or references.is_null_ref(ref):
        return None
    try:
        target = references.resolve(table_group, ref)
    except ObjectReferenceError:
        return None
    if (
        not isinstance(target, h5py.Dataset)
        or target.name is None
        or target.ndim != 1
        or ATTR_KIND in target.attrs
    ):
        return None
    si_group = table_group.get(GROUP_SEARCH_INDEXES)
    if si_group is None or not isinstance(si_group, h5py.Group):
        return None
    if not target.name.startswith(f"{si_group.name}/"):
        return None
    return target


def compute_bitmap(column_ds: Any, nrows: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Recompute a ``BITMAP`` enumeration for rows ``[0, nrows)``.

    Returns ``(values, bits, exhaustive)``: the distinct non-missing values in
    H5Col order, the ``(K, ceil(nrows / 8))`` uint8 bit matrix with bit
    ``r % 8`` of byte ``r // 8`` set where row ``r`` equals the ``k``-th value
    (pad bits zero), and the ``exhaustive`` claim. NaN cannot be enumerated —
    IEEE 754 equality never matches it — so non-missing NaN elements are left
    out of the enumeration and make the claim ``exhaustive = False``.

    Parameters
    ----------
    column_ds:
        The column dataset to derive the index from.
    nrows:
        The table's row count; rows at or above it are reserved storage and are
        not indexed.
    """
    dtype = column_ds.dtype
    if not supported_index_dtype(dtype):
        raise SchemaError(f"BITMAP is not supported over column dtype {dtype!r}")

    raw = column_ds[0:nrows]
    if FixedString.is_fixed_string(dtype):
        raw = normalize_strings(raw, spacepad=is_spacepad(column_ds))

    if np.dtype(dtype).kind == "f":
        nan_mask = np.isnan(raw)
    else:
        nan_mask = np.zeros(nrows, dtype=np.bool_)
    fill = _user_fill(column_ds)
    if fill is not None:
        fill_mask = is_missing(raw, fill)
    else:
        fill_mask = np.zeros(nrows, dtype=np.bool_)

    values = np.unique(raw[~fill_mask & ~nan_mask])
    exhaustive = not bool((nan_mask & ~fill_mask).any())

    n_bytes = bitmap_bytes(nrows)
    bits = np.zeros((len(values), n_bytes), dtype=np.uint8)
    for k, value in enumerate(values):
        # Missing rows cannot set a bit: a non-missing value never equals the
        # fill (that is the canonical missing test), and NaN equals nothing.
        bits[k] = np.packbits(
            np.asarray(raw == value, dtype=np.bool_), bitorder="little"
        )
    return values, bits, exhaustive


# --------------------------------------------------------------------------- #
# H5Col's own kinds, as builders
# --------------------------------------------------------------------------- #
def _minmax_dtype_compatible(index_dtype: np.dtype, column_dtype: Any) -> bool:
    """True if a ``CHUNK_MINMAX`` compound dtype can hold entries losslessly.

    Writing into a mismatched foreign compound would let HDF5 silently
    convert the ``min``/``max`` fields — clamping an int64 bound into an
    int32 field, say — and stamp the corrupted bounds valid.

    Parameters
    ----------
    index_dtype:
        The existing index dataset's compound dtype. Its field names must be
        ``MINMAX_FIELDS`` in that order, and the three counter fields uint64.
    column_dtype:
        The source column's element dtype, which the ``min`` and ``max`` fields
        are compared against through :func:`_same_element_dtype`.
    """
    if index_dtype.names != MINMAX_FIELDS:
        return False
    for counter in ("nan_count", "fill_count", "n"):
        fdt = index_dtype[counter]
        if not (fdt.kind == "u" and fdt.itemsize == 8):
            return False
    return _same_element_dtype(
        index_dtype["min"], column_dtype
    ) and _same_element_dtype(index_dtype["max"], column_dtype)


class _H5ColBuilder(IndexBuilder):
    """What H5Col's own kinds share: each describes a column dataset's values."""

    def accepts(self, site: IndexSite) -> bool:
        return isinstance(site.column, h5py.Dataset) and supported_index_dtype(
            site.column.dtype
        )


class _ChunkMinMaxBuilder(_H5ColBuilder):
    """``CHUNK_MINMAX``: the bounds and counts of each chunk of a column."""

    kind = KIND_CHUNK_MINMAX

    def compute(self, site: IndexSite) -> np.ndarray:
        return compute_chunk_minmax(site.column, site.nrows)

    def create(self, site: IndexSite, content: np.ndarray) -> None:
        index_ds = site.create_index((len(content),), content.dtype)
        if len(content):
            index_ds[...] = content

    def fits(self, site: IndexSite, content: np.ndarray) -> bool:
        index_ds = site.index
        return (
            index_ds.ndim == 1
            and _minmax_dtype_compatible(index_ds.dtype, site.column.dtype)
            and site.can_hold(index_ds, (len(content),))
        )

    def update(self, site: IndexSite, content: np.ndarray) -> None:
        # Never shrinks: entries past the data-bearing chunk count are tail
        # residue that consumers ignore.
        site.write(site.index, content)

    def validate(self, site: IndexSite, *, deep: bool) -> None:
        index_ds, col_ds, nrows = site.index, site.column, site.nrows
        _validate_minmax_structure(index_ds, col_ds, nrows, site.name)
        # A conformant foreign index over a dtype this builder cannot recompute
        # (variable-length strings, say) has nothing to be compared with.
        if deep and supported_index_dtype(col_ds.dtype):
            n_chunks = data_chunk_count(col_ds, nrows)
            expected = compute_chunk_minmax(col_ds, nrows)
            if not _minmax_entries_equal(index_ds[:n_chunks], expected):
                raise ConformanceError(
                    f"CHUNK_MINMAX {site.name!r} content does not describe its "
                    "column (deep check)"
                )


def _write_sorted_rows_attrs(index_ds: Any, fill_tail: int, nan_tail: int) -> None:
    """Write a ``SORTED_ROWS`` index's tail lengths and its ``ordered`` claim.

    The permutation h5col builds is total, so the mandatory ``ordered`` claim
    is always this producer's to assert, even over an index another writer
    left without it.
    """
    write_uint64_attr(index_ds, ATTR_FILL_TAIL_LENGTH, fill_tail)
    write_uint64_attr(index_ds, ATTR_NAN_TAIL_LENGTH, nan_tail)
    write_bool_attr(index_ds, ATTR_ORDERED, True)


class _SortedRowsBuilder(_H5ColBuilder):
    """``SORTED_ROWS``: the row positions of a column in value order."""

    kind = KIND_SORTED_ROWS

    def compute(self, site: IndexSite) -> tuple[np.ndarray, int, int]:
        return compute_sorted_rows(site.column, site.nrows)

    def create(self, site: IndexSite, content: tuple[np.ndarray, int, int]) -> None:
        perm, fill_tail, nan_tail = content
        index_ds = site.create_index((site.nrows,), np.dtype("<u8"))
        if site.nrows:
            index_ds[...] = perm
        _write_sorted_rows_attrs(index_ds, fill_tail, nan_tail)

    def fits(self, site: IndexSite, content: tuple[np.ndarray, int, int]) -> bool:
        index_ds, nrows = site.index, site.nrows
        if index_ds.ndim != 1 or index_ds.dtype.kind != "u":
            return False
        # The datatype has to be able to address the last row.
        if nrows and int(np.iinfo(index_ds.dtype).max) < nrows - 1:
            return False
        return site.can_hold(index_ds, (nrows,))

    def update(self, site: IndexSite, content: tuple[np.ndarray, int, int]) -> None:
        perm, fill_tail, nan_tail = content
        site.write(site.index, perm.astype(site.index.dtype))
        _write_sorted_rows_attrs(site.index, fill_tail, nan_tail)

    def validate(self, site: IndexSite, *, deep: bool) -> None:
        index_ds, col_ds, nrows = site.index, site.column, site.nrows
        _validate_sorted_rows_structure(index_ds, col_ds, nrows, site.name)
        if deep and supported_index_dtype(col_ds.dtype):
            perm, fill_tail, nan_tail = compute_sorted_rows(col_ds, nrows)
            stored_perm = index_ds[:nrows].astype(np.uint64)
            if (
                not np.array_equal(stored_perm, perm)
                or int(index_ds.attrs[ATTR_FILL_TAIL_LENGTH]) != fill_tail
                or int(index_ds.attrs[ATTR_NAN_TAIL_LENGTH]) != nan_tail
            ):
                raise ConformanceError(
                    f"SORTED_ROWS {site.name!r} content does not describe its "
                    "column (deep check)"
                )


class _BitmapBuilder(_H5ColBuilder):
    """``BITMAP``: one row of bits per distinct value, with a values dataset."""

    kind = KIND_BITMAP

    def compute(self, site: IndexSite) -> tuple[np.ndarray, np.ndarray, bool]:
        return compute_bitmap(site.column, site.nrows)

    def create(
        self, site: IndexSite, content: tuple[np.ndarray, np.ndarray, bool]
    ) -> None:
        values, bits, exhaustive = content
        # The values dataset holds "the same datatype as the source column":
        # the HDF5 datatype, so it is copied from the column, not rebuilt from
        # its NumPy view.
        values_ds = site.create_accompanying(
            f"{site.name}_values", (len(values),), like=site.column
        )
        bitmap_ds = site.create_index(
            bits.shape, np.uint8, chunks=(1, INDEX_CHUNK_BYTES)
        )
        if len(values):
            values_ds[...] = values
            bitmap_ds[...] = bits
        # VALUES is the link H5Col assigns to BITMAP, so it is written here
        # directly rather than through IndexSite.link, which keeps H5Col's
        # attribute names away from other kinds.
        references.write_ref_attr(bitmap_ds, ATTR_VALUES, values_ds)
        write_bool_attr(bitmap_ds, ATTR_ORDERED, True)
        write_bool_attr(bitmap_ds, ATTR_EXHAUSTIVE, exhaustive)

    def fits(
        self, site: IndexSite, content: tuple[np.ndarray, np.ndarray, bool]
    ) -> bool:
        values, bits, _ = content
        index_ds = site.index
        if index_ds.ndim != 2 or index_ds.dtype != np.uint8:
            return False
        values_ds = bitmap_values_dataset(site.table_group, index_ds)
        if values_ds is None:
            return False
        if not values_ds.id.get_type().equal(site.column.id.get_type()):
            return False
        # Both extents are exact: K is the number of indexed values, so rows
        # left over from a longer enumeration would read as indexed values.
        return site.can_hold(values_ds, values.shape, exact=True) and site.can_hold(
            index_ds, bits.shape, exact=True
        )

    def update(
        self, site: IndexSite, content: tuple[np.ndarray, np.ndarray, bool]
    ) -> None:
        values, bits, exhaustive = content
        index_ds = site.index
        values_ds = bitmap_values_dataset(site.table_group, index_ds)
        if values_ds is None:  # fits() has already checked
            raise SchemaError(f"bitmap {index_ds.name!r} has no usable values dataset")
        if values_ds.shape != values.shape:
            values_ds.resize(values.shape)
        if index_ds.shape != bits.shape:
            index_ds.resize(bits.shape)
        if len(values):
            values_ds[...] = values
            index_ds[...] = bits
        # The rebuilt enumeration is sorted and complete, so both claims are
        # this producer's, whatever the previous writer declared.
        write_bool_attr(index_ds, ATTR_ORDERED, True)
        write_bool_attr(index_ds, ATTR_EXHAUSTIVE, exhaustive)

    def validate(self, site: IndexSite, *, deep: bool) -> None:
        tg, index_ds, col_ds, nrows = (
            site.table_group,
            site.index,
            site.column,
            site.nrows,
        )
        _validate_bitmap_structure(tg, index_ds, col_ds, nrows, site.name)
        if deep and supported_index_dtype(col_ds.dtype):
            _deep_check_bitmap(tg, index_ds, col_ds, nrows, site.name)


_H5COL_BUILDERS: dict[str, IndexBuilder] = {
    builder.kind: builder
    for builder in (_ChunkMinMaxBuilder(), _SortedRowsBuilder(), _BitmapBuilder())
}


def index_builder(table_group: Any, kind: str | None) -> IndexBuilder | None:
    """The builder h5col uses for *kind* in this table, or None if it has none.

    For one of H5Col's own kinds that h5col builds, the answer is h5col's own
    builder, in any table. For a kind a specification layered on H5Col
    defines, it is the builder registered for it with
    :func:`h5col.register_index_builder`, but only in a table that follows
    that specification. Every other kind gets None, and h5col leaves its
    indexes alone.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    kind:
        The ``KIND`` value, or None for a missing or malformed one.
    """
    if kind is None:
        return None
    if kind in _H5COL_BUILDERS:
        return _H5COL_BUILDERS[kind]
    if kind in SEARCH_INDEX_KINDS:
        return None
    return _layered_builder(table_group, kind)


def _no_builder_reason(table_group: Any, kind: str) -> str:
    """Why :func:`index_builder` found nothing for *kind*, for an error message."""
    if kind in SEARCH_INDEX_KINDS:
        return f"h5col has not implemented building {kind} search indexes"
    defining = [h for h in layers.active_heps(table_group) if kind in h.kinds]
    if len(defining) > 1:
        prefixes = sorted(h.prefix for h in defining)
        return (
            f"{kind} is defined by more than one specification the table follows "
            f"({', '.join(prefixes)}), so it has no single meaning here"
        )
    if defining:
        return (
            f"no builder is registered for {kind}, a kind of the "
            f"{defining[0].prefix} specification"
        )
    known = sorted(
        h.prefix for h in layers.registered_heps().values() if kind in h.kinds
    )
    if known:
        return (
            f"{kind} is a kind of the {known[0]} specification, which this table "
            "does not say it follows"
        )
    return (
        f"{kind} is not a search-index kind of H5Col or of any specification "
        "h5col has been told this table follows"
    )


# --------------------------------------------------------------------------- #
# Building an index of any kind
# --------------------------------------------------------------------------- #
def _counted_references(index_ds: Any, kind: str | None) -> list[Any]:
    """The object references on *index_ds* that may point at accompanying data.

    ``BITMAP`` points at its values dataset through a single ``VALUES``
    reference and at nothing else. The other kinds H5Col defines have no
    accompanying datasets at all. Any other kind, whether a specification
    h5col knows about defines it or not, may point at its accompanying
    datasets through any object-reference attribute, holding one reference or
    a 1-D array of them.
    """
    attrs = index_ds.attrs
    if kind == KIND_BITMAP:
        if ATTR_VALUES not in attrs:
            return []
        ref = attrs[ATTR_VALUES]
        return [ref] if isinstance(ref, h5py.h5r.Reference) else []
    if kind in SEARCH_INDEX_KINDS:
        return []
    found: list[Any] = []
    for attr in attrs:
        try:
            dtype = attrs.get_id(attr).dtype
        except (KeyError, TypeError, ValueError):
            continue
        if h5py.check_ref_dtype(dtype) is not h5py.Reference:
            continue
        value = attrs[attr]
        if isinstance(value, h5py.h5r.Reference):
            found.append(value)
            continue
        arr = np.asarray(value)
        if arr.ndim == 1:
            found.extend(r for r in arr if isinstance(r, h5py.h5r.Reference))
    return found


#: Attributes h5col itself writes on every index. A builder writing them does
#: no harm, as h5col writes them again, but every other catalog name is off
#: limits to a builder of another kind.
_TOKEN_AND_KIND = frozenset({ATTR_KIND, ATTR_SOURCE_GENERATION, ATTR_SOURCE_NROWS})


def _refuse_catalog_attributes(kind: str, *datasets: Any) -> None:
    """Refuse H5Col catalog attribute names a layered builder wrote.

    H5Col's own builders write the attributes H5Col assigns to their kinds,
    ``VALUES`` among them, so only the builders of other kinds are checked.
    """
    if kind in SEARCH_INDEX_KINDS:
        return
    for dataset in datasets:
        taken = sorted(
            (set(dataset.attrs) & RESERVED_ATTRIBUTE_NAMES) - _TOKEN_AND_KIND
        )
        if taken:
            raise ReservedNameError(
                f"the {kind} builder wrote {taken} on {dataset.name or 'a dataset'}; "
                "those are names H5Col gives a meaning of its own"
            )


def accompanying_datasets(table_group: Any, index_ds: Any) -> list[Any]:
    """The accompanying datasets *index_ds* points at, as the convention links them.

    A dataset in ``SEARCH_INDEXES`` without ``KIND`` is an accompanying dataset
    only if some search index needs it, and the only way an index can say so
    is an object reference. A ``BITMAP`` index points at its values dataset
    through ``VALUES``. An index of any kind H5Col does not define may point
    at its accompanying datasets through any object-reference attribute,
    holding a single reference or a 1-D array of them, so h5col recognises
    them without having to be told how each kind names its links.

    References that do not resolve, or resolve to anything but a dataset
    without ``KIND`` in this table's ``SEARCH_INDEXES``, are skipped.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    index_ds:
        A search-index dataset.
    """
    found: dict[str, Any] = {}
    for ref in _counted_references(index_ds, index_kind(index_ds)):
        target = _accompanying_target(table_group, ref)
        if target is not None:
            found.setdefault(target.name, target)
    return list(found.values())


def create_index(
    table_group: Any,
    column: Any,
    kind: str,
    *,
    name: str | None = None,
    description: str | None = None,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """Build a search index of *kind* over *column*, and link it to the column.

    Any kind with a builder can be built: H5Col's own ``CHUNK_MINMAX``,
    ``SORTED_ROWS`` and ``BITMAP``, and the kinds of a specification layered
    on H5Col that the table follows, once a builder is registered for them
    (see :func:`h5col.register_index_builder`). A list column
    takes only a kind its specification declares for list columns.

    The builder works out the content and creates the datasets; h5col does the
    rest. The datasets stay unnamed until the index is complete, then h5col
    writes ``KIND``, the description and the validity tokens, links the index
    and its accompanying datasets into ``SEARCH_INDEXES``, and adds the index
    to the column's ``SEARCH_INDEX_LIST``. Building over an unchanged table is
    not a mutation: ``GENERATION`` is created when absent, never incremented.
    If anything fails, nothing of the index is left in the file.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    column:
        The column to index: a column dataset of the table, or one of its
        top-level list column groups.
    kind:
        The ``KIND`` of the index.
    name:
        Name for the index dataset. None derives one from the column name and
        the kind, ``<column>__<kind in lowercase>``. The name carries no
        meaning; the linkage is the object reference in ``SEARCH_INDEX_LIST``.
    description:
        Free text stored on the index as its ``description`` attribute.
    params:
        Settings for the builder, which H5Col's own kinds do not take. A
        builder that needs them again to rebuild the index stores them on it.

    Returns
    -------
    h5py.Dataset
        The index dataset.

    Raises
    ------
    ConformanceError
        If the table group has no ``NROWS`` attribute.
    SchemaError
        If *column* is not a column of the table; h5col has no builder for
        *kind* in this table; *kind* does not apply to the column, as with a
        list column and a kind not declared for list columns, or a datatype
        the builder does not support; *params* are given for one of H5Col's
        own kinds; ``SEARCH_INDEXES`` already holds a dataset of a chosen
        name; or the builder does not create the index as its contract says.
    ReservedNameError
        If the name of the index or of an accompanying dataset is a H5Col
        reserved name, or one reserved by a layered specification the table
        group says it follows.
    """
    nrows = read_uint64_attr(table_group, ATTR_NROWS)
    if nrows is None:
        raise ConformanceError("table group has no NROWS attribute")
    col_name = (column.name or "").rsplit("/", 1)[-1]
    if table_columns(table_group).get(col_name) != column:
        raise SchemaError(f"{column.name!r} is not a column of this table")
    builder = index_builder(table_group, kind)
    if builder is None:
        raise SchemaError(
            f"cannot build {kind!r} over column {col_name!r}: "
            f"{_no_builder_reason(table_group, kind)}"
        )
    is_list = isinstance(column, h5py.Group)
    if is_list and kind not in layers.list_column_kinds(table_group):
        why = (
            "none of the kinds H5Col defines describes a list column"
            if kind in SEARCH_INDEX_KINDS
            else "the specification that defines it does not declare it for "
            "list columns"
        )
        raise SchemaError(f"cannot build {kind} over list column {col_name!r}: {why}")
    if params and kind in SEARCH_INDEX_KINDS:
        raise SchemaError(f"{kind} takes no params")
    if name is None:
        name = f"{col_name}__{kind.lower()}"
    site = IndexSite(
        table_group=table_group,
        column=column,
        kind=kind,
        nrows=nrows,
        name=name,
        params=params,
        mode=_BUILD,
    )
    if not builder.accepts(site):
        what = "list column" if is_list else "column"
        dtype = "" if is_list else f" with dtype {column.dtype!r}"
        raise SchemaError(f"cannot build {kind} over {what} {column.name!r}{dtype}")
    validate_index_dataset_name(name, layers.reserved_names(table_group))
    existing = table_group.get(GROUP_SEARCH_INDEXES)
    if isinstance(existing, h5py.Group) and name in existing:
        raise SchemaError(f"SEARCH_INDEXES already contains a dataset {name!r}")

    # Everything up to the linking below writes only to datasets that have no
    # name yet, so a failure leaves the file as it was.
    content = builder.compute(site)
    builder.create(site, content)
    index_ds = site.index
    if index_ds is None:
        raise SchemaError(
            f"{type(builder).__name__}.create did not create the index dataset"
        )
    pointed_at: list[Any] = []
    for ref in _counted_references(index_ds, kind):
        if references.is_null_ref(ref):
            continue
        try:
            pointed_at.append(index_ds.file[ref])
        except (KeyError, ValueError):
            continue
    for acc_name, acc in site._accompanying.items():
        if ATTR_KIND in acc.attrs:
            raise SchemaError(
                f"accompanying dataset {acc_name!r} carries KIND; only a "
                "search-index dataset may"
            )
        if not any(acc == target for target in pointed_at):
            raise SchemaError(
                f"accompanying dataset {acc_name!r} is not pointed at by the "
                "index; link it with IndexSite.link"
            )
    _refuse_catalog_attributes(kind, index_ds, *site._accompanying.values())
    write_ascii_token_attr(index_ds, ATTR_KIND, kind)
    if description is not None:
        write_utf8_attr(index_ds, ATTR_DESCRIPTION, description)
    # GENERATION comes first when the table did not previously carry it, so
    # the tokens have something to be compared against.
    generation = ensure_generation(table_group)
    _write_tokens(index_ds, generation, nrows)

    si_group = table_group.require_group(GROUP_SEARCH_INDEXES)
    for taken in (name, *site._accompanying):
        if taken in si_group:
            raise SchemaError(f"SEARCH_INDEXES already contains a dataset {taken!r}")
    linked: list[str] = []
    try:
        # The index first: until it is linked, an accompanying dataset in
        # SEARCH_INDEXES would be one no index vouches for (rule 3).
        si_group[name] = index_ds
        linked.append(name)
        for acc_name, acc in site._accompanying.items():
            si_group[acc_name] = acc
            linked.append(acc_name)
        references.append_ref_to_array_attr(column, ATTR_SEARCH_INDEX_LIST, index_ds)
    except BaseException:
        for leftover in reversed(linked):
            try:
                if leftover in si_group:
                    del si_group[leftover]
            except Exception:  # noqa: S110 - the original error matters more
                pass
        raise
    table_group.file.flush()
    return index_ds


def mark_index_current(table_group: Any, index_ds: Any) -> None:
    """Give *index_ds* the tokens of the table's current state, making it valid.

    For an index put together without a builder. This is the last write of
    building or rebuilding an index over the table as it stands: call it only
    once the content is complete and correct. Writing the tokens before the
    content would let a half-written index pass the validity check. Never
    call it in the middle of an append or a truncation, whose indexes have
    to describe the state about to be committed rather than the current one.

    ``GENERATION`` is created first when the table does not carry it yet.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    index_ds:
        The search-index dataset, which carries ``KIND``.

    Raises
    ------
    ConformanceError
        If the table group has no ``NROWS`` attribute.
    SchemaError
        If *index_ds* is not a dataset carrying ``KIND`` in this table's
        ``SEARCH_INDEXES``. Tokens written onto another table's index would be
        compared with that table's state, which they say nothing about.
    """
    nrows = read_uint64_attr(table_group, ATTR_NROWS)
    if nrows is None:
        raise ConformanceError("table group has no NROWS attribute")
    _require_table_index(table_group, index_ds)
    _write_tokens(index_ds, ensure_generation(table_group), nrows)


def _in_search_indexes(table_group: Any, obj: Any) -> bool:
    """Whether *obj* is a dataset carrying KIND in this table's SEARCH_INDEXES."""
    si_group = table_group.get(GROUP_SEARCH_INDEXES)
    return (
        isinstance(si_group, h5py.Group)
        and isinstance(obj, h5py.Dataset)
        and obj.name is not None
        and obj.name.startswith(f"{si_group.name}/")
        and ATTR_KIND in obj.attrs
    )


def _require_table_index(table_group: Any, index_ds: Any) -> None:
    if not _in_search_indexes(table_group, index_ds):
        raise SchemaError(
            f"{getattr(index_ds, 'name', index_ds)!r} is not a dataset carrying "
            "KIND in this table's SEARCH_INDEXES"
        )


def link_index(table_group: Any, column: Any, index_ds: Any) -> None:
    """Add *index_ds* to the ``SEARCH_INDEX_LIST`` of *column*.

    For an index put together without a builder; :func:`create_index` links
    the indexes it builds itself. The column-side reference is the only link
    the convention defines between a column and its indexes, so this is the
    step that makes the index the column's. Linking an index the column
    already references changes nothing.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    column:
        A column dataset of the table, or one of its top-level list column
        groups.
    index_ds:
        A dataset carrying ``KIND`` in the table's ``SEARCH_INDEXES`` group.

    Raises
    ------
    SchemaError
        If *index_ds* is not such a dataset, *column* is not a column of the
        table, the index's kind is not declared for list columns and *column*
        is one, or another column already references the index: one index
        covers exactly one column.
    """
    _require_table_index(table_group, index_ds)
    col_name = (column.name or "").rsplit("/", 1)[-1]
    if table_columns(table_group).get(col_name) != column:
        raise SchemaError(f"{column.name!r} is not a column of this table")
    kind = index_kind(index_ds)
    if isinstance(column, h5py.Group) and kind not in layers.list_column_kinds(
        table_group
    ):
        raise SchemaError(
            f"a {kind} index cannot describe list column {col_name!r}; its kind "
            "is not declared for list columns"
        )
    owners = _claimants(table_group).get(index_ds.name, [])
    if any(owner == column for owner in owners):
        return
    if owners:
        other = owners[0].name.rsplit("/", 1)[-1]
        raise SchemaError(
            f"search index {index_ds.name!r} already covers column {other!r}; an "
            "index covers exactly one column"
        )
    references.append_ref_to_array_attr(column, ATTR_SEARCH_INDEX_LIST, index_ds)


def create_chunk_minmax(
    table_group: Any,
    column_ds: Any,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Any:
    """Build a ``CHUNK_MINMAX`` index over *column_ds* and link it.

    The same as :func:`create_index` with ``kind="CHUNK_MINMAX"``.

    Parameters
    ----------
    table_group:
        The table's HDF5 group. The index is created under its
        ``SEARCH_INDEXES`` group, which is created when absent.
    column_ds:
        The column dataset to index.
    name:
        Name for the index dataset. None derives one from the column name and
        the kind; the name carries no meaning, the linkage is the object
        reference in the column's ``SEARCH_INDEX_LIST``.
    description:
        Free text stored on the index as its ``description`` attribute.

    Raises
    ------
    ConformanceError
        If the table group has no ``NROWS`` attribute.
    SchemaError
        If the column's datatype is unsupported, or ``SEARCH_INDEXES`` already
        holds a dataset of the chosen name.
    ReservedNameError
        If *name* is a H5Col reserved name, or one reserved by a layered
        specification the table group says it follows.
    """
    return create_index(
        table_group, column_ds, KIND_CHUNK_MINMAX, name=name, description=description
    )


def create_sorted_rows(
    table_group: Any,
    column_ds: Any,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Any:
    """Build a ``SORTED_ROWS`` index over *column_ds* and link it.

    The same as :func:`create_index` with ``kind="SORTED_ROWS"``.

    Parameters
    ----------
    table_group:
        The table's HDF5 group. The index is created under its
        ``SEARCH_INDEXES`` group, which is created when absent.
    column_ds:
        The column dataset to index.
    name:
        Name for the index dataset. None derives one from the column name and
        the kind; the name carries no meaning, the linkage is the object
        reference in the column's ``SEARCH_INDEX_LIST``.
    description:
        Free text stored on the index as its ``description`` attribute.

    Raises
    ------
    ConformanceError
        If the table group has no ``NROWS`` attribute.
    SchemaError
        If the column's datatype is unsupported, or ``SEARCH_INDEXES`` already
        holds a dataset of the chosen name.
    ReservedNameError
        If *name* is a H5Col reserved name, or one reserved by a layered
        specification the table group says it follows.
    """
    return create_index(
        table_group, column_ds, KIND_SORTED_ROWS, name=name, description=description
    )


def create_bitmap(
    table_group: Any,
    column_ds: Any,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Any:
    """Build a ``BITMAP`` index over *column_ds*, with its values dataset.

    The same as :func:`create_index` with ``kind="BITMAP"``. The accompanying
    values dataset is created as ``<name>_values`` next to the bitmap (its
    name carries no meaning; the linkage is the bitmap's scalar ``VALUES``
    object reference). The enumeration is the distinct non-missing values in
    H5Col order, so ``ordered`` is true; ``exhaustive`` is true unless the
    column holds non-missing NaN elements, which IEEE 754 equality makes
    impossible to enumerate.

    Parameters
    ----------
    table_group:
        The table's HDF5 group. The index is created under its
        ``SEARCH_INDEXES`` group, which is created when absent.
    column_ds:
        The column dataset to index.
    name:
        Name for the index dataset. None derives one from the column name and
        the kind; the name carries no meaning, the linkage is the object
        reference in the column's ``SEARCH_INDEX_LIST``.
    description:
        Free text stored on the index as its ``description`` attribute.

    Raises
    ------
    ConformanceError
        If the table group has no ``NROWS`` attribute.
    SchemaError
        If the column's datatype is unsupported, or ``SEARCH_INDEXES`` already
        holds the bitmap name or its ``<name>_values`` name.
    ReservedNameError
        If *name* (or ``<name>_values``) is a H5Col reserved name, or one
        reserved by a layered specification the table group says it follows.
    """
    return create_index(
        table_group, column_ds, KIND_BITMAP, name=name, description=description
    )


# --------------------------------------------------------------------------- #
# Keeping indexes up to date
# --------------------------------------------------------------------------- #
def _indexes_of(table_group: Any, column: Any) -> list[Any]:
    """The column's indexes that maintenance may touch, each once.

    Only datasets carrying ``KIND`` in this table's ``SEARCH_INDEXES``, which
    rule 4 requires of every index a column references. A reference to
    anything else is a violation ``validate`` reports, and maintenance leaves
    it alone: the check for leftover tokens looks in ``SEARCH_INDEXES`` only,
    so an index elsewhere given tokens here would escape it.

    A malformed ``SEARCH_INDEX_LIST`` gives no indexes rather than an error,
    so one column's bad attribute does not stop the others' indexes from
    being maintained; ``validate`` reports it.
    """
    if ATTR_SEARCH_INDEX_LIST not in column.attrs:
        return []
    try:
        found = column_index_datasets(table_group, column)
    except ConformanceError:
        return []
    unique: dict[str, Any] = {}
    for index_ds in found:
        if _in_search_indexes(table_group, index_ds):
            unique.setdefault(index_ds.name, index_ds)
    return list(unique.values())


def _claimants(table_group: Any) -> dict[str, list[Any]]:
    """Every index some column references, with the columns that reference it.

    An index two columns claim violates "a single search-index dataset MUST
    NOT cover multiple columns". There is no right column to rebuild it
    against, so maintenance leaves such an index alone (and ``validate``
    reports it).
    """
    found: dict[str, list[Any]] = {}
    for col in table_columns(table_group).values():
        # _indexes_of lists each index once, so a column that references an
        # index twice still counts as one claimant.
        for index_ds in _indexes_of(table_group, col):
            found.setdefault(index_ds.name, []).append(col)
    return found


def _sharing_indexes(table_group: Any) -> set[str]:
    """Indexes that point at an accompanying dataset another index points at too.

    Rebuilding one of them would rewrite data the other one still relies on,
    and leave the other passing the validity check over content that no
    longer describes its column. So maintenance leaves them both alone.
    """
    users: dict[str, set[str]] = {}
    for index_ds in search_index_datasets(table_group).values():
        for target in accompanying_datasets(table_group, index_ds):
            users.setdefault(target.name, set()).add(index_ds.name)
    return {name for names in users.values() if len(names) > 1 for name in names}


def _read_tokens(index_ds: Any) -> tuple[int | None, int | None]:
    return (
        _scalar_uint64(index_ds.attrs, ATTR_SOURCE_GENERATION),
        _scalar_uint64(index_ds.attrs, ATTR_SOURCE_NROWS),
    )


def _kill_tokens(table_group: Any, index_ds: Any) -> None:
    """Give *index_ds* tokens that fail the validity check now and forever.

    ``SOURCE_GENERATION`` is the table's current ``GENERATION``, which every
    later mutation leaves behind, and ``SOURCE_NROWS`` differs from the
    current ``NROWS``, so the pair matches no state the table is in or will
    ever be in.
    """
    gen = _scalar_uint64(table_group.attrs, ATTR_GENERATION) or 0
    nrows = _scalar_uint64(table_group.attrs, ATTR_NROWS) or 0
    _write_tokens(index_ds, gen, (nrows + 1) % (1 << 64))


def _maintenance_site(
    table_group: Any,
    index_ds: Any,
    column: Any,
    nrows: int,
    claims: Mapping[str, list[Any]],
    sharing: set[str],
) -> tuple[IndexBuilder, IndexSite] | None:
    """The builder and site to maintain *index_ds* with, or None to leave it be."""
    if len(claims.get(index_ds.name, ())) != 1 or index_ds.name in sharing:
        return None
    kind = index_kind(index_ds)
    builder = index_builder(table_group, kind)
    if builder is None or kind is None:
        return None
    if isinstance(column, h5py.Group) and kind not in layers.list_column_kinds(
        table_group
    ):
        return None
    site = IndexSite(
        table_group=table_group,
        column=column,
        kind=kind,
        nrows=nrows,
        name=index_ds.name.rsplit("/", 1)[-1],
        index=index_ds,
        mode=_MAINTAIN,
    )
    if not builder.accepts(site):
        return None
    return builder, site


def _require_tokens(
    builder: IndexBuilder, site: IndexSite, before: tuple[int | None, int | None]
) -> None:
    """Raise if the builder changed the index's validity tokens."""
    if _read_tokens(site.index) != before:
        raise SchemaError(
            f"{type(builder).__name__} changed the validity tokens of "
            f"{site.name!r}; only h5col may write them"
        )


def _update_checked(builder: IndexBuilder, site: IndexSite, content: Any) -> None:
    """Run ``builder.update`` and make sure it kept to its contract.

    It must leave the validity tokens alone, and a builder of a layered kind
    must not write any other attribute name from H5Col's catalog.
    """
    before = _read_tokens(site.index)
    builder.update(site, content)
    _require_tokens(builder, site, before)
    _refuse_catalog_attributes(site.kind, site.index)


def _refresh_one(
    table_group: Any,
    index_ds: Any,
    column: Any,
    nrows: int,
    generation: int,
    sharing: set[str],
) -> bool:
    """Rebuild one stale index over the committed state: content first, tokens last.

    Returns False, leaving the index entirely untouched, tokens included,
    when h5col cannot rebuild it: it has no builder for the kind, the builder
    does not accept the column, the content does not fit the existing
    datasets, or the index shares an accompanying dataset with another.

    If the builder raises, or touches the tokens itself, the index is given
    tokens that can never pass before the error propagates. The index was
    stale to begin with, so nothing usable is lost, and the half-written
    content cannot be taken for valid.

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    index_ds:
        The index dataset to rebuild.
    column:
        The column the index covers, which the content is worked out from.
    nrows:
        The table's committed row count, also written as ``SOURCE_NROWS``.
    generation:
        The table's current ``GENERATION``, written as ``SOURCE_GENERATION``
        once the content is in place.
    sharing:
        The indexes that share an accompanying dataset with another index,
        from :func:`_sharing_indexes`.
    """
    claims = {index_ds.name: [column]}
    found = _maintenance_site(table_group, index_ds, column, nrows, claims, sharing)
    if found is None:
        return False
    builder, site = found
    before = _read_tokens(index_ds)
    try:
        content = builder.compute(site)
        fits = builder.fits(site, content)
        _require_tokens(builder, site, before)
        if not fits:
            return False
        _update_checked(builder, site, content)
    except BaseException:
        try:
            _kill_tokens(table_group, index_ds)
        except Exception:  # noqa: S110 - the original error matters more
            pass
        raise
    _write_tokens(index_ds, generation, nrows)
    return True


def refresh_index(table_group: Any, index_ds: Any, column_ds: Any) -> None:
    """Rebuild *index_ds* against the table's current committed state.

    The current ``GENERATION``/``NROWS`` are already committed, so the order is
    content first, tokens last (writing current-valued tokens before the
    content would let a mid-rebuild index pass the check).

    A currently *valid* index is left untouched: its content already describes
    the committed state (rule 9), and rewriting it in place would open a crash
    window where torn content sits behind still-passing tokens — the one state
    the token protocol exists to prevent.

    .. versionchanged:: 0.6.0
       Any kind with a builder is rebuilt, and *column_ds* has to be the column
       that references the index.

    Parameters
    ----------
    table_group:
        The table's HDF5 group, whose committed state the index is rebuilt
        against.
    index_ds:
        The index dataset to rebuild.
    column_ds:
        The column the index covers, which its content is derived from. It has
        to be the column that references the index.

    Raises
    ------
    ConformanceError
        If the table group has no ``NROWS`` attribute, or more than one column
        references the index.
    SchemaError
        If *index_ds* is not a dataset carrying ``KIND`` in this table's
        ``SEARCH_INDEXES``, *column_ds* does not reference it, the index shares an
        accompanying dataset with another index (rebuilding one would rewrite
        data the other relies on), or h5col cannot rebuild it (no builder for
        its kind, a column the builder does not accept, or content that does
        not fit the existing datasets).
    """
    nrows = read_uint64_attr(table_group, ATTR_NROWS)
    if nrows is None:
        raise ConformanceError("table group has no NROWS attribute")
    _require_table_index(table_group, index_ds)
    owner = find_index_column(table_group, index_ds)
    if owner is None or owner != column_ds:
        raise SchemaError(
            f"{column_ds.name!r} does not reference search index {index_ds.name!r} "
            "in its SEARCH_INDEX_LIST"
        )
    generation = ensure_generation(table_group)
    if index_is_valid(index_ds, table_group):
        return
    sharing = _sharing_indexes(table_group)
    if index_ds.name in sharing:
        raise SchemaError(
            f"search index {index_ds.name!r} shares an accompanying dataset with "
            "another index; rebuilding it would rewrite data the other relies on"
        )
    if not _refresh_one(table_group, index_ds, column_ds, nrows, generation, sharing):
        raise SchemaError(
            f"cannot rebuild search index {index_ds.name!r} (no builder for its "
            "kind, a column the builder does not accept, or recomputed content "
            "that does not fit)"
        )


def append_refresh_indexes(table_group: Any, g_old: int, n_new: int) -> bool:
    """Mutation-protocol step 4: bring every index h5col can rebuild up to date.

    Used by any ``NROWS``-gated mutation — append and truncation share the
    same steps 4-6, with *n_new* the post-mutation row count. For each
    maintained index, the *future-valued* tokens
    (``SOURCE_GENERATION = g_old + 1``, ``SOURCE_NROWS = n_new``) are written
    **before** the content — the index fails the validity check throughout its
    own rebuild, because the new generation does not yet exist on the table
    group. The caller commits ``GENERATION`` and ``NROWS`` afterwards.

    Every kind with a builder is maintained, over a column dataset or, for a
    kind declared for list columns, a list column. Indexes h5col cannot
    rebuild are left untouched, with their tokens intact: those of a kind
    without a builder, those whose content no longer fits, those two columns
    claim, and those that share an accompanying dataset with another index.

    If rebuilding any index raises, every index already given future tokens is
    given tokens that can never pass instead, and the error propagates. The
    caller has committed nothing yet, so the table is left as it was, with
    those indexes detectably stale and every other index as valid as before.

    Returns True when any index was rewritten, so the caller knows to flush.

    .. versionchanged:: 0.6.0
       Maintains every kind with a builder, list columns included, leaves alone
       indexes that share an accompanying dataset, and leaves every index it
       had started on detectably stale if a rebuild raises.

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    g_old:
        The pre-mutation ``GENERATION``, from :func:`mutation_generation`. The
        tokens are written for ``g_old + 1``, the generation the caller is
        about to commit.
    n_new:
        The post-mutation row count the caller is about to commit.
    """
    claims = _claimants(table_group)
    sharing = _sharing_indexes(table_group)
    touched: list[Any] = []
    try:
        for col in table_columns(table_group).values():
            for index_ds in _indexes_of(table_group, col):
                found = _maintenance_site(
                    table_group, index_ds, col, n_new, claims, sharing
                )
                if found is None:
                    continue
                builder, site = found
                # Compute first (read-only): a failure here must not have
                # clobbered the tokens of an index that is still valid.
                before = _read_tokens(index_ds)
                content = builder.compute(site)
                fits = builder.fits(site, content)
                if _read_tokens(index_ds) != before:
                    touched.append(index_ds)
                    _require_tokens(builder, site, before)
                if not fits:
                    continue
                _write_tokens(index_ds, g_old + 1, n_new)
                touched.append(index_ds)
                _update_checked(builder, site, content)
    except BaseException:
        for index_ds in touched:
            try:
                _kill_tokens(table_group, index_ds)
            except Exception:  # noqa: S110 - the original error matters more
                pass
        raise
    return bool(touched)


def refresh_all_indexes(table_group: Any) -> int:
    """Rebuild every *stale* index h5col can rebuild, against the committed state.

    Returns the number of indexes refreshed. Indexes h5col cannot rebuild are
    left untouched, and stay detectably stale if they already were: those of
    a kind without a builder, those no column or more than one column claims,
    those that share an accompanying dataset with another index, and those
    whose content no longer fits. Currently valid indexes are also left
    untouched: they already describe the committed state, and rewriting them
    in place would open a crash window with torn content behind passing
    tokens.

    .. versionchanged:: 0.6.0
       Any kind with a builder is rebuilt, list columns included, and an index
       claimed by more than one column is skipped instead of raising.

    Parameters
    ----------
    table_group:
        The table's HDF5 group, whose committed state every index is rebuilt
        against.
    """
    nrows = read_uint64_attr(table_group, ATTR_NROWS)
    if nrows is None:
        raise ConformanceError("table group has no NROWS attribute")
    generation = ensure_generation(table_group)
    claims = _claimants(table_group)
    sharing = _sharing_indexes(table_group)
    count = 0
    for index_ds in search_index_datasets(table_group).values():
        if index_is_valid(index_ds, table_group):
            continue
        owners = claims.get(index_ds.name, [])
        if len(owners) != 1 or index_ds.name in sharing:
            continue
        if _refresh_one(table_group, index_ds, owners[0], nrows, generation, sharing):
            count += 1
    if count:
        table_group.file.flush()
    return count


# --------------------------------------------------------------------------- #
# Validation (consistency rules 3, 4, 9, 12, 14)
# --------------------------------------------------------------------------- #
def _require_scalar_uint64(obj: Any, attr: str, what: str) -> None:
    """Require *attr* on *obj* to be present and a scalar uint64 (rule 12).

    Parameters
    ----------
    obj:
        The HDF5 object carrying the attribute — a table group or an index
        dataset.
    attr:
        Name of the attribute. It also appears in the error messages.
    what:
        How the object is named in the error message, such as ``"table group"``
        or ``"index 'x__bitmap'"``. Used only to make the message specific.
    """
    if attr not in obj.attrs:
        raise ConformanceError(f"{what} has no {attr} attribute")
    val = np.asarray(obj.attrs[attr])
    if val.shape != ():
        raise ConformanceError(f"{what} {attr} must be scalar, got shape {val.shape}")
    if not (val.dtype.kind == "u" and val.dtype.itemsize == 8):
        raise ConformanceError(f"{what} {attr} must be uint64, got {val.dtype}")


def _require_bool_attr(
    obj: Any, attr: str, what: str, *, must_be_true: bool = False
) -> None:
    """Require a scalar H5Col boolean attribute (with the spec's tolerance).

    Accepts any enumeration whose base is a one-byte integer of either
    signedness with members exactly ``FALSE = 0`` and ``TRUE = 1``.

    Parameters
    ----------
    obj:
        The HDF5 object carrying the attribute.
    attr:
        Name of the attribute. It also appears in the error messages.
    what:
        How the object is named in the error message, such as
        ``"SORTED_ROWS 'x__sorted_rows'"``. Used only to make the message
        specific.
    must_be_true:
        When True, a well-formed attribute holding false is a violation too.
        When False, only the attribute's presence and datatype are checked.
    """
    if attr not in obj.attrs:
        raise ConformanceError(f"{what} has no {attr} attribute")
    if np.asarray(obj.attrs[attr]).shape != ():
        raise ConformanceError(f"{what} {attr} must be a scalar attribute")
    tid = obj.attrs.get_id(attr).get_type()
    if (
        tid.get_class() != h5t.ENUM
        or tid.get_super().get_size() != 1
        or tid.get_nmembers() != 2
        or {
            tid.get_member_name(i): tid.get_member_value(i)
            for i in range(tid.get_nmembers())
        }
        != {b"FALSE": 0, b"TRUE": 1}
    ):
        raise ConformanceError(f"{what} {attr} must be a H5Col boolean")
    if must_be_true and not bool(obj.attrs[attr]):
        raise ConformanceError(f"{what} {attr} must be true")


def _require_kind_attr(obj: Any, name: str) -> None:
    """``KIND`` MUST be a scalar fixed-length ASCII string attribute.

    Parameters
    ----------
    obj:
        A dataset already known to carry ``KIND``. Absence is not checked here
        because absence is not a violation: by rule 3 a ``KIND``-less dataset
        in ``SEARCH_INDEXES`` is an *accompanying* dataset that some index
        requires, such as a BITMAP's values. Deciding which of the two a
        dataset is belongs to :func:`validate_search_indexes`, and only the
        branch that found ``KIND`` calls this.
    name:
        The index dataset's name, used only to make the error messages
        specific.
    """
    if np.asarray(obj.attrs[ATTR_KIND]).shape != ():
        raise ConformanceError(f"search index {name!r} KIND must be a scalar attribute")
    if index_kind(obj) is None:
        raise ConformanceError(f"search index {name!r} KIND does not decode as text")
    tid = obj.attrs.get_id(ATTR_KIND).get_type()
    if (
        tid.get_class() != h5t.STRING
        or tid.is_variable_str()
        or tid.get_cset() != h5t.CSET_ASCII
    ):
        raise ConformanceError(
            f"search index {name!r} KIND must be a fixed-length ASCII string"
        )


def _same_element_dtype(field_dtype: np.dtype, column_dtype: np.dtype) -> bool:
    """Loose element-dtype equality across h5py's read-side conversions.

    h5py normalizes the H5Col boolean enum to NumPy ``bool`` when reading a
    compound field, so an exact dtype comparison would wrongly reject a
    conformant boolean min/max field.

    Parameters
    ----------
    field_dtype:
        The dtype of the index's ``min`` or ``max`` compound field, as h5py
        reports it on read.
    column_dtype:
        The source column's element dtype. The comparison is symmetric — the
        two names only say where each side comes from.
    """
    from .booleans import is_bool_dtype

    if is_bool_dtype(field_dtype) and is_bool_dtype(column_dtype):
        return True
    return np.dtype(field_dtype) == np.dtype(column_dtype)


def _validate_minmax_structure(
    index_ds: Any, column_ds: Any, nrows: int, name: str
) -> None:
    """Cheap structural checks of a *valid* ``CHUNK_MINMAX`` dataset (rule 9).

    Parameters
    ----------
    index_ds:
        The ``CHUNK_MINMAX`` dataset to check. Only its ``n`` field is read;
        the stored bounds are left to the deep check.
    column_ds:
        The column the index covers. Its datatype and chunk layout are read,
        its data is not.
    nrows:
        The table's committed row count, from which the expected chunk count
        and per-chunk ``n`` values are derived.
    name:
        The index dataset's name, used only to make the error messages
        specific.
    """
    if index_ds.ndim != 1:
        raise ConformanceError(f"CHUNK_MINMAX {name!r} must be 1-D")
    if not is_orderable(column_ds.dtype):
        raise ConformanceError(
            f"CHUNK_MINMAX {name!r} is built over a column whose datatype "
            f"{column_ds.dtype!r} has no H5Col-defined order"
        )
    fields = index_ds.dtype.names
    if fields != MINMAX_FIELDS:
        raise ConformanceError(
            f"CHUNK_MINMAX {name!r} fields {fields} != {MINMAX_FIELDS}"
        )
    for counter in ("nan_count", "fill_count", "n"):
        fdt = index_ds.dtype[counter]
        if not (fdt.kind == "u" and fdt.itemsize == 8):
            raise ConformanceError(
                f"CHUNK_MINMAX {name!r} field {counter!r} must be uint64"
            )
    if not _same_element_dtype(index_ds.dtype["min"], column_ds.dtype):
        raise ConformanceError(
            f"CHUNK_MINMAX {name!r} min/max dtype does not match its column"
        )
    n_chunks = data_chunk_count(column_ds, nrows)
    if index_ds.shape[0] < n_chunks:
        raise ConformanceError(
            f"CHUNK_MINMAX {name!r} has {index_ds.shape[0]} entries but the "
            f"column has {n_chunks} data-bearing chunks"
        )
    if n_chunks:
        # The n field is derivable without reading column data: every chunk but
        # the last covers chunk_len rows.
        chunk_len = source_chunk_len(column_ds, nrows)
        expected = np.minimum(
            chunk_len, nrows - chunk_len * np.arange(n_chunks, dtype=np.int64)
        )
        got = index_ds[:n_chunks]["n"].astype(np.int64)
        if not np.array_equal(got, expected):
            raise ConformanceError(
                f"CHUNK_MINMAX {name!r} n fields do not match the column's "
                "chunk coverage"
            )


def _minmax_entries_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Field-wise equality of two entry arrays, with NaN == NaN for floats.

    Parameters
    ----------
    a:
        One array of ``CHUNK_MINMAX`` entries, which must carry every field in
        ``MINMAX_FIELDS``.
    b:
        The other array, under the same requirement. Differing lengths simply
        compare unequal.
    """
    for field in MINMAX_FIELDS:
        fa, fb = a[field], b[field]
        if fa.dtype.kind == "f":
            if not np.array_equal(fa, fb, equal_nan=True):
                return False
        elif not np.array_equal(fa, fb):
            return False
    return True


def _validate_sorted_rows_structure(
    index_ds: Any, column_ds: Any, nrows: int, name: str
) -> None:
    """Structural rule-9 checks of a *valid* ``SORTED_ROWS`` dataset.

    Reads the permutation (it is the index) but never the column data.

    Parameters
    ----------
    index_ds:
        The ``SORTED_ROWS`` dataset to check, together with its tail-length and
        ``ORDERED`` attributes.
    column_ds:
        The column the index covers. Only its datatype is examined.
    nrows:
        The table's committed row count. The stored permutation must cover
        exactly ``[0, nrows)``, the index datatype must be able to address
        ``nrows - 1``, and the two tail lengths must not exceed it.
    name:
        The index dataset's name, used only to make the error messages
        specific.
    """
    if index_ds.ndim != 1:
        raise ConformanceError(f"SORTED_ROWS {name!r} must be 1-D")
    if index_ds.dtype.kind != "u":
        raise ConformanceError(
            f"SORTED_ROWS {name!r} must have an unsigned integer datatype, "
            f"got {index_ds.dtype}"
        )
    if not is_orderable(column_ds.dtype):
        raise ConformanceError(
            f"SORTED_ROWS {name!r} is built over a column whose datatype "
            f"{column_ds.dtype!r} has no H5Col-defined order"
        )
    if nrows and int(np.iinfo(index_ds.dtype).max) < nrows - 1:
        raise ConformanceError(
            f"SORTED_ROWS {name!r} datatype {index_ds.dtype} cannot address "
            f"every row of a {nrows}-row table"
        )
    if index_ds.shape[0] < nrows:
        raise ConformanceError(
            f"SORTED_ROWS {name!r} has {index_ds.shape[0]} entries but the "
            f"table has {nrows} rows"
        )
    _require_scalar_uint64(index_ds, ATTR_NAN_TAIL_LENGTH, f"SORTED_ROWS {name!r}")
    _require_scalar_uint64(index_ds, ATTR_FILL_TAIL_LENGTH, f"SORTED_ROWS {name!r}")
    _require_bool_attr(
        index_ds, ATTR_ORDERED, f"SORTED_ROWS {name!r}", must_be_true=True
    )
    nan_tail = int(index_ds.attrs[ATTR_NAN_TAIL_LENGTH])
    fill_tail = int(index_ds.attrs[ATTR_FILL_TAIL_LENGTH])
    if nan_tail + fill_tail > nrows:
        raise ConformanceError(
            f"SORTED_ROWS {name!r} tail lengths {fill_tail}+{nan_tail} exceed "
            f"NROWS {nrows}"
        )
    if nrows:
        perm = index_ds[:nrows]
        if int(perm.max()) >= nrows:
            raise ConformanceError(
                f"SORTED_ROWS {name!r} is not a permutation of [0, {nrows})"
            )
        counts = np.bincount(perm.astype(np.int64), minlength=nrows)
        if not bool((counts == 1).all()):
            raise ConformanceError(
                f"SORTED_ROWS {name!r} is not a permutation of [0, {nrows})"
            )


def _validate_bitmap_structure(
    table_group: Any, index_ds: Any, column_ds: Any, nrows: int, name: str
) -> None:
    """Structural rule-9 checks of a *valid* ``BITMAP`` dataset.

    Parameters
    ----------
    table_group:
        The table's HDF5 group, against which the ``VALUES`` reference is
        resolved and its target's placement under ``SEARCH_INDEXES`` checked.
    index_ds:
        The ``BITMAP`` dataset to check, together with its ``VALUES``,
        ``ORDERED``, and ``EXHAUSTIVE`` attributes. Of its content only the
        final data byte is read, for the padding-bit check.
    column_ds:
        The column the index covers, whose HDF5 datatype the values dataset
        must equal.
    nrows:
        The table's committed row count, which sets the required row width
        ``ceil(nrows / 8)`` and which bit positions count as padding.
    name:
        The index dataset's name, used only to make the error messages
        specific.
    """
    if index_ds.ndim != 2:
        raise ConformanceError(f"BITMAP {name!r} must be 2-D")
    if index_ds.dtype != np.uint8:
        raise ConformanceError(f"BITMAP {name!r} must be uint8, got {index_ds.dtype}")
    if ATTR_VALUES not in index_ds.attrs:
        raise ConformanceError(f"BITMAP {name!r} has no VALUES attribute")
    ref = index_ds.attrs[ATTR_VALUES]
    if not isinstance(ref, h5py.h5r.Reference):
        raise ConformanceError(
            f"BITMAP {name!r} VALUES must be a scalar object reference"
        )
    if references.is_null_ref(ref):
        raise ConformanceError(f"BITMAP {name!r} VALUES is a null reference")
    try:
        values_ds = references.resolve(table_group, ref)
    except ObjectReferenceError as exc:
        raise ConformanceError(
            f"BITMAP {name!r} VALUES reference does not resolve"
        ) from exc
    si_group = table_group.get(GROUP_SEARCH_INDEXES)
    si_prefix = f"{si_group.name}/" if isinstance(si_group, h5py.Group) else None
    if (
        not isinstance(values_ds, h5py.Dataset)
        or values_ds.name is None
        or si_prefix is None
        or not values_ds.name.startswith(si_prefix)
    ):
        raise ConformanceError(
            f"BITMAP {name!r} VALUES must resolve to a sibling dataset under "
            "SEARCH_INDEXES"
        )
    if ATTR_KIND in values_ds.attrs:
        raise ConformanceError(
            f"BITMAP {name!r} values dataset carries a KIND attribute; an "
            "accompanying dataset must not"
        )
    if values_ds.ndim != 1:
        raise ConformanceError(f"BITMAP {name!r} values dataset must be 1-D")
    # "In the same datatype as the source column" is the HDF5 datatype:
    # character set, enum identity, and padding are part of it, so the loose
    # NumPy-level comparison is not enough here.
    if not values_ds.id.get_type().equal(column_ds.id.get_type()):
        raise ConformanceError(
            f"BITMAP {name!r} values dataset dtype does not match its column"
        )
    k = values_ds.shape[0]
    if index_ds.shape[0] != k:
        raise ConformanceError(
            f"BITMAP {name!r} has {index_ds.shape[0]} rows but its values "
            f"dataset holds {k} values"
        )
    n_bytes = bitmap_bytes(nrows)
    if index_ds.shape[1] < n_bytes:
        raise ConformanceError(
            f"BITMAP {name!r} rows hold {index_ds.shape[1]} bytes but "
            f"ceil(NROWS / 8) is {n_bytes}"
        )
    for attr in (ATTR_ORDERED, ATTR_EXHAUSTIVE):
        if attr in index_ds.attrs:
            _require_bool_attr(index_ds, attr, f"BITMAP {name!r}")
    if nrows % 8 and k:
        # Pad bits (positions >= NROWS in the final data byte) MUST be 0.
        pad_mask = np.uint8((0xFF << (nrows % 8)) & 0xFF)
        if bool((index_ds[:, n_bytes - 1] & pad_mask).any()):
            raise ConformanceError(
                f"BITMAP {name!r} has nonzero padding bits at positions >= NROWS"
            )


def _deep_check_bitmap(
    table_group: Any, index_ds: Any, column_ds: Any, nrows: int, name: str
) -> None:
    """Semantic rule-9 check: the stored bits describe the column exactly.

    Parameters
    ----------
    table_group:
        The table's HDF5 group, against which the bitmap's ``VALUES`` reference
        is resolved.
    index_ds:
        The ``BITMAP`` dataset whose stored bits are compared against bits
        packed afresh from the column, and whose ``EXHAUSTIVE`` claim is
        checked when it is set.
    column_ds:
        The column the index covers. Rows ``[0, nrows)`` are read and compared
        against every enumerated value.
    nrows:
        The table's committed row count; rows at or above it are reserved
        storage and are not indexed.
    name:
        The index dataset's name, used only to make the error messages
        specific.
    """
    values_ds = bitmap_values_dataset(table_group, index_ds)
    if values_ds is None:  # unreachable after _validate_bitmap_structure
        raise ConformanceError(f"BITMAP {name!r} has no usable values dataset")
    raw = column_ds[0:nrows]
    if FixedString.is_fixed_string(column_ds.dtype):
        raw = normalize_strings(raw, spacepad=is_spacepad(column_ds))
    stored = values_ds[...]
    if FixedString.is_fixed_string(values_ds.dtype):
        stored = normalize_strings(stored, spacepad=is_spacepad(values_ds))
    n_bytes = bitmap_bytes(nrows)
    for k in range(stored.shape[0]):
        expected = np.packbits(
            np.asarray(raw == stored[k], dtype=np.bool_), bitorder="little"
        )
        if not np.array_equal(index_ds[k, :n_bytes], expected):
            raise ConformanceError(
                f"BITMAP {name!r} bits for value index {k} do not describe "
                "its column (deep check)"
            )
    if read_bool_attr(index_ds, ATTR_EXHAUSTIVE):
        if np.dtype(column_ds.dtype).kind == "f":
            nan_mask = np.isnan(raw)
        else:
            nan_mask = np.zeros(nrows, dtype=np.bool_)
        fill = _user_fill(column_ds)
        fill_mask = (
            is_missing(raw, fill)
            if fill is not None
            else np.zeros(nrows, dtype=np.bool_)
        )
        if bool((nan_mask & ~fill_mask).any()):
            raise ConformanceError(
                f"BITMAP {name!r} claims an exhaustive enumeration but the "
                "column holds non-missing NaN values, which IEEE 754 equality "
                "cannot enumerate"
            )
        distinct = np.unique(raw[~fill_mask & ~nan_mask])
        if not bool(np.isin(distinct, stored).all()):
            raise ConformanceError(
                f"BITMAP {name!r} claims an exhaustive enumeration but misses "
                "distinct non-missing column values (deep check)"
            )


def _objects_below(group: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Every object below *group*, each with its path relative to it.

    Datasets as well as groups: a list column's ``OFFSETS`` is as much a part
    of that column's encoding as a nested level is, and neither is a column of
    the table.

    Parameters
    ----------
    group:
        The group to descend into.
    prefix:
        Path already walked, used by the recursion; callers leave it empty.
    """
    found: list[tuple[str, Any]] = []
    for name, obj in group.items():
        path = f"{prefix}{name}"
        found.append((path, obj))
        if isinstance(obj, h5py.Group):
            found.extend(_objects_below(obj, f"{path}/"))
    return found


def validate_list_column_indexes(table_group: Any) -> None:
    """Rule 14: a list column carries ``SEARCH_INDEX_LIST`` only on two conditions.

    It must be a direct child of the table group, and every search index it
    references must be of a kind declared to apply to list columns. None of the
    kinds H5Col itself defines describes a list column — they describe the
    values of a rank-1 dataset, and a list column's row value is a list — so
    the attribute belongs on one only in a table that follows a layered
    specification declaring kinds for them.

    A group nested inside a list column is part of that column's encoding and
    is not a column of the table, so it may not carry the attribute at all,
    whatever the table follows.

    Where the table carries a marker for a specification h5col has not been
    told about, a kind h5col cannot otherwise place is accepted. That
    specification may well declare it for list columns, and h5col should not
    reject a file on the strength of what it has not been told.

    A kind defined by a specification the table follows *and* h5col has been
    told about is not such a kind, even alongside a marker h5col cannot check.
    A table may carry several markers only when no kind is defined by more than
    one of the specifications, so the one that defines a kind is the one that
    says whether it describes a list column, and its answer is final.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    table_group:
        The table's HDF5 group.

    Raises
    ------
    ConformanceError
        On the first violation found.
    """
    allowed = layers.list_column_kinds(table_group)
    defined = {kind for hep in layers.active_heps(table_group) for kind in hep.kinds}
    unverifiable = bool(layers.unregistered_markers(table_group))
    for name, group in list_column_groups(table_group).items():
        for path, nested in _objects_below(group):
            if ATTR_SEARCH_INDEX_LIST in nested.attrs:
                raise ConformanceError(
                    f"{path!r} inside list column {name!r} carries "
                    "SEARCH_INDEX_LIST; it is part of the column's encoding, "
                    "not a column of the table"
                )
        if ATTR_SEARCH_INDEX_LIST not in group.attrs:
            continue
        for index_ds in column_index_datasets(table_group, group):
            kind = index_kind(index_ds)
            if kind is None:
                # A missing or malformed KIND is rule 3's and rule 4's to
                # report, with messages that say what is wrong with it.
                continue
            if kind in SEARCH_INDEX_KINDS:
                raise ConformanceError(
                    f"list column {name!r} references a {kind} search index; "
                    "none of the kinds H5Col defines describes a list column"
                )
            if kind in allowed:
                continue
            if kind in defined:
                raise ConformanceError(
                    f"list column {name!r} references a {kind} search index; "
                    "the specification that defines that kind does not declare "
                    "it for list columns"
                )
            if unverifiable:
                continue
            raise ConformanceError(
                f"list column {name!r} references a {kind} search index, which "
                "no specification this table follows declares for list columns"
            )


def validate_search_indexes(
    table_group: Any, nrows: int, *, deep: bool = False
) -> None:
    """Enforce consistency rules 3, 4, 12, and 14, and rule 9 where h5col can.

    Rule 9 is checked by the builder of each kind h5col has one for in this
    table: H5Col's own ``CHUNK_MINMAX``, ``SORTED_ROWS`` and ``BITMAP``, and
    any kind of a layered specification the table follows whose builder
    checks its indexes. An index of any other kind is skipped. Rule 9 applies
    only to indexes whose validity check passes; a stale index is exempt
    (consumers treat it as absent). The structural checks always run; the
    semantic check, recomputing the index from its column, costs an index
    build and runs only with ``deep=True``.

    A dataset without ``KIND`` passes rule 3 when some index points at it as
    :func:`accompanying_datasets` describes.

    .. versionchanged:: 0.6.0
       Checks the rule for search indexes over list columns, has the builder of
       a layered kind check that kind's indexes, and accepts an accompanying
       dataset an index points at through any object-reference attribute.

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    nrows:
        The table's committed row count, which the indexes' extents and tokens
        are checked against.
    deep:
        When True, also recompute each valid index from its column and compare,
        which costs an index build apiece.

    Raises
    ------
    ConformanceError
        On the first consistency violation found.
    """
    si_group = table_group.get(GROUP_SEARCH_INDEXES)
    if si_group is not None and not isinstance(si_group, h5py.Group):
        raise ConformanceError(
            "SEARCH_INDEXES is a reserved name for a group, "
            f"got {type(si_group).__name__}"
        )
    indexes: dict[str, Any] = {}
    accompanying: dict[str, Any] = {}
    if si_group is not None:
        for name, obj in si_group.items():
            if not isinstance(obj, h5py.Dataset):
                raise ConformanceError(
                    f"SEARCH_INDEXES contains a non-dataset object {name!r}"
                )
            if ATTR_KIND in obj.attrs:
                _require_kind_attr(obj, name)
                indexes[name] = obj
            else:
                accompanying[name] = obj

        # Rule 3: a KIND-less dataset is permitted only as an accompanying
        # dataset some search index requires, and an index says so with an
        # object reference. BITMAP's is its scalar VALUES; the other kinds
        # H5Col defines have none, so a reference on one of them vouches for
        # nothing. Any other kind may use any reference attribute: h5col
        # recognises its accompanying datasets without being told how that
        # kind names its links.
        referenced = {
            target.name
            for obj in indexes.values()
            for target in accompanying_datasets(table_group, obj)
        }
        for name, obj in accompanying.items():
            if obj.name not in referenced:
                raise ConformanceError(
                    f"dataset {name!r} in SEARCH_INDEXES carries no KIND and is "
                    "not an accompanying dataset of any search index"
                )

    # Rule 12: with >= 1 search-index dataset, the table must carry a scalar
    # uint64 GENERATION and every index scalar uint64 source tokens.
    if indexes:
        _require_scalar_uint64(table_group, ATTR_GENERATION, "table group")
        for name, obj in indexes.items():
            _require_scalar_uint64(obj, ATTR_SOURCE_GENERATION, f"index {name!r}")
            _require_scalar_uint64(obj, ATTR_SOURCE_NROWS, f"index {name!r}")

    # Rule 14: which list columns may carry SEARCH_INDEX_LIST, and for what.
    validate_list_column_indexes(table_group)

    # Rule 4: every SEARCH_INDEX_LIST reference resolves to a KIND-tagged
    # dataset under this table's SEARCH_INDEXES subgroup — and no index
    # dataset is claimed by more than one column ("a single search-index
    # dataset MUST NOT cover multiple columns").
    si_prefix = None if si_group is None else f"{si_group.name}/"
    claimed_by: dict[str, str] = {}
    columns = table_columns(table_group)
    for col_name, col_ds in columns.items():
        if ATTR_SEARCH_INDEX_LIST not in col_ds.attrs:
            continue
        refs = np.asarray(col_ds.attrs[ATTR_SEARCH_INDEX_LIST])
        if refs.ndim != 1:
            raise ConformanceError(
                f"column {col_name!r} SEARCH_INDEX_LIST must be a 1-D array of "
                "object references"
            )
        for ref in refs:
            if references.is_null_ref(ref):
                raise ConformanceError(
                    f"column {col_name!r} SEARCH_INDEX_LIST contains a null reference"
                )
            try:
                target = references.resolve(table_group, ref)
            except ObjectReferenceError as exc:
                raise ConformanceError(
                    f"column {col_name!r} SEARCH_INDEX_LIST reference does not resolve"
                ) from exc
            # A reference to a deleted (unlinked) object may still dereference;
            # such a target has no path and is not under SEARCH_INDEXES.
            if target.name is None:
                raise ConformanceError(
                    f"column {col_name!r} SEARCH_INDEX_LIST reference resolves "
                    "to an unlinked object"
                )
            if (
                si_prefix is None
                or not isinstance(target, h5py.Dataset)
                or not target.name.startswith(si_prefix)
                or ATTR_KIND not in target.attrs
            ):
                raise ConformanceError(
                    f"column {col_name!r} SEARCH_INDEX_LIST entry {target.name!r} "
                    "is not a search-index dataset under SEARCH_INDEXES"
                )
            other = claimed_by.setdefault(target.name, col_name)
            if other != col_name:
                raise ConformanceError(
                    f"search index {target.name!r} is referenced by columns "
                    f"{other!r} and {col_name!r}; an index dataset must cover "
                    "exactly one column"
                )

    # Rule 9, through the builder of each kind h5col has one for in this table,
    # on indexes that pass the validity check (a stale index is exempt;
    # consumers treat it as absent). Rule 4 above has already refused an
    # index claimed by two columns, and rule 14 one of H5Col's kinds over a
    # list column.
    for name, obj in indexes.items():
        if not index_is_valid(obj, table_group):
            continue
        kind = index_kind(obj)
        builder = index_builder(table_group, kind)
        if builder is None or kind is None:
            continue
        col = find_index_column(table_group, obj)
        if col is None:
            continue  # orphan index: no column claims it, nothing to describe
        site = IndexSite(
            table_group=table_group,
            column=col,
            kind=kind,
            nrows=nrows,
            name=name,
            index=obj,
            mode=_VALIDATE,
        )
        # H5Col's own builders check structure even over a datatype they could
        # not build from. A layered builder is asked only about a column it
        # accepts: whether its kind may describe any other is its
        # specification's business, which h5col cannot judge.
        if kind not in _H5COL_BUILDERS and not builder.accepts(site):
            continue
        builder.validate(site, deep=deep)


__all__ = [
    "INDEX_CHUNK_BYTES",
    "MINMAX_FIELDS",
    "SUPPORTED_KINDS",
    "accompanying_datasets",
    "append_refresh_indexes",
    "bitmap_bytes",
    "bitmap_values_dataset",
    "column_datasets",
    "column_index_datasets",
    "compute_bitmap",
    "compute_chunk_minmax",
    "compute_sorted_rows",
    "create_bitmap",
    "create_chunk_minmax",
    "create_index",
    "create_sorted_rows",
    "data_chunk_count",
    "ensure_generation",
    "find_index_column",
    "index_builder",
    "index_is_valid",
    "index_kind",
    "link_index",
    "list_column_groups",
    "mark_index_current",
    "minmax_dtype",
    "mutation_generation",
    "refresh_all_indexes",
    "refresh_index",
    "search_index_datasets",
    "source_chunk_len",
    "supported_index_dtype",
    "supported_minmax_dtype",
    "table_columns",
    "table_generation",
    "validate_list_column_indexes",
    "validate_search_indexes",
]
