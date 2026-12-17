"""Tests for the public dataset-creation module (h5col.datasets).

create_column_dataset has built every H5Col column since 0.1.0, so most of its
behaviour is pinned elsewhere. What is pinned here is what changes when it is
public: it is reachable, it accepts what a caller outside h5col naturally
passes, it refuses bad input with an error that says what is wrong, and it
fits the way a layered specification uses it: a column goes through the table,
while a dataset that is not a column can be made here directly.
"""

from __future__ import annotations

from collections.abc import Iterator

import h5py
import hdf5plugin  # noqa: F401  (registers the zstd plugin)
import numpy as np
import pytest

import h5col
from h5col import (
    ColumnSpec,
    FillValueError,
    FilterPipeline,
    FixedString,
    LayeredHEP,
    LeafValuesSpec,
    ListColumnSpec,
    SchemaError,
    Table,
    from_name,
    indexes,
    opaque_fill_bytes,
    references,
    register_hep,
)
from h5col.attrs import write_ascii_token_attr, write_uint64_attr
from h5col.datasets import (
    CACHE_FRACTION,
    MAX_CHUNK_BYTES,
    MIN_CHUNK_BYTES,
    create_column_dataset,
    default_chunk_len,
    extend_to,
    target_chunk_bytes,
)
from h5col.layers import unregister_hep


def test_the_module_is_public() -> None:
    assert "datasets" in h5col.__all__
    assert h5col.datasets.create_column_dataset is create_column_dataset


# -- what a caller outside h5col naturally passes ----------------------------- #
@pytest.mark.parametrize("dtype", ["f4", "<i8", np.float32, np.dtype("u2")])
def test_a_dtype_can_be_given_any_way_numpy_accepts(
    h5file: h5py.File, dtype: object
) -> None:
    # h5py's own create_dataset takes "f4". A string used to crash inside the
    # fixed-length string check, which runs only for a dataset given a fill
    # value -- so the fill is what makes this test reach the old failure.
    ds = create_column_dataset(h5file, "d", dtype, fill_value=0)
    assert ds.dtype == np.dtype(dtype)  # type: ignore[call-overload]
    assert ds.id.get_create_plist().fill_value_defined() == 2


def test_the_shape_is_rank_one_and_grows(h5file: h5py.File) -> None:
    ds = create_column_dataset(h5file, "d", "i4", initial_len=3)
    assert ds.shape == (3,) and ds.maxshape == (None,)
    extend_to(ds, 10)
    assert ds.shape == (10,)
    extend_to(ds, 4)  # never shrinks
    assert ds.shape == (10,)


def test_a_string_fill_is_stored_as_the_characters(h5file: h5py.File) -> None:
    # The trap the module exists to hide: handed to the property list the
    # obvious way, a fixed-length string fill lands in the file as a pointer.
    text = FixedString(nbytes=8, encoding="utf-8")
    ds = create_column_dataset(h5file, "s", text.dtype, fill_value="MISSING")
    assert ds.id.get_create_plist().fill_value_defined() == 2
    assert text.decode_scalar(ds.fillvalue) == "MISSING"


def test_the_filter_pipeline_keeps_its_order(h5file: h5py.File) -> None:
    pipeline = FilterPipeline(["shuffle", from_name("zstd")])
    ds = create_column_dataset(h5file, "d", "f4", filters=pipeline)
    assert [f.plugin_id for f in FilterPipeline.from_dataset(ds)] == [
        f.plugin_id for f in pipeline
    ]


# -- refusing bad input with an error that says so ---------------------------- #
@pytest.mark.parametrize("chunks", [0, -3, (10, 5), (0,), ()])
def test_a_chunk_shape_that_cannot_work_is_refused(
    h5file: h5py.File, chunks: object
) -> None:
    # These used to reach HDF5 and come back as an OverflowError about hsize_t
    # or a ValueError about dataspace dimensionality.
    with pytest.raises(SchemaError, match="chunks"):
        create_column_dataset(h5file, "d", "i4", chunks=chunks)  # type: ignore[arg-type]


def test_a_negative_initial_length_is_refused(h5file: h5py.File) -> None:
    with pytest.raises(SchemaError, match="initial_len"):
        create_column_dataset(h5file, "d", "i4", initial_len=-1)


def test_a_valid_explicit_chunk_is_used_as_given(h5file: h5py.File) -> None:
    assert create_column_dataset(h5file, "a", "i4", chunks=64).chunks == (64,)
    assert create_column_dataset(h5file, "b", "i4", chunks=(32,)).chunks == (32,)


# -- the default chunk policy, now public ------------------------------------- #
def test_the_policy_constants_hold_together() -> None:
    assert 0 < MIN_CHUNK_BYTES < MAX_CHUNK_BYTES
    assert 0 < CACHE_FRACTION <= 1


def test_the_default_chunk_follows_the_policy(h5file: h5py.File) -> None:
    target = target_chunk_bytes(h5file)
    assert MIN_CHUNK_BYTES <= target <= MAX_CHUNK_BYTES
    rows = default_chunk_len("f8", h5file)
    assert rows == target // 8
    assert create_column_dataset(h5file, "d", "f8").chunks == (rows,)


# -- columns go through the table; other datasets may use this ---------------- #
EXAMPLE = LayeredHEP(
    prefix="EXAMPLE",
    attribute_names={"EXAMPLE_SCALE"},
    column_names={"EXAMPLE_WEIGHTS"},
    group_names={"EXAMPLE_SIDECAR"},
    kinds={"EXAMPLE_SKETCH"},
)


@pytest.fixture
def example_table(h5file: h5py.File) -> Iterator[Table]:
    """A three-row table following EXAMPLE, registered for one test."""
    register_hep(EXAMPLE)
    try:
        group = h5file.create_group("t")
        write_ascii_token_attr(group, "EXAMPLE_VERSION", "1.0")
        t = Table.create(group, [ColumnSpec(name="x", dtype="i4")])
        t.append({"x": [1, 2, 3]})
        yield t
    finally:
        unregister_hep(EXAMPLE.prefix)


def test_a_column_a_layered_specification_adds_goes_through_the_table(
    example_table: Table,
) -> None:
    # What the guide shows: the column is an ordinary column of the table, and
    # add_column does the bookkeeping that makes it one.
    t = example_table
    col = t.add_column(
        ColumnSpec(
            name="EXAMPLE_WEIGHTS",
            dtype="f4",
            fill_value=float("nan"),
            filters=FilterPipeline(["shuffle", from_name("zstd")]),
            attributes={"EXAMPLE_SCALE": 0.1},
        )
    )
    assert t.column_names == ["x", "EXAMPLE_WEIGHTS"]
    assert col.dataset.attrs["EXAMPLE_SCALE"] == 0.1
    assert col.dataset.shape == (t.nrows,)
    assert np.isnan(col.dataset[:]).all()
    assert col.dataset.chunks == (default_chunk_len("f4", t.group),)
    t.validate()


def test_a_layered_specification_can_create_columns_of_every_kind(
    h5file: h5py.File,
) -> None:
    # Booleans and list columns cannot be added to a table that has rows, so
    # the guide sends them to Table.create; there they are like any column.
    register_hep(EXAMPLE)
    try:
        group = h5file.create_group("t")
        write_ascii_token_attr(group, "EXAMPLE_VERSION", "1.0")
        t = Table.create(
            group,
            [
                ColumnSpec(name="x", dtype="i4"),
                ColumnSpec(name="flag", dtype="bool"),
                ColumnSpec(name="label", dtype=FixedString(nbytes=8)),
                ListColumnSpec(name="hits", values=LeafValuesSpec(dtype="i4")),
            ],
        )
        t.append(
            {
                "x": [1, 2],
                "flag": [True, False],
                "label": ["a", "b"],
                "hits": [[1], [2, 3]],
            }
        )
        assert t.column_names == ["x", "flag", "label", "hits"]
        t.validate()
        with pytest.raises(SchemaError):
            t.add_column(ColumnSpec(name="late_flag", dtype="bool"))
    finally:
        unregister_hep(EXAMPLE.prefix)


@pytest.mark.parametrize(
    ("drop_order", "length", "outcome"),
    [
        (False, 3, "column-order"),  # not listed in column-order
        (True, 5, "unequal extents"),  # not the table's row count
        (True, 3, None),  # nothing left to record: it is simply a column
    ],
)
def test_a_column_made_without_the_table_needs_its_bookkeeping_done(
    h5file: h5py.File, drop_order: bool, length: int, outcome: str | None
) -> None:
    # A rank-1 dataset in the table group is a column however it was made.
    # Made here rather than with add_column, the bookkeeping add_column does is
    # left to the caller; this pins what the guide says validate reports when
    # that is not done.
    t = Table.create(h5file.create_group("t"), [ColumnSpec(name="x", dtype="i4")])
    t.append({"x": [1, 2, 3]})
    if drop_order:
        del t.group.attrs["column-order"]
    ds = create_column_dataset(t.group, "weights", "f4", fill_value=0.0)
    extend_to(ds, length)
    if outcome is None:
        t.validate()
        assert "weights" in t.column_names
    else:
        with pytest.raises(h5col.ConformanceError, match=outcome):
            t.validate()


def test_a_dataset_in_a_group_of_its_own_is_not_a_column(
    example_table: Table,
) -> None:
    # The API page's example: a growable dataset that is not one of the
    # table's columns, so its length owes nothing to the table's row count.
    t = example_table
    group = t.group.require_group("EXAMPLE_SIDECAR")
    entries = create_column_dataset(
        group,
        "entries",
        "u8",
        fill_value=0,
        filters=FilterPipeline(["shuffle", from_name("zstd")]),
    )
    extend_to(entries, 5)
    entries[:] = [17, 42, 99, 7, 1]
    t.validate()
    assert t.column_names == ["x"]
    assert entries.chunks == (default_chunk_len("u8", group),)


# -- whole numbers of rows, however they are written ------------------------- #
@pytest.mark.parametrize("chunks", [np.int64(64), np.int32(64), [64], (64,)])
def test_a_numpy_integer_or_a_list_is_a_chunk_size(
    h5file: h5py.File, chunks: object
) -> None:
    # A layered implementation computing a chunk size with NumPy used to get a
    # TypeError about iterating a numpy.int64.
    ds = create_column_dataset(h5file, "d", "i4", chunks=chunks)  # type: ignore[arg-type]
    assert ds.chunks == (64,)


@pytest.mark.parametrize("chunks", [64.0, True, "8", 2**64])
def test_a_chunk_size_that_is_not_a_whole_number_is_refused(
    h5file: h5py.File, chunks: object
) -> None:
    with pytest.raises(SchemaError, match="chunks"):
        create_column_dataset(h5file, "d", "i4", chunks=chunks)  # type: ignore[arg-type]


@pytest.mark.parametrize("initial_len", [2.5, True])
def test_an_initial_length_that_is_not_a_whole_number_is_refused(
    h5file: h5py.File, initial_len: object
) -> None:
    with pytest.raises(SchemaError, match="initial_len"):
        create_column_dataset(h5file, "d", "i4", initial_len=initial_len)  # type: ignore[arg-type]


# -- a fill value is stored exactly, or refused ------------------------------- #
OPAQUE8 = h5py.opaque_dtype(np.dtype("V8"))
TEXT8 = FixedString(nbytes=8, encoding="utf-8").dtype

CHANGED_FILLS = [
    ("i1", np.int64(300)),  # wrapped to 44
    ("i1", np.int64(-129)),  # wrapped to 127
    ("i8", np.uint64(2**63)),  # wrapped to -2**63
    ("i4", 1.7),  # truncated to 1
    ("u1", np.float64(3.9)),  # truncated to 3
    ("f2", 1e10),  # overflowed to inf
    ("i4", float("nan")),
    ("i4", [1, 2]),  # kept only the first element
    ("i4", []),  # read past an empty buffer
    (OPAQUE8, np.void(b"123456789")),  # truncated
    (OPAQUE8, b"1234"),  # zero-padded
    (TEXT8, "a\x00b"),  # cut at the NUL
]


@pytest.mark.parametrize(("dtype", "fill"), CHANGED_FILLS)
def test_a_fill_that_would_change_is_refused(
    h5file: h5py.File, dtype: object, fill: object
) -> None:
    with pytest.raises(FillValueError):
        create_column_dataset(h5file, "d", dtype, fill_value=fill)


@pytest.mark.parametrize(("dtype", "fill"), CHANGED_FILLS)
def test_table_create_refuses_the_same_fills(
    h5file: h5py.File, dtype: object, fill: object
) -> None:
    # The corruption reached users through Table.create, which has always been
    # public; the public function is how it was found.
    with pytest.raises(FillValueError):
        Table.create(
            h5file.create_group("t"),
            [ColumnSpec(name="x", dtype=dtype, fill_value=fill)],
        )


@pytest.mark.parametrize(
    ("dtype", "fill", "stored"),
    [
        ("i1", -1, -1),
        ("u8", np.uint64(2**64 - 1), 2**64 - 1),
        ("f4", 0.1, np.float32(0.1)),  # rounding to the nearest float32 is fine
        (OPAQUE8, opaque_fill_bytes(8), opaque_fill_bytes(8)),
        (TEXT8, "MISSING", b"MISSING"),
    ],
)
def test_a_fill_that_fits_is_kept_exactly(
    h5file: h5py.File, dtype: object, fill: object, stored: object
) -> None:
    ds = create_column_dataset(h5file, "d", dtype, fill_value=fill)
    got = ds.fillvalue
    if isinstance(stored, bytes) and not isinstance(got, bytes):
        got = bytes(got)  # an opaque fill reads back as np.void
    assert got == stored


def test_a_nan_fill_stays_nan(h5file: h5py.File) -> None:
    ds = create_column_dataset(h5file, "d", "f4", fill_value=float("nan"))
    assert np.isnan(ds.fillvalue)


# -- an index of a layered kind, put together by hand ------------------------ #
@pytest.mark.parametrize("pointed_at", [True, False])
def test_an_accompanying_dataset_is_recognised_through_any_reference(
    h5file: h5py.File, pointed_at: bool
) -> None:
    # A KIND-less dataset in SEARCH_INDEXES accompanies an index of a kind
    # H5Col does not define when the index points at it through an object
    # reference, whatever the attribute is called. Without one, it is a
    # dataset nothing needs, and validate() refuses it.
    t = Table.create(h5file.create_group("t"), [ColumnSpec(name="x", dtype="i4")])
    t.append({"x": [1, 2, 3]})
    indexes.ensure_generation(t.group)
    si = t.group.require_group("SEARCH_INDEXES")
    idx = create_column_dataset(
        si,
        "x__sketch",
        "u8",
        initial_len=1,
        default_chunk_bytes=indexes.INDEX_CHUNK_BYTES,
    )
    write_ascii_token_attr(idx, "KIND", "EXAMPLE_SKETCH")
    write_uint64_attr(idx, "SOURCE_GENERATION", indexes.table_generation(t.group))
    write_uint64_attr(idx, "SOURCE_NROWS", t.nrows)
    parts = create_column_dataset(si, "x__sketch_parts", "f8", initial_len=4)
    if pointed_at:
        references.write_ref_attr(idx, "EXAMPLE_PARTS", parts)
    references.append_ref_to_array_attr(t["x"].dataset, "SEARCH_INDEX_LIST", idx)
    if pointed_at:
        t.validate()
    else:
        with pytest.raises(h5col.ConformanceError, match="accompanying"):
            t.validate()
