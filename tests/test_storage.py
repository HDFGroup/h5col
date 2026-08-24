"""Tests for the storage measurements (h5col.storage)."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from h5col import (
    ColumnSpec,
    FilterPipeline,
    LeafValuesSpec,
    ListColumnSpec,
    Shuffle,
    Storage,
    Table,
    dataset_storage,
    group_storage,
)


def test_ratio_is_logical_over_stored() -> None:
    assert Storage(1000, 250).ratio == 4.0


@pytest.mark.parametrize("sizes", [(0, 0), (1000, 0), (0, 1000), (1000, -1)], ids=str)
def test_ratio_is_unknowable_rather_than_infinite(sizes: tuple[int, int]) -> None:
    # An empty column and an all-fill column both leave HDF5 nothing to
    # allocate. Neither is infinite compression.
    assert Storage(*sizes).ratio is None


def test_sizes_add_up() -> None:
    total = Storage(100, 40) + Storage(300, 60)
    assert (total.logical, total.stored) == (400, 100)
    assert sum([Storage(100, 40), Storage(300, 60)]).ratio == 4.0


def test_repr_reads_at_a_glance() -> None:
    assert repr(Storage(80_000, 30_647)) == "<h5col.Storage 80.0 kB -> 30.6 kB (2.6x)>"
    assert repr(Storage(0, 0)) == "<h5col.Storage 0 B -> 0 B (—)>"


def test_compression_shows_up_in_the_ratio(h5file: h5py.File) -> None:
    values = np.arange(20_000, dtype="i4")
    t = Table.create(
        h5file.create_group("t"),
        [
            ColumnSpec(name="plain", dtype="i4", chunks=2000),
            ColumnSpec(
                name="packed",
                dtype="i4",
                chunks=2000,
                filters=FilterPipeline([Shuffle(), "zstd"]),
            ),
        ],
    )
    t.append({"plain": values, "packed": values})
    plain, packed = t["plain"].storage, t["packed"].storage
    assert plain.logical == packed.logical == values.nbytes
    assert packed.stored < plain.stored
    assert packed.ratio is not None and packed.ratio > 2
    # Uncompressed storage is the values themselves, give or take chunk padding.
    assert plain.ratio is not None and 0.9 < plain.ratio < 1.1


def test_unwritten_column_has_nothing_allocated(h5file: h5py.File) -> None:
    t = Table.create(
        h5file.create_group("t"),
        [ColumnSpec(name="a", dtype="i4"), ColumnSpec(name="b", dtype="i4")],
    )
    t.append({"a": np.arange(100, dtype="i4")})  # b left to its fill value
    assert t["b"].storage.stored == 0
    assert t["b"].storage.ratio is None


def test_empty_column_measures_zero(h5file: h5py.File) -> None:
    t = Table.create(h5file.create_group("t"), [ColumnSpec(name="x", dtype="i4")])
    assert t["x"].storage == Storage(0, 0)


def test_list_column_adds_its_datasets_together(h5file: h5py.File) -> None:
    t = Table.create(
        h5file.create_group("t"),
        [ListColumnSpec(name="r", values=LeafValuesSpec(dtype="f4"), nullable=True)],
    )
    t.append({"r": [[1.0, 2.0], None, [3.0]]})
    total = t["r"].storage
    parts = sum(
        (dataset_storage(t["r"].group[name]) for name in ("OFFSETS", "VALUES", "MASK")),
        Storage(),
    )
    assert total == parts
    assert total.logical > 0


def test_group_storage_walks_nested_datasets(h5file: h5py.File) -> None:
    outer = h5file.create_group("outer")
    outer.create_dataset("a", data=np.arange(100, dtype="i4"))
    outer.create_group("inner").create_dataset("b", data=np.arange(50, dtype="i8"))
    total = group_storage(outer)
    assert total.logical == 100 * 4 + 50 * 8


def test_dataset_storage_works_on_a_plain_dataset(h5file: h5py.File) -> None:
    # Not only H5Col columns.
    ds = h5file.create_dataset("d", data=np.arange(1000, dtype="i8"))
    assert dataset_storage(ds).logical == 8000
