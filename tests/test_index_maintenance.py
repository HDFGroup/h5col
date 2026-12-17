"""Tests for keeping search indexes safe across interrupted and failed mutations."""

from __future__ import annotations

from typing import Any

import h5py
import pytest

from h5col import ColumnSpec, ConformanceError, SchemaError, Table, indexes, references
from h5col.reserved import ATTR_GENERATION, ATTR_SEARCH_INDEX_LIST, ATTR_VALUES


def make_table(h5file: h5py.File) -> Table:
    t = Table.create(
        h5file.create_group("t"),
        [
            ColumnSpec(name="x", dtype="i8", chunks=2),
            ColumnSpec(name="y", dtype="i8", chunks=2),
        ],
    )
    t.append({"x": [5, 1, 3], "y": [2, 2, 7]})
    return t


def interrupt_append(t: Table, rows: dict[str, list[int]]) -> None:
    """Run an append with index maintenance up to step 4, then stop.

    This is the state a producer leaves when it dies after rebuilding the
    indexes but before committing GENERATION and NROWS.
    """
    k = len(next(iter(rows.values())))
    n_old = t.nrows
    g_old = indexes.mutation_generation(t.group)
    assert g_old is not None
    for name, values in rows.items():
        ds = t.group[name]
        ds.resize((n_old + k,))
        ds[n_old:] = values
    indexes.append_refresh_indexes(t.group, g_old, n_old + k)


# -- leftover tokens from an interrupted mutation ---------------------------- #
@pytest.mark.parametrize("kind", ["CHUNK_MINMAX", "SORTED_ROWS", "BITMAP"])
def test_a_retried_append_does_not_validate_leftover_tokens(
    h5file: h5py.File, kind: str
) -> None:
    t = make_table(h5file)
    si = t.add_search_index("x", kind)
    interrupt_append(t, {"x": [100, 0], "y": [0, 0]})
    assert not si.is_valid
    # The retry appends as many rows, with other data, and does not maintain
    # the index. Without the guard it would commit exactly the leftover
    # tokens and the index would describe rows that are not there.
    t.append({"x": [-7, 50], "y": [1, 1]})
    assert not si.is_valid
    t.validate(deep=True)
    assert t.refresh_indexes() == 1
    t.validate(deep=True)


def test_the_guard_moves_generation_two_ahead(h5file: h5py.File) -> None:
    t = make_table(h5file)
    si = t.add_search_index("x", "SORTED_ROWS")
    g0 = t.generation
    assert g0 is not None
    interrupt_append(t, {"x": [100, 0], "y": [0, 0]})
    assert si.source_generation == g0 + 1
    assert indexes.mutation_generation(t.group) == g0 + 2
    assert t.generation == g0 + 2  # written, not only returned
    # A second look finds nothing left over and changes nothing.
    assert indexes.mutation_generation(t.group) == g0 + 2


def test_a_retry_that_maintains_the_index_rebuilds_it(h5file: h5py.File) -> None:
    t = make_table(h5file)
    si = t.add_search_index("x", "SORTED_ROWS")
    interrupt_append(t, {"x": [100, 0], "y": [0, 0]})
    t.append({"x": [-7, 50], "y": [1, 1]}, maintain_indexes=True)
    assert si.is_valid
    t.validate(deep=True)


def test_no_leftovers_means_one_increment(h5file: h5py.File) -> None:
    t = make_table(h5file)
    t.add_search_index("x", "CHUNK_MINMAX")
    g0 = t.generation
    assert g0 is not None
    t.append({"x": [1], "y": [1]})
    assert t.generation == g0 + 1
    t.truncate(2)
    assert t.generation == g0 + 2


def test_a_truncation_after_an_interruption_is_guarded_too(h5file: h5py.File) -> None:
    t = make_table(h5file)
    t.append({"x": [8, 9], "y": [1, 1]})  # five rows
    si = t.add_search_index("x", "SORTED_ROWS")
    # A truncation to three rows, interrupted after its step 4.
    g_old = indexes.mutation_generation(t.group)
    assert g_old is not None
    indexes.append_refresh_indexes(t.group, g_old, 3)
    # The retry is the same truncation, which would commit exactly the
    # leftover tokens. Their content may have been cut short by the
    # interruption, so the guard keeps them stale until a rebuild.
    t.truncate(3)
    assert not si.is_valid
    assert t.refresh_indexes() == 1


def test_without_generation_there_is_nothing_to_guard(h5file: h5py.File) -> None:
    t = make_table(h5file)
    assert ATTR_GENERATION not in t.group.attrs
    assert indexes.mutation_generation(t.group) is None


# -- a rebuild that fails part of the way ------------------------------------ #
def test_a_failed_rebuild_leaves_tokens_that_never_pass(
    h5file: h5py.File, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = make_table(h5file)
    first = t.add_search_index("x", "SORTED_ROWS")
    second = t.add_search_index("y", "SORTED_ROWS")
    builder = indexes.index_builder(t.group, "SORTED_ROWS")
    assert builder is not None
    calls = {"n": 0}
    real = type(builder).update

    def update(self: Any, site: Any, content: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("disk full")
        real(self, site, content)

    monkeypatch.setattr(type(builder), "update", update)
    with pytest.raises(RuntimeError, match="disk full"):
        t.append({"x": [1], "y": [1]}, maintain_indexes=True)
    assert t.nrows == 3
    # Both indexes were given the new state's tokens before their content was
    # written, so both now carry tokens that cannot match any state.
    for si in (first, second):
        assert not si.is_valid
        assert si.source_generation == t.generation
        assert si.source_nrows != t.nrows
    monkeypatch.undo()
    t.append({"x": [1], "y": [1]})  # retry, one row as before
    assert not first.is_valid and not second.is_valid


# -- indexes that share an accompanying dataset ------------------------------ #
def test_indexes_sharing_a_values_dataset_are_left_alone(h5file: h5py.File) -> None:
    t = make_table(h5file)
    a = t.add_search_index("x", "BITMAP")
    b = t.add_search_index("y", "BITMAP")
    # Point b at a's values dataset and drop its own, as a careless writer
    # might. Rebuilding a would rewrite the values b relies on.
    own = b.values_dataset
    references.write_ref_attr(b.dataset, ATTR_VALUES, a.values_dataset)
    del t.group["SEARCH_INDEXES"][own.name.rsplit("/", 1)[-1]]
    t.append({"x": [4], "y": [4]}, maintain_indexes=True)
    assert not a.is_valid and not b.is_valid
    assert t.refresh_indexes() == 0


# -- refreshing one index ---------------------------------------------------- #
def test_refresh_index_needs_the_column_that_references_it(h5file: h5py.File) -> None:
    t = make_table(h5file)
    si = t.add_search_index("x", "SORTED_ROWS")
    t.append({"x": [1], "y": [1]})
    with pytest.raises(SchemaError, match="does not reference"):
        indexes.refresh_index(t.group, si.dataset, t.group["y"])
    assert not si.is_valid
    indexes.refresh_index(t.group, si.dataset, t.group["x"])
    assert si.is_valid


def test_refresh_index_refuses_an_index_two_columns_claim(h5file: h5py.File) -> None:
    t = make_table(h5file)
    si = t.add_search_index("x", "SORTED_ROWS")
    references.append_ref_to_array_attr(
        t.group["y"], ATTR_SEARCH_INDEX_LIST, si.dataset
    )
    t.append({"x": [1], "y": [1]})
    with pytest.raises(ConformanceError, match="multiple columns"):
        indexes.refresh_index(t.group, si.dataset, t.group["x"])
    assert not si.is_valid


def test_a_refresh_that_fails_leaves_the_index_stale(
    h5file: h5py.File, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = make_table(h5file)
    si = t.add_search_index("x", "SORTED_ROWS")
    t.append({"x": [1], "y": [1]})
    builder = indexes.index_builder(t.group, "SORTED_ROWS")
    assert builder is not None

    def update(self: Any, site: Any, content: Any) -> None:
        site.index.resize((1,))  # part of the way through
        raise RuntimeError("disk full")

    monkeypatch.setattr(type(builder), "update", update)
    with pytest.raises(RuntimeError, match="disk full"):
        t.refresh_indexes()
    assert not si.is_valid
    monkeypatch.undo()
    t.append({"x": [1], "y": [1]})  # no later state can make it pass
    assert not si.is_valid
    assert t.refresh_indexes() == 1


def test_refresh_skips_an_index_two_columns_claim(h5file: h5py.File) -> None:
    t = make_table(h5file)
    si = t.add_search_index("x", "SORTED_ROWS")
    references.append_ref_to_array_attr(
        t.group["y"], ATTR_SEARCH_INDEX_LIST, si.dataset
    )
    t.append({"x": [1], "y": [1]})
    assert t.refresh_indexes() == 0
    assert not si.is_valid


def test_an_index_one_column_lists_twice_is_still_refreshed(h5file: h5py.File) -> None:
    t = make_table(h5file)
    si = t.add_search_index("x", "CHUNK_MINMAX")
    references.append_ref_to_array_attr(
        t.group["x"], ATTR_SEARCH_INDEX_LIST, si.dataset
    )
    t.validate(deep=True)
    t.append({"x": [9], "y": [1]})
    assert t.refresh_indexes() == 1
    assert si.is_valid
    t.append({"x": [4], "y": [1]}, maintain_indexes=True)
    assert si.is_valid
    t.validate(deep=True)


def test_refresh_index_refuses_an_index_sharing_its_values(h5file: h5py.File) -> None:
    t = make_table(h5file)
    a = t.add_search_index("x", "BITMAP")
    b = t.add_search_index("y", "BITMAP")
    own = b.values_dataset
    references.write_ref_attr(b.dataset, ATTR_VALUES, a.values_dataset)
    del t.group["SEARCH_INDEXES"][own.name.rsplit("/", 1)[-1]]
    t.append({"x": [9], "y": [7]})
    for si, column in ((b, "y"), (a, "x")):
        with pytest.raises(SchemaError, match="shares an accompanying dataset"):
            indexes.refresh_index(t.group, si.dataset, t.group[column])
    assert not a.is_valid and not b.is_valid


def test_an_index_outside_search_indexes_is_not_maintained(h5file: h5py.File) -> None:
    t = make_table(h5file)
    si = t.add_search_index("x", "CHUNK_MINMAX")
    # A careless tool moves the index; validate() reports it, but the column's
    # reference still resolves.
    h5file.move(si.dataset.name, "/elsewhere")
    moved = h5file["/elsewhere"]
    tokens = (int(moved.attrs["SOURCE_GENERATION"]), int(moved.attrs["SOURCE_NROWS"]))
    interrupt_append(t, {"x": [100, 0], "y": [0, 0]})
    assert (
        int(moved.attrs["SOURCE_GENERATION"]),
        int(moved.attrs["SOURCE_NROWS"]),
    ) == tokens
    t.append({"x": [-7, 50], "y": [1, 1]})
    assert not indexes.index_is_valid(moved, t.group)
    with pytest.raises(ConformanceError, match="not a search-index dataset"):
        t.validate()


def test_refresh_index_refuses_an_index_outside_search_indexes(
    h5file: h5py.File,
) -> None:
    t = make_table(h5file)
    si = t.add_search_index("x", "CHUNK_MINMAX")
    h5file.move(si.dataset.name, "/elsewhere")
    t.append({"x": [1], "y": [1]})
    with pytest.raises(SchemaError, match="SEARCH_INDEXES"):
        indexes.refresh_index(t.group, h5file["/elsewhere"], t.group["x"])
    assert not indexes.index_is_valid(h5file["/elsewhere"], t.group)
