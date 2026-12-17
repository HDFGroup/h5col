"""Tests for search-index builders: any KIND, built and kept up to date by h5col."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import h5py
import numpy as np
import pytest

from h5col import (
    ColumnSpec,
    ConformanceError,
    IndexBuilder,
    IndexSite,
    LayeredHEP,
    LeafValuesSpec,
    ListColumnSpec,
    SchemaError,
    SearchIndex,
    Table,
    indexes,
    register_hep,
    register_index_builder,
)
from h5col.attrs import write_ascii_token_attr
from h5col.datasets import create_column_dataset
from h5col.exceptions import ReservedNameError
from h5col.indexbuilder import registered_index_builders, unregister_index_builder
from h5col.layers import unregister_hep
from h5col.reserved import ATTR_GENERATION, ATTR_SEARCH_INDEX_LIST
from h5col.searchindex import BitmapIndex

# A specification that does not exist, standing in for any that might.
EXAMPLE = LayeredHEP(
    prefix="EXAMPLE",
    attribute_names={"EXAMPLE_EDGES", "EXAMPLE_BINS"},
    group_names={"EXAMPLE_SIDECAR"},
    kinds={"EXAMPLE_HIST", "EXAMPLE_LEN", "EXAMPLE_PLAIN"},
    list_column_kinds={"EXAMPLE_LEN"},
)


class HistIndex(SearchIndex):
    """The read side of an EXAMPLE_HIST index."""

    @property
    def counts(self) -> np.ndarray:
        return np.asarray(self.dataset[...])


class HistBuilder(IndexBuilder):
    """EXAMPLE_HIST: counts of a numeric column's values in equal-width bins.

    The bin edges live in an accompanying dataset the index points at through
    EXAMPLE_EDGES, and the number of bins is a setting stored on the index.
    """

    kind = "EXAMPLE_HIST"
    wrapper = HistIndex

    def accepts(self, site: IndexSite) -> bool:
        return isinstance(site.column, h5py.Dataset) and site.column.dtype.kind in "iuf"

    def _bins(self, site: IndexSite) -> int:
        if site.index is None or "EXAMPLE_BINS" not in site.index.attrs:
            return int(site.params.get("bins", 4))
        return int(site.index.attrs["EXAMPLE_BINS"])

    def compute(self, site: IndexSite) -> tuple[np.ndarray, np.ndarray]:
        counts, edges = np.histogram(site.column[: site.nrows], bins=self._bins(site))
        return counts.astype("u8"), edges.astype("f8")

    def create(self, site: IndexSite, content: Any) -> None:
        counts, edges = content
        index = site.create_index(counts.shape, "u8")
        index[...] = counts
        index.attrs["EXAMPLE_BINS"] = np.uint64(len(counts))
        edges_ds = site.create_accompanying(f"{site.name}_edges", edges.shape, "f8")
        edges_ds[...] = edges
        site.link("EXAMPLE_EDGES", edges_ds)

    def fits(self, site: IndexSite, content: Any) -> bool:
        counts, edges = content
        edges_ds = site.accompanying("EXAMPLE_EDGES")
        return (
            edges_ds is not None
            and site.can_hold(site.index, counts.shape, exact=True)
            and site.can_hold(edges_ds, edges.shape, exact=True)
        )

    def update(self, site: IndexSite, content: Any) -> None:
        counts, edges = content
        site.write(site.index, counts, exact=True)
        site.write(site.accompanying("EXAMPLE_EDGES"), edges, exact=True)

    def validate(self, site: IndexSite, *, deep: bool) -> None:
        if site.accompanying("EXAMPLE_EDGES") is None:
            raise ConformanceError(f"EXAMPLE_HIST {site.name!r} has no edges")
        if deep:
            counts, _ = self.compute(site)
            if not np.array_equal(site.index[...], counts):
                raise ConformanceError(
                    f"EXAMPLE_HIST {site.name!r} does not describe its column"
                )


class LengthBuilder(IndexBuilder):
    """EXAMPLE_LEN: the length of each row's list, a kind for list columns."""

    kind = "EXAMPLE_LEN"

    def __init__(self) -> None:
        self.seen: list[tuple[int, int]] = []

    def accepts(self, site: IndexSite) -> bool:
        return isinstance(site.column, h5py.Group)

    def compute(self, site: IndexSite) -> np.ndarray:
        # What the builder is asked for, beside what the table says right now.
        self.seen.append((site.nrows, int(site.table_group.attrs["NROWS"])))
        offsets = site.column["OFFSETS"][: site.nrows + 1]
        return np.diff(offsets).astype("u8")

    def create(self, site: IndexSite, content: Any) -> None:
        site.create_index(content.shape, "u8")[...] = content

    def fits(self, site: IndexSite, content: Any) -> bool:
        return site.can_hold(site.index, content.shape, exact=True)

    def update(self, site: IndexSite, content: Any) -> None:
        site.write(site.index, content, exact=True)

    def validate(self, site: IndexSite, *, deep: bool) -> None:
        if deep and not np.array_equal(site.index[...], self.compute(site)):
            raise ConformanceError(f"EXAMPLE_LEN {site.name!r} is out of date")


@pytest.fixture
def registered() -> Iterator[dict[str, IndexBuilder]]:
    """EXAMPLE and builders for two of its kinds, for one test."""
    register_hep(EXAMPLE)
    builders: dict[str, IndexBuilder] = {
        "EXAMPLE_HIST": HistBuilder(),
        "EXAMPLE_LEN": LengthBuilder(),
    }
    for builder in builders.values():
        register_index_builder("EXAMPLE", builder)
    try:
        yield builders
    finally:
        unregister_hep("EXAMPLE")


def make_table(h5file: h5py.File, *, marked: bool = True, name: str = "t") -> Table:
    t = Table.create(
        h5file.create_group(name),
        [
            ColumnSpec(name="a", dtype="i8", chunks=4),
            ColumnSpec(name="b", dtype="f8", chunks=4),
            ListColumnSpec(name="r", values=LeafValuesSpec(dtype="i4")),
        ],
    )
    if marked:
        t.group.attrs["EXAMPLE_VERSION"] = np.bytes_(b"1.0")
    t.append(
        {
            "a": [5, 1, 9, 3, 7, 2],
            "b": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
            "r": [[1, 2], [3], [], [4, 5, 6], [7], [8, 9]],
        }
    )
    return t


def si_names(t: Table) -> set[str]:
    group = t.group.get("SEARCH_INDEXES")
    return set() if group is None else set(group)


def assert_nothing_left(t: Table, before: set[str], had_generation: bool) -> None:
    """A failed build leaves the file as it was."""
    assert si_names(t) == before
    assert (ATTR_GENERATION in t.group.attrs) == had_generation
    t.validate()


# -- registering builders ---------------------------------------------------- #
def test_the_specification_has_to_be_registered_first() -> None:
    with pytest.raises(SchemaError, match="register_hep"):
        register_index_builder("EXAMPLE", HistBuilder())


def test_the_kind_has_to_be_one_of_the_specifications() -> None:
    class Stranger(HistBuilder):
        kind = "EXAMPLE_UNKNOWN"

    register_hep(EXAMPLE)
    try:
        with pytest.raises(SchemaError, match="not one of the kinds"):
            register_index_builder("EXAMPLE", Stranger())
    finally:
        unregister_hep("EXAMPLE")


def test_only_a_builder_can_be_registered() -> None:
    register_hep(EXAMPLE)
    try:
        with pytest.raises(SchemaError, match="not an IndexBuilder"):
            register_index_builder("EXAMPLE", object())  # type: ignore[arg-type]
    finally:
        unregister_hep("EXAMPLE")


def test_registering_again(registered: dict[str, IndexBuilder]) -> None:
    first = registered["EXAMPLE_HIST"]
    register_index_builder("EXAMPLE", first)  # the same object: no change
    assert registered_index_builders()[("EXAMPLE", "EXAMPLE_HIST")] is first
    again = HistBuilder()  # the same class, as after a module reload
    register_index_builder("EXAMPLE", again)
    assert registered_index_builders()[("EXAMPLE", "EXAMPLE_HIST")] is again

    class Rival(HistBuilder):
        pass

    with pytest.raises(ReservedNameError, match="already registered"):
        register_index_builder("EXAMPLE", Rival())


@pytest.mark.parametrize("wrapper", [int, BitmapIndex])
def test_the_wrapper_has_to_be_a_search_index_of_its_own(wrapper: type) -> None:
    class Odd(HistBuilder):
        pass

    Odd.wrapper = wrapper  # type: ignore[assignment]
    register_hep(EXAMPLE)
    try:
        with pytest.raises(SchemaError, match="wrapper"):
            register_index_builder("EXAMPLE", Odd())
    finally:
        unregister_hep("EXAMPLE")


def test_unregistering(registered: dict[str, IndexBuilder]) -> None:
    builder = registered["EXAMPLE_LEN"]
    assert unregister_index_builder("EXAMPLE", "EXAMPLE_LEN") is builder
    assert unregister_index_builder("EXAMPLE", "EXAMPLE_LEN") is None
    unregister_hep("EXAMPLE")  # forgets the remaining builder too
    assert registered_index_builders() == {}


# -- building ---------------------------------------------------------------- #
def test_building_a_layered_kind(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    t = make_table(h5file)
    si = t.add_search_index("b", "EXAMPLE_HIST", params={"bins": 3}, description="d")
    assert isinstance(si, HistIndex)
    assert si.kind == "EXAMPLE_HIST" and si.is_valid and si.description == "d"
    assert si.name == "b__example_hist"
    assert si.counts.tolist() == [2, 2, 2]
    assert int(si.dataset.attrs["EXAMPLE_BINS"]) == 3
    assert si_names(t) == {"b__example_hist", "b__example_hist_edges"}
    (acc,) = indexes.accompanying_datasets(t.group, si.dataset)
    assert acc.name.endswith("b__example_hist_edges")
    assert [x.name for x in t["b"].search_indexes] == ["b__example_hist"]
    assert t.generation == 0  # building is not a mutation
    t.validate(deep=True)


def test_a_list_column_takes_a_kind_declared_for_list_columns(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    t = make_table(h5file)
    si = t["r"].add_search_index("EXAMPLE_LEN")
    assert si.dataset[...].tolist() == [2, 1, 0, 3, 1, 2]
    assert ATTR_SEARCH_INDEX_LIST in t.group["r"].attrs
    t.validate(deep=True)


@pytest.mark.parametrize(
    ("column", "kind", "message"),
    [
        ("r", "EXAMPLE_HIST", "does not declare it for list columns"),
        ("r", "CHUNK_MINMAX", "none of the kinds H5Col defines"),
        ("r", None, "give the kind"),
        ("a", "EXAMPLE_LEN", "cannot build EXAMPLE_LEN over column"),
        ("a", "EXAMPLE_PLAIN", "no builder is registered"),
        ("a", "CHUNK_BLOOM", "not implemented"),
        ("a", "OTHER_KIND", "not a search-index kind"),
    ],
)
def test_kinds_that_do_not_apply(
    h5file: h5py.File,
    registered: dict[str, IndexBuilder],
    column: str,
    kind: str | None,
    message: str,
) -> None:
    t = make_table(h5file)
    with pytest.raises(SchemaError, match=message):
        t.add_search_index(column, kind)
    assert_nothing_left(t, set(), had_generation=False)


def test_a_layered_kind_means_nothing_in_a_table_that_does_not_follow_it(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    t = make_table(h5file, marked=False)
    with pytest.raises(SchemaError, match="does not say it follows"):
        t.add_search_index("b", "EXAMPLE_HIST")


def test_nor_when_h5col_has_not_been_told_about_the_specification(
    h5file: h5py.File,
) -> None:
    t = make_table(h5file)
    with pytest.raises(SchemaError, match="not a search-index kind"):
        t.add_search_index("b", "EXAMPLE_HIST")


def test_a_kind_two_followed_specifications_define_has_no_builder(
    h5file: h5py.File,
) -> None:
    aaa = LayeredHEP(prefix="AAA", kinds={"BOTH_KIND"})
    zzz = LayeredHEP(prefix="ZZZ", kinds={"BOTH_KIND"})

    class Both(HistBuilder):
        kind = "BOTH_KIND"

    register_hep(aaa)
    register_hep(zzz)
    register_index_builder("AAA", Both())
    try:
        t = make_table(h5file, marked=False)
        t.group.attrs["AAA_VERSION"] = np.bytes_(b"1")
        t.group.attrs["ZZZ_VERSION"] = np.bytes_(b"1")
        with pytest.raises(SchemaError, match="more than one specification"):
            t.add_search_index("b", "BOTH_KIND")
        del t.group.attrs["ZZZ_VERSION"]
        assert t.add_search_index("b", "BOTH_KIND").is_valid
    finally:
        unregister_hep("AAA")
        unregister_hep("ZZZ")


def test_h5col_kinds_take_no_params(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    t = make_table(h5file)
    with pytest.raises(SchemaError, match="takes no params"):
        t.add_search_index("a", "CHUNK_MINMAX", params={"bins": 3})


@pytest.mark.parametrize(
    ("name", "error"),
    [("CLASS", ReservedNameError), ("EXAMPLE_SIDECAR", ReservedNameError)],
)
def test_the_index_name_is_checked(
    h5file: h5py.File,
    registered: dict[str, IndexBuilder],
    name: str,
    error: type[Exception],
) -> None:
    t = make_table(h5file)
    with pytest.raises(error):
        t.add_search_index("b", "EXAMPLE_HIST", name=name)
    assert_nothing_left(t, set(), had_generation=False)


def test_the_accompanying_names_are_checked(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    t = make_table(h5file)
    t.add_search_index("a", "CHUNK_MINMAX", name="h_edges")
    before = si_names(t)
    # The accompanying dataset of index "h" would be "h_edges", which is taken.
    with pytest.raises(SchemaError, match="already contains"):
        t.add_search_index("b", "EXAMPLE_HIST", name="h")
    assert_nothing_left(t, before, had_generation=True)


class Faulty(HistBuilder):
    """A builder that breaks its contract in a way chosen by *fault*."""

    def __init__(self, fault: str) -> None:
        self.fault = fault

    def create(self, site: IndexSite, content: Any) -> None:
        counts, edges = content
        if self.fault == "no index":
            return
        index = site.create_index(counts.shape, "u8")
        index[...] = counts
        if self.fault == "raises":
            raise RuntimeError("builder failed")
        if self.fault == "writes tokens":
            write_ascii_token_attr(index, "KIND", "SOMETHING_ELSE")
            index.attrs["SOURCE_GENERATION"] = np.uint64(99)
            return
        if self.fault == "reserved accompanying":
            site.create_accompanying("EXAMPLE_SIDECAR", edges.shape, "f8")
        edges_ds = site.create_accompanying(f"{site.name}_edges", edges.shape, "f8")
        if self.fault == "kind on accompanying":
            write_ascii_token_attr(edges_ds, "KIND", "EXAMPLE_HIST")
        if self.fault == "links through VALUES":
            site.link("VALUES", edges_ds)
        if self.fault not in ("unlinked", "kind on accompanying"):
            site.link("EXAMPLE_EDGES", edges_ds)


@pytest.mark.parametrize(
    ("fault", "error", "message"),
    [
        ("no index", SchemaError, "did not create the index"),
        ("raises", RuntimeError, "builder failed"),
        ("unlinked", SchemaError, "not pointed at"),
        ("kind on accompanying", SchemaError, "carries KIND"),
        ("links through VALUES", ReservedNameError, "VALUES"),
        ("reserved accompanying", ReservedNameError, "EXAMPLE_SIDECAR"),
    ],
)
def test_a_failed_build_leaves_nothing_behind(
    h5file: h5py.File,
    registered: dict[str, IndexBuilder],
    fault: str,
    error: type[Exception],
    message: str,
) -> None:
    unregister_index_builder("EXAMPLE", "EXAMPLE_HIST")
    register_index_builder("EXAMPLE", Faulty(fault))
    t = make_table(h5file)
    with pytest.raises(error, match=message):
        t.add_search_index("b", "EXAMPLE_HIST")
    assert_nothing_left(t, set(), had_generation=False)
    assert ATTR_SEARCH_INDEX_LIST not in t.group["b"].attrs


def test_h5col_writes_kind_and_tokens_whatever_the_builder_wrote(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    unregister_index_builder("EXAMPLE", "EXAMPLE_HIST")
    register_index_builder("EXAMPLE", Faulty("writes tokens"))
    t = make_table(h5file)
    si = t.add_search_index("b", "EXAMPLE_HIST")
    assert si.kind == "EXAMPLE_HIST"
    assert si.is_valid and si.source_generation == t.generation


def test_site_helpers_refuse_outside_a_build(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    t = make_table(h5file)
    si = t.add_search_index("b", "EXAMPLE_HIST")
    site = IndexSite(
        table_group=t.group,
        column=t.group["b"],
        kind="EXAMPLE_HIST",
        nrows=t.nrows,
        name=si.name,
        index=si.dataset,
        mode="maintain",
    )
    with pytest.raises(SchemaError, match="only possible while an index is being"):
        site.create_index((3,), "u8")
    assert site.accompanying("EXAMPLE_EDGES") is not None
    assert site.accompanying("EXAMPLE_BINS") is None  # not a reference
    assert site.accompanying("NOT_THERE") is None


def test_site_dataset_shapes(h5file: h5py.File) -> None:
    t = make_table(h5file, marked=False)
    site = IndexSite(
        table_group=t.group,
        column=t.group["a"],
        kind="K",
        nrows=6,
        name="n",
        mode="build",
    )
    with pytest.raises(SchemaError, match="explicit chunk shape"):
        site.create_index((2, 3), "u1")
    with pytest.raises(SchemaError, match="exactly one of dtype and like"):
        site.create_index((2,))
    with pytest.raises(SchemaError, match="smaller than shape"):
        site.create_index((4,), "u1", maxshape=(2,))
    index = site.create_index((2, 3), "u1", chunks=(1, 3), maxshape=(None, 3))
    assert index.maxshape == (None, 3) and index.chunks == (1, 3)
    assert index.name is None  # not linked until the index is complete
    with pytest.raises(SchemaError, match="already created"):
        site.create_index((2,), "u1")
    copy = site.create_accompanying("n_copy", (2,), like=t.group["a"])
    assert copy.id.get_type().equal(t.group["a"].id.get_type())


def test_site_write_never_truncates_a_string(h5file: h5py.File) -> None:
    from h5col import FixedString, OversizedStringError

    ds = h5file.create_dataset(
        "s", shape=(2,), maxshape=(None,), chunks=(2,), dtype=FixedString(3).dtype
    )
    IndexSite.write(ds, ["abc", "de", "f"])
    assert ds.shape == (3,)
    with pytest.raises(OversizedStringError):
        IndexSite.write(ds, ["abcd"])
    fixed = h5file.create_dataset("f", shape=(2,), dtype="u1")
    assert not IndexSite.can_hold(fixed, (3,))
    assert IndexSite.can_hold(fixed, (1,))
    assert not IndexSite.can_hold(fixed, (1,), exact=True)


# -- keeping indexes up to date ---------------------------------------------- #
def test_append_and_truncate_keep_layered_indexes_up_to_date(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    t = make_table(h5file)
    hist = t.add_search_index("b", "EXAMPLE_HIST", params={"bins": 2})
    lens = t.add_search_index("r", "EXAMPLE_LEN")
    t.append({"a": [4], "b": [100.0], "r": [[1, 2, 3, 4]]}, maintain_indexes=True)
    assert hist.is_valid and lens.is_valid
    assert lens.dataset[...].tolist() == [2, 1, 0, 3, 1, 2, 4]
    assert hist.counts.sum() == 7 and len(hist.counts) == 2  # the setting is kept
    # The list builder was asked for the new row count while NROWS still
    # held the old one.
    assert registered["EXAMPLE_LEN"].seen[-1] == (7, 6)  # type: ignore[attr-defined]
    t.validate(deep=True)
    t.truncate(3, maintain_indexes=True)
    assert hist.is_valid and lens.is_valid
    assert lens.dataset[...].tolist() == [2, 1, 0]
    t.validate(deep=True)


def test_refresh_restores_layered_indexes(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    t = make_table(h5file)
    hist = t.add_search_index("b", "EXAMPLE_HIST")
    lens = t.add_search_index("r", "EXAMPLE_LEN")
    t.append({"a": [4], "b": [1.0], "r": [[1]]})
    assert not hist.is_valid and not lens.is_valid
    assert t.refresh_indexes() == 2
    assert hist.is_valid and lens.is_valid
    t.validate(deep=True)


def test_a_builder_that_cannot_update_leaves_its_index_alone(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    class CreateOnly(IndexBuilder):
        kind = "EXAMPLE_HIST"

        def compute(self, site: IndexSite) -> np.ndarray:
            return np.asarray(site.column[: site.nrows])

        def create(self, site: IndexSite, content: Any) -> None:
            site.create_index(content.shape, content.dtype)[...] = content

    unregister_index_builder("EXAMPLE", "EXAMPLE_HIST")
    register_index_builder("EXAMPLE", CreateOnly())
    t = make_table(h5file)
    si = t.add_search_index("b", "EXAMPLE_HIST")
    tokens = (si.source_generation, si.source_nrows)
    t.append({"a": [4], "b": [1.0], "r": [[1]]}, maintain_indexes=True)
    assert not si.is_valid and (si.source_generation, si.source_nrows) == tokens
    assert t.refresh_indexes() == 0


class Breaks(HistBuilder):
    """A builder that fails while an index is being maintained."""

    def __init__(self, fault: str) -> None:
        self.fault = fault

    def compute(self, site: IndexSite) -> tuple[np.ndarray, np.ndarray]:
        if site.index is not None and self.fault == "compute":
            raise RuntimeError("compute failed")
        return super().compute(site)

    def update(self, site: IndexSite, content: Any) -> None:
        if self.fault == "tokens":
            site.index.attrs["SOURCE_NROWS"] = np.uint64(0)
        super().update(site, content)


@pytest.mark.parametrize(
    ("fault", "error"), [("compute", RuntimeError), ("tokens", SchemaError)]
)
def test_a_builder_failing_during_an_append_aborts_it(
    h5file: h5py.File, registered: dict[str, IndexBuilder], fault: str, error: type
) -> None:
    unregister_index_builder("EXAMPLE", "EXAMPLE_HIST")
    register_index_builder("EXAMPLE", Breaks(fault))
    t = make_table(h5file)
    before = t.add_search_index("a", "SORTED_ROWS")  # column "a" comes first
    broken = t.add_search_index("b", "EXAMPLE_HIST")
    after = t.add_search_index("r", "EXAMPLE_LEN")  # the list column comes last
    with pytest.raises(error):
        t.append({"a": [4], "b": [1.0], "r": [[1]]}, maintain_indexes=True)
    assert t.nrows == 6 and t.generation == 0  # nothing committed
    # An index the append reached and gave the new state's tokens is now
    # stale; one it never reached is as valid as before.
    assert not before.is_valid
    assert after.is_valid
    assert broken.is_valid == (fault == "compute")
    # Retrying the append cannot make the stale ones pass.
    t.append({"a": [4], "b": [1.0], "r": [[1]]})
    assert not before.is_valid and not broken.is_valid


def test_without_the_marker_a_layered_index_is_left_alone(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    t = make_table(h5file)
    si = t.add_search_index("b", "EXAMPLE_HIST")
    del t.group.attrs["EXAMPLE_VERSION"]
    (plain,) = t["b"].search_indexes
    assert type(plain) is SearchIndex
    tokens = (si.source_generation, si.source_nrows)
    t.append({"a": [4], "b": [1.0], "r": [[1]]}, maintain_indexes=True)
    assert (si.source_generation, si.source_nrows) == tokens
    assert t.refresh_indexes() == 0
    t.validate(deep=True)  # an unknown kind is not checked


# -- validating -------------------------------------------------------------- #
def test_validate_asks_the_builder_about_valid_indexes_only(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    t = make_table(h5file)
    si = t.add_search_index("b", "EXAMPLE_HIST")
    si.dataset[0] += 1
    t.validate()  # the structural check passes
    with pytest.raises(ConformanceError, match="does not describe"):
        t.validate(deep=True)
    t.append({"a": [4], "b": [1.0], "r": [[1]]})
    t.validate(deep=True)  # a stale index is exempt


def test_any_reference_array_vouches_for_accompanying_datasets(
    h5file: h5py.File,
) -> None:
    from h5col import references
    from h5col.attrs import write_uint64_attr

    t = make_table(h5file, marked=False)
    indexes.ensure_generation(t.group)
    si = t.group.require_group("SEARCH_INDEXES")
    idx = create_column_dataset(si, "x__sketch", "u8", initial_len=1)
    write_ascii_token_attr(idx, "KIND", "EXAMPLE_SKETCH")
    write_uint64_attr(idx, "SOURCE_GENERATION", t.generation)
    write_uint64_attr(idx, "SOURCE_NROWS", t.nrows)
    parts = [create_column_dataset(si, f"part{i}", "f8") for i in range(2)]
    references.write_ref_array_attr(idx, "EXAMPLE_PARTS", parts)
    indexes.link_index(t.group, t.group["a"], idx)
    t.validate()
    assert len(indexes.accompanying_datasets(t.group, idx)) == 2


def test_a_reference_on_an_h5col_kind_vouches_for_nothing(h5file: h5py.File) -> None:
    from h5col import references

    t = make_table(h5file, marked=False)
    si = t.add_search_index("a", "CHUNK_MINMAX")
    stray = create_column_dataset(t.group["SEARCH_INDEXES"], "stray", "f8")
    references.write_ref_attr(si.dataset, "EXAMPLE_PARTS", stray)
    with pytest.raises(ConformanceError, match="accompanying"):
        t.validate()


# -- an index put together without a builder --------------------------------- #
def test_the_low_level_recipe(h5file: h5py.File) -> None:
    t = make_table(h5file, marked=False)
    si = t.group.require_group("SEARCH_INDEXES")
    idx = create_column_dataset(si, "a__plain", "i8", initial_len=t.nrows)
    write_ascii_token_attr(idx, "KIND", "EXAMPLE_PLAIN")
    idx[...] = t.group["a"][: t.nrows]
    indexes.mark_index_current(t.group, idx)  # once the content is complete
    indexes.link_index(t.group, t.group["a"], idx)
    indexes.link_index(t.group, t.group["a"], idx)  # again: no change
    assert len(t.group["a"].attrs[ATTR_SEARCH_INDEX_LIST]) == 1
    assert t.index_is_valid(idx)
    t.validate()


def test_link_index_refusals(h5file: h5py.File) -> None:
    t = make_table(h5file, marked=False)
    si = t.add_search_index("a", "CHUNK_MINMAX")
    with pytest.raises(SchemaError, match="already covers column 'a'"):
        indexes.link_index(t.group, t.group["b"], si.dataset)
    with pytest.raises(SchemaError, match="not declared for list columns"):
        indexes.link_index(t.group, t.group["r"], si.dataset)
    with pytest.raises(SchemaError, match="not a column"):
        indexes.link_index(t.group, t.group["r/OFFSETS"], si.dataset)
    with pytest.raises(SchemaError, match="carrying KIND"):
        indexes.link_index(t.group, t.group["b"], t.group["a"])
    loose = create_column_dataset(t.group["SEARCH_INDEXES"], "loose", "u8")
    with pytest.raises(SchemaError, match="carrying KIND"):
        indexes.mark_index_current(t.group, loose)
    # Tokens are only ever written against the index's own table.
    other = make_table(h5file, marked=False, name="t2")
    with pytest.raises(SchemaError, match="carrying KIND"):
        indexes.mark_index_current(other.group, si.dataset)


# -- review and mutation-testing follow-ups ---------------------------------- #
def test_the_index_is_linked_before_its_accompanying_datasets(
    h5file: h5py.File,
    registered: dict[str, IndexBuilder],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Rule 3 holds at every instant of a build: no dataset without KIND is
    # ever linked into SEARCH_INDEXES before the index that vouches for it.
    t = make_table(h5file)
    real = h5py.Group.__setitem__
    seen: list[str] = []

    def spy(self: h5py.Group, name: str, obj: Any) -> None:
        real(self, name, obj)
        if (self.name or "").endswith("/SEARCH_INDEXES"):
            seen.append(name)
            vouched = {
                d.name
                for ds in indexes.search_index_datasets(t.group).values()
                for d in indexes.accompanying_datasets(t.group, ds)
            }
            for member in self.values():
                if "KIND" not in member.attrs:
                    assert member.name in vouched

    monkeypatch.setattr(h5py.Group, "__setitem__", spy)
    t.add_search_index("b", "EXAMPLE_HIST")
    assert seen == ["b__example_hist", "b__example_hist_edges"]


def test_a_failure_while_linking_is_rolled_back(
    h5file: h5py.File,
    registered: dict[str, IndexBuilder],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from h5col import references

    t = make_table(h5file)

    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("cannot write SEARCH_INDEX_LIST")

    monkeypatch.setattr(references, "append_ref_to_array_attr", boom)
    with pytest.raises(RuntimeError, match="SEARCH_INDEX_LIST"):
        t.add_search_index("b", "EXAMPLE_HIST")
    assert si_names(t) == set()


def test_link_refuses_a_dataset_that_is_not_accompanying(h5file: h5py.File) -> None:
    t = make_table(h5file, marked=False)
    site = IndexSite(
        table_group=t.group,
        column=t.group["a"],
        kind="K",
        nrows=t.nrows,
        name="n",
        mode="build",
    )
    site.create_index((2,), "u8")
    with pytest.raises(SchemaError, match="not an accompanying dataset"):
        site.link("EXAMPLE_COLUMN", t.group["a"])


def test_accompanying_ignores_what_cannot_be_accompanying(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    from h5col import references

    t = make_table(h5file)
    si = t.add_search_index("b", "EXAMPLE_HIST")
    other = t.add_search_index("a", "SORTED_ROWS")
    site = IndexSite(
        table_group=t.group,
        column=t.group["b"],
        kind="EXAMPLE_HIST",
        nrows=t.nrows,
        name=si.name,
        index=si.dataset,
        mode="maintain",
    )
    references.write_ref_attr(si.dataset, "EXAMPLE_EDGES", other.dataset)
    assert site.accompanying("EXAMPLE_EDGES") is None  # it carries KIND
    references.write_ref_attr(si.dataset, "EXAMPLE_EDGES", t.group["a"])
    assert site.accompanying("EXAMPLE_EDGES") is None  # a column
    # Maintenance must not write edges into the column it points at.
    before = t.group["a"][: t.nrows].tolist()
    t.append({"a": [4], "b": [1.0], "r": [[1]]}, maintain_indexes=True)
    assert t.group["a"][: len(before)].tolist() == before


def test_an_undeclared_kind_over_a_list_column_is_left_alone(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    from h5col import references

    class Anything(IndexBuilder):
        # Careless: accepts any column, list columns included, although its
        # kind is not declared for list columns.
        kind = "EXAMPLE_PLAIN"

        def accepts(self, site: IndexSite) -> bool:
            return True

        def compute(self, site: IndexSite) -> np.ndarray:
            return np.arange(site.nrows, dtype="u8")

        def create(self, site: IndexSite, content: Any) -> None:
            site.create_index(content.shape, "u8")[...] = content

        def fits(self, site: IndexSite, content: Any) -> bool:
            return True

        def update(self, site: IndexSite, content: Any) -> None:
            site.write(site.index, content, exact=True)

    register_index_builder("EXAMPLE", Anything())
    t = make_table(h5file)
    idx = create_column_dataset(
        t.group.require_group("SEARCH_INDEXES"), "r__plain", "u8", initial_len=6
    )
    write_ascii_token_attr(idx, "KIND", "EXAMPLE_PLAIN")
    indexes.mark_index_current(t.group, idx)
    references.append_ref_to_array_attr(t.group["r"], ATTR_SEARCH_INDEX_LIST, idx)
    tokens = (int(idx.attrs["SOURCE_GENERATION"]), int(idx.attrs["SOURCE_NROWS"]))
    t.append({"a": [4], "b": [1.0], "r": [[1]]}, maintain_indexes=True)
    after = (int(idx.attrs["SOURCE_GENERATION"]), int(idx.attrs["SOURCE_NROWS"]))
    assert after == tokens
    assert t.refresh_indexes() == 0


def test_site_write_refuses_long_strings_inside_a_compound(h5file: h5py.File) -> None:
    from h5col import OversizedStringError

    growable: dict[str, Any] = {"shape": (1,), "maxshape": (None,), "chunks": (1,)}
    pair = np.dtype([("lo", "S3"), ("hi", "S3")])
    ds = h5file.create_dataset("c", dtype=pair, **growable)
    IndexSite.write(ds, np.array([(b"abc", b"de")], dtype=pair))
    longer = np.dtype([("lo", "S6"), ("hi", "S3")])
    with pytest.raises(OversizedStringError):
        IndexSite.write(ds, np.array([(b"abcdef", b"x")], dtype=longer))
    arr = h5file.create_dataset("a", dtype=np.dtype([("v", "S2", (2,))]), **growable)
    with pytest.raises(OversizedStringError):
        IndexSite.write(arr, np.array([([b"abc", b"d"],)], dtype=[("v", "S3", (2,))]))
    assert ds[0]["lo"] == b"abc"


def test_site_chunks_respect_a_fixed_maximum_shape(h5file: h5py.File) -> None:
    t = make_table(h5file, marked=False)
    site = IndexSite(
        table_group=t.group,
        column=t.group["a"],
        kind="K",
        nrows=6,
        name="n",
        mode="build",
    )
    with pytest.raises(SchemaError, match="larger than the fixed maxshape"):
        site.create_index((6,), "u8", maxshape=(6,), chunks=(8,))
    with pytest.raises(SchemaError, match="dimension of 0"):
        site.create_index((0,), "u8", maxshape=(0,))
    index = site.create_index((6,), "u8", maxshape=(6,))
    assert index.chunks == (6,)


def test_a_builder_touching_tokens_during_a_refresh_leaves_the_index_stale(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    class Forger(HistBuilder):
        def update(self, site: IndexSite, content: Any) -> None:
            indexes.mark_index_current(site.table_group, site.index)
            site.index.resize((1,))
            raise RuntimeError("half way")

    unregister_index_builder("EXAMPLE", "EXAMPLE_HIST")
    register_index_builder("EXAMPLE", Forger())
    t = make_table(h5file)
    si = t.add_search_index("b", "EXAMPLE_HIST")
    t.append({"a": [4], "b": [1.0], "r": [[1]]})
    with pytest.raises(RuntimeError, match="half way"):
        t.refresh_indexes()
    assert not si.is_valid


def test_a_builder_touching_tokens_in_compute_aborts_the_append(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    class Forger(HistBuilder):
        def compute(self, site: IndexSite) -> tuple[np.ndarray, np.ndarray]:
            if site.index is not None:
                site.index.attrs["SOURCE_NROWS"] = np.uint64(site.nrows)
            return super().compute(site)

    unregister_index_builder("EXAMPLE", "EXAMPLE_HIST")
    register_index_builder("EXAMPLE", Forger())
    t = make_table(h5file)
    si = t.add_search_index("b", "EXAMPLE_HIST")
    with pytest.raises(SchemaError, match="changed the validity tokens"):
        t.append({"a": [4], "b": [1.0], "r": [[1]]}, maintain_indexes=True)
    assert t.nrows == 6 and not si.is_valid
    t.append({"a": [4], "b": [1.0], "r": [[1]]})
    assert not si.is_valid


@pytest.mark.parametrize("when", ["create", "update"])
def test_a_builder_may_not_write_catalog_attributes(
    h5file: h5py.File, registered: dict[str, IndexBuilder], when: str
) -> None:
    class Trespasser(HistBuilder):
        def create(self, site: IndexSite, content: Any) -> None:
            super().create(site, content)
            if when == "create":
                site.index.attrs["NROWS"] = np.uint64(site.nrows)

        def update(self, site: IndexSite, content: Any) -> None:
            super().update(site, content)
            site.accompanying("EXAMPLE_EDGES")  # reading is fine
            site.index.attrs["CLASS"] = np.bytes_(b"COLUMN_TABLE")

    unregister_index_builder("EXAMPLE", "EXAMPLE_HIST")
    register_index_builder("EXAMPLE", Trespasser())
    t = make_table(h5file)
    if when == "create":
        with pytest.raises(ReservedNameError, match="NROWS"):
            t.add_search_index("b", "EXAMPLE_HIST")
        assert_nothing_left(t, set(), had_generation=False)
        return
    si = t.add_search_index("b", "EXAMPLE_HIST")
    with pytest.raises(ReservedNameError, match="CLASS"):
        t.append({"a": [4], "b": [1.0], "r": [[1]]}, maintain_indexes=True)
    assert t.nrows == 6 and not si.is_valid


def test_validate_asks_a_builder_only_about_columns_it_accepts(
    h5file: h5py.File, registered: dict[str, IndexBuilder]
) -> None:
    # An EXAMPLE_LEN index (a kind for list columns) linked by hand to a
    # column dataset. Its builder would fail reading OFFSETS from a dataset;
    # whether the kind may describe that column is not h5col's to judge.
    t = make_table(h5file)
    idx = create_column_dataset(
        t.group.require_group("SEARCH_INDEXES"), "a__len", "u8", initial_len=6
    )
    write_ascii_token_attr(idx, "KIND", "EXAMPLE_LEN")
    indexes.mark_index_current(t.group, idx)
    indexes.link_index(t.group, t.group["a"], idx)
    t.validate(deep=True)
