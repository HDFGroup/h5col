"""Tests for layered specifications and their marker attributes (h5col.layers)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import h5py
import numpy as np
import pytest

from h5col import (
    ColumnSpec,
    ConformanceError,
    LayeredHEP,
    LeafValuesSpec,
    ListColumn,
    ListColumnSpec,
    SchemaError,
    Table,
    references,
    register_hep,
)
from h5col.exceptions import ReservedNameError
from h5col.layers import (
    active_heps,
    list_column_kinds,
    marker_attributes,
    registered_heps,
    reserved_column_names,
    reserved_names,
    unregister_hep,
    unregistered_markers,
)
from h5col.lists import create_list_column, validate_list_column_spec
from h5col.reserved import ATTR_SEARCH_INDEX_LIST

# A specification that does not exist, standing in for any that might. Nothing
# in h5col knows or implements a particular one.
EXAMPLE = LayeredHEP(
    prefix="EXAMPLE",
    attribute_names={"EXAMPLE_SCALE", "example_detail"},
    column_names={"EXAMPLE_WEIGHTS"},
    group_names={"EXAMPLE_SIDECAR"},
    kinds={"EXAMPLE_SKETCH", "EXAMPLE_SUMMARY"},
    list_column_kinds={"EXAMPLE_SKETCH"},
)


@pytest.fixture
def registered() -> Iterator[LayeredHEP]:
    """EXAMPLE registered for one test, and forgotten afterwards."""
    register_hep(EXAMPLE)
    try:
        yield EXAMPLE
    finally:
        unregister_hep(EXAMPLE.prefix)


def marked_table(h5file: h5py.File, name: str = "t", **markers: str) -> Table:
    t = Table.create(h5file.create_group(name), [ColumnSpec(name="x", dtype="i4")])
    for prefix, revision in markers.items():
        t.group.attrs[f"{prefix}_VERSION"] = np.bytes_(revision.encode())
    return t


# -- describing one ---------------------------------------------------------- #
def test_marker_attribute_is_the_prefix_plus_version() -> None:
    assert EXAMPLE.marker_attribute == "EXAMPLE_VERSION"


def test_names_gathers_every_sort_of_name() -> None:
    assert EXAMPLE.names == {
        "EXAMPLE_SCALE",
        "example_detail",
        "EXAMPLE_WEIGHTS",
        "EXAMPLE_SIDECAR",
    }


@pytest.mark.parametrize(
    "prefix", ["example", "Example", "EX AMPLE", "EX-AMPLE", "_EXAMPLE", "EXAMPLE_", ""]
)
def test_prefix_must_be_written_the_way_the_convention_says(prefix: str) -> None:
    with pytest.raises(SchemaError, match="prefix"):
        LayeredHEP(prefix=prefix)


@pytest.mark.parametrize("name", ["Mixed_Case", "has-hyphen", "_leading", "двойка"])
def test_a_layered_name_follows_the_naming_rules(name: str) -> None:
    # Uppercase or lowercase snake_case; the spellings H5Col borrows from other
    # ecosystems are its own and are not available here.
    with pytest.raises(SchemaError):
        LayeredHEP(prefix="EXAMPLE", attribute_names={name})


@pytest.mark.parametrize("name", ["Mixed_Case", "has-hyphen", "_leading", "a/b"])
def test_a_column_name_follows_the_same_rules(name: str) -> None:
    with pytest.raises(SchemaError, match="column name"):
        LayeredHEP(prefix="EXAMPLE", column_names={name})


def test_both_cases_the_convention_allows_are_accepted() -> None:
    hep = LayeredHEP(prefix="EXAMPLE", attribute_names={"UPPER_NAME", "lower_name"})
    assert hep.attribute_names == {"UPPER_NAME", "lower_name"}


def test_a_kind_must_be_uppercase() -> None:
    with pytest.raises(SchemaError, match="KIND"):
        LayeredHEP(prefix="EXAMPLE", kinds={"lower_kind"})


def test_list_column_kinds_must_be_kinds() -> None:
    with pytest.raises(SchemaError, match="not listed"):
        LayeredHEP(
            prefix="EXAMPLE", kinds={"EXAMPLE_A"}, list_column_kinds={"EXAMPLE_B"}
        )


@pytest.mark.parametrize("name", ["CLASS", "NROWS", "SEARCH_INDEXES", "OFFSETS"])
def test_a_h5col_name_cannot_be_taken_over(name: str) -> None:
    # Those names keep their H5Col meaning in every table group.
    with pytest.raises(ReservedNameError, match="already named"):
        LayeredHEP(prefix="EXAMPLE", attribute_names={name}, group_names={name})


@pytest.mark.parametrize(
    "category", ["attribute_names", "column_names", "group_names", "member_names"]
)
@pytest.mark.parametrize("name", ["CLASS", "SEARCH_INDEXES", "OFFSETS"])
def test_no_category_can_take_over_a_h5col_name(category: str, name: str) -> None:
    with pytest.raises(ReservedNameError, match="already named"):
        LayeredHEP(prefix="EXAMPLE", **{category: {name}})


@pytest.mark.parametrize("kind", ["CHUNK_MINMAX", "SORTED_ROWS", "BITMAP"])
def test_a_h5col_kind_cannot_be_redefined(kind: str) -> None:
    with pytest.raises(ReservedNameError, match="already a H5Col search-index"):
        LayeredHEP(prefix="EXAMPLE", kinds={kind})


@pytest.mark.parametrize(
    "name", ["units", "units_vocabulary", "description", "ordered"]
)
def test_an_attribute_h5col_writes_itself_cannot_be_taken_over(name: str) -> None:
    # Not in the catalog, but H5Col has given them a meaning, and attributes=
    # refuses them: accepting them here would promise what h5col cannot keep.
    with pytest.raises(ReservedNameError, match="already named"):
        LayeredHEP(prefix="EXAMPLE", attribute_names={name})


def test_a_column_may_be_called_like_an_attribute_h5col_writes() -> None:
    # A column called description is ordinary in H5Col, and so it is here.
    hep = LayeredHEP(prefix="EXAMPLE", column_names={"description"})
    assert hep.column_names == {"description"}


def test_one_name_cannot_be_both_a_column_and_a_group() -> None:
    with pytest.raises(SchemaError, match="both a column and a group"):
        LayeredHEP(prefix="EXAMPLE", column_names={"EX_X"}, group_names={"EX_X"})


def test_a_column_and_a_member_may_share_a_name() -> None:
    # A member lives inside a list column group, not beside the columns.
    hep = LayeredHEP(prefix="EXAMPLE", column_names={"EX_X"}, member_names={"EX_X"})
    assert hep.names == {"EX_X"}


@pytest.mark.parametrize(
    "category",
    [
        "attribute_names",
        "column_names",
        "group_names",
        "member_names",
        "kinds",
        "list_column_kinds",
    ],
)
@pytest.mark.parametrize("value", ["EXAMPLE_WEIGHTS", b"EXAMPLE_WEIGHTS"])
def test_a_single_string_is_not_a_collection_of_names(
    category: str, value: object
) -> None:
    # It used to become a set of its letters, each a valid uppercase name.
    with pytest.raises(SchemaError, match="collection of names"):
        LayeredHEP(prefix="EXAMPLE", **{category: value})


@pytest.mark.parametrize("category", ["column_names", "kinds"])
def test_a_name_that_is_not_a_string_is_refused_plainly(category: str) -> None:
    with pytest.raises(SchemaError):
        LayeredHEP(prefix="EXAMPLE", **{category: ["EX_A", b"EX_B"]})


def test_names_may_be_any_iterable() -> None:
    hep = LayeredHEP(
        prefix="EXAMPLE",
        kinds=["EXAMPLE_A", "EXAMPLE_A"],
        column_names=["EXAMPLE_C"],
    )
    assert hep.kinds == frozenset({"EXAMPLE_A"})
    assert hep.column_names == frozenset({"EXAMPLE_C"})


# -- the registry ------------------------------------------------------------ #
def test_registering_is_idempotent(registered: LayeredHEP) -> None:
    register_hep(registered)  # a module imported twice must not fail
    assert registered_heps()["EXAMPLE"] == registered


def test_a_prefix_belongs_to_one_specification(registered: LayeredHEP) -> None:
    with pytest.raises(ReservedNameError, match="belongs to one"):
        register_hep(LayeredHEP(prefix="EXAMPLE", kinds={"EXAMPLE_OTHER"}))


def test_unregistering_answers_what_was_there() -> None:
    register_hep(EXAMPLE)
    assert unregister_hep("EXAMPLE") == EXAMPLE
    assert unregister_hep("EXAMPLE") is None
    assert "EXAMPLE" not in registered_heps()


def test_registered_heps_is_a_copy(registered: LayeredHEP) -> None:
    registered_heps().clear()
    assert "EXAMPLE" in registered_heps()


# -- reading markers off a table --------------------------------------------- #
def test_a_table_lists_what_it_says_it_follows(h5file: h5py.File) -> None:
    t = marked_table(h5file, EXAMPLE="1.0", OTHER="2.3")
    assert t.layered_heps == {"EXAMPLE": "1.0", "OTHER": "2.3"}


def test_an_unmarked_table_follows_nothing(h5file: h5py.File) -> None:
    assert marked_table(h5file).layered_heps == {}


def test_h5cols_own_version_is_not_a_marker(h5file: h5py.File) -> None:
    t = marked_table(h5file)
    assert t.version == "1.0"
    assert t.layered_heps == {}


@pytest.mark.parametrize("name", ["_VERSION", "lower_VERSION", "VERSION_EXTRA"])
def test_an_attribute_that_is_not_a_marker_is_left_out(
    h5file: h5py.File, name: str
) -> None:
    t = marked_table(h5file)
    t.group.attrs[name] = np.bytes_(b"1.0")
    assert t.layered_heps == {}


def test_a_marker_with_no_string_value_is_left_out(h5file: h5py.File) -> None:
    t = marked_table(h5file)
    t.group.attrs["EXAMPLE_VERSION"] = np.int32(7)
    assert t.layered_heps == {}


def test_markers_are_reported_even_for_unknown_specifications(
    h5file: h5py.File,
) -> None:
    # Listing what a table follows must not depend on knowing any of them.
    t = marked_table(h5file, NOBODYKNOWS="4.2")
    assert marker_attributes(t.group) == {"NOBODYKNOWS": "4.2"}
    assert active_heps(t.group) == ()


# -- which specifications are in force --------------------------------------- #
def test_a_registered_marked_specification_is_active(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    assert active_heps(t.group) == (registered,)


def test_registration_alone_does_not_make_one_active(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    # Without the marker the specification says nothing about this table.
    assert active_heps(marked_table(h5file).group) == ()


def test_a_marker_alone_does_not_make_one_active(h5file: h5py.File) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    assert active_heps(t.group) == ()


# -- what a marker reserves -------------------------------------------------- #
def test_an_unmarked_table_reserves_nothing_extra(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file)
    assert reserved_names(t.group) == {}
    assert reserved_column_names(t.group) == {}


def test_a_marked_table_reserves_the_specifications_names(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    assert reserved_names(t.group) == {
        "EXAMPLE_SCALE": "EXAMPLE",
        "example_detail": "EXAMPLE",
        "EXAMPLE_WEIGHTS": "EXAMPLE",
        "EXAMPLE_SIDECAR": "EXAMPLE",
    }


def test_a_column_may_take_only_the_specifications_column_names(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    # A column is the use the specification gives EXAMPLE_WEIGHTS, so a column
    # is the one thing that name is free for.
    t = marked_table(h5file, EXAMPLE="1.0")
    assert reserved_column_names(t.group) == {
        "EXAMPLE_SCALE": "EXAMPLE",
        "example_detail": "EXAMPLE",
        "EXAMPLE_SIDECAR": "EXAMPLE",
    }


def test_a_marker_h5col_does_not_know_reserves_nothing(h5file: h5py.File) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    assert reserved_names(t.group) == {}
    assert reserved_column_names(t.group) == {}


def test_registering_without_the_marker_reserves_nothing(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file, OTHER="1.0")
    assert reserved_names(t.group) == {}


def test_one_name_two_specifications_names_the_first_prefix(
    h5file: h5py.File,
) -> None:
    first = LayeredHEP(prefix="AAA", attribute_names={"SHARED_NAME"})
    second = LayeredHEP(prefix="ZZZ", attribute_names={"SHARED_NAME"})
    register_hep(first)
    register_hep(second)
    try:
        t = marked_table(h5file, AAA="1", ZZZ="1")
        assert reserved_names(t.group) == {"SHARED_NAME": "AAA"}
    finally:
        unregister_hep("AAA")
        unregister_hep("ZZZ")


# -- column names ------------------------------------------------------------ #
def test_a_layered_name_cannot_be_a_column_in_a_marked_table(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    with pytest.raises(ReservedNameError, match="EXAMPLE"):
        t.add_column(ColumnSpec(name="EXAMPLE_SIDECAR", dtype="i4"))


def test_the_same_name_is_an_ordinary_column_without_the_marker(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file)
    t.add_column(ColumnSpec(name="EXAMPLE_SIDECAR", dtype="i4"))
    assert "EXAMPLE_SIDECAR" in t.column_names


def test_the_same_name_is_an_ordinary_column_when_nothing_is_registered(
    h5file: h5py.File,
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    t.add_column(ColumnSpec(name="EXAMPLE_SIDECAR", dtype="i4"))
    assert "EXAMPLE_SIDECAR" in t.column_names


def test_create_reads_a_marker_the_group_already_carries(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    g = h5file.create_group("t")
    g.attrs["EXAMPLE_VERSION"] = np.bytes_(b"1.0")
    with pytest.raises(ReservedNameError, match="EXAMPLE"):
        Table.create(g, [ColumnSpec(name="EXAMPLE_SCALE", dtype="i4")])
    # Refused before anything was written, so no half-built table is left.
    assert not Table.is_table_group(g)


def test_the_pre_flight_reads_the_group_for_a_plain_column(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    # Creation checks the name again, which would hide a pre-flight that did
    # not; the pre-flight is what refuses before anything is written.
    t = marked_table(h5file, EXAMPLE="1.0")
    with pytest.raises(ReservedNameError, match="EXAMPLE"):
        Table._validate_column_spec(
            ColumnSpec(name="EXAMPLE_SCALE", dtype="i4"), t.group
        )
    Table._validate_column_spec(ColumnSpec(name="EXAMPLE_WEIGHTS", dtype="i4"), t.group)


def test_a_layered_name_cannot_be_a_list_column(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    with pytest.raises(ReservedNameError, match="EXAMPLE"):
        t.add_column(
            ListColumnSpec(name="EXAMPLE_SIDECAR", values=LeafValuesSpec(dtype="i4"))
        )


def test_h5col_own_names_stay_reserved_in_a_marked_table(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    with pytest.raises(ReservedNameError, match="H5Col reserved"):
        t.add_column(ColumnSpec(name="CATEGORIES", dtype="i4"))


# -- a column the specification defines ------------------------------------- #
def test_a_specifications_column_name_is_accepted_as_a_column(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    t.add_column(ColumnSpec(name="EXAMPLE_WEIGHTS", dtype="f4", fill_value=0.0))
    assert t.column_names == ["x", "EXAMPLE_WEIGHTS"]
    t.validate()


@pytest.mark.parametrize(
    "spec",
    [
        ColumnSpec(name="EXAMPLE_WEIGHTS", dtype="f8", fill_value=-1.0),
        ColumnSpec(name="EXAMPLE_WEIGHTS", dtype="bool"),
        ColumnSpec(name="EXAMPLE_WEIGHTS", dtype="u1", categories=["lo", "hi"]),
        ListColumnSpec(name="EXAMPLE_WEIGHTS", values=LeafValuesSpec(dtype="f4")),
    ],
    ids=["plain", "boolean", "categorical", "list"],
)
def test_the_column_may_be_of_any_type(
    h5file: h5py.File, registered: LayeredHEP, spec: Any
) -> None:
    g = h5file.create_group("t")
    g.attrs["EXAMPLE_VERSION"] = np.bytes_(b"1.0")
    t = Table.create(g, [ColumnSpec(name="x", dtype="i4"), spec])
    assert t.column_names == ["x", "EXAMPLE_WEIGHTS"]
    t.validate()


def test_a_specifications_column_name_cannot_name_a_search_index(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    # A column is the use the specification gives the name; an index is not.
    t = marked_table(h5file, EXAMPLE="1.0")
    t.append({"x": [3, 1, 2]})
    with pytest.raises(ReservedNameError, match="EXAMPLE"):
        t["x"].add_search_index(name="EXAMPLE_WEIGHTS")


def test_one_specification_may_define_a_name_as_column_and_attribute(
    h5file: h5py.File,
) -> None:
    # Both uses are ones it assigns, so the name is free for each of them.
    hep = LayeredHEP(
        prefix="BOTH", attribute_names={"BOTH_NAME"}, column_names={"BOTH_NAME"}
    )
    register_hep(hep)
    try:
        t = marked_table(h5file, BOTH="1.0")
        col = t.add_column(
            ColumnSpec(name="BOTH_NAME", dtype="i4", attributes={"BOTH_NAME": 1})
        )
        assert col.dataset.attrs["BOTH_NAME"] == 1
        assert reserved_column_names(t.group) == {}
    finally:
        unregister_hep("BOTH")


def test_a_column_name_another_active_specification_defines_otherwise(
    h5file: h5py.File,
) -> None:
    # The convention rules out such a pair of markers. Should a table carry it
    # anyway, the specification defining the name for something else is not
    # overruled by the one defining it as a column.
    as_column = LayeredHEP(prefix="AAA", column_names={"SHARED_NAME"})
    as_group = LayeredHEP(prefix="ZZZ", group_names={"SHARED_NAME"})
    register_hep(as_column)
    register_hep(as_group)
    try:
        t = marked_table(h5file, AAA="1", ZZZ="1")
        with pytest.raises(ReservedNameError, match="ZZZ"):
            t.add_column(ColumnSpec(name="SHARED_NAME", dtype="i4"))
    finally:
        unregister_hep("AAA")
        unregister_hep("ZZZ")


# -- search-index dataset names ---------------------------------------------- #
def test_a_layered_name_cannot_name_a_search_index(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    t.append({"x": [3, 1, 2]})
    with pytest.raises(ReservedNameError, match="EXAMPLE"):
        t["x"].add_search_index(name="EXAMPLE_SIDECAR")


def test_the_same_index_name_is_free_without_the_marker(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file)
    t.append({"x": [3, 1, 2]})
    index = t["x"].add_search_index(name="EXAMPLE_SIDECAR")
    assert index.name == "EXAMPLE_SIDECAR"


def test_a_bitmap_values_dataset_name_is_checked_too(
    h5file: h5py.File,
) -> None:
    hep = LayeredHEP(prefix="EDGE", group_names={"pick_values"})
    register_hep(hep)
    try:
        t = marked_table(h5file, EDGE="1.0")
        t.append({"x": [3, 1, 2]})
        with pytest.raises(ReservedNameError, match="EDGE"):
            t["x"].add_search_index("BITMAP", name="pick")
    finally:
        unregister_hep("EDGE")


# -- producer attribute names ------------------------------------------------ #
def test_a_layered_attribute_name_is_accepted_as_an_attribute(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    # Writing it is what the specification defines the name for, and in a
    # table carrying the marker that is the use it is put to.
    t = marked_table(h5file, EXAMPLE="1.0")
    col = t.add_column(
        ColumnSpec(
            name="y",
            dtype="i4",
            attributes={"example_detail": "housing B", "EXAMPLE_SCALE": 0.1},
        )
    )
    assert col.dataset.attrs["EXAMPLE_SCALE"] == 0.1
    assert "example_detail" in col.dataset.attrs
    t.validate()


def test_a_layered_attribute_name_is_accepted_on_every_kind_of_column(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    g = h5file.create_group("t")
    g.attrs["EXAMPLE_VERSION"] = np.bytes_(b"1.0")
    t = Table.create(
        g,
        [
            ColumnSpec(
                name="c",
                dtype="u1",
                categories=["a", "b"],
                attributes={"EXAMPLE_SCALE": 2},
            ),
            ListColumnSpec(
                name="r",
                values=LeafValuesSpec(dtype="i4"),
                attributes={"EXAMPLE_SCALE": 3},
            ),
        ],
    )
    assert t["c"].dataset.attrs["EXAMPLE_SCALE"] == 2
    assert t.group["r"].attrs["EXAMPLE_SCALE"] == 3
    t.validate()


@pytest.mark.parametrize("name", ["EXAMPLE_SIDECAR", "EXAMPLE_WEIGHTS"])
def test_a_layered_link_name_is_fine_as_producer_metadata(
    h5file: h5py.File, registered: LayeredHEP, name: str
) -> None:
    # Group and column names live in the link namespace, apart from attributes.
    t = marked_table(h5file, EXAMPLE="1.0")
    col = t.add_column(ColumnSpec(name="y", dtype="i4", attributes={name: 1}))
    assert col.dataset.attrs[name] == 1


def test_the_same_attribute_name_is_free_without_the_marker(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file)
    col = t.add_column(
        ColumnSpec(name="y", dtype="i4", attributes={"example_detail": 1})
    )
    assert col.dataset.attrs["example_detail"] == 1


def test_from_arrow_carries_a_layered_attribute_name_across(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    pa = pytest.importorskip("pyarrow")
    g = h5file.create_group("t")
    g.attrs["EXAMPLE_VERSION"] = np.bytes_(b"1.0")
    field = pa.field("y", pa.int32(), metadata={"EXAMPLE_SCALE": "0.5"})
    arrow = pa.table([pa.array([1, 2], pa.int32())], schema=pa.schema([field]))
    t = Table.from_arrow(g, arrow)
    assert "EXAMPLE_SCALE" in t["y"].dataset.attrs


@pytest.mark.parametrize("name", ["NROWS", "description"])
def test_h5col_own_attribute_names_stay_reserved_in_a_marked_table(
    h5file: h5py.File, registered: LayeredHEP, name: str
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    with pytest.raises(ReservedNameError, match="H5Col writes itself"):
        t.add_column(ColumnSpec(name="y", dtype="i4", attributes={name: 1}))


# The list column name is checked twice: once in the pre-flight that runs
# before anything is written, and again by the creation helper, which is also
# reachable on its own. Either alone would make the table above fail, so each
# is pinned here.
def test_the_list_column_pre_flight_reads_the_group(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    with pytest.raises(ReservedNameError, match="EXAMPLE"):
        validate_list_column_spec(
            ListColumnSpec(name="EXAMPLE_SIDECAR", values=LeafValuesSpec(dtype="i4")),
            t.group,
        )


def test_creating_a_list_column_checks_the_name_itself(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    with pytest.raises(ReservedNameError, match="EXAMPLE"):
        create_list_column(
            t.group,
            ListColumnSpec(name="EXAMPLE_SIDECAR", values=LeafValuesSpec(dtype="i4")),
        )


def test_the_list_column_pre_flight_accepts_a_specifications_column_name(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    validate_list_column_spec(
        ListColumnSpec(name="EXAMPLE_WEIGHTS", values=LeafValuesSpec(dtype="i4")),
        t.group,
    )


def test_creating_a_list_column_accepts_a_specifications_column_name(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = marked_table(h5file, EXAMPLE="1.0")
    g = create_list_column(
        t.group,
        ListColumnSpec(name="EXAMPLE_WEIGHTS", values=LeafValuesSpec(dtype="i4")),
    )
    assert g.name.endswith("/EXAMPLE_WEIGHTS")


# -- search indexes over list columns ---------------------------------------- #
def list_table(h5file: h5py.File, **markers: str) -> Table:
    """A table with one list column holding two rows, plus any markers."""
    t = Table.create(
        h5file.create_group("t"),
        [ListColumnSpec(name="r", values=LeafValuesSpec(dtype="f4"))],
    )
    t.append({"r": [[1.0], [2.0, 3.0]]})
    for prefix, revision in markers.items():
        t.group.attrs[f"{prefix}_VERSION"] = np.bytes_(revision.encode())
    return t


def link(column: Any, index: Any) -> None:
    """Reference *index* from *column*'s SEARCH_INDEX_LIST."""
    references.append_ref_to_array_attr(column, ATTR_SEARCH_INDEX_LIST, index)


def test_a_declared_kind_makes_a_list_column_index_conformant(
    h5file: h5py.File, registered: LayeredHEP, hand_built_index: Any
) -> None:
    t = list_table(h5file, EXAMPLE="1.0")
    link(t["r"].group, hand_built_index(t, "r__sketch", "EXAMPLE_SKETCH"))
    t.validate()


def test_a_kind_the_specification_does_not_declare_for_lists_is_refused(
    h5file: h5py.File, registered: LayeredHEP, hand_built_index: Any
) -> None:
    # EXAMPLE defines EXAMPLE_SUMMARY but declares only EXAMPLE_SKETCH for
    # list columns.
    t = list_table(h5file, EXAMPLE="1.0")
    link(t["r"].group, hand_built_index(t, "r__summary", "EXAMPLE_SUMMARY"))
    with pytest.raises(ConformanceError, match="does not declare it for list"):
        t.validate()


def test_an_unknown_marker_does_not_excuse_a_registered_kind(
    h5file: h5py.File, registered: LayeredHEP, hand_built_index: Any
) -> None:
    # A table may carry several markers only when no kind is defined by more
    # than one of the specifications. EXAMPLE defines EXAMPLE_SUMMARY, so
    # OTHER cannot be the one that declares it for list columns, whatever
    # OTHER turns out to be: EXAMPLE's answer is final and h5col can check it.
    t = list_table(h5file, EXAMPLE="1.0", OTHER="2.0")
    link(t["r"].group, hand_built_index(t, "r__summary", "EXAMPLE_SUMMARY"))
    with pytest.raises(ConformanceError, match="does not declare it for list"):
        t.validate()


def test_an_unknown_marker_still_excuses_a_kind_nobody_registered_defines(
    h5file: h5py.File, registered: LayeredHEP, hand_built_index: Any
) -> None:
    # The other side of the same rule: no registered specification defines
    # OTHER_SKETCH, so OTHER may well be the one that declares it.
    t = list_table(h5file, EXAMPLE="1.0", OTHER="2.0")
    link(t["r"].group, hand_built_index(t, "r__other", "OTHER_SKETCH"))
    t.validate()


def test_the_same_index_is_refused_without_the_marker(
    h5file: h5py.File, registered: LayeredHEP, hand_built_index: Any
) -> None:
    # A kind defined by a layered specification is unknown in a table that
    # does not carry that specification's marker.
    t = list_table(h5file)
    link(t["r"].group, hand_built_index(t, "r__sketch", "EXAMPLE_SKETCH"))
    with pytest.raises(ConformanceError, match="no specification this table"):
        t.validate()


def test_a_marker_h5col_cannot_check_is_given_the_benefit_of_the_doubt(
    h5file: h5py.File, hand_built_index: Any
) -> None:
    # Nothing registered: h5col cannot tell whether OTHER declares this kind
    # for list columns, and must not reject the file on that ignorance.
    t = list_table(h5file, OTHER="1.0")
    link(t["r"].group, hand_built_index(t, "r__sketch", "OTHER_SKETCH"))
    t.validate()


def test_an_unknown_marker_does_not_excuse_a_h5col_kind(
    h5file: h5py.File, hand_built_index: Any
) -> None:
    # No layered specification may redefine a H5Col kind, so an unverifiable
    # marker cannot make one legal over a list column.
    t = list_table(h5file, OTHER="1.0")
    link(t["r"].group, hand_built_index(t, "r__bitmap", "BITMAP"))
    with pytest.raises(ConformanceError, match="none of the kinds H5Col"):
        t.validate()


def test_one_index_claimed_by_a_list_column_and_a_scalar_column(
    h5file: h5py.File, registered: LayeredHEP, hand_built_index: Any
) -> None:
    # Rule 4's "a single search-index dataset MUST NOT cover multiple columns"
    # has to span both column shapes, or the check has a hole.
    t = Table.create(
        h5file.create_group("t"),
        [
            ColumnSpec(name="x", dtype="i4"),
            ListColumnSpec(name="r", values=LeafValuesSpec(dtype="f4")),
        ],
    )
    t.append({"x": [1, 2], "r": [[1.0], [2.0, 3.0]]})
    t.group.attrs["EXAMPLE_VERSION"] = np.bytes_(b"1.0")
    index = hand_built_index(t, "shared__sketch", "EXAMPLE_SKETCH")
    link(t["r"].group, index)
    link(t["x"].dataset, index)
    with pytest.raises(ConformanceError, match="exactly one column"):
        t.validate()


# -- the object API ----------------------------------------------------------- #
def test_a_list_column_reports_its_search_indexes(
    h5file: h5py.File, registered: LayeredHEP, hand_built_index: Any
) -> None:
    t = list_table(h5file, EXAMPLE="1.0")
    link(t["r"].group, hand_built_index(t, "r__sketch", "EXAMPLE_SKETCH"))
    found = t["r"].search_indexes
    assert [si.name for si in found] == ["r__sketch"]
    assert found[0].kind == "EXAMPLE_SKETCH"


def test_a_list_column_without_indexes_reports_none(h5file: h5py.File) -> None:
    assert list_table(h5file)["r"].search_indexes == []


def test_an_index_resolves_back_to_its_list_column(
    h5file: h5py.File, registered: LayeredHEP, hand_built_index: Any
) -> None:
    # Through Table.search_indexes the wrapper is unbound, so this exercises
    # the scan rather than the binding.
    t = list_table(h5file, EXAMPLE="1.0")
    link(t["r"].group, hand_built_index(t, "r__sketch", "EXAMPLE_SKETCH"))
    column = t.search_indexes["r__sketch"].column
    assert isinstance(column, ListColumn)
    assert column.name == "r"


def test_a_list_column_index_has_no_column_dataset_to_read(
    h5file: h5py.File, registered: LayeredHEP, hand_built_index: Any
) -> None:
    # The families h5col implements answer predicates by reading the column's
    # values; a list column holds lists, so there is nothing for them to read.
    t = list_table(h5file, EXAMPLE="1.0")
    link(t["r"].group, hand_built_index(t, "r__sketch", "EXAMPLE_SKETCH"))
    with pytest.raises(SchemaError, match="list column"):
        t["r"].search_indexes[0]._column_dataset()


def test_building_an_index_over_a_list_column_is_still_refused(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    # Every kind h5col builds describes a column dataset, marker or no marker.
    t = list_table(h5file, EXAMPLE="1.0")
    with pytest.raises(SchemaError, match="list column"):
        t.add_search_index("r")


def test_info_reports_a_list_columns_indexes(
    h5file: h5py.File, registered: LayeredHEP, hand_built_index: Any
) -> None:
    t = list_table(h5file, EXAMPLE="1.0")
    link(t["r"].group, hand_built_index(t, "r__sketch", "EXAMPLE_SKETCH"))
    (info_r,) = [c for c in t.info().columns if c.name == "r"]
    reported = info_r.indexes
    assert [i.kind for i in reported] == ["EXAMPLE_SKETCH"]


# -- the per-table kind questions --------------------------------------------- #
def test_no_h5col_kind_describes_a_list_column(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    assert list_column_kinds(list_table(h5file).group) == frozenset()


def test_a_marked_table_offers_the_specifications_list_kinds(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = list_table(h5file, EXAMPLE="1.0")
    assert list_column_kinds(t.group) == {"EXAMPLE_SKETCH"}
    # EXAMPLE_SUMMARY is one of its kinds but not one it declares for lists.
    assert "EXAMPLE_SUMMARY" in EXAMPLE.kinds


def test_unregistered_markers_are_reported_as_such(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    t = list_table(h5file, EXAMPLE="1.0", OTHER="2.0")
    assert unregistered_markers(t.group) == {"OTHER"}
    assert list_column_kinds(t.group) == {"EXAMPLE_SKETCH"}


# -- info() reports what a table follows -------------------------------------- #
def test_info_lists_the_specifications_a_table_follows(h5file: h5py.File) -> None:
    t = marked_table(h5file, EXAMPLE="1.0", OTHER="2.1")
    report = t.info()
    assert report.layered_heps == (("EXAMPLE", "1.0"), ("OTHER", "2.1"))
    assert "also follows: EXAMPLE 1.0, OTHER 2.1" in repr(report)
    assert "also follows: EXAMPLE 1.0, OTHER 2.1" in report._repr_html_()


def test_info_says_nothing_about_layers_when_there_are_none(
    h5file: h5py.File,
) -> None:
    report = marked_table(h5file).info()
    assert report.layered_heps == ()
    assert "also follows" not in repr(report)
    assert "also follows" not in report._repr_html_()


def test_info_reports_a_marker_h5col_knows_nothing_about(h5file: h5py.File) -> None:
    # Listing what a table follows without knowing any of them is the point.
    report = marked_table(h5file, OTHER="2.1").info()
    assert report.layered_heps == (("OTHER", "2.1"),)


def test_list_spec_check_still_takes_the_spec_alone(
    h5file: h5py.File, registered: LayeredHEP
) -> None:
    # Called as in 0.5.0, it checks H5Col's own names only.
    spec = ListColumnSpec(name="EXAMPLE_SIDECAR", values=LeafValuesSpec(dtype="f4"))
    validate_list_column_spec(spec)
    t = marked_table(h5file, EXAMPLE="1.0")
    with pytest.raises(ReservedNameError, match="EXAMPLE"):
        validate_list_column_spec(spec, t.group)
