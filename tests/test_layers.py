"""Tests for layered specifications and their marker attributes (h5col.layers)."""

from __future__ import annotations

from collections.abc import Iterator

import h5py
import numpy as np
import pytest

from h5col import ColumnSpec, LayeredHEP, Table, register_hep
from h5col.exceptions import ReservedNameError, SchemaError
from h5col.layers import (
    active_heps,
    marker_attributes,
    registered_heps,
    unregister_hep,
)

# A specification that does not exist, standing in for any that might. Nothing
# in h5col knows or implements a particular one.
EXAMPLE = LayeredHEP(
    prefix="EXAMPLE",
    attribute_names={"EXAMPLE_SCALE", "example_detail"},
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
    assert EXAMPLE.names == {"EXAMPLE_SCALE", "example_detail", "EXAMPLE_SIDECAR"}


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


@pytest.mark.parametrize("kind", ["CHUNK_MINMAX", "SORTED_ROWS", "BITMAP"])
def test_a_h5col_kind_cannot_be_redefined(kind: str) -> None:
    with pytest.raises(ReservedNameError, match="already a H5Col search-index"):
        LayeredHEP(prefix="EXAMPLE", kinds={kind})


def test_names_may_be_any_iterable() -> None:
    hep = LayeredHEP(prefix="EXAMPLE", kinds=["EXAMPLE_A", "EXAMPLE_A"])
    assert hep.kinds == frozenset({"EXAMPLE_A"})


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
