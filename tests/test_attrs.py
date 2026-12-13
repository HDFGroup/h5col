"""Tests for the public typed-attribute helpers (h5col.attrs).

The functions themselves have been exercised through the rest of the suite
since 0.1.0. What is pinned here is that they are reachable as public API and
that each writes the HDF5 datatype H5Col specifies, which is the reason a
specification layered on H5Col needs them rather than raw h5py.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from h5py import h5t

import h5col
from h5col.attrs import (
    has_attr,
    read_bool_attr,
    read_str_array_attr,
    read_str_attr,
    read_uint64_attr,
    write_ascii_token_attr,
    write_bool_attr,
    write_extra_attributes,
    write_uint64_attr,
    write_utf8_array_attr,
    write_utf8_attr,
)


@pytest.fixture
def obj(h5file: h5py.File) -> h5py.Group:
    return h5file.create_group("g")


def type_of(obj: h5py.Group, name: str) -> h5t.TypeID:
    return obj.attrs.get_id(name).get_type()


def test_the_module_is_public(h5file: h5py.File) -> None:
    assert "attrs" in h5col.__all__
    assert h5col.attrs.read_str_attr is read_str_attr


# -- the datatypes the convention asks for ----------------------------------- #
def test_a_token_is_fixed_ascii_with_room_for_the_terminator(
    obj: h5py.Group,
) -> None:
    write_ascii_token_attr(obj, "CLASS", "COLUMN_TABLE")
    tid = type_of(obj, "CLASS")
    assert tid.get_class() == h5t.STRING
    assert not tid.is_variable_str()
    assert tid.get_cset() == h5t.CSET_ASCII
    assert tid.get_size() == len("COLUMN_TABLE") + 1
    assert read_str_attr(obj, "CLASS") == "COLUMN_TABLE"


def test_a_token_matches_how_h5col_writes_its_own(h5file: h5py.File) -> None:
    # The reason this helper is public: a layered specification's marker has
    # to be spelled the way H5Col spells CLASS and VERSION.
    t = h5col.Table.create(
        h5file.create_group("t"), [h5col.ColumnSpec(name="x", dtype="i4")]
    )
    write_ascii_token_attr(t.group, "EXAMPLE_VERSION", "1.0")
    own = type_of(t.group, "VERSION")
    marker = type_of(t.group, "EXAMPLE_VERSION")
    assert (marker.get_size(), marker.get_cset(), marker.is_variable_str()) == (
        own.get_size(),
        own.get_cset(),
        own.is_variable_str(),
    )
    assert t.layered_heps == {"EXAMPLE": "1.0"}


def test_a_utf8_attribute_round_trips_non_ascii(obj: h5py.Group) -> None:
    write_utf8_attr(obj, "description", "Temperatur (°C)")
    assert type_of(obj, "description").get_cset() == h5t.CSET_UTF8
    assert read_str_attr(obj, "description") == "Temperatur (°C)"


def test_a_uint64_attribute_is_scalar_uint64(obj: h5py.Group) -> None:
    write_uint64_attr(obj, "NROWS", 7)
    stored = np.asarray(obj.attrs["NROWS"])
    assert stored.shape == () and stored.dtype == np.uint64
    assert read_uint64_attr(obj, "NROWS") == 7


def test_a_uint64_attribute_replaces_a_wrongly_typed_one(obj: h5py.Group) -> None:
    # attrs.modify would keep the int32 and the table would fail rule 12.
    obj.attrs.create("NROWS", np.int32(3))
    write_uint64_attr(obj, "NROWS", 9)
    assert np.asarray(obj.attrs["NROWS"]).dtype == np.uint64
    assert read_uint64_attr(obj, "NROWS") == 9


def test_a_boolean_attribute_uses_the_h5col_enumeration(obj: h5py.Group) -> None:
    write_bool_attr(obj, "ordered", True)
    tid = type_of(obj, "ordered")
    assert tid.get_class() == h5t.ENUM
    assert {tid.get_member_name(i) for i in range(tid.get_nmembers())} == {
        b"FALSE",
        b"TRUE",
    }
    assert read_bool_attr(obj, "ordered") is True


def test_a_string_array_round_trips(obj: h5py.Group) -> None:
    write_utf8_array_attr(obj, "column-order", ["time", "temp", "°C"])
    assert read_str_array_attr(obj, "column-order") == ["time", "temp", "°C"]


# -- the readers answer None rather than raising ------------------------------ #
@pytest.mark.parametrize(
    "reader", [read_str_attr, read_uint64_attr, read_bool_attr, read_str_array_attr]
)
def test_an_absent_attribute_reads_as_none(obj: h5py.Group, reader: object) -> None:
    assert reader(obj, "nothing_here") is None  # type: ignore[operator]


def test_a_wrongly_shaped_number_reads_as_none(obj: h5py.Group) -> None:
    # Not a TypeError: a caller asking for a generation wants to hear that the
    # file has not got one.
    obj.attrs.create("GENERATION", np.array([1, 2], dtype=np.uint64))
    assert read_uint64_attr(obj, "GENERATION") is None
    obj.attrs.create("ordered", np.int32(1))
    assert read_bool_attr(obj, "ordered") is None


def test_the_string_readers_decode_whatever_is_there(obj: h5py.Group) -> None:
    # Documented behaviour, not an oversight: they do not check the stored
    # datatype, so a caller that must tell a real string attribute from a
    # number has to look at the type itself (as h5col.layers does for a
    # marker attribute).
    obj.attrs.create("VERSION", np.int32(7))
    assert read_str_attr(obj, "VERSION") == "7"


def test_has_attr_asks_only_whether_it_is_there(obj: h5py.Group) -> None:
    assert not has_attr(obj, "k")
    obj.attrs.create("k", np.int32(0))
    assert has_attr(obj, "k")


def test_extra_attributes_keep_their_datatypes(obj: h5py.Group) -> None:
    write_extra_attributes(obj, {"text": "a", "count": 3, "flag": True})
    assert read_str_attr(obj, "text") == "a"
    assert np.asarray(obj.attrs["count"]).dtype.kind == "i"
    assert bool(obj.attrs["flag"]) is True
    write_extra_attributes(obj, None)  # None is accepted and does nothing
