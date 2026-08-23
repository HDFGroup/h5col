"""Tests for reading a filter pipeline back out of HDF5 (h5col.filters)."""

from __future__ import annotations

import h5py
import hdf5plugin
import numpy as np
import pytest
from h5py import h5p, h5z

from h5col import (
    ColumnSpec,
    Deflate,
    Filter,
    FilterPipeline,
    FixedString,
    LeafValuesSpec,
    ListColumnSpec,
    Shuffle,
    StringValuesSpec,
    Table,
)
from h5col.exceptions import FilterError
from h5col.filters import _PLUGIN_NAMES, from_name, plugin_name


# -- the canonical name table ----------------------------------------------- #
def test_every_name_round_trips_through_its_identifier() -> None:
    # Catches a typo or a repeated identifier in the table.
    for plugin_id, name in _PLUGIN_NAMES.items():
        assert plugin_name(plugin_id) == name
        assert from_name(name).plugin_id == plugin_id
    assert len(set(_PLUGIN_NAMES.values())) == len(_PLUGIN_NAMES)


def test_builtin_and_registry_names() -> None:
    assert plugin_name(1) == "deflate"
    assert plugin_name(32015) == "zstd"
    assert plugin_name(32032) == "bitround"


def test_unknown_identifier_still_gets_a_name() -> None:
    assert plugin_name(32999) == "plugin_32999"


# -- naming a filter to write ------------------------------------------------ #
def test_from_name_builds_the_named_plugin() -> None:
    f = from_name("zstd", 5)
    assert (f.plugin_id, f.cd_values, f.name) == (32015, (5,), "zstd")
    assert from_name("zstd").cd_values == ()  # plugin's own defaults
    assert from_name("zstd", 5, optional=True).flags == int(h5z.FLAG_OPTIONAL)


def test_from_name_matches_exactly() -> None:
    # The registry treats its names as case-sensitive, so accepting "ZSTD"
    # would quietly diverge from the vocabulary being adopted.
    with pytest.raises(FilterError, match="lower case"):
        from_name("ZSTD")
    with pytest.raises(FilterError, match="not a known filter plugin name"):
        from_name("nope")


def test_a_pipeline_accepts_plain_names() -> None:
    pipe = FilterPipeline(["shuffle", "zstd"])
    assert [f.plugin_id for f in pipe] == [2, 32015]
    with pytest.raises(FilterError):
        FilterPipeline(["nope"])


# -- reading a pipeline back ------------------------------------------------- #
def test_unfiltered_and_contiguous_datasets_give_an_empty_pipeline(
    h5file: h5py.File,
) -> None:
    chunked = h5file.create_dataset("c", data=np.arange(100), chunks=(10,))
    contiguous = h5file.create_dataset("s", data=np.arange(100))
    assert len(FilterPipeline.from_dataset(chunked)) == 0
    assert len(FilterPipeline.from_dataset(contiguous)) == 0


def test_deflate_level_survives_the_round_trip(h5file: h5py.File) -> None:
    ds = h5file.create_dataset(
        "d",
        data=np.arange(1000, dtype="i4"),
        chunks=(100,),
        compression="gzip",
        compression_opts=7,
    )
    (deflate,) = FilterPipeline.from_dataset(ds)
    assert (deflate.plugin_id, deflate.cd_values, deflate.name) == (1, (7,), "deflate")


@pytest.mark.parametrize(("dtype", "itemsize"), [("i4", 4), ("i8", 8)])
def test_shuffle_reports_the_element_size_it_was_applied_to(
    h5file: h5py.File, dtype: str, itemsize: int
) -> None:
    # Declared with no client data at all; the plugin records the element size
    # while the dataset is created. Reading back is not the inverse of writing.
    t = Table.create(
        h5file.create_group("t"),
        [ColumnSpec(name="x", dtype=dtype, filters=FilterPipeline([Shuffle()]))],
    )
    (shuffle,) = t["x"].filters
    assert shuffle.cd_values == (itemsize,)
    assert Shuffle().cd_values == ()


def test_blosc2_reports_more_client_data_than_it_was_given(h5file: h5py.File) -> None:
    given = hdf5plugin.Blosc2(cname="zstd", clevel=5)
    ds = h5file.create_dataset(
        "b", data=np.arange(1000, dtype="i4"), chunks=(1000,), **given
    )
    (blosc2,) = FilterPipeline.from_dataset(ds)
    assert blosc2.name == "blosc2"
    # The plugin declares placeholders and fills them in while the dataset is
    # created, so what is stored is not what was handed over.
    declared = tuple(given["compression_opts"])
    assert declared[:4] == (0, 0, 0, 0)
    assert blosc2.cd_values != declared
    # The element size and the chunk's size in bytes, neither of them declared.
    assert blosc2.cd_values[2] == 4
    assert blosc2.cd_values[3] == 1000 * 4


def test_pipeline_order_is_the_order_hdf5_stored(h5file: h5py.File) -> None:
    t = Table.create(
        h5file.create_group("t"),
        [
            ColumnSpec(
                name="x",
                dtype="i4",
                filters=FilterPipeline([Shuffle(), from_name("zstd", 3), Deflate(1)]),
            )
        ],
    )
    assert [f.plugin_id for f in t["x"].filters] == [2, 32015, 1]


def test_optional_flag_survives_the_round_trip(h5file: h5py.File) -> None:
    for name, optional in (("mandatory", False), ("optional", True)):
        spec = ColumnSpec(
            name=name,
            dtype="i4",
            filters=FilterPipeline([from_name("zstd", 3, optional=optional)]),
        )
        t = Table.create(h5file.create_group(name), [spec])
        (zstd,) = t[name].filters
        assert zstd.optional is optional


def test_absent_plugin_is_named_from_the_table_not_the_file(h5file: h5py.File) -> None:
    # Optional, so HDF5 records it without being able to run it. The stored
    # name is whatever the writer wrote; ours comes from the registry.
    absent = Filter(32032, cd_values=(2,), optional=True, name="bitround")
    t = Table.create(
        h5file.create_group("t"),
        [ColumnSpec(name="x", dtype="i4", filters=FilterPipeline([absent]))],
    )
    (back,) = t["x"].filters
    assert back.plugin_id == 32032
    assert back.name == "bitround"
    assert not back.available


def test_registry_name_wins_over_the_one_the_file_carries(h5file: h5py.File) -> None:
    # The name HDF5 stores comes from the plugin, and a plugin may register
    # anything: zstd registers a whole sentence with a URL. That is why the
    # registry table is consulted before the file.
    ds = h5file.create_dataset(
        "z",
        data=np.arange(1000, dtype="i4"),
        chunks=(100,),
        **hdf5plugin.Zstd(clevel=5),
    )
    (zstd,) = FilterPipeline.from_dataset(ds)
    assert zstd.name == "zstd"
    in_the_file = ds.id.get_create_plist().get_filter(0)[3].decode()
    assert in_the_file != "zstd"
    assert len(in_the_file) > len("zstd")


def test_unnamed_plugin_falls_back_to_the_identifier() -> None:
    # Nothing registered this identifier, so the file carries no name for it
    # either and the last resort stands in.
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_chunk((10,))
    dcpl.set_filter(32999, int(h5z.FLAG_OPTIONAL), (1,))
    (unknown,) = FilterPipeline.from_dcpl(dcpl)
    assert unknown.plugin_id == 32999
    # Nothing named it, so the last resort stands in.
    assert unknown.name == "plugin_32999"


def test_from_dcpl_matches_from_dataset(h5file: h5py.File) -> None:
    ds = h5file.create_dataset(
        "d",
        data=np.arange(1000, dtype="i4"),
        chunks=(100,),
        shuffle=True,
        compression="gzip",
    )
    assert list(FilterPipeline.from_dataset(ds)) == list(
        FilterPipeline.from_dcpl(ds.id.get_create_plist())
    )


def test_string_column_reports_its_pipeline(h5file: h5py.File) -> None:
    t = Table.create(
        h5file.create_group("t"),
        [
            ColumnSpec(
                name="s",
                dtype=FixedString(8).dtype,
                filters=FilterPipeline(["shuffle", "zstd"]),
            )
        ],
    )
    assert [f.plugin_id for f in t["s"].filters] == [2, 32015]


# -- list columns ------------------------------------------------------------ #
def test_list_column_reports_one_pipeline_per_dataset(h5file: h5py.File) -> None:
    t = Table.create(
        h5file.create_group("t"),
        [
            ListColumnSpec(
                name="r",
                values=LeafValuesSpec(dtype="f4", filters=FilterPipeline(["zstd"])),
                nullable=True,
            )
        ],
    )
    t.append({"r": [[1.0, 2.0], None]})
    found = t["r"].filters
    assert set(found) == {"OFFSETS", "VALUES", "MASK"}
    assert [f.plugin_id for f in found["VALUES"]] == [32015]


def test_string_list_column_keys_nest(h5file: h5py.File) -> None:
    t = Table.create(
        h5file.create_group("t"),
        [ListColumnSpec(name="w", values=StringValuesSpec(nbytes=8))],
    )
    t.append({"w": [["ab", "cd"]]})
    assert set(t["w"].filters) >= {"OFFSETS", "VALUES/OFFSETS", "VALUES/CHARS"}
