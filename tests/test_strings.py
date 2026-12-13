"""Tests for the fixed-length string handler (h5col.strings)."""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from h5py import h5p

from h5col import ColumnSpec, Table
from h5col.exceptions import OversizedStringError, SchemaError
from h5col.strings import FixedString, ascii_token_dtype, decoded_string_dtype


def test_construction_validation() -> None:
    with pytest.raises(SchemaError):
        FixedString(0)
    with pytest.raises(SchemaError):
        FixedString(-1)
    with pytest.raises(SchemaError):
        FixedString(4, encoding="latin-1")


def test_dtype_is_fixed_length_string() -> None:
    fs = FixedString(4, encoding="utf-8")
    info = h5py.check_string_dtype(fs.dtype)
    assert info is not None
    assert info.length == 4
    assert info.encoding == "utf-8"


def test_encode_decode_roundtrip() -> None:
    fs = FixedString(4)
    encoded = fs.encode(["abcd", "ab"])
    assert encoded.dtype.kind == "S"
    assert encoded.dtype.itemsize == 4
    decoded = fs.decode(encoded)
    assert list(decoded) == ["abcd", "ab"]


def test_oversize_ascii_raises_not_truncates() -> None:
    fs = FixedString(4)
    with pytest.raises(OversizedStringError) as exc:
        fs.encode(["abcde"])
    assert exc.value.actual_bytes == 5
    assert exc.value.max_bytes == 4
    assert exc.value.index == 0


def test_limit_is_bytes_not_characters() -> None:
    fs = FixedString(4)
    # 'é' is two UTF-8 bytes: two fit, three do not.
    assert fs.encode(["éé"])[0] == "éé".encode()
    with pytest.raises(OversizedStringError) as exc:
        fs.encode(["ééé"])  # 6 bytes
    assert exc.value.actual_bytes == 6


def test_multibyte_is_never_split() -> None:
    # h5py would silently truncate "ééé" to 4 bytes (splitting a code point);
    # the handler must refuse instead.
    fs = FixedString(4)
    with pytest.raises(OversizedStringError):
        fs.encode(["ééé"])


def test_h5py_would_truncate_but_handler_prevents_it(h5file: h5py.File) -> None:
    fs = FixedString(4)
    # Writing pre-validated bytes stores them intact.
    d = h5file.create_dataset("s", shape=(1,), dtype=fs.dtype)
    d[...] = fs.encode(["abcd"])
    assert fs.decode(d[...])[0] == "abcd"

    # Direct str assignment of an oversize value is silently truncated by h5py —
    # exactly the behavior the handler exists to prevent.
    d[0] = "abcde"
    assert d[0] == b"abcd"


def test_decode_strips_trailing_nulls() -> None:
    fs = FixedString(4)
    raw = np.array([b"ab"], dtype="S4")
    assert fs.decode(raw)[0] == "ab"
    assert fs.decode_scalar(b"ab\x00\x00") == "ab"


def test_ascii_encoding_rejects_non_ascii() -> None:
    fs = FixedString(8, encoding="ascii")
    with pytest.raises(UnicodeEncodeError):
        fs.encode(["é"])


def test_from_dtype_roundtrip() -> None:
    fs = FixedString(11, encoding="ascii")
    back = FixedString.from_dtype(fs.dtype)
    assert back.nbytes == 11
    assert back.encoding == "ascii"


def test_from_dtype_rejects_vlen_and_nonstring() -> None:
    with pytest.raises(SchemaError):
        FixedString.from_dtype(h5py.string_dtype())  # variable-length
    with pytest.raises(SchemaError):
        FixedString.from_dtype(np.dtype("i4"))


def test_is_fixed_string() -> None:
    assert FixedString.is_fixed_string(FixedString(4).dtype)
    assert not FixedString.is_fixed_string(h5py.string_dtype())  # vlen
    assert not FixedString.is_fixed_string(np.dtype("i4"))


def test_ascii_token_dtype_sized_for_value_plus_nul() -> None:
    dt = ascii_token_dtype("COLUMN_TABLE")  # 12 chars
    info = h5py.check_string_dtype(dt)
    assert info is not None
    assert info.length == 13  # value + NUL
    assert info.encoding == "ascii"


# --------------------------------------------------------------------------- #
# StringDType is the decode target
# --------------------------------------------------------------------------- #
def test_decode_returns_string_dtype() -> None:
    out = FixedString(nbytes=8).decode(np.array([b"aa\x00\x00", b"bb"], dtype="S8"))
    assert out.dtype == decoded_string_dtype()
    assert list(out) == ["aa", "bb"]
    assert all(isinstance(v, str) for v in out)


def test_decode_matches_scalar_decode_on_every_edge_case() -> None:
    fs = FixedString(nbytes=8)
    raw = np.array([b"aa\x00\x00", b"", "héllo".encode(), b"a\x00b"], dtype="S8")
    assert list(fs.decode(raw)) == [fs.decode_scalar(v) for v in raw]


def test_decode_surfaces_invalid_utf8_on_element_access() -> None:
    # The S -> StringDType cast copies bytes eagerly but defers the UTF-8
    # decode, so bytes a non-conformant producer wrote raise when the offending
    # value is read out rather than when the column is read.
    raw = np.array([b"ok", b"\xff\xfe"], dtype="S4")
    out = FixedString(nbytes=4).decode(raw)
    assert out[0] == "ok"
    with pytest.raises(UnicodeDecodeError):
        str(out[1])


def test_decoded_string_dtype_nullable_holds_none() -> None:
    plain, nullable = decoded_string_dtype(), decoded_string_dtype(nullable=True)
    assert plain != nullable
    arr = np.array(["a", None], dtype=nullable)
    assert arr.tolist() == ["a", None]


def test_string_column_reads_as_string_dtype(h5file: h5py.File) -> None:
    t = Table.create(
        h5file.create_group("t"),
        [ColumnSpec(name="s", dtype=FixedString(nbytes=8))],
    )
    t.append({"s": ["alpha", "béta"]})
    out = t["s"].read()
    assert out.dtype == decoded_string_dtype()
    assert list(out) == ["alpha", "béta"]


def test_categorical_string_labels_read_as_nullable_string_dtype(
    h5file: h5py.File,
) -> None:
    t = Table.create(
        h5file.create_group("t"), [ColumnSpec(name="c", categories=["a", "b"])]
    )
    t.append({"c": ["a", None, "b"]})
    out = t["c"].read()
    assert out.dtype == decoded_string_dtype(nullable=True)
    assert out.tolist() == ["a", None, "b"]
    assert t["c"].categories.dtype == decoded_string_dtype()


def test_categorical_numeric_labels_stay_object(h5file: h5py.File) -> None:
    # Numeric categories have no string dtype to move to, and the container
    # must still be able to hold None for a missing row.
    t = Table.create(
        h5file.create_group("t"), [ColumnSpec(name="n", categories=[10, 20])]
    )
    t.append({"n": [10, None, 20]})
    out = t["n"].read()
    assert out.dtype == np.dtype(object)
    assert out.tolist() == [10, None, 20]


# -- fill values on the low-level creation path ----------------------------- #
@pytest.mark.parametrize(
    ("encoding", "nbytes", "fill"),
    [
        ("ascii", 8, b"MISSING!"),
        ("ascii", 8, "MISSING!"),
        ("utf-8", 12, "mångd"),
        ("utf-8", 12, "mångd".encode()),
    ],
)
def test_string_fill_survives_creation(
    h5file: h5py.File, encoding: str, nbytes: int, fill: object
) -> None:
    # h5py's low-level set_fill_value stores a |S value as a pointer rather
    # than as characters, so the fill goes in as a variable-length string and
    # HDF5 converts it. Whatever the caller passed has to come back out.
    text = FixedString(nbytes, encoding=encoding)
    t = Table.create(
        h5file.create_group("t"),
        [ColumnSpec(name="s", dtype=text.dtype, fill_value=fill)],
    )
    ds = t["s"].dataset
    expected = fill if isinstance(fill, bytes) else fill.encode(encoding)
    assert ds.fillvalue == expected
    assert ds.id.get_create_plist().fill_value_defined() == 2  # user-defined
    # An unwritten row reads back as the fill, decoded through the column.
    ds.resize((3,))
    t.group.attrs["NROWS"] = np.int64(3)
    assert t["s"].read(masked=False)[2] == expected.decode(encoding)


def test_oversized_string_fill_is_refused(h5file: h5py.File) -> None:
    # HDF5 would truncate it to fit without saying so.
    with pytest.raises(OversizedStringError):
        Table.create(
            h5file.create_group("t"),
            [ColumnSpec(name="s", dtype=FixedString(4).dtype, fill_value=b"too wide")],
        )


def test_plain_numpy_string_fill_is_still_stored_wrongly_by_h5py() -> None:
    # Pins the h5py bug the conversion above works around, so that its fix
    # (h5py PR 2964) is noticed here rather than going unremarked: when this
    # assertion starts failing, drop `datasets._fill_array`'s string branch.
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_fill_value(np.array(b"MISSING!", dtype="S8"))
    stored = np.zeros((), dtype="S8")
    dcpl.get_fill_value(stored)
    assert stored[()] != b"MISSING!"


def test_string_column_matches_the_old_high_level_layout(h5file: h5py.File) -> None:
    # The properties h5py's create_dataset used to set on H5Col's behalf are
    # now H5Col's to set. Anything that drifts changes the file for readers.
    text = FixedString(8, encoding="ascii")
    t = Table.create(
        h5file.create_group("t"),
        [ColumnSpec(name="s", dtype=text.dtype, fill_value=b"MISSING!", chunks=64)],
    )
    h5file.create_dataset(
        "reference",
        shape=(0,),
        maxshape=(None,),
        chunks=(64,),
        dtype=text.dtype,
        fillvalue=b"MISSING!",
    )
    # Both looked up by name, so both are read back from the file. A property
    # list taken straight off a freshly created dataset still holds what it was
    # created with, which is not what a later reader sees.
    ours = t["s"].dataset.id.get_create_plist()
    theirs = h5file["reference"].id.get_create_plist()
    assert t["s"].dataset.fillvalue == h5file["reference"].fillvalue
    assert ours.fill_value_defined() == theirs.fill_value_defined()
    assert ours.get_chunk() == theirs.get_chunk()
    assert ours.get_alloc_time() == theirs.get_alloc_time()
    assert ours.get_fill_time() == theirs.get_fill_time()
