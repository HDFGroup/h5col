"""Tests for the table report (h5col.info and its renderers)."""

from __future__ import annotations

from html.parser import HTMLParser

import h5py
import numpy as np

from h5col import (
    ColumnSpec,
    FilterPipeline,
    FixedString,
    LeafValuesSpec,
    ListColumnSpec,
    Shuffle,
    Table,
    bool_dtype,
)
from h5col.reserved import ATTR_VERSION


def make_table(h5file: h5py.File, n: int = 300) -> Table:
    t = Table.create(
        h5file.create_group("m"),
        [
            ColumnSpec(
                name="time",
                dtype="i8",
                units="s",
                chunks=64,
                filters=FilterPipeline([Shuffle(), "zstd"]),
            ),
            ColumnSpec(
                name="temp_c",
                dtype="f4",
                units="degC",
                units_vocabulary="UDUNITS-2",
                valid_min=-5.0,
                valid_max=40.0,
                description="Sea surface temperature",
                chunks=64,
            ),
            ColumnSpec(name="station", categories=["a", "b", "c"], ordered=True),
            ColumnSpec(name="qc", dtype=bool_dtype()),
            ColumnSpec(name="notes", dtype=FixedString(16).dtype),
            ListColumnSpec(
                name="readings", values=LeafValuesSpec(dtype="f4"), nullable=True
            ),
        ],
        title="Ocean buoy observations",
    )
    t.append(
        {
            "time": np.arange(n, dtype="i8"),
            "temp_c": np.linspace(0, 30, n).astype("f4"),
            "station": ["a", "b", "c"] * (n // 3),
            "qc": [True] * n,
            "notes": ["x"] * n,
            "readings": [[1.0, 2.0]] * n,
        }
    )
    return t


# -- what gets gathered ------------------------------------------------------ #
def test_reports_every_column_and_its_kind(h5file: h5py.File) -> None:
    info = make_table(h5file).info()
    assert [c.name for c in info.columns] == [
        "time",
        "temp_c",
        "station",
        "qc",
        "notes",
        "readings",
    ]
    assert [c.kind for c in info.columns] == [
        "numeric",
        "numeric",
        "categorical",
        "boolean",
        "string",
        "list",
    ]


def test_reports_the_table_header(h5file: h5py.File) -> None:
    info = make_table(h5file).info()
    assert info.path == "/m"
    assert info.nrows == 300
    assert info.version == "1.0"
    assert info.title == "Ocean buoy observations"


def test_reports_column_metadata(h5file: h5py.File) -> None:
    info = make_table(h5file).info()
    by_name = {c.name: c for c in info.columns}
    temp = by_name["temp_c"]
    assert temp.units == "degC"
    assert temp.units_vocabulary == "UDUNITS-2"
    assert temp.description == "Sea surface temperature"
    assert (temp.valid_min, temp.valid_max) == (-5.0, 40.0)
    assert temp.chunk == 64
    assert by_name["station"].n_categories == 3
    assert by_name["station"].ordered is True
    assert by_name["notes"].dtype == "S16 utf-8"
    assert by_name["readings"].nullable is True
    assert [f.plugin_id for f in by_name["time"].filters] == [2, 32015]


def test_note_gathers_the_kind_specific_extras(h5file: h5py.File) -> None:
    by_name = {c.name: c for c in make_table(h5file).info().columns}
    assert by_name["station"].note == "3 categories, ordered"
    assert by_name["readings"].note == "nullable"
    assert by_name["time"].note == ""


def test_reports_search_indexes_and_staleness(h5file: h5py.File) -> None:
    t = make_table(h5file)
    t.build_index("time", "CHUNK_MINMAX")
    assert t.info().indexes[0].current is True
    t.append(
        {
            "time": [999],
            "temp_c": [1.0],
            "station": ["a"],
            "qc": [False],
            "notes": ["y"],
            "readings": [[0.0]],
        }
    )
    stale = t.info().indexes[0]
    assert stale.kind == "CHUNK_MINMAX"
    assert stale.current is False


# -- what it costs ----------------------------------------------------------- #
def test_storage_is_off_by_default(h5file: h5py.File, monkeypatch) -> None:
    # Measuring walks a chunk index per column, so the default path must not.
    import h5col.info as info_module

    def explode(*_args: object) -> None:
        raise AssertionError("storage was measured without being asked for")

    monkeypatch.setattr(info_module, "dataset_storage", explode)
    monkeypatch.setattr(info_module, "group_storage", explode)
    report = make_table(h5file).info()
    assert all(c.storage is None for c in report.columns)
    assert report.column_storage is None


def test_storage_totals_add_up(h5file: h5py.File) -> None:
    report = make_table(h5file).info(storage=True)
    assert report.column_storage is not None
    assert report.column_storage.logical == sum(
        c.storage.logical for c in report.columns if c.storage
    )
    assert all(c.storage is not None for c in report.columns)


def test_list_column_parts_only_under_full(h5file: h5py.File) -> None:
    t = make_table(h5file)
    readings = {c.name: c for c in t.info(storage=True).columns}["readings"]
    assert readings.parts is None
    full = {c.name: c for c in t.info(storage=True, full=True).columns}["readings"]
    assert set(full.parts) == {"OFFSETS", "VALUES", "MASK"}


# -- a file that is wrong ---------------------------------------------------- #
def test_survives_a_table_missing_its_version(h5file: h5py.File) -> None:
    t = make_table(h5file)
    del t.group.attrs[ATTR_VERSION]
    report = t.info()
    assert report.version is None
    assert len(report.columns) == 6
    assert "Columns (6)" in repr(report)


def test_survives_a_malformed_search_index_list(h5file: h5py.File) -> None:
    t = make_table(h5file)
    t.build_index("time", "CHUNK_MINMAX")
    t.group["time"].attrs["SEARCH_INDEX_LIST"] = np.array([1, 2, 3])
    report = t.info()
    assert {c.name: c for c in report.columns}["time"].indexes == ()
    assert "time" in repr(report)


# -- text -------------------------------------------------------------------- #
def test_text_has_headers_over_its_columns(h5file: h5py.File) -> None:
    text = repr(make_table(h5file).info())
    assert "name" in text and "kind" in text and "dtype" in text
    assert "nrows=300" in text
    for name in ("time", "temp_c", "station", "qc", "notes", "readings"):
        assert name in text


def test_text_omits_a_display_column_nothing_uses(h5file: h5py.File) -> None:
    t = Table.create(h5file.create_group("plain"), [ColumnSpec(name="x", dtype="i4")])
    text = repr(t.info())
    assert "units" not in text  # no column has any
    assert "notes" not in text


def test_text_clips_a_runaway_cell(h5file: h5py.File) -> None:
    from h5col._info_text import MAX_CELL

    long_name = "x" * 200
    t = Table.create(h5file.create_group("t"), [ColumnSpec(name=long_name, dtype="i4")])
    line = next(ln for ln in repr(t.info()).splitlines() if "xxx" in ln)
    assert "…" in line
    assert len(line) < MAX_CELL * 3


def test_full_labels_every_line_and_lines_them_up(h5file: h5py.File) -> None:
    text = repr(make_table(h5file).info(full=True))
    assert "valid range" in text and "description" in text
    labelled = [ln for ln in text.splitlines() if ln.startswith("      ")]
    # Labels start at column 6, except a list column's per-dataset sizes, which
    # are indented two further to group them under the column's own total.
    assert {len(ln) - len(ln.lstrip()) for ln in labelled} <= {6, 8}
    # One shared label width, so every value begins in the same column whatever
    # its label. The label is left-justified and padded, so the value starts
    # after the first run of spaces following it.
    import re

    value_starts = {re.match(r"^ {6}\s*\S.*?  +", ln).end() for ln in labelled}
    assert len(value_starts) == 1


# -- html -------------------------------------------------------------------- #
class _Wellformed(HTMLParser):
    """Fails if a tag closes out of order or is left open."""

    VOID = {"br", "input", "img", "meta", "link", "hr"}

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: object) -> None:
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        assert self.stack and self.stack[-1] == tag, f"{tag} closed out of order"
        self.stack.pop()


def test_html_is_wellformed(h5file: h5py.File) -> None:
    parser = _Wellformed()
    parser.feed(make_table(h5file).info(storage=True)._repr_html_())
    assert parser.stack == []


def test_html_names_every_column(h5file: h5py.File) -> None:
    html = make_table(h5file).info()._repr_html_()
    for name in ("time", "temp_c", "station", "qc", "notes", "readings"):
        assert name in html


def test_html_needs_no_javascript(h5file: h5py.File) -> None:
    # Front ends strip scripts out of _repr_html_ output, so the triangles are
    # checkboxes and labels or they do not work at all.
    html = make_table(h5file).info()._repr_html_()
    assert "<script" not in html.lower()
    assert "onclick" not in html.lower()
    assert 'type="checkbox"' in html


def test_html_escapes_what_the_file_says(h5file: h5py.File) -> None:
    payload = "<script>alert(1)</script>"
    t = Table.create(
        h5file.create_group("t"),
        [ColumnSpec(name="x", dtype="i4", description=payload, units=payload)],
        title=payload,
    )
    html = t.info()._repr_html_()
    assert payload not in html
    assert "&lt;script&gt;" in html


def test_html_ids_are_stable_across_renders(h5file: h5py.File) -> None:
    t = make_table(h5file)
    assert t.info()._repr_html_() == t.info()._repr_html_()


def test_html_ids_differ_between_tables(h5file: h5py.File) -> None:
    import re

    a = make_table(h5file).info()._repr_html_()
    other = Table.create(
        h5file.create_group("other"), [ColumnSpec(name="time", dtype="i8")]
    )
    b = other.info()._repr_html_()
    ids = lambda html: set(re.findall(r'id="([^"]+)"', html))  # noqa: E731
    assert ids(a) & ids(b) == set()


def test_survives_a_categorical_pointing_nowhere(h5file: h5py.File) -> None:
    # Reading the labels of a categorical column whose CATEGORIES reference
    # does not resolve raises. A report on a broken file is worth more than a
    # traceback about one of its fields, so the column is reported without its
    # count rather than not at all.
    t = make_table(h5file)
    t.group["station"].attrs["CATEGORIES"] = b"nowhere"
    report = t.info()
    station = {c.name: c for c in report.columns}["station"]
    assert station.kind == "categorical"
    assert station.n_categories is None
    assert station.ordered is None
    assert "station" in repr(report)
    assert "station" in report._repr_html_()


def test_full_measures_storage_without_being_asked(h5file: h5py.File) -> None:
    # A report called "full" that left out what a column costs would not be
    # full. Asking for everything asks for that too.
    report = make_table(h5file).info(full=True)
    assert all(c.storage is not None for c in report.columns)
    assert report.column_storage is not None
    assert "storage" in repr(report)
    readings = {c.name: c for c in report.columns}["readings"]
    assert set(readings.parts or {}) == {"OFFSETS", "VALUES", "MASK"}


def test_table_info_keeps_its_0_5_0_positional_fields() -> None:
    # layered_heps arrived in 0.6.0 as a keyword-only field, so a TableInfo
    # built positionally the 0.5.0 way still means what it meant.
    from h5col import TableInfo

    ti = TableInfo("/t", 3, "1.0", "My title", "Some description")
    assert ti.title == "My title"
    assert ti.description == "Some description"
    assert ti.layered_heps == ()
    assert "My title" in str(ti)
