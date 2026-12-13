"""Rendering a table report as aligned text.

The summary is a headed table, one line per column, with any display column
that is empty for every row left out — a table with no units does not print six
blank cells. ``full`` swaps the summary for a labelled block per column, which
is the same detail a notebook shows when a disclosure triangle is opened.

Not part of the public API; reached through ``repr()`` of the report.
"""

from __future__ import annotations

from typing import Any

from .info import ColumnInfo, TableInfo
from .storage import Storage, _human

#: Widest a single cell may print before it is cut short. Long enough for a
#: pipeline of three filters, short enough that one pathological column cannot
#: push the header off the screen.
MAX_CELL = 34


def _clip(text: str) -> str:
    """*text* shortened to fit a cell, with a mark where it was cut.

    Parameters
    ----------
    text:
        One cell's content.
    """
    return text if len(text) <= MAX_CELL else text[: MAX_CELL - 1] + "…"


def _value(value: Any) -> str:
    """One value written for a person to read.

    Parameters
    ----------
    value:
        Anything a column can carry. Bytes are shown decoded where they decode,
        since a fixed-length string's fill value is far more legible that way
        than as an escaped literal.
    """
    if value is None:
        return ""
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return repr(value)
    return str(value)


def _ratio(storage: Storage | None) -> str:
    """A storage ratio as ``4.0x``, or nothing when it was not measured.

    Parameters
    ----------
    storage:
        A measurement, or None when storage was not asked for.
    """
    return "" if storage is None else storage.ratio_text


def _table(headers: list[str], rows: list[list[str]], indent: str = "  ") -> list[str]:
    """Lay out *rows* under *headers*, dropping any column that is all empty.

    Parameters
    ----------
    headers:
        One heading per column, in order.
    rows:
        The body, each row the same length as *headers*.
    indent:
        Written before every line.
    """
    keep = [i for i, _ in enumerate(headers) if any(row[i].strip() for row in rows)]
    if not keep:
        return []
    headers = [headers[i] for i in keep]
    rows = [[row[i] for i in keep] for row in rows]
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        if rows
        else len(headers[i])
        for i in range(len(headers))
    ]

    def line(cells: list[str]) -> str:
        return (
            indent + "  ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True))
        ).rstrip()

    return [
        line(headers),
        line(["-" * w for w in widths]),
        *(line(row) for row in rows),
    ]


def _column_rows(info: TableInfo) -> tuple[list[str], list[list[str]]]:
    """The summary table's headings and body.

    Parameters
    ----------
    info:
        The gathered report. Storage columns appear only when it holds
        measurements.
    """
    storage = any(c.storage is not None for c in info.columns)
    headers = ["name", "kind", "dtype", "units", "chunk", "filters"]
    if storage:
        headers += ["logical", "stored", "ratio"]
    headers += ["notes"]

    rows = []
    for c in info.columns:
        row = [
            _clip(c.name),
            c.kind,
            _clip(c.dtype),
            _clip(_value(c.units)),
            "" if c.chunk is None else f"{c.chunk:,}",
            _clip(" | ".join(repr(f) for f in c.filters)),
        ]
        if storage:
            row += [
                _human(c.storage.logical) if c.storage else "",
                _human(c.storage.stored) if c.storage else "",
                _ratio(c.storage),
            ]
        row += [c.note]
        rows.append(row)
    return headers, rows


def _detail_pairs(c: ColumnInfo) -> list[tuple[str, str]]:
    """One column's detail as label/value pairs, in the order they read best.

    Shared with the HTML renderer, so the two show the same facts in the same
    order rather than drifting apart.

    Parameters
    ----------
    c:
        The column's facts. Only what the column actually has is included.
    """
    pairs: list[tuple[str, str]] = [("kind", c.kind), ("dtype", c.dtype)]
    if c.note:
        pairs.append(("notes", c.note))
    if c.fill_value is not None:
        pairs.append(("fill value", _value(c.fill_value)))
    if c.units:
        units = _value(c.units)
        if c.units_vocabulary:
            units += f"   (vocabulary: {c.units_vocabulary})"
        pairs.append(("units", units))
    if c.valid_min is not None or c.valid_max is not None:
        pairs.append(("valid range", f"{_value(c.valid_min)} .. {_value(c.valid_max)}"))
    if c.chunk is not None:
        pairs.append(("chunk", f"{c.chunk:,} rows"))
    if len(c.filters):
        pairs.append(("filters", " | ".join(repr(f) for f in c.filters)))
    if c.storage is not None:
        pairs.append(
            (
                "storage",
                f"{_human(c.storage.logical)} -> {_human(c.storage.stored)} "
                f"({_ratio(c.storage)})",
            )
        )
    for name, part in (c.parts or {}).items():
        pairs.append(
            (
                f"  {name}",
                f"{_human(part.logical)} -> {_human(part.stored)} ({_ratio(part)})",
            )
        )
    for index in c.indexes:
        state = "current" if index.current else "stale"
        pairs.append(("index", f"{index.name} ({index.kind}, {state})"))
    if c.description:
        pairs.append(("description", c.description))

    return pairs


def _detail(c: ColumnInfo, width: int | None = None) -> list[str]:
    """One column written as a labelled block, every line named.

    Parameters
    ----------
    c:
        The column's facts.
    width:
        Label column width. Passed in so every block in one report lines up
        with the others rather than each choosing its own.
    """
    pairs = _detail_pairs(c)
    width = width or max(len(name) for name, _ in pairs)
    return [f"  {c.name}"] + [
        f"      {name.ljust(width)}  {value}" for name, value in pairs
    ]


def render_text(info: TableInfo) -> str:
    """The whole report as text.

    Parameters
    ----------
    info:
        The gathered report.
    """
    head = f"h5col.Table {info.path!r}  nrows={info.nrows:,}"
    if info.version:
        head += f"  version={info.version}"
    out = [head]
    if info.layered_heps:
        follows = ", ".join(f"{prefix} {rev}" for prefix, rev in info.layered_heps)
        out.append(f"also follows: {follows}")
    if info.title:
        out.append(f'"{info.title}"')
    if info.description:
        out.append(info.description)

    out += ["", f"Columns ({len(info.columns)})"]
    if info.full:
        width = max(
            (len(name) for c in info.columns for name, _ in _detail_pairs(c)),
            default=0,
        )
        for c in info.columns:
            out += _detail(c, width)
    else:
        out += _table(*_column_rows(info))

    totals = [
        ("columns", info.column_storage),
        ("categories", info.category_storage),
        ("search indexes", info.index_storage),
    ]
    shown = [(name, s) for name, s in totals if s is not None and s.logical]
    if shown:
        out += ["", "Storage"]
        out += _table(
            ["what", "logical", "stored", "ratio"],
            [
                [name, _human(s.logical), _human(s.stored), _ratio(s)]
                for name, s in shown
            ],
        )

    if info.indexes:
        by_column = {i.name: c.name for c in info.columns for i in c.indexes}
        out += ["", f"Search indexes ({len(info.indexes)})"]
        out += _table(
            ["column", "name", "kind", "state"],
            [
                [
                    by_column.get(i.name, ""),
                    i.name,
                    i.kind or "",
                    "current" if i.current else "stale",
                ]
                for i in info.indexes
            ],
        )
    return "\n".join(out)
