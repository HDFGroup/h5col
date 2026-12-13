"""Rendering a table report as collapsible HTML for a notebook.

The disclosure triangles are checkboxes and labels styled with sibling
selectors, so nothing here needs JavaScript. That matters: front ends strip
scripts out of ``_repr_html_`` output but keep an inline stylesheet, so a
script-driven version would render as a page of permanently open sections in
nbconvert, nbviewer and VS Code alike.

Element identifiers are derived from what they name rather than drawn fresh
each time, so re-rendering an unchanged table produces identical markup and a
committed notebook does not churn.

Every value written into the page is escaped. Column names, descriptions, units
and category labels all come out of a file H5Col did not write.

Not part of the public API; reached through ``_repr_html_`` of the report.
"""

from __future__ import annotations

from hashlib import blake2s
from html import escape

from .info import ColumnInfo, TableInfo
from .storage import Storage, _human

_CSS = """
.h5col-info {
  font-family: var(--jp-content-font-family, system-ui, sans-serif);
  font-size: 13px;
  line-height: 1.5;
  color: var(--jp-content-font-color0, #212121);
  max-width: 100%;
  overflow-x: auto;
}
.h5col-info .h5col-head { font-weight: 600; margin-bottom: 2px; }
.h5col-info .h5col-sub {
  color: var(--jp-content-font-color2, #616161);
  margin-bottom: 8px;
}
.h5col-info .h5col-toggle { display: none; }
.h5col-info .h5col-section > label {
  cursor: pointer;
  display: block;
  padding: 2px 0;
  font-weight: 600;
  user-select: none;
}
.h5col-info .h5col-section > label::before {
  content: "\\25b8";
  display: inline-block;
  width: 1em;
  transition: transform 120ms ease;
}
.h5col-info .h5col-toggle:checked + label::before { transform: rotate(90deg); }
.h5col-info .h5col-body { display: none; padding: 2px 0 6px 1em; }
.h5col-info .h5col-toggle:checked + label + .h5col-body { display: block; }
.h5col-info table { border-collapse: collapse; margin: 0; }
.h5col-info th, .h5col-info td {
  text-align: left;
  padding: 1px 12px 1px 0;
  border: none;
  white-space: nowrap;
  vertical-align: top;
}
.h5col-info th {
  font-weight: 600;
  color: var(--jp-content-font-color2, #616161);
  border-bottom: 1px solid var(--jp-border-color2, #e0e0e0);
}
.h5col-info .h5col-name { font-family: var(--jp-code-font-family, monospace); }
.h5col-info .h5col-kind { color: var(--jp-content-font-color2, #616161); }
.h5col-info .h5col-num { text-align: right; font-variant-numeric: tabular-nums; }
.h5col-info dl { display: grid; grid-template-columns: max-content 1fr; margin: 0; }
.h5col-info dt {
  color: var(--jp-content-font-color2, #616161);
  padding-right: 12px;
  font-weight: 400;
}
.h5col-info dd { margin: 0; }
@media (prefers-color-scheme: dark) {
  .h5col-info { color: var(--jp-content-font-color0, #e0e0e0); }
  .h5col-info .h5col-sub,
  .h5col-info th,
  .h5col-info .h5col-kind,
  .h5col-info dt { color: var(--jp-content-font-color2, #9e9e9e); }
  .h5col-info th { border-bottom-color: var(--jp-border-color2, #424242); }
}
"""


def _ident(*parts: str) -> str:
    """A stable element identifier for the thing *parts* names.

    Derived from the name rather than drawn fresh, so the same table renders
    to the same markup every time and a committed notebook does not churn. Two
    copies of one table on a page share identifiers, which makes their
    triangles open together — odd to look at, and worth it for the diffs.

    Parameters
    ----------
    parts:
        Whatever identifies the section: a table path, a column name.
    """
    digest = blake2s("\x00".join(parts).encode("utf-8"), digest_size=6).hexdigest()
    return f"h5col-{digest}"


def _section(ident: str, label: str, body: str, *, open_: bool = False) -> str:
    """One collapsible section.

    Parameters
    ----------
    ident:
        The identifier tying the checkbox to its label.
    label:
        The heading, already escaped.
    body:
        The section's markup, shown when the triangle is opened.
    open_:
        Whether the section starts open.
    """
    checked = " checked" if open_ else ""
    return (
        f'<div class="h5col-section">'
        f'<input type="checkbox" class="h5col-toggle" id="{ident}"{checked}>'
        f'<label for="{ident}">{label}</label>'
        f'<div class="h5col-body">{body}</div>'
        f"</div>"
    )


def _sizes(storage: Storage | None) -> tuple[str, str, str]:
    """A measurement as its three cells, or three blanks.

    Parameters
    ----------
    storage:
        A measurement, or None when storage was not asked for.
    """
    if storage is None:
        return "", "", ""
    return _human(storage.logical), _human(storage.stored), storage.ratio_text


def _detail_html(c: ColumnInfo) -> str:
    """One column's labelled detail, the same facts the text form indents.

    Parameters
    ----------
    c:
        The column's facts.
    """
    from ._info_text import _detail_pairs

    rows = "".join(
        f"<dt>{escape(name.strip())}</dt><dd>{escape(value)}</dd>"
        for name, value in _detail_pairs(c)
    )
    return f"<dl>{rows}</dl>"


def _columns_html(info: TableInfo) -> str:
    """The column list: a line each, expanding to that column's detail.

    Parameters
    ----------
    info:
        The gathered report.
    """
    storage = any(c.storage is not None for c in info.columns)
    out = []
    for c in info.columns:
        logical, stored, ratio = _sizes(c.storage)
        cells = [
            f'<span class="h5col-name">{escape(c.name)}</span>',
            f'<span class="h5col-kind">{escape(c.kind)}</span>',
            escape(c.dtype),
        ]
        if storage:
            cells += [escape(stored), escape(ratio)]
        cells.append(escape(c.note))
        label = "&nbsp;&nbsp;".join(cell for cell in cells if cell)
        out.append(_section(_ident(info.path, c.name), label, _detail_html(c)))
    return "".join(out)


def _rows_html(headers: list[str], rows: list[list[str]]) -> str:
    """A plain table, used for the sections that do not expand.

    Parameters
    ----------
    headers:
        One heading per column.
    rows:
        The body, each row the same length as *headers*.
    """
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_html(info: TableInfo) -> str:
    """The whole report as HTML.

    Parameters
    ----------
    info:
        The gathered report.
    """
    head = (
        f'<div class="h5col-head">h5col.Table '
        f"{escape(repr(info.path))}&nbsp;&nbsp;nrows={info.nrows:,}"
    )
    if info.version:
        head += f"&nbsp;&nbsp;version={escape(info.version)}"
    head += "</div>"

    sub = ""
    if info.layered_heps:
        follows = ", ".join(
            f"{escape(prefix)} {escape(rev)}" for prefix, rev in info.layered_heps
        )
        sub += f"also follows: {follows}"
    if info.title:
        sub += ("<br>" if sub else "") + escape(info.title)
    if info.description:
        sub += ("<br>" if sub else "") + escape(info.description)
    if sub:
        sub = f'<div class="h5col-sub">{sub}</div>'

    sections = _section(
        _ident(info.path, "columns"),
        f"Columns ({len(info.columns)})",
        _columns_html(info),
        open_=True,
    )

    totals = [
        ("columns", info.column_storage),
        ("categories", info.category_storage),
        ("search indexes", info.index_storage),
    ]
    shown = [(name, s) for name, s in totals if s is not None and s.logical]
    if shown:
        sections += _section(
            _ident(info.path, "storage"),
            "Storage",
            _rows_html(
                ["what", "logical", "stored", "ratio"],
                [[name, *_sizes(s)] for name, s in shown],
            ),
        )

    if info.indexes:
        by_column = {i.name: c.name for c in info.columns for i in c.indexes}
        sections += _section(
            _ident(info.path, "indexes"),
            f"Search indexes ({len(info.indexes)})",
            _rows_html(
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
            ),
        )

    return f'<style>{_CSS}</style><div class="h5col-info">{head}{sub}{sections}</div>'
