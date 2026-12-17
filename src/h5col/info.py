"""What a table holds and what it costs, gathered once and rendered two ways.

:meth:`h5col.Table.info` collects a table's facts into the records below, which
then print as an aligned block at a prompt and as a collapsible view in a
notebook. Both renderings show the same two levels: a line per column, and the
labelled detail behind it.

Gathering never reads a column's values, and by default never measures stored
size either, so asking a large table what it contains costs a handful of header
reads. Nothing here raises on a malformed file: ``info()`` is what you reach for
when a file looks wrong, so a fact that cannot be read is reported as absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import categorical
from .filters import FilterPipeline
from .opaque import is_opaque_dtype
from .storage import Storage, dataset_storage, group_storage
from .strings import FixedString

if TYPE_CHECKING:
    from .table import Table


def _quietly(fn: Any, default: Any = None) -> Any:
    """Call ``fn``, answering *default* if the file cannot say.

    Parameters
    ----------
    fn:
        A no-argument callable reading one fact from the file.
    default:
        What to report when reading it fails. A report on a broken file is
        worth more than a traceback about one of its fields.
    """
    try:
        return fn()
    except Exception:
        return default


@dataclass(frozen=True)
class IndexInfo:
    """One search index bound to a column.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    name:
        The index dataset's name.
    kind:
        Its ``KIND``, or None on an index that declares none.
    current:
        Whether the index still matches the column it indexes. Comparing the
        recorded generation against the column's is metadata only, so this
        costs nothing to know.
    """

    name: str
    kind: str | None
    current: bool


@dataclass(frozen=True)
class ColumnInfo:
    """One column's facts.

    .. versionadded:: 0.5.0
    """

    name: str
    kind: str
    dtype: str
    chunk: int | None = None
    filters: FilterPipeline = field(default_factory=FilterPipeline)
    fill_value: Any = None
    units: str | None = None
    units_vocabulary: str | None = None
    description: str | None = None
    valid_min: Any = None
    valid_max: Any = None
    n_categories: int | None = None
    ordered: bool | None = None
    nullable: bool | None = None
    storage: Storage | None = None
    parts: dict[str, Storage] | None = None
    indexes: tuple[IndexInfo, ...] = ()

    @property
    def note(self) -> str:
        """The kind-specific extra shown in the last column of a summary line.

        A category count, an ordering, or whether a list column's rows may be
        null — whichever of those applies, and nothing when none does.
        """
        parts = []
        if self.n_categories is not None:
            parts.append(f"{self.n_categories} categories")
        if self.ordered:
            parts.append("ordered")
        if self.nullable:
            parts.append("nullable")
        return ", ".join(parts)


@dataclass(frozen=True)
class TableInfo:
    """A table's facts, as :meth:`h5col.Table.info` collected them.

    Prints as an aligned block, and renders as a collapsible view in a
    notebook. The records stay reachable for anyone who wants the numbers
    rather than the picture.

    .. versionadded:: 0.5.0
    """

    path: str
    nrows: int
    version: str | None = None
    #: Specifications layered on H5Col that the table says it follows, as
    #: ``(prefix, revision)`` pairs sorted by prefix. Everything the file
    #: claims, including specifications h5col knows nothing about.
    #:
    #: Keyword-only, so that the fields released in 0.5.0 keep their positions.
    #:
    #: .. versionadded:: 0.6.0
    layered_heps: tuple[tuple[str, str], ...] = field(default=(), kw_only=True)
    title: str | None = None
    description: str | None = None
    columns: tuple[ColumnInfo, ...] = ()
    indexes: tuple[IndexInfo, ...] = ()
    column_storage: Storage | None = None
    category_storage: Storage | None = None
    index_storage: Storage | None = None
    full: bool = False

    def __repr__(self) -> str:
        """The report as text, laid out in aligned columns."""
        from ._info_text import render_text

        return render_text(self)

    def _repr_html_(self) -> str:
        """The report as HTML, for a notebook that asks for it."""
        from ._info_html import render_html

        return render_html(self)


def _dtype_label(column: Any) -> str:
    """A column's datatype, written the way the report shows it.

    Parameters
    ----------
    column:
        A :class:`~h5col.Column`. Fixed-length strings gain their width and
        encoding, opaque types their width, and everything else prints as its
        NumPy dtype.
    """
    dtype = column.dtype
    if column.is_string:
        text = FixedString.from_dtype(dtype)
        return f"S{text.nbytes} {text.encoding}"
    if is_opaque_dtype(dtype):
        return f"V{dtype.itemsize} opaque"
    if column.is_boolean:
        return str(dtype.base if dtype.names is None else dtype)
    return str(dtype)


def _kind(column: Any) -> str:
    """Which sort of column this is, in one word.

    Parameters
    ----------
    column:
        A :class:`~h5col.Column` or :class:`~h5col.ListColumn`.
    """
    if getattr(column, "is_list", False):
        return "list"
    if column.is_categorical:
        return "categorical"
    if column.is_boolean:
        return "boolean"
    if column.is_string:
        return "string"
    if is_opaque_dtype(column.dtype):
        return "opaque"
    return "numeric"


def _leaf_dataset(group: Any) -> Any:
    """The dataset holding a list column's leaf values, or None.

    Parameters
    ----------
    group:
        A list column's group. ``VALUES`` may itself be a group, for a column
        of lists of lists or of strings, so this descends until it finds a
        dataset.
    """
    node = group.get("VALUES")
    while node is not None and hasattr(node, "keys"):
        node = node.get("VALUES") or node.get("CHARS")
    return node


def _index_infos(column: Any) -> tuple[IndexInfo, ...]:
    """The search indexes bound to a column.

    Parameters
    ----------
    column:
        A column wrapper. A malformed index list reports as no indexes rather
        than raising, which is the whole point of looking.
    """
    found = _quietly(lambda: column.search_indexes, [])
    return tuple(
        IndexInfo(
            name=_quietly(lambda i=i: i.name, "?"),
            kind=_quietly(lambda i=i: i.kind),
            current=bool(_quietly(lambda i=i: i.is_valid, False)),
        )
        for i in found
    )


def _column_info(column: Any, table: Table, *, storage: bool, full: bool) -> ColumnInfo:
    """Gather one column's facts.

    Parameters
    ----------
    column:
        A :class:`~h5col.Column` or :class:`~h5col.ListColumn`.
    table:
        The table it belongs to, needed for a categorical column's labels.
    storage:
        Whether to measure what the column costs, which walks a chunk index.
    full:
        Whether to gather the per-dataset breakdown of a list column.
    """
    is_list = bool(getattr(column, "is_list", False))
    if is_list:
        leaf = _leaf_dataset(column.group)
        dtype = str(leaf.dtype) if leaf is not None else "?"
        chunk = leaf.chunks[0] if leaf is not None and leaf.chunks else None
        filters = _quietly(
            lambda: FilterPipeline.from_dataset(leaf) if leaf is not None else None
        )
        measured = group_storage(column.group) if storage else None
        parts = None
        if storage and full:
            # The filter map is already keyed by dataset path within the group.
            parts = {
                name: dataset_storage(column.group[name])
                for name in _quietly(lambda: list(column.filters), [])
            }
        return ColumnInfo(
            name=column.name,
            kind="list",
            dtype=dtype,
            chunk=chunk,
            filters=filters or FilterPipeline(),
            units=_quietly(lambda: column.units),
            units_vocabulary=_quietly(lambda: column.units_vocabulary),
            description=_quietly(lambda: column.description),
            nullable=_quietly(lambda: column.nullable),
            storage=measured,
            parts=parts,
            indexes=_index_infos(column),
        )

    dataset = column.dataset
    n_categories = None
    if _quietly(lambda: column.is_categorical, False):
        n_categories = _quietly(lambda: categorical.n_categories(table.group, dataset))
    return ColumnInfo(
        name=column.name,
        kind=_kind(column),
        dtype=_quietly(lambda: _dtype_label(column), "?"),
        chunk=dataset.chunks[0] if dataset.chunks else None,
        filters=_quietly(lambda: FilterPipeline.from_dataset(dataset))
        or FilterPipeline(),
        fill_value=_quietly(lambda: column.fill_value),
        units=_quietly(lambda: column.units),
        units_vocabulary=_quietly(lambda: column.units_vocabulary),
        description=_quietly(lambda: column.description),
        valid_min=_quietly(lambda: column.valid_min),
        valid_max=_quietly(lambda: column.valid_max),
        n_categories=n_categories,
        ordered=_quietly(lambda: column.ordered),
        storage=dataset_storage(dataset) if storage else None,
        indexes=_index_infos(column),
    )


def gather(table: Table, *, storage: bool = False, full: bool = False) -> TableInfo:
    """Collect a table's facts.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    table:
        The table to report on.
    storage:
        Whether to measure what each column costs. Off by default: measuring
        walks every column's chunk index, which is quick on a local file and a
        round trip or several against object storage.
    full:
        Whether to gather everything known about each column — descriptions,
        valid ranges, and a list column's per-dataset sizes. What a column
        costs is part of everything, so this turns *storage* on as well.
    """
    storage = storage or full
    columns = tuple(
        _column_info(table[name], table, storage=storage, full=full)
        for name in _quietly(lambda: table.column_names, [])
    )
    column_total = None
    if storage:
        column_total = sum(
            (c.storage for c in columns if c.storage is not None), Storage()
        )
    return TableInfo(
        path=_quietly(lambda: table.group.name, "?"),
        nrows=int(_quietly(lambda: table.nrows, 0)),
        version=_quietly(lambda: table.version),
        layered_heps=tuple(sorted(_quietly(lambda: table.layered_heps, {}).items())),
        title=_quietly(lambda: table.title),
        description=_quietly(lambda: table.description),
        columns=columns,
        indexes=tuple(
            sorted({i for c in columns for i in c.indexes}, key=lambda i: i.name)
        ),
        column_storage=column_total,
        category_storage=_group_total(table, "CATEGORIES") if storage else None,
        index_storage=_group_total(table, "SEARCH_INDEXES") if storage else None,
        full=full,
    )


def _group_total(table: Table, name: str) -> Storage | None:
    """What one of a table's side groups costs, or None when it has none.

    Parameters
    ----------
    table:
        The table to look in.
    name:
        A reserved group name, ``CATEGORIES`` or ``SEARCH_INDEXES``. Kept apart
        from the column total so an index-heavy table cannot make its columns
        look better compressed than they are.
    """
    group = _quietly(lambda: table.group.get(name))
    if group is None or not hasattr(group, "keys"):
        return None
    return _quietly(lambda: group_storage(group))
