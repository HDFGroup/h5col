"""The ListColumn class: a read-friendly wrapper over one H5Col list column."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import numpy.typing as npt

from . import indexes, lists
from ._hdf5 import (
    row_positions,
)
from .attrs import (
    read_str_attr,
)
from .booleans import decode_bool
from .filters import FilterPipeline
from .reserved import (
    ATTR_DESCRIPTION,
    ATTR_UNITS,
    ATTR_UNITS_VOCABULARY,
    MEMBER_MASK,
)
from .searchindex import SearchIndex, wrap_index
from .storage import Storage, group_storage

if TYPE_CHECKING:
    from .table import Table


class ListColumn:
    """One list column of a H5Col table, wrapping its ``CLASS=LIST_COLUMN`` group.

    Reading returns one Python ``list`` per row (or ``None`` for a null list),
    with elements decoded to friendly values — nested lists become nested Python
    lists, string elements become ``str``, and missing leaf elements become
    ``None``.
    """

    is_list = True

    def __init__(self, group: Any, table: Table) -> None:
        self._g = group
        self._table = table

    def __len__(self) -> int:
        """The number of rows in the column, which is the table's ``NROWS``.

        .. versionadded:: 0.3.0
        """
        return int(self._table.nrows)

    def __iter__(self) -> Iterator[Any]:
        """Iterate the rows, each a list or ``None``.

        .. versionadded:: 0.3.0
        """
        return iter(self.read())

    def __getitem__(self, key: Any) -> Any:
        """Read rows by subscript, the same keys a scalar column takes.

        An integer returns one row — a list, or ``None`` if the row is null —
        and every other key returns a list of rows. Negative positions count
        back from the last row.

        Only the rows asked for are read; see :meth:`read_rows` for what that
        means when the positions are scattered rather than a range.

        .. versionadded:: 0.3.0

        Parameters
        ----------
        key:
            An integer, a slice, a sequence of positions, or a boolean array
            with one entry per row.

        Raises
        ------
        IndexError
            If a row position is out of range, a boolean mask is the wrong
            length, or *key* is a tuple.
        TypeError
            If *key* holds values that are neither integers nor booleans.
        """
        if isinstance(key, tuple):
            raise IndexError(
                f"a column is one-dimensional and takes one index; got a "
                f"{len(key)}-tuple for column {self.name!r}"
            )
        if isinstance(key, (bool, np.bool_)):
            raise TypeError(
                f"a single boolean is not a row selection for column "
                f"{self.name!r}; pass a mask with one entry per row"
            )
        if isinstance(key, (int, np.integer)):
            # Wrapped in a list so a bare integer gets the same range check,
            # and the same message, as one inside a sequence.
            positions = row_positions([int(key)], self._table.nrows, self.name)
            return lists.read_list_column(self._g, 1, start=int(positions[0]))[0]
        return self.read_rows(key)

    def __repr__(self) -> str:
        try:
            return (
                f"<h5col.ListColumn {self.name!r} "
                f"nullable={self.nullable} nrows={self._table.nrows}>"
            )
        except Exception:
            return "<h5col.ListColumn (closed or invalid)>"

    @property
    def name(self) -> str:
        """The list column's name (the final component of its HDF5 path)."""
        return self._g.name.rsplit("/", 1)[-1]

    @property
    def group(self) -> Any:
        """The underlying h5py Group (for advanced/low-level access)."""
        return self._g

    @property
    def nullable(self) -> bool:
        """True if the top level carries a ``MASK`` (null lists are possible)."""
        return MEMBER_MASK in self._g

    @property
    def units(self) -> str | None:
        """The list column's ``units`` attribute, or None when unset."""
        return read_str_attr(self._g, ATTR_UNITS)

    @property
    def units_vocabulary(self) -> str | None:
        """The list column's ``units_vocabulary`` attribute, or None when unset."""
        return read_str_attr(self._g, ATTR_UNITS_VOCABULARY)

    @property
    def description(self) -> str | None:
        """The list column's ``description`` attribute, or None when unset."""
        return read_str_attr(self._g, ATTR_DESCRIPTION)

    @property
    def filters(self) -> dict[str, FilterPipeline]:
        """The filter pipeline of each dataset making up this column.

        A list column is several datasets rather than one, so this answers with
        a pipeline per dataset, keyed by the dataset's path within the column
        group: ``OFFSETS``, ``VALUES``, ``MASK``, and for a column of strings
        ``VALUES/OFFSETS`` and ``VALUES/CHARS``. A column of lists of lists
        nests the same way.

        .. versionadded:: 0.5.0
        """
        found: dict[str, FilterPipeline] = {}

        def visit(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                found[name] = FilterPipeline.from_dataset(obj)

        self._g.visititems(visit)
        return found

    @property
    def storage(self) -> Storage:
        """What this column costs in the file, its datasets added together.

        .. versionadded:: 0.5.0
        """
        return group_storage(self._g)

    @property
    def search_indexes(self) -> list[SearchIndex]:
        """Search indexes bound to this column, from ``SEARCH_INDEX_LIST``.

        A list column may carry the attribute only when the table follows a
        specification layered on H5Col that declares search-index kinds for
        list columns; see :func:`h5col.indexes.validate_list_column_indexes`.

        This reports what the file says, as a consumer does: whatever the
        column references, without asking whether the table is entitled to it.
        ``Table.validate`` is what answers that. Dangling and null references
        are skipped.

        The wrappers are bound to this column, so they report it as their
        column even on a non-conformant file where another column claims the
        same index dataset.

        .. versionadded:: 0.6.0

        Raises
        ------
        ConformanceError
            If the column's ``SEARCH_INDEX_LIST`` attribute is malformed (not
            a 1-D array of object references).
        """
        return [
            wrap_index(ds, self._table, self._g)
            for ds in indexes.column_index_datasets(self._table.group, self._g)
        ]

    def add_search_index(
        self,
        kind: str,
        *,
        name: str | None = None,
        description: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> SearchIndex:
        """Build a search index over this list column (:meth:`Table.add_search_index`).

        None of H5Col's own kinds describes a list column, so *kind* has to be
        one a specification layered on H5Col declares for list columns, in a
        table that follows it, with a builder registered for it.

        .. versionadded:: 0.6.0

        Parameters
        ----------
        kind:
            The ``KIND`` of the index.
        name:
            Name for the index dataset under ``SEARCH_INDEXES``. None derives
            one from the column name and the kind.
        description:
            Free text stored on the index as its ``description`` attribute.
        params:
            Settings handed to the builder.

        Raises
        ------
        SchemaError
            If h5col has no builder for *kind* in this table, the kind is not
            declared for list columns, or ``SEARCH_INDEXES`` already holds a
            dataset of a chosen name.
        ReservedNameError
            If *name* is a H5Col reserved name, or one reserved by a layered
            specification the table says it follows.
        ConformanceError
            If the table carries no ``NROWS`` attribute.
        """
        return self._table.add_search_index(
            self.name, kind, name=name, description=description, params=params
        )

    def read(self, *, masked: bool = True) -> list[Any]:
        """Read rows ``[0, NROWS)`` as a list of per-row lists (``None`` = null).

        Parameters
        ----------
        masked:
            Accepted and ignored, so a caller can pass it uniformly across a
            table's columns. A list column is ragged and so cannot be a
            :class:`numpy.ma.MaskedArray`; it already spells a null row
            ``None``.
        """
        return lists.read_list_column(self._g, self._table.nrows)

    def read_rows(self, rows: Any, *, masked: bool = True) -> list[Any]:
        """Read just *rows*, in the order given, as a list of (list | None).

        A contiguous range is read directly. Scattered positions are served
        from the range that spans them, from the lowest wanted row to the
        highest, which is never wider than the column itself: rows that sit
        near each other cost almost nothing, and rows spread from end to end
        cost what reading the column costs.

        .. versionadded:: 0.3.0

        Parameters
        ----------
        rows:
            The same row specs :meth:`Column.read_rows` takes — a slice, a
            sequence of positions, or a boolean mask — so a caller can select
            rows the same way whatever kind of column it holds.
        masked:
            Accepted and ignored, as it is by :meth:`read`.
        """
        n = self._table.nrows
        if isinstance(rows, slice):
            start, stop, step = rows.indices(n)
            if step == 1:
                return lists.read_list_column(
                    self._g, max(0, stop - start), start=start
                )
            positions = np.arange(start, stop, step, dtype=np.int64)
        else:
            positions = row_positions(rows, n, self.name)
        if positions.size == 0:
            return []
        lo = int(positions.min())
        span = lists.read_list_column(self._g, int(positions.max()) + 1 - lo, start=lo)
        return [span[int(i) - lo] for i in positions]

    def is_missing(self) -> npt.NDArray[np.bool_]:
        """Boolean mask of null-list rows over ``[0, NROWS)``.

        A list column with no top-level ``MASK`` cannot mark a row missing, so
        every row reads as present.
        """
        n = self._table.nrows
        if MEMBER_MASK not in self._g:
            return np.zeros(n, dtype=np.bool_)
        return ~decode_bool(self._g[MEMBER_MASK][0:n])
