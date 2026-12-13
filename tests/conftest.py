"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from h5col import Table, indexes
from h5col.attrs import (
    write_ascii_token_attr,
    write_uint64_attr,
)
from h5col.reserved import (
    ATTR_KIND,
    ATTR_SOURCE_GENERATION,
    ATTR_SOURCE_NROWS,
    GROUP_SEARCH_INDEXES,
)


@pytest.fixture
def h5path(tmp_path: Path) -> Path:
    return tmp_path / "test.h5"


@pytest.fixture
def h5file(h5path: Path) -> Iterator[h5py.File]:
    with h5py.File(h5path, "w") as f:
        yield f


@pytest.fixture
def hand_built_index() -> Callable[[Table, str, str], Any]:
    """Build a search-index dataset of an arbitrary ``KIND``.

    h5col builds only the three families it implements, so a test that needs an
    index of any other kind — one a layered specification would define — has to
    write it itself. The returned function takes the table, the dataset name,
    and the kind, and leaves the table's ``GENERATION`` and the index's
    validity tokens consistent.

    Only those: the content is a placeholder, with none of the structure a
    particular kind calls for. That is enough for the linkage and scoping
    rules, which is what these tests are about, but a test that reaches the
    per-family structure checks needs a real index from ``add_search_index``.
    """

    def build(table: Table, name: str, kind: str) -> Any:
        indexes.ensure_generation(table.group)
        si = table.group.require_group(GROUP_SEARCH_INDEXES)
        ds = si.create_dataset(name, data=np.zeros(1, dtype="u8"))
        write_ascii_token_attr(ds, ATTR_KIND, kind)
        write_uint64_attr(
            ds, ATTR_SOURCE_GENERATION, indexes.table_generation(table.group)
        )
        write_uint64_attr(ds, ATTR_SOURCE_NROWS, table.nrows)
        return ds

    return build
