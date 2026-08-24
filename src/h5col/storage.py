"""How much space a column takes in a file, before and after filtering.

The two numbers worth knowing about a stored column are how many bytes its
values would occupy laid out plainly, and how many bytes HDF5 actually wrote.
Their ratio is what a filter pipeline bought.

Both are measured over the dataset as it exists, extent and all, rather than
over the table's row count. A H5Col column's extent normally is its row count,
and where the two differ — after a truncate, say — the reserved tail is part of
what the file holds, so counting it on both sides keeps the ratio honest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import h5py

_UNITS = ("B", "kB", "MB", "GB", "TB", "PB")


def _human(nbytes: int) -> str:
    """A byte count in units someone can read at a glance.

    Parameters
    ----------
    nbytes:
        A size in bytes. Scaled by 1000 rather than 1024, so the numbers agree
        with the ones storage services and object stores quote.
    """
    size = float(nbytes)
    for unit in _UNITS:
        if abs(size) < 1000 or unit == _UNITS[-1]:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    raise AssertionError("unreachable")  # pragma: no cover


@dataclass(frozen=True)
class Storage:
    """What a column costs in a file.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    logical:
        Bytes the values would occupy with no filters applied.
    stored:
        Bytes HDF5 wrote. Zero for a column whose chunks were never allocated,
        which is what an all-fill column looks like on disk.
    """

    logical: int = 0
    stored: int = 0

    def __add__(self, other: Storage) -> Storage:
        """The two sizes added, so a column of several datasets sums up.

        Parameters
        ----------
        other:
            Another :class:`Storage`; anything else defers to it.
        """
        if not isinstance(other, Storage):
            return NotImplemented
        return Storage(self.logical + other.logical, self.stored + other.stored)

    def __radd__(self, other: Any) -> Storage:
        """Addition from the left, so ``sum()`` works without a start value.

        Parameters
        ----------
        other:
            Another :class:`Storage`, or the ``0`` :func:`sum` begins with,
            which stands for nothing measured yet.
        """
        if isinstance(other, int) and other == 0:
            return self
        return self.__add__(other)

    @property
    def ratio(self) -> float | None:
        """How many times smaller the stored form is, or None when unknowable.

        None rather than a number when nothing was written, or when there is
        nothing to write: an empty column and an all-fill column both leave
        HDF5 with no chunks to allocate, and dividing by that is not a ratio of
        infinite compression.
        """
        if self.stored <= 0 or self.logical <= 0:
            return None
        return self.logical / self.stored

    @property
    def ratio_text(self) -> str:
        """The ratio written for a report, or an em dash when there is none.

        A ratio below 1, for an over-sized chunk, takes more room than its
        values need, gets a second decimal because ``0.03x`` says something that
        ``0.0x`` does not.

        .. versionadded:: 0.5.0
        """
        if self.ratio is None:
            return "—"
        return f"{self.ratio:.1f}x" if self.ratio >= 1 else f"{self.ratio:.2f}x"

    def __repr__(self) -> str:
        """The sizes and the ratio, ``80.0 kB -> 30.6 kB (2.6x)``."""
        return (
            f"<h5col.Storage {_human(self.logical)} -> "
            f"{_human(self.stored)} ({self.ratio_text})>"
        )


def dataset_storage(dataset: Any) -> Storage:
    """What one dataset costs.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    dataset:
        Any h5py dataset, not only a H5Col column. Measuring the stored size
        means walking the chunk index, which is quick on a local file and may
        be slow on a remote one if not cloud optimized.
    """
    return Storage(int(dataset.nbytes), int(dataset.id.get_storage_size()))


def group_storage(group: Any) -> Storage:
    """What every dataset under a group costs, added up.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    group:
        Any h5py group. Its datasets are visited recursively, so a list column
        counts its offsets, values and mask together, however deeply nested.
    """
    total = Storage()

    def visit(_name: str, obj: Any) -> None:
        nonlocal total
        if isinstance(obj, h5py.Dataset):
            total += dataset_storage(obj)

    group.visititems(visit)
    return total
