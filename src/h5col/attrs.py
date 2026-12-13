"""Reading and writing the typed HDF5 attributes H5Col uses.

H5Col gives several of its attributes a particular HDF5 datatype rather than
leaving it to whatever h5py infers: a reserved token such as ``CLASS`` is a
scalar fixed-length ASCII string sized to its value plus a terminator, a row
count is a scalar ``uint64``, a flag is the H5Col boolean enumeration. Writing
one of those by hand is easy to get subtly wrong — ``attrs[name] = "x"`` stores
a variable-length UTF-8 string, and ``attrs.modify`` will quietly keep an
existing attribute's wrong datatype — so each shape has a function here that
writes it correctly and a reader that answers None rather than raising when the
file does not hold what it expected.

These are the helpers a specification layered on H5Col needs to write its own
attributes in the same shapes, including its ``<PREFIX>_VERSION`` marker, which
h5col will never write for it. See the :doc:`layered specifications
</guide/layered-specifications>` chapter.

.. versionadded:: 0.6.0
   Previously internal, in a private module.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .strings import FixedString, ascii_token_dtype


def _to_str(value: Any) -> str:
    """Decode an attribute value to ``str``.

    Parameters
    ----------
    value:
        An attribute value as h5py handed it back. A bytes-like one — how a
        fixed-length string attribute comes back — has its trailing NUL
        padding stripped and is decoded as UTF-8; anything else goes through
        ``str``.
    """
    if isinstance(value, bytes | bytearray | np.bytes_):
        return bytes(value).rstrip(b"\x00").decode("utf-8")
    return str(value)


def write_ascii_token_attr(obj: Any, name: str, value: str) -> None:
    """Write a scalar fixed-length ASCII reserved-token attribute (CLASS, ...).

    Parameters
    ----------
    obj:
        The dataset or group to write the attribute on.
    name:
        The attribute's name.
    value:
        The token, which H5Col defines as ASCII. Its length sizes the datatype,
        with room for a trailing NUL.
    """
    obj.attrs.create(
        name, np.array(value.encode("ascii"), dtype=ascii_token_dtype(value))
    )


def write_utf8_attr(obj: Any, name: str, value: str) -> None:
    """Write a scalar fixed-length UTF-8 string attribute.

    Parameters
    ----------
    obj:
        The dataset or group to write the attribute on.
    name:
        The attribute's name.
    value:
        The string. Its encoded length sizes the datatype, with room for a
        trailing NUL.
    """
    nbytes = len(value.encode("utf-8")) + 1
    obj.attrs.create(
        name, np.array(value.encode("utf-8"), dtype=FixedString(nbytes).dtype)
    )


def write_utf8_array_attr(obj: Any, name: str, values: Sequence[str]) -> None:
    """Write a 1-D fixed-length UTF-8 string array attribute (e.g. column-order).

    Parameters
    ----------
    obj:
        The dataset or group to write the attribute on.
    name:
        The attribute's name.
    values:
        The strings, which share one width taken from the widest of them. An
        empty sequence writes an empty array rather than no attribute.
    """
    if len(values) == 0:
        obj.attrs.create(name, np.array([], dtype=FixedString(1).dtype))
        return
    nbytes = max(len(v.encode("utf-8")) for v in values) + 1
    dt = FixedString(nbytes).dtype
    arr = np.array([v.encode("utf-8") for v in values], dtype=dt)
    obj.attrs.create(name, arr)


def write_uint64_attr(obj: Any, name: str, value: int) -> None:
    """Write (creating or updating) a scalar ``uint64`` attribute (NROWS, ...).

    An existing attribute of the wrong shape or datatype (e.g. an ``int32``
    ``GENERATION`` left by a foreign tool) is deleted and recreated as scalar
    uint64 — ``attrs.modify`` alone would silently preserve the malformed
    datatype forever.

    Parameters
    ----------
    obj:
        The dataset or group to write the attribute on.
    name:
        The attribute's name.
    value:
        The number to store.
    """
    if name in obj.attrs:
        existing = np.asarray(obj.attrs[name])
        if existing.shape == () and existing.dtype == np.uint64:
            obj.attrs.modify(name, np.uint64(value))
            return
        del obj.attrs[name]
    obj.attrs.create(name, np.uint64(value))


def write_bool_attr(obj: Any, name: str, value: bool) -> None:
    """Write a scalar H5Col boolean attribute (the ``FALSE``/``TRUE`` enum).

    h5py maps NumPy ``bool`` to exactly the H5Col boolean datatype on disk.
    Like :func:`write_uint64_attr`, an existing attribute of the wrong shape or
    datatype is deleted and recreated rather than silently preserved.

    Parameters
    ----------
    obj:
        The dataset or group to write the attribute on.
    name:
        The attribute's name.
    value:
        The value to store.
    """
    if name in obj.attrs:
        existing = obj.attrs[name]
        if isinstance(existing, np.bool_):
            obj.attrs.modify(name, np.bool_(value))
            return
        del obj.attrs[name]
    obj.attrs.create(name, np.bool_(value))


def read_bool_attr(obj: Any, name: str) -> bool | None:
    """Read a scalar boolean attribute, or None when absent or not a boolean.

    h5py reads any one-byte ``FALSE``/``TRUE`` enum — exactly the set the
    H5Col tolerance rule admits — as NumPy ``bool``; anything else (a plain
    integer, a string, an array) is not a H5Col boolean and yields None.

    Parameters
    ----------
    obj:
        The dataset or group to read the attribute from.
    name:
        The attribute's name.
    """
    if name not in obj.attrs:
        return None
    value = obj.attrs[name]
    if isinstance(value, np.bool_):
        return bool(value)
    return None


def read_str_attr(obj: Any, name: str) -> str | None:
    """Read a scalar string attribute as ``str`` (or None if absent).

    Parameters
    ----------
    obj:
        The dataset or group to read the attribute from.
    name:
        The attribute's name.
    """
    if name not in obj.attrs:
        return None
    return _to_str(obj.attrs[name])


def read_str_array_attr(obj: Any, name: str) -> list[str] | None:
    """Read a 1-D string attribute as a list of ``str`` (or None if absent).

    Parameters
    ----------
    obj:
        The dataset or group to read the attribute from.
    name:
        The attribute's name.
    """
    if name not in obj.attrs:
        return None
    return [_to_str(v) for v in obj.attrs[name]]


def read_uint64_attr(obj: Any, name: str) -> int | None:
    """Read a scalar integer attribute as ``int``.

    Parameters
    ----------
    obj:
        The dataset or group to read the attribute from.
    name:
        The attribute's name. An absent attribute, or one holding an array
        rather than a single value, answers None — a caller asking for a row
        count or a generation can report that the file does not have one, and
        has nothing to do with a TypeError.
    """
    if name not in obj.attrs:
        return None
    value = np.asarray(obj.attrs[name])
    if value.shape != ():
        return None
    return int(value)


def has_attr(obj: Any, name: str) -> bool:
    """True if the attribute is present, whatever its value.

    Parameters
    ----------
    obj:
        The dataset or group to look at.
    name:
        The attribute's name.
    """
    return name in obj.attrs


def write_extra_attributes(target: Any, attributes: dict[str, Any] | None) -> None:
    """Write producer-supplied attributes onto a column.

    Names are validated separately, before anything is created, so that an
    invalid one cannot leave a half-built column behind.

    Parameters
    ----------
    target:
        The dataset or group to write on.
    attributes:
        Name-to-value mapping, or None. ``str`` values are written as UTF-8;
        everything else goes through NumPy, so ints, floats, bools and arrays
        keep their datatype rather than being stringified.
    """
    for name, value in (attributes or {}).items():
        if isinstance(value, str):
            write_utf8_attr(target, name, value)
        else:
            target.attrs.create(name, np.asarray(value))


__all__ = [
    "has_attr",
    "read_bool_attr",
    "read_str_array_attr",
    "read_str_attr",
    "read_uint64_attr",
    "write_ascii_token_attr",
    "write_bool_attr",
    "write_extra_attributes",
    "write_uint64_attr",
    "write_utf8_array_attr",
    "write_utf8_attr",
]
