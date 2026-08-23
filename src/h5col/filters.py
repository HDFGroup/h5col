"""An H5Col filter API modeled as an ordered pipeline of filter plugins.

H5Col columns benefit from per-column filter pipelines. Rather than exposing
h5py's high-level filter keywords (which allow only a single plugin compressor),
H5Col represents a pipeline as an ordered list of :class:`Filter` entries and
applies them through the HDF5 dataset-creation property list, mimicking the HDF5
filter pipeline itself. Filters from the ``hdf5plugin`` package are accepted
directly and adapted transparently.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from h5py import h5z

from .exceptions import FilterError

# Built-in HDF5 filter identifiers.
FILTER_DEFLATE = int(h5z.FILTER_DEFLATE)
FILTER_SHUFFLE = int(h5z.FILTER_SHUFFLE)
FILTER_FLETCHER32 = int(h5z.FILTER_FLETCHER32)
FILTER_SZIP = int(h5z.FILTER_SZIP)
FILTER_NBIT = int(h5z.FILTER_NBIT)
FILTER_SCALEOFFSET = int(h5z.FILTER_SCALEOFFSET)

_FLAG_OPTIONAL = int(h5z.FLAG_OPTIONAL)

# The largest identifier HDF5 will accept for a filter plugin. Everything up to
# 255 is reserved for the library's own filters; the rest is handed out by the
# plugin registry.
_FILTER_MAX = int(h5z.FILTER_MAX)

# HDF5's filter-configuration bits, reported per registered plugin.
_CONFIG_ENCODE = int(h5z.FILTER_CONFIG_ENCODE_ENABLED)
_CONFIG_DECODE = int(h5z.FILTER_CONFIG_DECODE_ENABLED)

#: Filter plugin names. Identifiers up to 255 are HDF5's own, so those names
#: come from the library. The rest are the canonical names kept by The HDF
#: Group's plugin registry, https://github.com/HDFGroup/hdf5_plugins/issues/255
#: (read 2026-08-20; the list there is not necessarily complete here, and names
#: it marks Proposed rather than Confirmed may still change). Update this table
#: against the registry rather than against any one package: names in use
#: elsewhere do differ, and the registry is what settles them.
_PLUGIN_NAMES: dict[int, str] = {
    1: "deflate",
    2: "shuffle",
    3: "fletcher32",
    4: "szip",
    5: "nbit",
    6: "scaleoffset",
    257: "hzip-silo",
    258: "fpzip-silo",
    305: "lzo",
    307: "bzip2",
    32000: "lzf",
    32001: "blosc",
    32002: "mafisc",
    32003: "snappy",
    32004: "lz4",
    32005: "apax",
    32006: "cbf",
    32007: "jpeg-xr",
    32008: "bitshuffle",
    32009: "spdp",
    32010: "lpc-rice",
    32011: "ccsds-123",
    32012: "jpeg-ls",
    32013: "zfp",
    32014: "fpzip",
    32015: "zstd",
    32016: "b3d",
    32017: "sz",
    32018: "fcidecomp",
    32019: "jpeg",
    32020: "vbz",
    32021: "fapec",
    32022: "bitgroom",
    32023: "granular-bitround",
    32024: "sz3",
    32025: "delta-rice",
    32026: "blosc2",
    32027: "flac",
    32028: "sperr",
    32029: "terse-prolix",
    32030: "ffmpeg",
    32031: "jpeg2000",
    32032: "bitround",
}

_PLUGIN_IDS: dict[str, int] = {name: pid for pid, name in _PLUGIN_NAMES.items()}


def plugin_name(plugin_id: int) -> str:
    """The canonical name of a filter plugin.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    plugin_id:
        A filter plugin identifier. One the registry does not name answers
        ``"plugin_<id>"``, which is still something to print and to search for.
    """
    return _PLUGIN_NAMES.get(int(plugin_id), f"plugin_{int(plugin_id)}")


@dataclass(frozen=True)
class Filter:
    """One entry of a filter pipeline.

    Parameters
    ----------
    plugin_id:
        The registered HDF5 filter plugin identifier. A filter plugin is the
        piece of software that connects the HDF5 library to the code that
        actually filters a chunk's bytes.
    cd_values:
        Client data (the filter's unsigned-int parameters), in order.
    optional:
        If True, HDF5 may skip the filter for a chunk it cannot process instead
        of failing the write (the ``H5Z_FLAG_OPTIONAL`` flag).
    name:
        Human-readable label (informational only).
    """

    plugin_id: int
    cd_values: tuple[int, ...] = ()
    optional: bool = False
    name: str = ""

    def __post_init__(self) -> None:
        """Refuse an identifier no filter plugin could have.

        Asking HDF5 anything about an out-of-range identifier is an error, so
        catching it here keeps every later question — is it available, can it
        write — answerable.

        Raises
        ------
        FilterError
            If ``plugin_id`` falls outside the range HDF5 accepts.
        """
        if not 0 <= self.plugin_id <= _FILTER_MAX:
            raise FilterError(
                f"a filter plugin id must be in 0..{_FILTER_MAX}, got {self.plugin_id}"
            )

    def __repr__(self) -> str:
        """The filter as its name and ``cd_values[]`` data.

        The generated dataclass form names every field and runs long, which
        made a pipeline of three filters unreadable in a notebook. Client data
        is printed whole and undecoded: a plugin adds values of its own to what
        it was given, and which are which is not something to guess at.
        """
        args = ", ".join(str(v) for v in self.cd_values)
        label = self.name or plugin_name(self.plugin_id)
        return f"{label}({args})" if args else label

    @property
    def flags(self) -> int:
        """The HDF5 filter flags for this entry."""
        return _FLAG_OPTIONAL if self.optional else 0

    @property
    def available(self) -> bool:
        """Whether this plugin is registered with the HDF5 library right now.

        A plugin has to be installed and loadable for its filter to run. One
        that is not stays absent for this process only, so a column written
        with it elsewhere is still perfectly good — it just cannot be filtered
        or unfiltered here.

        .. versionadded:: 0.5.0
        """
        return bool(h5z.filter_avail(self.plugin_id))

    def _capability(self, bit: int) -> bool:
        """Whether the library reports a capability bit for this plugin.

        Parameters
        ----------
        bit:
            One of HDF5's filter-configuration flags. An unregistered plugin
            reports nothing at all — asking about it raises — so it answers
            False here rather than propagating that.
        """
        if not self.available:
            return False
        return bool(h5z.get_filter_info(self.plugin_id) & bit)

    @property
    def can_encode(self) -> bool:
        """Whether this filter can transform data on its way into a file.

        A plugin may ship able to read what it wrote elsewhere but not to write
        anything itself; szip is the one usually built that way.

        .. versionadded:: 0.5.0
        """
        return self._capability(_CONFIG_ENCODE)

    @property
    def can_decode(self) -> bool:
        """Whether this filter can restore data on its way out of a file.

        .. versionadded:: 0.5.0
        """
        return self._capability(_CONFIG_DECODE)


# --------------------------------------------------------------------------- #
# Built-in filter constructors
# --------------------------------------------------------------------------- #
def Deflate(level: int = 4) -> Filter:
    """The built-in deflate compression filter (HDF5's ``H5Z_FILTER_DEFLATE``).

    Parameters
    ----------
    level:
        Compression level, ``0``–``9`` (default ``4``).

    Raises
    ------
    FilterError
        If *level* is outside ``0``–``9``.
    """
    if not 0 <= level <= 9:
        raise FilterError(f"deflate level must be in 0..9, got {level}")
    return Filter(FILTER_DEFLATE, (int(level),), name="deflate")


def Shuffle() -> Filter:
    """The built-in byte-shuffle filter."""
    return Filter(FILTER_SHUFFLE, (), name="shuffle")


def Fletcher32() -> Filter:
    """The built-in Fletcher-32 checksum filter."""
    return Filter(FILTER_FLETCHER32, (), name="fletcher32")


def from_name(name: str, *cd_values: int, optional: bool = False) -> Filter:
    """A filter, named by the plugin that implements it.

    .. versionadded:: 0.5.0

    Parameters
    ----------
    name:
        A canonical plugin name, such as ``"zstd"``. The registry treats these
        names as case-sensitive and writes them in lower case, so they are
        matched exactly here rather than folded.
    cd_values:
        Client data for the plugin, in order. Leave them out to let the plugin
        choose its own defaults.
    optional:
        If True, HDF5 may skip the filter for a chunk it cannot process instead
        of failing the write.

    Raises
    ------
    FilterError
        If *name* is not a plugin name the registry knows.
    """
    try:
        plugin_id = _PLUGIN_IDS[name]
    except KeyError:
        raise FilterError(
            f"{name!r} is not a known filter plugin name; names are lower case, "
            "and h5col.filters.plugin_name() gives the one for an identifier"
        ) from None
    return Filter(
        plugin_id, tuple(int(v) for v in cd_values), optional=optional, name=name
    )


def from_hdf5plugin(obj: Any) -> Filter:
    """Adapt an ``hdf5plugin`` filter instance to a :class:`Filter`.

    ``hdf5plugin`` filter objects behave like mappings of h5py create_dataset
    keyword arguments (``compression`` = filter id, ``compression_opts`` =
    client data) and expose a ``filter_id`` attribute.

    Parameters
    ----------
    obj:
        An ``hdf5plugin`` filter instance such as ``hdf5plugin.Zstd()``.
        Anything else that converts to such a mapping and carries a filter id
        also works; the class itself is not required.

    Raises
    ------
    FilterError
        If *obj* cannot be interpreted as an ``hdf5plugin`` filter or carries no
        filter id.
    """
    try:
        mapping = dict(obj)
    except (TypeError, ValueError) as exc:
        raise FilterError(f"cannot interpret {obj!r} as an hdf5plugin filter") from exc
    fid = mapping.get("compression", getattr(obj, "filter_id", None))
    if fid is None:
        raise FilterError(f"{obj!r} has no filter id")
    opts = mapping.get("compression_opts") or ()
    return Filter(
        int(fid),
        tuple(int(x) for x in opts),
        name=type(obj).__name__.lower(),
    )


def _cannot_write(f: Filter) -> str:
    """Explain why *f* cannot filter data on the way into a file.

    Parameters
    ----------
    f:
        A filter whose plugin is either absent or present without an encoder.
        The two call for different fixes, so they are worded differently.
    """
    label = f"{f.name!r} " if f.name else ""
    reason = (
        "is registered without an encoder"
        if f.available
        else "is not registered with the HDF5 library here"
    )
    return (
        f"filter plugin {label}(id {f.plugin_id}) {reason}, so it cannot write. "
        "Install the plugin, or mark the filter optional to have HDF5 skip it."
    )


def _coerce(obj: Any) -> Filter:
    """Return *obj* as a :class:`Filter`, adapting an ``hdf5plugin`` filter.

    Parameters
    ----------
    obj:
        One pipeline entry. A :class:`Filter` is returned unchanged. A string
        is a plugin name, taken as that filter with no client data, through
        :func:`from_name`. An ``hdf5plugin`` filter instance goes through
        :func:`from_hdf5plugin`; it is recognized by having a ``filter_id``
        attribute, or by being mapping-like (having ``keys``) with a
        ``compression`` key. Anything else raises :class:`FilterError`.
    """
    if isinstance(obj, Filter):
        return obj
    if isinstance(obj, str):
        return from_name(obj)
    # hdf5plugin filter instance (mapping-like with a filter id).
    if hasattr(obj, "filter_id") or (hasattr(obj, "keys") and "compression" in obj):
        return from_hdf5plugin(obj)
    raise FilterError(f"cannot interpret {obj!r} as a filter")


@dataclass(frozen=True)
class FilterPipeline(Sequence[Filter]):
    """An ordered, immutable sequence of :class:`Filter` entries.

    Accepts :class:`Filter` instances and ``hdf5plugin`` filter objects, adapting
    the latter automatically.

    Raises
    ------
    FilterError
        If an entry is neither a :class:`Filter` nor an ``hdf5plugin`` filter.
    """

    filters: tuple[Filter, ...] = field(default_factory=tuple)

    def __init__(self, filters: Iterable[Any] = ()) -> None:
        object.__setattr__(self, "filters", tuple(_coerce(f) for f in filters))

    def __repr__(self) -> str:
        """The pipeline as its filters in order, ``shuffle(8) | zstd(5)``."""
        if not self.filters:
            return "<h5col.FilterPipeline empty>"
        return "<h5col.FilterPipeline " + " | ".join(repr(f) for f in self) + ">"

    @classmethod
    def from_dcpl(cls, dcpl: Any) -> FilterPipeline:
        """The pipeline recorded in a dataset-creation property list.

        The counterpart to :meth:`apply`, though not its inverse. What comes
        back is what HDF5 stored, which is not always what was handed over: a
        plugin may add client data of its own while the dataset is being
        created. Shuffle records the element size it was applied to, and Blosc2
        records that plus the chunk's size in bytes. For the same reason the
        result describes one particular dataset and is not a template for
        creating another.

        .. versionadded:: 0.5.0

        Parameters
        ----------
        dcpl:
            A dataset-creation property list, left unmodified. One with no
            filters gives an empty pipeline.
        """
        found: list[Filter] = []
        for i in range(dcpl.get_nfilters()):
            plugin_id, flags, cd_values, stored = dcpl.get_filter(i)
            if isinstance(stored, bytes):
                # Written by whoever created the dataset, so not to be trusted
                # to decode cleanly.
                stored = stored.decode("utf-8", errors="replace")
            found.append(
                Filter(
                    int(plugin_id),
                    tuple(int(v) for v in cd_values),
                    optional=bool(flags & _FLAG_OPTIONAL),
                    name=_PLUGIN_NAMES.get(int(plugin_id))
                    or stored
                    or plugin_name(plugin_id),
                )
            )
        return cls(found)

    @classmethod
    def from_dataset(cls, dataset: Any) -> FilterPipeline:
        """The pipeline a dataset was created with.

        .. versionadded:: 0.5.0

        Parameters
        ----------
        dataset:
            Any h5py dataset, not only a H5Col column. An unfiltered or
            contiguous one gives an empty pipeline.
        """
        return cls.from_dcpl(dataset.id.get_create_plist())

    def __getitem__(self, index: Any) -> Any:
        """One filter by position, or a tuple of them for a slice.

        Parameters
        ----------
        index:
            An integer position in pipeline order, or a slice.
        """
        return self.filters[index]

    def __len__(self) -> int:
        return len(self.filters)

    def __iter__(self) -> Iterator[Filter]:
        return iter(self.filters)

    def apply(self, dcpl: Any) -> None:
        """Add every filter, in order, to an HDF5 dataset-creation property list.

        .. versionchanged:: 0.5.0
           A mandatory filter that cannot write in this process is refused here,
           rather than failing later inside HDF5 with a message that does not
           say which filter or what to do about it.

        Parameters
        ----------
        dcpl:
            A dataset-creation property list, modified in place. Declaration
            order is pipeline order, so filters are added exactly as listed.

        Raises
        ------
        FilterError
            If a filter this process cannot run is mandatory. An optional one
            is allowed through: HDF5 skips a filter it cannot apply, and the
            data is written without it.
        """
        for f in self.filters:
            if not f.optional and not f.can_encode:
                raise FilterError(_cannot_write(f))
            dcpl.set_filter(f.plugin_id, f.flags, f.cd_values)

    def to_h5py_kwargs(self) -> dict[str, Any]:
        """Map the pipeline to h5py high-level ``create_dataset`` keyword arguments.

        .. deprecated:: 0.5.0
           H5Col builds every column from a dataset-creation property list, so
           this is no longer part of writing a table. It stays for the moment
           as a convenience for code calling h5py's ``create_dataset``
           directly, and will be removed in a later release. Use :meth:`apply`
           instead.

        The builtin shuffle and fletcher32 filters map to their boolean
        keywords, and the single remaining compressor maps to ``compression``
        and ``compression_opts``.

        What this mapping cannot express is a fair summary of why H5Col stopped
        using it: h5py's keywords hold one compressor, in an order h5py chooses,
        with flags h5py chooses. :meth:`apply` has none of those limits.

        Raises :class:`FilterError` if the pipeline needs more than one
        compressor filter, which the high-level API cannot express (combine them
        into a Blosc/Blosc2 meta-compressor, or drive the low-level DCPL via
        :meth:`apply`).
        """
        warnings.warn(
            "FilterPipeline.to_h5py_kwargs() is deprecated and will be removed "
            "in a later release; use FilterPipeline.apply() on a "
            "dataset-creation property list instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        kwargs: dict[str, Any] = {}
        compressors: list[Filter] = []
        for f in self.filters:
            if f.plugin_id == FILTER_SHUFFLE:
                kwargs["shuffle"] = True
            elif f.plugin_id == FILTER_FLETCHER32:
                kwargs["fletcher32"] = True
            else:
                compressors.append(f)
        if len(compressors) > 1:
            names = [c.name or c.plugin_id for c in compressors]
            raise FilterError(
                "h5py's high-level dataset API supports only one compressor "
                f"filter; this pipeline has {len(compressors)}: {names}"
            )
        if compressors:
            c = compressors[0]
            if c.plugin_id == FILTER_DEFLATE:
                kwargs["compression"] = "gzip"  # h5py's spelling for deflate
                kwargs["compression_opts"] = int(c.cd_values[0]) if c.cd_values else 4
            else:
                kwargs["compression"] = c.plugin_id
                kwargs["compression_opts"] = c.cd_values or None
        return kwargs
