"""Builders: how a kind of search index is built, kept up to date and checked.

Every search index has the same outer form, whatever its kind. It is a dataset
in the table's ``SEARCH_INDEXES`` group with a ``KIND`` attribute and the two
validity tokens, it may have accompanying datasets beside it, and the column
it describes lists it in ``SEARCH_INDEX_LIST``. What differs from one kind to
the next is the content: what the index records and how that is worked out
from the column.

A builder supplies that content for one kind and nothing else. h5col takes
care of the outer form for every kind alike: it checks the names, creates
``GENERATION`` and ``SEARCH_INDEXES``, writes ``KIND``, ``description`` and
the tokens in the order the convention requires, links the index from its
column, and cleans up after a failure. H5Col's own kinds are built this way
too, so a specification layered on H5Col gets exactly the same mechanism for
its kinds once it registers a builder for each of them with
:func:`register_index_builder`.

.. versionadded:: 0.6.0
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

import h5py
import numpy as np
from h5py import h5d, h5p, h5s, h5t

from . import layers, references
from .exceptions import ReservedNameError, SchemaError
from .reserved import (
    ATTR_KIND,
    COLUMN_ANNOTATION_NAMES,
    GROUP_SEARCH_INDEXES,
    RESERVED_ATTRIBUTE_NAMES,
    is_valid_link_name,
    validate_index_dataset_name,
)
from .strings import FixedString

if TYPE_CHECKING:
    from .filters import FilterPipeline
    from .searchindex import SearchIndex

_BUILD = "build"
_MAINTAIN = "maintain"
_VALIDATE = "validate"


# --------------------------------------------------------------------------- #
# Creating the datasets of an index
# --------------------------------------------------------------------------- #
def _whole(value: Any, what: str) -> int:
    """*value* as a plain int, refusing booleans, fractions and other types."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise SchemaError(f"{what} must be a whole number, got {value!r}")
    return int(value)


def _create_anonymous(
    group: Any,
    shape: tuple[int, ...],
    dtype: Any,
    *,
    like: Any,
    maxshape: tuple[int | None, ...] | None,
    chunks: tuple[int, ...] | None,
    fill_value: Any,
    filters: FilterPipeline | None,
) -> Any:
    """Create a dataset with no name yet, chunked so that it can grow.

    An unnamed dataset is reachable from nothing in the file, so a build that
    fails, or a process that dies, before h5col links it leaves nothing
    behind. HDF5 frees it when its last identifier closes.
    """
    from .datasets import _fill_array
    from .indexes import INDEX_CHUNK_BYTES

    shape = tuple(_whole(n, "a dimension of shape") for n in shape)
    if not shape or any(n < 0 for n in shape):
        raise SchemaError(
            f"an index dataset needs a shape of rank 1 or more with no "
            f"negative dimension, got {shape!r}"
        )
    if (dtype is None) == (like is None):
        raise SchemaError("give exactly one of dtype and like")
    if like is not None:
        # The HDF5 datatype itself, so the character set of a string and the
        # members of an enum come across exactly, not just their NumPy view.
        tid = like.id.get_type()
        np_dtype = like.dtype
    else:
        np_dtype = np.dtype(dtype)
        tid = h5t.py_create(np_dtype, logical=True)

    if maxshape is None:
        dims_max: tuple[int, ...] = (h5s.UNLIMITED,) * len(shape)
    else:
        if len(maxshape) != len(shape):
            raise SchemaError(
                f"maxshape {maxshape!r} does not have the rank of shape {shape!r}"
            )
        dims_max = tuple(
            h5s.UNLIMITED if m is None else _whole(m, "a dimension of maxshape")
            for m in maxshape
        )
        for n, m in zip(shape, dims_max, strict=True):
            if m != h5s.UNLIMITED and m < n:
                raise SchemaError(
                    f"maxshape {maxshape!r} is smaller than shape {shape!r}"
                )

    if any(m == 0 for m in dims_max):
        raise SchemaError(
            f"maxshape {maxshape!r} has a dimension of 0, which a chunked "
            "dataset cannot have"
        )
    if chunks is None:
        if len(shape) != 1:
            raise SchemaError(
                "a dataset of rank 2 or more needs an explicit chunk shape"
            )
        chunk: tuple[int, ...] = (
            max(1, INDEX_CHUNK_BYTES // max(1, np_dtype.itemsize)),
        )
        if dims_max[0] != h5s.UNLIMITED:
            chunk = (min(chunk[0], dims_max[0]),)
    else:
        chunk = tuple(_whole(c, "a chunk dimension") for c in chunks)
        if len(chunk) != len(shape) or any(c < 1 for c in chunk):
            raise SchemaError(
                f"chunks {chunks!r} must give a positive length for each of the "
                f"{len(shape)} dimensions"
            )
        for c, m in zip(chunk, dims_max, strict=True):
            if m != h5s.UNLIMITED and c > m:
                raise SchemaError(
                    f"chunks {chunks!r} are larger than the fixed maxshape {maxshape!r}"
                )

    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_chunk(chunk)
    if fill_value is not None:
        dcpl.set_fill_value(_fill_array(fill_value, np_dtype))
    if filters is not None:
        filters.apply(dcpl)  # keeps the declared order and each optional flag
    space = h5s.create_simple(shape, dims_max)
    dsid = h5d.create(group.id, None, tid, space, dcpl=dcpl)
    return h5py.Dataset(dsid)


def _refuse_long_strings(dtype: np.dtype, values: Any) -> None:
    """Raise if a fixed-length string inside *dtype* would be cut short.

    HDF5 shortens a string that is too long for its fixed-length field without
    a word, also when the field is a member of a compound datatype or the base
    of an array datatype. Each such string is put through h5col's encoding,
    which raises instead.
    """
    if FixedString.is_fixed_string(dtype):
        FixedString.from_dtype(dtype).encode(values)
        return
    if dtype.subdtype is not None:
        _refuse_long_strings(dtype.subdtype[0], values)
        return
    if dtype.names:
        arr = np.asarray(values)
        if arr.dtype.names is None:
            return
        for name in dtype.names:
            if name in arr.dtype.names:
                _refuse_long_strings(dtype[name], arr[name])


def _check_link_attribute(attr: Any) -> str:
    """The name of a reference attribute a builder writes, if it may write it."""
    if not isinstance(attr, str) or not is_valid_link_name(attr):
        raise SchemaError(f"{attr!r} is not a valid attribute name")
    if attr in RESERVED_ATTRIBUTE_NAMES or attr in COLUMN_ANNOTATION_NAMES:
        raise ReservedNameError(
            f"{attr!r} is an attribute name H5Col gives a meaning of its own; "
            "an index of another kind cannot use it to point at its datasets"
        )
    return attr


# --------------------------------------------------------------------------- #
# The site of one index
# --------------------------------------------------------------------------- #
class IndexSite:
    """Everything a builder needs to know about one index, as h5col hands it over.

    h5col makes one of these for every index it builds, maintains or checks,
    and passes it to the builder's methods. It says which table and column the
    index belongs to and how many rows the content has to describe, and while
    an index is being built it is also how the builder creates the index's
    datasets.

    A builder never creates an instance itself.

    .. versionadded:: 0.6.0
    """

    def __init__(
        self,
        *,
        table_group: Any,
        column: Any,
        kind: str,
        nrows: int,
        name: str,
        index: Any = None,
        params: Mapping[str, Any] | None = None,
        mode: str,
    ) -> None:
        self._table_group = table_group
        self._column = column
        self._kind = kind
        self._nrows = nrows
        self._name = name
        self._index = index
        self._params = MappingProxyType(dict(params or {}))
        self._mode = mode
        # Accompanying datasets created during a build, by name, in order.
        self._accompanying: dict[str, Any] = {}

    # -- what the index is about -------------------------------------------- #
    @property
    def table_group(self) -> Any:
        """The table's HDF5 group."""
        return self._table_group

    @property
    def column(self) -> Any:
        """The column the index describes.

        Either a column dataset or a top-level list column group. The second
        happens only for a kind its specification declares for list columns.
        """
        return self._column

    @property
    def kind(self) -> str:
        """The ``KIND`` of the index."""
        return self._kind

    @property
    def nrows(self) -> int:
        """How many rows the content has to describe, rows ``[0, nrows)``.

        This is not always the table's ``NROWS`` attribute. While an append or
        a truncation brings the indexes up to date, the table still says how
        many rows it had before, and *nrows* is the number it is about to
        have. Read the column's rows below this number and no others.
        """
        return self._nrows

    @property
    def name(self) -> str:
        """The name of the index dataset in ``SEARCH_INDEXES``."""
        return self._name

    @property
    def index(self) -> Any:
        """The index dataset, or None while building, until it is created."""
        return self._index

    @property
    def params(self) -> Mapping[str, Any]:
        """The settings the index was asked to be built with.

        They are given to :meth:`h5col.Table.add_search_index` as ``params``,
        and are empty when the index is being maintained or checked. Anything
        a later rebuild needs to know has to be stored on the index when it is
        created, usually as attributes, and read back from :attr:`index`.
        """
        return self._params

    # -- creating datasets (while building) ---------------------------------- #
    def _require_build(self, what: str) -> None:
        if self._mode != _BUILD:
            raise SchemaError(f"{what} is only possible while an index is being built")

    def _taken(self, name: str) -> bool:
        """Whether *name* is taken in ``SEARCH_INDEXES`` or by this build."""
        if name == self._name or name in self._accompanying:
            return True
        si_group = self._table_group.get(GROUP_SEARCH_INDEXES)
        return isinstance(si_group, h5py.Group) and name in si_group

    def create_index(
        self,
        shape: tuple[int, ...],
        dtype: Any = None,
        *,
        like: Any = None,
        maxshape: tuple[int | None, ...] | None = None,
        chunks: tuple[int, ...] | None = None,
        fill_value: Any = None,
        filters: FilterPipeline | None = None,
    ) -> Any:
        """Create the index dataset. Call it exactly once from ``create``.

        The dataset is created without a name and h5col links it as
        :attr:`name` only once the whole index is complete, so a failure part
        of the way leaves nothing behind in the file.

        Parameters
        ----------
        shape:
            The initial shape, of rank 1 or more.
        dtype:
            The datatype, anything :class:`numpy.dtype` accepts. Give this or
            *like*, not both.
        like:
            A dataset whose HDF5 datatype is copied exactly, such as the
            column, for content that must have "the same datatype as the
            source column".
        maxshape:
            The largest shape it may grow to, with None for an unlimited
            dimension. None, the default, leaves every dimension unlimited,
            which the convention recommends so that appends can extend an
            index in place.
        chunks:
            The chunk shape. A rank-1 dataset may leave it out, and is then
            chunked at about :data:`h5col.indexes.INDEX_CHUNK_BYTES`; a dataset
            of higher rank has to give it.
        fill_value:
            A fill value to store with the dataset, or None for none.
        filters:
            A filter pipeline to apply, or None for an unfiltered dataset.

        Raises
        ------
        SchemaError
            If it is called a second time or outside a build, or if the shape,
            maximum shape or chunk shape does not make sense.
        """
        self._require_build("creating the index dataset")
        if self._index is not None:
            raise SchemaError(f"the index dataset {self._name!r} is already created")
        # Unnamed datasets need no group of their own, so SEARCH_INDEXES is not
        # created until the index is complete.
        self._index = _create_anonymous(
            self._table_group,
            shape,
            dtype,
            like=like,
            maxshape=maxshape,
            chunks=chunks,
            fill_value=fill_value,
            filters=filters,
        )
        return self._index

    def create_accompanying(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: Any = None,
        *,
        like: Any = None,
        maxshape: tuple[int | None, ...] | None = None,
        chunks: tuple[int, ...] | None = None,
        fill_value: Any = None,
        filters: FilterPipeline | None = None,
    ) -> Any:
        """Create an accompanying dataset of the index, to be linked as *name*.

        Like the index itself, it stays unnamed until the whole index is
        complete. Point the index at it with :meth:`link` before ``create``
        returns: an accompanying dataset is recognised as one only through a
        reference from its index, so h5col refuses to link one that the index
        does not point at.

        Parameters
        ----------
        name:
            The name it will have in ``SEARCH_INDEXES``. Like the name of the
            index, it may be neither a name H5Col reserves nor one reserved by
            a specification the table follows, and must not be taken already.
        shape, dtype, like, maxshape, chunks, fill_value, filters:
            As for :meth:`create_index`.

        Raises
        ------
        SchemaError
            Outside a build, if *name* is not a valid link name or is already
            taken, or if the shapes do not make sense.
        ReservedNameError
            If *name* is reserved, as above.
        """
        self._require_build("creating an accompanying dataset")
        validate_index_dataset_name(name, layers.reserved_names(self._table_group))
        if self._taken(name):
            raise SchemaError(f"SEARCH_INDEXES already contains a dataset {name!r}")
        dataset = _create_anonymous(
            self._table_group,
            shape,
            dtype,
            like=like,
            maxshape=maxshape,
            chunks=chunks,
            fill_value=fill_value,
            filters=filters,
        )
        self._accompanying[name] = dataset
        return dataset

    def link(self, attr: str, target: Any) -> None:
        """Point the index at an accompanying dataset through attribute *attr*.

        The attribute holds an HDF5 object reference, the way the convention
        links everything. The specification's own attribute names are the
        natural choice. Refused are the attribute names in H5Col's reserved
        name catalog, such as ``VALUES``, and its descriptive annotations,
        such as ``units`` and ``description``.

        Parameters
        ----------
        attr:
            The name of the attribute written on the index.
        target:
            An accompanying dataset made by :meth:`create_accompanying`.

        Raises
        ------
        SchemaError
            Outside a build, before the index dataset exists, or if *target* is
            not one of this index's accompanying datasets.
        ReservedNameError
            If *attr* is one of the names refused above.
        """
        self._require_build("linking an accompanying dataset")
        if self._index is None:
            raise SchemaError("create the index dataset before linking to it")
        _check_link_attribute(attr)
        if not any(target == ds for ds in self._accompanying.values()):
            raise SchemaError(
                "the target is not an accompanying dataset of this index; create "
                "it with create_accompanying"
            )
        references.write_ref_attr(self._index, attr, target)

    # -- reading the existing index ------------------------------------------ #
    def accompanying(self, attr: str) -> Any:
        """The accompanying dataset the index points at through *attr*, or None.

        None when the attribute is absent, holds something other than a single
        object reference, or points at anything but a dataset without ``KIND``
        in this table's ``SEARCH_INDEXES``. An index in that state cannot be
        maintained, so ``fits`` should answer False.

        Parameters
        ----------
        attr:
            The name of the reference attribute on the index.
        """
        index = self._index
        if index is None or attr not in index.attrs:
            return None
        ref = index.attrs[attr]
        if not isinstance(ref, h5py.h5r.Reference) or references.is_null_ref(ref):
            return None
        for dataset in self._accompanying.values():  # still unnamed while building
            if dataset == index.file[ref]:
                return dataset
        return _accompanying_target(self._table_group, ref)

    # -- writing content ----------------------------------------------------- #
    @staticmethod
    def can_hold(dataset: Any, shape: tuple[int, ...], *, exact: bool = False) -> bool:
        """Whether :meth:`write` can store content of *shape* in *dataset*.

        Parameters
        ----------
        dataset:
            The existing dataset.
        shape:
            The shape of the content.
        exact:
            Whether the dataset has to end up exactly this shape. Use it when
            the extent itself carries meaning, as with a list of values, where
            rows left over from an earlier, longer content would look like
            values. Without it the dataset only has to be at least this large,
            and whatever lies beyond the content is left alone.
        """
        shape = tuple(int(n) for n in shape)
        if len(dataset.shape) != len(shape):
            return False
        wanted = (
            shape
            if exact
            else tuple(
                max(n, have) for n, have in zip(shape, dataset.shape, strict=True)
            )
        )
        if wanted == dataset.shape:
            return True
        if dataset.chunks is None:
            return False
        return all(
            m is None or m >= n for m, n in zip(dataset.maxshape, wanted, strict=True)
        )

    @staticmethod
    def write(dataset: Any, data: Any, *, exact: bool = False) -> None:
        """Write *data* at the start of *dataset*, resizing it as needed.

        The dataset grows when the data does not fit, and with *exact* it is
        also shrunk to the data's shape. Fixed-length strings go through
        h5col's string encoding, which raises on a value that is too long
        instead of cutting it short the way HDF5 would. That includes strings
        that are members of a compound datatype or the base of an array
        datatype. Use this method rather than plain assignment whenever the
        content holds strings, when creating an index as well as updating it.

        Parameters
        ----------
        dataset:
            The existing dataset, which :meth:`can_hold` has accepted.
        data:
            The content to write.
        exact:
            As for :meth:`can_hold`.

        Raises
        ------
        SchemaError
            If the dataset cannot take the content; check with
            :meth:`can_hold` first.
        OversizedStringError
            If a string is longer than the dataset's strings.
        """
        if FixedString.is_fixed_string(dataset.dtype):
            data = FixedString.from_dtype(dataset.dtype).encode(np.asarray(data))
        else:
            data = np.asarray(data)
            _refuse_long_strings(dataset.dtype, data)
        if not IndexSite.can_hold(dataset, data.shape, exact=exact):
            raise SchemaError(
                f"dataset {dataset.name!r} of shape {dataset.shape} cannot hold "
                f"content of shape {data.shape}"
            )
        target = (
            data.shape
            if exact
            else tuple(
                max(n, have) for n, have in zip(data.shape, dataset.shape, strict=True)
            )
        )
        if target != dataset.shape:
            dataset.resize(target)
        if data.size:
            dataset[tuple(slice(0, n) for n in data.shape)] = data


def _accompanying_target(table_group: Any, ref: Any) -> Any:
    """The dataset *ref* points at, if it can be an accompanying dataset; else None.

    Lenient, as every consumer path is: a null or dangling reference, or one to
    an unlinked object, a group, a dataset carrying ``KIND`` or one outside
    this table's ``SEARCH_INDEXES``, all give None.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    ref:
        A single HDF5 object reference.
    """
    from .exceptions import ObjectReferenceError

    if references.is_null_ref(ref):
        return None
    try:
        target = references.resolve(table_group, ref)
    except ObjectReferenceError:
        return None
    si_group = table_group.get(GROUP_SEARCH_INDEXES)
    if (
        not isinstance(target, h5py.Dataset)
        or target.name is None
        or ATTR_KIND in target.attrs
        or si_group is None
        or not isinstance(si_group, h5py.Group)
        or not target.name.startswith(f"{si_group.name}/")
    ):
        return None
    return target


# --------------------------------------------------------------------------- #
# The builder interface
# --------------------------------------------------------------------------- #
class IndexBuilder(abc.ABC):
    """How one kind of search index is built, kept up to date and checked.

    Subclass it for each kind your specification defines, set :attr:`kind`,
    and register an instance with :func:`register_index_builder`. h5col then
    calls its methods whenever an index of that kind is built, maintained or
    validated in a table that follows your specification, and does everything
    else itself: names, ``GENERATION``, ``KIND``, ``description``, the validity
    tokens and their order, linking the index from its column, and cleaning up
    after a failure. None of those may be written by the builder.

    Only :meth:`compute` and :meth:`create` have to be written. A builder with
    nothing more can build indexes but not maintain them: they are left alone,
    to be disabled by the validity check, when rows are appended or removed.
    Add :meth:`fits` and :meth:`update` to keep them up to date, and
    :meth:`validate` to have :meth:`h5col.Table.validate` check their content.

    .. versionadded:: 0.6.0
    """

    #: The ``KIND`` this builder builds.
    kind: ClassVar[str]

    #: The class :attr:`h5col.Table.search_indexes` wraps an index of this kind
    #: in, or None for the plain :class:`h5col.SearchIndex`. It must derive from
    #: :class:`h5col.SearchIndex`, and not from the classes of H5Col's own
    #: kinds.
    wrapper: ClassVar[type[SearchIndex] | None] = None

    def accepts(self, site: IndexSite) -> bool:
        """Whether this kind of index can describe ``site.column``.

        Look at the column's metadata only, never at its values. The default
        accepts a column dataset and refuses a list column; a kind declared
        for list columns has to say which ones it accepts.

        Parameters
        ----------
        site:
            Where the index would be.
        """
        return isinstance(site.column, h5py.Dataset)

    @abc.abstractmethod
    def compute(self, site: IndexSite) -> Any:
        """Work out the content of the index for rows ``[0, site.nrows)``.

        Read only. h5col calls this before it writes anything to the index, so
        a failure here leaves the index as it was. While building, nothing has
        been written to the file at all. During an append or a truncation the
        column data is already written, and an exception stops the operation
        without committing it. The value returned is handed unchanged to
        :meth:`create`, :meth:`fits` and :meth:`update`; h5col never looks
        inside it.

        When an index is being maintained, ``site.params`` is empty and the
        settings it was built with have to be read back from ``site.index``.

        Parameters
        ----------
        site:
            Where the index is or will be.
        """

    @abc.abstractmethod
    def create(self, site: IndexSite, content: Any) -> None:
        """Create the index and write *content* into it.

        Call :meth:`IndexSite.create_index` exactly once, create any
        accompanying datasets with :meth:`IndexSite.create_accompanying` and
        point the index at each of them with :meth:`IndexSite.link`. Write the
        content and the attributes your kind defines. Content holding
        fixed-length strings should be written with :meth:`IndexSite.write`,
        which refuses a string that is too long instead of cutting it short.
        The attribute names in H5Col's reserved name catalog are refused on the
        index and its accompanying datasets.

        Parameters
        ----------
        site:
            Where the index will be.
        content:
            What :meth:`compute` returned.
        """

    def fits(self, site: IndexSite, content: Any) -> bool:
        """Whether :meth:`update` can store *content* in the existing index.

        Read only. Growing or shrinking a dataset is fine, creating or deleting
        one is not. Answer False, too, when the existing datasets hold a
        datatype the content could only be written into with a loss, which
        HDF5 would otherwise do without a word. h5col then leaves the index
        alone, tokens included, and it is disabled by the validity check like
        any index nobody maintains. The default is False.

        Parameters
        ----------
        site:
            Where the existing index is; ``site.index`` is set.
        content:
            What :meth:`compute` returned.
        """
        return False

    def update(self, site: IndexSite, content: Any) -> None:
        """Rewrite the existing index so that it holds *content*.

        Called only after :meth:`fits` said yes. Write in place, resizing as
        needed, and write again any attribute your kind requires: the index
        may have been written by someone else.

        Parameters
        ----------
        site:
            Where the existing index is; ``site.index`` is set.
        content:
            What :meth:`compute` returned.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot update an index")

    def validate(self, site: IndexSite, *, deep: bool) -> None:
        """Check that a valid index describes its column, raising if not.

        Called by :meth:`h5col.Table.validate` for every index of this kind
        that passes the validity check, which is when the convention requires
        its content to describe the column, and only over a column
        :meth:`accepts` accepts. The default checks nothing.

        Parameters
        ----------
        site:
            Where the index is; ``site.index`` is set.
        deep:
            Whether to compare the content with the column's values, which
            costs about as much as building the index. Without it, check only
            what the index's shape and attributes can tell.

        Raises
        ------
        ConformanceError
            If the index does not describe its column.
        """
        return None


# --------------------------------------------------------------------------- #
# Registering builders for a specification's kinds
# --------------------------------------------------------------------------- #
_REGISTRY: dict[tuple[str, str], IndexBuilder] = {}


def _same_builder_class(a: IndexBuilder, b: IndexBuilder) -> bool:
    """True when two builders are the same class, even across a module reload."""
    ta, tb = type(a), type(b)
    return ta is tb or (
        ta.__module__ == tb.__module__ and ta.__qualname__ == tb.__qualname__
    )


def register_index_builder(prefix: str, builder: IndexBuilder) -> None:
    """Register *builder* for one of the kinds the specification *prefix* defines.

    From then on, in a table carrying that specification's marker, an index of
    ``builder.kind`` can be built with :meth:`h5col.Table.add_search_index`,
    is kept up to date by appends and truncations made with
    ``maintain_indexes=True`` and by :meth:`h5col.Table.refresh_indexes`, and
    is checked by :meth:`h5col.Table.validate`.

    Register the specification itself first, with :func:`h5col.register_hep`.
    Registering the same builder again does nothing. Registering another
    instance of the same class replaces the first, which is what happens when
    the module defining it is reloaded.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    prefix:
        The prefix of a registered specification.
    builder:
        The builder, whose ``kind`` must be one of the specification's kinds.

    Raises
    ------
    SchemaError
        If no specification with this prefix is registered, ``builder.kind``
        is not one of its kinds, or the builder or its ``wrapper`` is not of a
        suitable class.
    ReservedNameError
        If a builder of a different class is already registered for the kind.
    """
    from .searchindex import BitmapIndex, ChunkMinMaxIndex, SearchIndex, SortedRowsIndex

    if not isinstance(builder, IndexBuilder):
        raise SchemaError(f"{builder!r} is not an IndexBuilder")
    hep = layers.registered_heps().get(prefix)
    if hep is None:
        raise SchemaError(
            f"no specification with prefix {prefix!r} is registered; register it "
            "with h5col.register_hep first"
        )
    kind = getattr(builder, "kind", None)
    if not isinstance(kind, str) or kind not in hep.kinds:
        raise SchemaError(
            f"{type(builder).__name__}.kind is {kind!r}, which is not one of the "
            f"kinds the {prefix} specification defines"
        )
    wrapper = builder.wrapper
    if wrapper is not None and (
        not isinstance(wrapper, type)
        or not issubclass(wrapper, SearchIndex)
        or issubclass(wrapper, ChunkMinMaxIndex | SortedRowsIndex | BitmapIndex)
    ):
        raise SchemaError(
            f"{type(builder).__name__}.wrapper must derive from h5col.SearchIndex "
            "and not from the class of one of H5Col's own kinds"
        )
    current = _REGISTRY.get((prefix, kind))
    if current is not None and not _same_builder_class(current, builder):
        raise ReservedNameError(
            f"a {type(current).__name__} is already registered for {kind}; "
            f"unregister it before registering a {type(builder).__name__}"
        )
    _REGISTRY[(prefix, kind)] = builder


def unregister_index_builder(prefix: str, kind: str) -> IndexBuilder | None:
    """Forget the builder registered for *kind* of specification *prefix*.

    Indexes of that kind are then left alone, as if h5col knew nothing about
    how to build them. :func:`h5col.layers.unregister_hep` forgets a
    specification's builders along with the specification.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    prefix:
        The specification's prefix.
    kind:
        The kind.

    Returns
    -------
    IndexBuilder or None
        The builder that was registered, or None if there was none.
    """
    return _REGISTRY.pop((prefix, kind), None)


def registered_index_builders() -> dict[tuple[str, str], IndexBuilder]:
    """Every registered builder, keyed by the specification's prefix and the kind.

    .. versionadded:: 0.6.0
    """
    return dict(_REGISTRY)


def _forget_prefix(prefix: str) -> None:
    """Drop every builder of specification *prefix* (for ``unregister_hep``)."""
    for key in [k for k in _REGISTRY if k[0] == prefix]:
        del _REGISTRY[key]


def _layered_builder(table_group: Any, kind: str) -> IndexBuilder | None:
    """The registered builder for a layered *kind* in this table, or None.

    A kind defined by a specification layered on H5Col means something only in
    a table that follows that specification, so the answer is None unless
    exactly one registered specification whose marker the table carries
    defines the kind, and a builder is registered for it.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    table_group:
        The table's HDF5 group.
    kind:
        The ``KIND`` value.
    """
    defining = [hep for hep in layers.active_heps(table_group) if kind in hep.kinds]
    if len(defining) != 1:
        return None
    return _REGISTRY.get((defining[0].prefix, kind))


__all__ = [
    "IndexBuilder",
    "IndexSite",
    "register_index_builder",
    "registered_index_builders",
    "unregister_index_builder",
]
