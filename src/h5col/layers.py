"""Specifications layered on top of H5Col, and the names they bring with them.

Another specification may give H5Col table groups additional meaning. Such
conventions are called *layered*. This module enables these conventions to
declare: a *marker attribute* on the table group, named ``<PREFIX>_VERSION``,
whose value is the revision of that specification the table follows.

The marker decides what the layered names mean. A name a layered convention
defines is reserved inside a table group carrying its marker and is an ordinary
producer name anywhere else, so two of them may define the same name without
ambiguity, and a table that follows none of them is unaffected by all of them.

Describing a layered specification to h5col with :func:`register_hep` is what
lets h5col act on that scoping: whose names are reserved in a given table, what
each of them may be used for there, which search-index kinds are meaningful
there, and which of those kinds may describe a list column. Nothing has to be
registered — a table carrying a marker h5col knows nothing about still reads,
and its layered names and kinds are simply left alone.

h5col neither writes a marker attribute nor interprets anything a layered
specification defines beyond the scoping above. It implements the framework, not
any particular specification built on it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .attrs import (
    read_str_attr,
)
from .exceptions import ReservedNameError, SchemaError
from .reserved import (
    COLUMN_ANNOTATION_NAMES,
    RESERVED_ATTRIBUTE_NAMES,
    RESERVED_GROUP_NAMES,
    RESERVED_MEMBER_NAMES,
    SEARCH_INDEX_KINDS,
)

#: The suffix that marks a table group as following a layered specification.
#: Everything before it is that specification's prefix.
_MARKER_SUFFIX = "_VERSION"

# Naming rule 1: uppercase ASCII, underscores only as word separators.
_UPPERCASE_NAME = re.compile(r"^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*$")
# Naming rule 5: the lowercase snake_case form used for per-index attributes.
_LOWERCASE_NAME = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")

_HEP001_NAMES = RESERVED_GROUP_NAMES | RESERVED_MEMBER_NAMES | RESERVED_ATTRIBUTE_NAMES

#: Registered layered specifications, keyed by prefix.
_REGISTERED: dict[str, LayeredHEP] = {}


def _follows_naming_rules(name: object) -> bool:
    """Whether *name* is written the way a layered name has to be.

    Parameters
    ----------
    name:
        A candidate name. Uppercase with underscores is the usual form; the
        lowercase form the convention allows for per-index attributes is
        accepted too. Mixed case, leading or doubled underscores, hyphens and
        anything non-ASCII are not, which rules out the hyphenated and
        underscore-leading spellings H5Col carries from other ecosystems, such
        as ``column-order`` and ``_index``.
    """
    if not isinstance(name, str):
        return False
    return bool(_UPPERCASE_NAME.match(name) or _LOWERCASE_NAME.match(name))


def _is_scalar_string(value: Any) -> bool:
    """Whether an attribute's stored value is a scalar string.

    A marker attribute is specified as one, and nothing else is a marker. The
    check is on what the file holds rather than on what it can be turned into:
    reading an integer attribute as text would invent a revision number for a
    specification the table never claimed to follow.

    Parameters
    ----------
    value:
        An attribute value, as h5py read it.
    """
    if isinstance(value, np.ndarray):
        if value.shape != ():
            return False
        value = value[()]
    return isinstance(value, (str, bytes))


@dataclass(frozen=True)
class LayeredHEP:
    """A specification layered on top of H5Col, described to h5col.

    Describing one is how h5col learns to scope it: which names it reserves,
    which search-index kinds it defines, and which of those kinds say something
    about a list column. h5col does not implement any of what the
    specification means by them.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    prefix:
        The specification's own prefix, uppercase, from which its marker
        attribute name is built. A table group carrying
        ``<prefix>_VERSION`` follows that specification.
    attribute_names:
        Attribute names the specification defines, on the table group or on
        anything below it.
    column_names:
        Names of columns it defines in a table group. A column of that name,
        of any type, is the use the specification assigns the name, so in a
        table that follows the specification h5col accepts it as a column and
        refuses it as the name of a search-index dataset. An attribute of the
        same name is unaffected, since attributes and links are separate
        namespaces.
    group_names:
        Names of groups it defines directly under a table group.
    member_names:
        Names it defines for members of a list column group or of another
        composite.
    kinds:
        ``KIND`` values it defines for search-index datasets.
    list_column_kinds:
        Those of *kinds* the specification declares to describe list columns.
        A list column may carry search indexes only of such a kind, so a
        specification that declares none leaves list columns without indexes.

    Raises
    ------
    SchemaError
        If the prefix, a name, or a kind is not written the way the convention
        requires; if a category is given as a single string rather than a
        collection of names; if *list_column_kinds* names a kind that *kinds*
        does not; or if one name is both a column and a group, which would be
        two links of the same name in the table group.
    ReservedNameError
        If a name or kind is one H5Col has already given a meaning, including
        the descriptive attributes it writes itself, such as ``units`` and
        ``description``. Those keep their meaning in every table group, so a
        layered specification cannot take them over.
    """

    prefix: str
    attribute_names: frozenset[str] = field(default_factory=frozenset)
    column_names: frozenset[str] = field(default_factory=frozenset)
    group_names: frozenset[str] = field(default_factory=frozenset)
    member_names: frozenset[str] = field(default_factory=frozenset)
    kinds: frozenset[str] = field(default_factory=frozenset)
    list_column_kinds: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        """Check the description against the convention's rules for one.

        Raises
        ------
        SchemaError
            If anything is misspelled, or a list-column kind is not a kind.
        ReservedNameError
            If anything collides with a name or kind H5Col already defines.
        """
        if not _UPPERCASE_NAME.match(self.prefix):
            raise SchemaError(
                f"a layered specification's prefix must be uppercase ASCII with "
                f"underscores between words, got {self.prefix!r}"
            )
        # Frozen, so coerce the collections through object.__setattr__ to let
        # callers pass any iterable of names. A lone string is iterable too,
        # and would quietly become a set of its letters.
        for attr in (
            "attribute_names",
            "column_names",
            "group_names",
            "member_names",
            "kinds",
            "list_column_kinds",
        ):
            value = getattr(self, attr)
            if isinstance(value, str | bytes):
                raise SchemaError(
                    f"{self.prefix}: {attr} takes a collection of names, not the "
                    f"single string {value!r}"
                )
            object.__setattr__(self, attr, frozenset(value))

        for label, names in (
            ("attribute name", self.attribute_names),
            ("column name", self.column_names),
            ("group name", self.group_names),
            ("member name", self.member_names),
        ):
            for name in sorted(names, key=repr):
                if not _follows_naming_rules(name):
                    raise SchemaError(
                        f"{self.prefix}: {name!r} is not written the way a "
                        f"layered {label} has to be"
                    )
        for kind in sorted(self.kinds, key=repr):
            if not isinstance(kind, str) or not _UPPERCASE_NAME.match(kind):
                raise SchemaError(
                    f"{self.prefix}: a KIND value must be uppercase ASCII with "
                    f"underscores between words, got {kind!r}"
                )

        stray = self.list_column_kinds - self.kinds
        if stray:
            raise SchemaError(
                f"{self.prefix}: {sorted(stray)} declared for list columns but "
                "not listed among the specification's kinds"
            )

        both = self.column_names & self.group_names
        if both:
            raise SchemaError(
                f"{self.prefix}: {sorted(both)} listed as both a column and a "
                "group, but a table group holds one link of each name"
            )

        taken = (self.names & _HEP001_NAMES) | (
            self.attribute_names & COLUMN_ANNOTATION_NAMES
        )
        if taken:
            raise ReservedNameError(
                f"{self.prefix}: {sorted(taken)} already named by H5Col, which "
                "keeps that meaning in every table group"
            )
        taken_kinds = self.kinds & SEARCH_INDEX_KINDS
        if taken_kinds:
            raise ReservedNameError(
                f"{self.prefix}: {sorted(taken_kinds)} already a H5Col search-index "
                "kind, and no layered specification may redefine one"
            )

    @property
    def marker_attribute(self) -> str:
        """The attribute name that marks a table group as following this.

        .. versionadded:: 0.6.0
        """
        return f"{self.prefix}{_MARKER_SUFFIX}"

    @property
    def names(self) -> frozenset[str]:
        """Every name this specification defines, of whatever sort.

        .. versionadded:: 0.6.0
        """
        return (
            self.attribute_names
            | self.column_names
            | self.group_names
            | self.member_names
        )


def register_hep(hep: LayeredHEP) -> None:
    """Make a layered specification known to h5col.

    Registering the same description twice does nothing, so a module may
    register on import without guarding against being imported again.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    hep:
        The specification to register.

    Raises
    ------
    ReservedNameError
        If a different specification is already registered under the same
        prefix. A prefix belongs to one specification, which is what lets a
        marker attribute say unambiguously which one a table follows.
    """
    existing = _REGISTERED.get(hep.prefix)
    if existing is not None and existing != hep:
        raise ReservedNameError(
            f"a different layered specification is already registered as "
            f"{hep.prefix!r}; a prefix belongs to one specification"
        )
    _REGISTERED[hep.prefix] = hep


def unregister_hep(prefix: str) -> LayeredHEP | None:
    """Forget a layered specification, answering what was registered.

    The builders registered for its search-index kinds are forgotten with it.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    prefix:
        The specification's prefix. One that is not registered answers None
        rather than raising.
    """
    from .indexbuilder import _forget_prefix

    _forget_prefix(prefix)
    return _REGISTERED.pop(prefix, None)


def registered_heps() -> dict[str, LayeredHEP]:
    """Every layered specification h5col knows about, by prefix.

    .. versionadded:: 0.6.0
    """
    return dict(_REGISTERED)


def marker_attributes(group: Any) -> dict[str, str]:
    """The layered specifications a group says it follows, by prefix.

    Reads what the file claims, whether or not h5col knows the specification.
    That is the point of the marker: a tool can list what a table follows
    without knowing any of them in advance.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    group:
        A table group. An attribute whose name ends in the marker suffix but
        which carries no prefix or no scalar string value is not a marker and
        is left out. H5Col's own ``VERSION`` is left out by the same rule,
        having no prefix before the suffix to be a marker for.
    """
    found: dict[str, str] = {}
    for name in group.attrs:
        if not isinstance(name, str) or not name.endswith(_MARKER_SUFFIX):
            continue
        prefix = name[: -len(_MARKER_SUFFIX)]
        if not _UPPERCASE_NAME.match(prefix):
            continue
        if not _is_scalar_string(group.attrs[name]):
            continue
        revision = read_str_attr(group, name)
        if revision is not None:
            found[prefix] = revision
    return found


def active_heps(group: Any) -> tuple[LayeredHEP, ...]:
    """The registered specifications whose marker *group* carries, by prefix.

    These are the ones whose names are reserved in this table group and whose
    search-index kinds are meaningful in it. A marker whose specification is
    not registered is left out: h5col cannot act on what it has not been told
    about, and a table carrying one is none the worse for it.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    group:
        A table group.
    """
    markers = marker_attributes(group)
    return tuple(
        _REGISTERED[prefix] for prefix in sorted(markers) if prefix in _REGISTERED
    )


def reserved_names(group: Any) -> dict[str, str]:
    """Names reserved in ``group`` beyond H5Col's own, by claiming prefix.

    A group carrying no marker, or only markers for specifications h5col has
    not been told about, reserves nothing extra. The names are the producer's
    there, which is what scoping them to the marker is for.

    Every name here is refused as the name of a search-index dataset, since no
    specification defines names for those. A column may take the ones its
    specification defines as columns: :func:`reserved_column_names` leaves
    those out.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    group:
        A table group, or the group one is about to be written into.

    Returns
    -------
    dict
        Each reserved name mapped to the prefix of the specification that
        reserves it. Where two active specifications define the same name, the
        prefix that sorts first is reported.
    """
    claims: dict[str, str] = {}
    for hep in active_heps(group):
        for name in hep.names:
            claims.setdefault(name, hep.prefix)
    return claims


def reserved_column_names(group: Any) -> dict[str, str]:
    """Names a column may not take in ``group`` beyond H5Col's own, by claiming prefix.

    Every name an active specification defines, except where it defines that
    name as a column. There the column is the use the specification assigns
    the name, and writing it is the specification's own business, so the name
    is free for a column of any type. A name one active specification defines
    as a column and another defines as something else stays reserved, claimed
    by the second.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    group:
        A table group, or the group one is about to be written into.
    """
    claims: dict[str, str] = {}
    for hep in active_heps(group):
        for name in hep.names - hep.column_names:
            claims.setdefault(name, hep.prefix)
    return claims


def list_column_kinds(group: Any) -> frozenset[str]:
    """The search-index kinds that may describe a list column in ``group``.

    None of the kinds H5Col itself defines says anything about a list column,
    whose row values are lists rather than single values. So this is empty
    unless the group follows a layered specification that declares kinds for
    them.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    group:
        A table group.
    """
    kinds: set[str] = set()
    for hep in active_heps(group):
        kinds |= hep.list_column_kinds
    return frozenset(kinds)


def unregistered_markers(group: Any) -> frozenset[str]:
    """Prefixes of specifications *group* follows that h5col knows nothing about.

    The marker says the table follows something; with no description of it,
    h5col cannot tell what that specification defines. Where a check would
    otherwise refuse what one of them might well permit, this is the reason to
    accept instead — h5col should not reject a file on the strength of what it
    has not been told.

    .. versionadded:: 0.6.0

    Parameters
    ----------
    group:
        A table group.
    """
    known = {hep.prefix for hep in active_heps(group)}
    return frozenset(marker_attributes(group)) - known
