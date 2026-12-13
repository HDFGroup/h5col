# Specifications layered on H5Col

H5Col describes how to store a table in HDF5. Another specification can build
on that and give the same table groups meaning of its own — a particular set
of attributes, a group it expects to find, a new kind of search index. Such a
specification is called *layered*, and H5Col sets out how one declares itself
so that two of them never collide and a table that follows neither is
unaffected by both.

`h5col` implements that framework, and no particular specification built on
it.

The convention calls these documents HEPs, which is why the API spells them
that way: `LayeredHEP`, `register_hep`, `Table.layered_heps`.

## How a table says what it follows

A table group carries a *marker attribute* named `<PREFIX>_VERSION`, a scalar
ASCII string whose value is the revision of that specification the table
follows. A table following two of them carries two markers.

The marker is the whole mechanism. A name that a layered specification defines
is reserved inside a table group carrying its marker, and is an ordinary
producer name anywhere else. So two specifications may each define a `SCALE`
attribute without ambiguity, and your own column called `SCALE` stays legal in
a table that follows neither.

{attr}`Table.layered_heps <h5col.Table.layered_heps>` reports what a table
claims:

```python
>>> table.layered_heps
{'EXAMPLE': '1.0'}
```

It reports every marker, including ones `h5col` has never heard of. Being able
to list what a table follows without knowing any of them in advance is exactly
what the marker is for. {meth}`~h5col.Table.info` shows the same thing:

```python
>>> table.info()
h5col.Table '/measurements'  nrows=20,000  version=1.0
also follows: EXAMPLE 1.0
...
```

## Describing one to h5col

Reading a marker is one thing; acting on it is another. To have `h5col` apply
a specification's scoping, describe it with {class}`~h5col.LayeredHEP` and
register it:

```python
from h5col import LayeredHEP, register_hep

EXAMPLE = LayeredHEP(
    prefix="EXAMPLE",
    attribute_names={"EXAMPLE_SCALE", "example_detail"},
    group_names={"EXAMPLE_SIDECAR"},
    member_names={"EXAMPLE_RANGES"},
    kinds={"EXAMPLE_SKETCH", "EXAMPLE_SUMMARY"},
    list_column_kinds={"EXAMPLE_SKETCH"},
)
register_hep(EXAMPLE)
```

The four name categories say where each name lives: an attribute anywhere in
the table, a group directly under the table group, a member inside a list
column group or another composite, and the `KIND` values its search indexes
carry. `list_column_kinds` is the subset of `kinds` the specification declares
to describe list columns.

Registration lives in the running process. It writes nothing and changes no
file — another program reading the same file sees the same bytes whether or
not it has registered anything. Registering the same description twice does
nothing, so a module may register on import, but a prefix belongs to one
specification: a different description under a prefix already taken raises
{class}`~h5col.ReservedNameError`.

You are telling `h5col` what the specification *claims*, not what it *means*.
Nothing above says what an `EXAMPLE_SKETCH` index records or how to build one —
`h5col` neither knows nor needs to.

## What registering buys you

Two things, in a table that carries the matching marker.

**The names are reserved.** A column or a search-index dataset may not be given
any name the specification defines, and a producer attribute may not be given
one of its `attribute_names`. Either raises {class}`~h5col.ReservedNameError`,
from {meth}`~h5col.Table.create`, {meth}`~h5col.Table.add_column` or
{meth}`~h5col.Table.add_search_index`. The same names are free in a table
without the marker.

Group and member names do not stand in the way of a producer *attribute* of
the same name: attributes and HDF5 links are separate namespaces, so an
attribute called `EXAMPLE_SIDECAR` is fine even where a group of that name is
reserved.

**A list column may carry a search index** of a kind the specification declares
for list columns — `EXAMPLE_SKETCH` above, but not `EXAMPLE_SUMMARY`. The
[next section](#layered-list-column-indexes) covers that.

These checks read the marker off the group as each object is written, so write
the marker **before** you create the columns:

```python
import numpy as np
from h5col import ascii_token_dtype

revision = "1.0"
group.attrs.create(
    "EXAMPLE_VERSION",
    np.array(revision.encode("ascii"), dtype=ascii_token_dtype(revision)),
)
table = Table.create(group, columns)
```

{func}`~h5col.ascii_token_dtype` is what sizes the attribute: a reserved token
is a fixed-length ASCII string one byte longer than its value, leaving room for
the terminator, and that is how H5Col's own `CLASS` and `VERSION` are written.
`attrs.create(name, np.bytes_(b"1.0"))` leaves the byte off and
`attrs[name] = "1.0"` writes a variable-length UTF-8 string instead. Both read
back, but neither matches the way every other reserved token in the file is
spelled.

A marker added afterwards does not reach back: names already written are not
re-checked, and {meth}`~h5col.Table.validate` does not check producer names
against layered specifications either. Writing it first is what gets the names
checked.

## How the names have to be written

H5Col sets out how a layered specification spells things, and
{class}`~h5col.LayeredHEP` checks it when you construct one:

- The prefix and most names are uppercase ASCII with underscores between words.
- The lowercase `snake_case` form is allowed as well, for the per-index
  attributes that use it.
- `KIND` values are uppercase.
- A kind listed for list columns must be one of the specification's own kinds.
- Nothing may take over a name or kind H5Col itself defines. Those keep their
  meaning in every table group, so `CLASS`, `NROWS` and `CHUNK_MINMAX` are not
  available to anyone.

A misspelling or a stray list-column kind raises
{class}`~h5col.SchemaError`; a collision with H5Col's own names raises
{class}`~h5col.ReservedNameError`.

The two spellings above are the only ones allowed, which rules out the
hyphenated and underscore-leading names H5Col borrows from other ecosystems —
`column-order`, `_index`, `encoding-type`. Those spellings are H5Col's own and
are not a pattern to copy.

(layered-list-column-indexes)=
## Search indexes over list columns

None of the four [search-index](indexes.md) kinds H5Col defines says anything
about a [list column](list-columns.md): they describe the values of a rank-1
dataset, and a list column's row value is a list. So a list column carries
`SEARCH_INDEX_LIST` only when the table follows a specification that declares
a kind for list columns, and only for indexes of such a kind.

A group or dataset nested inside a list column may never carry it at all.
Nested objects are part of that column's encoding, not columns of the table.

{meth}`~h5col.Table.validate` checks both, raising
{class}`~h5col.ConformanceError`. {attr}`ListColumn.search_indexes
<h5col.ListColumn.search_indexes>` reports whatever a list column references,
and {meth}`~h5col.Table.info` lists it. `h5col` builds none of them: every kind
it knows how to build describes a column dataset, so
{meth}`~h5col.Table.add_search_index` still refuses a list column, and
{meth}`~h5col.Table.refresh_indexes` leaves one alone rather than rebuilding
it. Using such an index is for whatever implements that specification.

## A marker h5col has not been told about

Nothing has to be registered. A table carrying a marker for a specification
`h5col` knows nothing about reads perfectly well — its layered names are
treated as ordinary producer names, and its kinds are simply unknown, which the
convention says to ignore rather than reject.

That ignorance also buys the file the benefit of the doubt in one place.
Suppose a list column carries an index of some kind `h5col` cannot account for.
If the table carries a marker it has not been told about, the index is
accepted: that specification may well be the one that declares the kind, and
`h5col` should not reject a file on the strength of what it has not been told.

The benefit stops where `h5col` can answer the question for itself. If the kind
belongs to a specification the table follows *and* `h5col` has been told about,
then that specification has already said whether the kind describes a list
column, and its answer settles it. So an `EXAMPLE_SUMMARY` index over a list
column is a conformance error in a table following `EXAMPLE`, whatever else
that table also follows. The convention allows this because a table may carry
several markers only when no two of those specifications define the same kind.

{func}`~h5col.layers.list_column_kinds` and
{func}`~h5col.layers.unregistered_markers` answer the two questions directly
for a given table group.

## What h5col will not do

It will not write a marker attribute. Claiming that a table follows a
specification is a statement about the whole table's contents, and only the
producer of that table is in a position to make it.

It will not interpret anything a layered specification defines beyond the
scoping above. The attributes are yours to read and write, and the indexes are
yours to use.
