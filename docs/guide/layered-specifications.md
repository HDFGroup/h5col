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
    column_names={"EXAMPLE_WEIGHTS"},
    group_names={"EXAMPLE_SIDECAR"},
    member_names={"EXAMPLE_RANGES"},
    kinds={"EXAMPLE_SKETCH", "EXAMPLE_SUMMARY"},
    list_column_kinds={"EXAMPLE_SKETCH"},
)
register_hep(EXAMPLE)
```

Each category says what a name is for: an attribute anywhere in the table, a
column of the table, a group directly under the table group, a member inside a
list column group or another composite, and the `KIND` values its search
indexes carry. `list_column_kinds` is the subset of `kinds` the specification
declares to describe list columns.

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

**The names are kept for what the specification defines them for.** The
convention reserves a layered name against every use except the one its
specification gives it. So a column may be called `EXAMPLE_WEIGHTS`, which the
specification defines as a column, but not `EXAMPLE_SCALE` or
`EXAMPLE_SIDECAR`, which it defines as an attribute and a group. A search-index
dataset may take none of the specification's names, since it defines none for
one. A name used where it does not belong raises
{class}`~h5col.ReservedNameError`, from {meth}`~h5col.Table.create`,
{meth}`~h5col.Table.add_column` or {meth}`~h5col.Table.add_search_index`. The
same names are free in a table without the marker.

The specification's attribute names are accepted as attributes, which is what
they are for. That includes the `attributes=` of a column spec, so a column can
be created with them already in place.

Column, group and member names do not stand in the way of an *attribute* of the
same name: attributes and HDF5 links are separate namespaces, so an attribute
called `EXAMPLE_SIDECAR` is fine even where a group of that name is reserved.

**A list column may carry a search index** of a kind the specification declares
for list columns — `EXAMPLE_SKETCH` above, but not `EXAMPLE_SUMMARY`. The
[next section](#layered-list-column-indexes) covers that.

These checks read the marker off the group as each object is written, so write
the marker **before** you create the columns:

```python
from h5col.attrs import write_ascii_token_attr

write_ascii_token_attr(group, "EXAMPLE_VERSION", "1.0")
table = Table.create(group, columns)
```

{func}`~h5col.attrs.write_ascii_token_attr` writes the marker the way H5Col
writes its own `CLASS` and `VERSION`: a fixed-length ASCII string one byte
longer than its value, leaving room for the terminator. The default h5py
approaches miss — `attrs.create(name, np.bytes_(b"1.0"))` leaves the byte
off, and `attrs[name] = "1.0"` writes a variable-length UTF-8 string. Either
reads back, but neither matches the way every other reserved token in the file
is spelled.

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
  available to anyone. Neither can a specification list `units`,
  `units_vocabulary`, `description` or `ordered` among its own attribute names.
  Its columns carry those attributes like any other column does, with the
  meaning H5Col gives them: pass `units=` or `description=` in the column spec.
- One name cannot be both a column and a group, since both would be links of
  that name in the table group.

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

## Writing your specification's own objects

A layered specification puts the same kinds of objects into a table that H5Col
does: columns, search indexes, and attributes. `h5col` gives you the machinery
it uses for its own, so that yours come out the same way.

### Columns

Data your specification adds for each row is a column, like every other column
in the table. It can be of any type `h5col` supports — numeric, boolean,
string, categorical, list, or reference — and you create it the way you create
any column: list it with the others in {meth}`~h5col.Table.create`, or add it
later with {meth}`~h5col.Table.add_column`.

```python
from h5col import ColumnSpec, FilterPipeline, from_name

table.add_column(
    ColumnSpec(
        name="EXAMPLE_WEIGHTS",
        dtype="f4",
        fill_value=float("nan"),
        filters=FilterPipeline(["shuffle", from_name("zstd")]),
    )
)
```

`EXAMPLE_WEIGHTS` is a name the specification defines as a column, in
`column_names`, so `h5col` accepts it here as a column. In a table carrying the
marker it refuses the name for a search-index dataset, as described
[above](#what-registering-buys-you). A column whose name your specification
leaves to the producer needs no such entry.

Going through the table is critically important because a column is more than
its dataset. Besides creating the dataset, `add_column` lists the new column in
the table's `column-order` and grows it to the table's row count, so that every
existing row reads as the fill value. A column dataset made any other way — with
h5py, or with {func}`~h5col.datasets.create_column_dataset` below — is still a
column of the table, but that bookkeeping is then yours to do. Leave it undone
and {meth}`~h5col.Table.validate` reports the table as broken, because the
column is missing from `column-order` or its length differs from the other
columns'.

`add_column` refuses a boolean or a list column once the table has rows, since
neither has a way to mark the rows that came before it as missing. Create
those with the table, in `Table.create`.

### Attributes

{mod}`h5col.attrs` writes and reads each attribute shape H5Col uses, e.g.,
reserved tokens, UTF-8 strings, scalar `uint64` values, the boolean enumeration,
with the datatype H5Col specifies rather than whatever h5py defaults are:

```python
from h5col.attrs import write_utf8_attr

column = table["EXAMPLE_WEIGHTS"]
write_utf8_attr(column.dataset, "example_detail", "sensor housing B")
column.dataset.attrs.create("EXAMPLE_SCALE", 0.1)
```

`EXAMPLE_SCALE` is a plain number, and h5py already stores one of those the
way H5Col expects, so it needs no helper.

A column spec's `attributes=` takes your specification's attribute names too,
so `ColumnSpec(..., attributes={"EXAMPLE_SCALE": 0.1})` creates the column with
the attribute already in place. It writes a `str` as a UTF-8 string and passes
anything else through NumPy. For any other datatype, pass a NumPy value of that datatype or
write the attribute afterwards with {mod}`h5col.attrs`. Objects that have no
`attributes=` to give, such as the table group or an index dataset, get their
attributes from {mod}`h5col.attrs` as well.

### Search indexes

An index your specification defines is a search index like H5Col's own: a
dataset in the table's `SEARCH_INDEXES` group, carrying a `KIND` that says
what it is and the two validity tokens, and listed in the indexed column's
`SEARCH_INDEX_LIST`. {meth}`~h5col.Table.add_search_index` builds only the
kinds H5Col defines, so an index of a kind your specification defines is
yours to put together, from the same parts: its dataset from
{func}`~h5col.datasets.create_column_dataset`, its attributes from
{mod}`h5col.attrs`.

H5Col chunks its own index datasets at a fixed 64 KiB, far smaller than its
columns, because several of them grow with the number of chunks in the column
rather than with its rows. Pass `default_chunk_bytes=indexes.INDEX_CHUNK_BYTES`
when you create yours to size them the same way.

A dataset that accompanies an index carries no `KIND`. h5col recognises one
only when a search index refers to it through an attribute named `VALUES`, the
name H5Col's own `BITMAP` uses; any other dataset without a `KIND` in
`SEARCH_INDEXES` makes {meth}`~h5col.Table.validate` fail. Name the link
`VALUES` and h5col will accept it.

### Datasets that are not columns

{func}`~h5col.datasets.create_column_dataset` is what `Table.create` and
`add_column` use to build every column. Call it yourself for a growable rank-1
dataset that is not one of the table's columns: an index dataset, as above, or
a dataset inside a group your specification defines.

## What h5col will not do

It will not write a marker attribute. Claiming that a table follows a
specification is a statement about the whole table's contents, and only the
producer of that table is in a position to make it.

It will not interpret anything a layered specification defines beyond the
scoping above. The attributes are yours to read and write, and the indexes are
yours to use.
