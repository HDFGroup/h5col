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
    attribute_names={
        "EXAMPLE_SCALE", "EXAMPLE_DETAIL", "EXAMPLE_EDGES", "example_bins"
    },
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
Nothing above says what an `EXAMPLE_SKETCH` index records or how to build one,
and `h5col` does not need to know. If you want it to build and maintain those
indexes for you, you tell it how separately, with a builder for each kind (see
[search indexes](#search-indexes), below).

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
  attributes that use it. {class}`~h5col.LayeredHEP` cannot tell a per-index
  attribute from any other, so it accepts the lowercase form in every
  category; keeping it to per-index attributes is up to you.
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
and {meth}`~h5col.Table.info` lists it.

Once a builder is registered for such a kind, `h5col` builds these indexes with
{meth}`ListColumn.add_search_index <h5col.ListColumn.add_search_index>` and
keeps them up to date, exactly as it does indexes over column datasets (see
[search indexes](#search-indexes), below). Without a builder, it leaves them
alone. Using such an index to answer a question is for whatever implements
that specification.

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
write_utf8_attr(column.dataset, "EXAMPLE_DETAIL", "sensor housing B")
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

An index of a kind your specification defines has the same outer form as one
of H5Col's own. It is a dataset in the table's `SEARCH_INDEXES` group, it
carries a `KIND` that says what it is and the two validity tokens, any
accompanying datasets sit beside it, and the indexed column lists it in
`SEARCH_INDEX_LIST`. Only the content differs from one kind to the next: what
the index records, and how that is worked out from the column.

So the content is all you have to tell `h5col` about. You write a *builder* for
each of your kinds, a subclass of {class}`~h5col.IndexBuilder`, and register
it. `h5col` then does everything else, for your kinds exactly as for its own:

- it checks the names of the index and of its accompanying datasets against
  H5Col's reserved names and your specification's;
- it creates `GENERATION` and `SEARCH_INDEXES` if the table does not have them
  yet;
- it writes `KIND`, `description` and the validity tokens, in the order the
  convention requires;
- it links the index from the column's `SEARCH_INDEX_LIST`;
- and when something fails, it leaves nothing of the index behind.

Here is a builder for the `EXAMPLE_SUMMARY` kind, which in this made-up
specification counts how many of a column's values fall into each of a few
equal bins. The bin edges live in an accompanying dataset, and the number of
bins is a setting chosen when the index is built.

```python
import h5py
import numpy as np
from h5col import IndexBuilder, register_index_builder


class SummaryBuilder(IndexBuilder):
    kind = "EXAMPLE_SUMMARY"

    def accepts(self, site):
        # Floating-point column datasets only.
        column = site.column
        return isinstance(column, h5py.Dataset) and column.dtype.kind == "f"

    def compute(self, site):
        if site.index is None:  # building: the setting comes with the request
            bins = site.params.get("bins", 10)
        else:  # maintaining: read it back from the index
            bins = int(site.index.attrs["example_bins"])
        values = site.column[: site.nrows]
        values = values[~np.isnan(values)]  # a missing row, NaN, has no bin
        counts, edges = np.histogram(values, bins=bins)
        return counts.astype("u8"), edges

    def create(self, site, content):
        counts, edges = content
        index = site.create_index(counts.shape, "u8")
        site.write(index, counts)
        index.attrs["example_bins"] = np.uint64(len(counts))
        edges_ds = site.create_accompanying(f"{site.name}_edges", edges.shape, "f8")
        site.write(edges_ds, edges)
        site.link("EXAMPLE_EDGES", edges_ds)

    def fits(self, site, content):
        counts, edges = content
        edges_ds = site.accompanying("EXAMPLE_EDGES")
        return (
            edges_ds is not None
            and site.can_hold(site.index, counts.shape, exact=True)
            and site.can_hold(edges_ds, edges.shape, exact=True)
        )

    def update(self, site, content):
        counts, edges = content
        site.write(site.index, counts, exact=True)
        site.write(site.accompanying("EXAMPLE_EDGES"), edges, exact=True)


register_index_builder("EXAMPLE", SummaryBuilder())
```

With that registered, a table that follows `EXAMPLE` takes the index like any
other,

```python
table.add_search_index("EXAMPLE_WEIGHTS", "EXAMPLE_SUMMARY", params={"bins": 32})
```

and appends and truncations made with `maintain_indexes=True` keep it up to
date, as does `refresh_indexes()`.

Each method has one job:

- **`accepts`** says whether the kind can describe a given column, judging from
  its metadata alone. The default accepts any column dataset and refuses list
  columns.
- **`compute`** works out the content for rows `[0, site.nrows)`, and only
  reads. `site.nrows` is not always the table's `NROWS`: while an append brings
  the indexes up to date, the table still says how many rows it had, and
  `site.nrows` is how many it is about to have. Whatever `compute` returns is
  handed unchanged to the other methods.
- **`create`** makes the index through the site:
  {meth}`~h5col.IndexSite.create_index` exactly once,
  {meth}`~h5col.IndexSite.create_accompanying` for each accompanying dataset,
  and {meth}`~h5col.IndexSite.link` to point the index at each of them. The
  datasets get their names only once the whole index is complete, so a
  failure, or a crash, part of the way leaves nothing behind. Write the content
  with {meth}`~h5col.IndexSite.write`, as the example does: it refuses a string
  too long for its dataset instead of cutting it short, which plain assignment
  through h5py would do.
- **`fits`** and **`update`** keep an existing index up to date. `fits` only
  looks: it says whether the new content can be written into the datasets that
  are there, growing or shrinking them but creating none. `update` then writes
  it. The site's {meth}`~h5col.IndexSite.can_hold` and
  {meth}`~h5col.IndexSite.write` do the resizing.
- **`validate`**, if you write it, is called by {meth}`~h5col.Table.validate`
  for every valid index of your kind. It raises {class}`~h5col.ConformanceError`
  when the index does not describe its column, and with `deep=True` it may
  compare the content with the column's values.

Only `compute` and `create` are required. A builder without `fits` and `update`
builds indexes but does not maintain them: an append leaves them alone, to be
disabled by the validity check like any index nobody maintains.

Settings given as `params` reach `compute` and `create` when the index is
built, and nowhere else. Anything a later rebuild needs to know has to be
stored on the index, as `example_bins` is above. It is spelled in lowercase
because the convention writes a setting private to one kind of index that way.

A builder is used only in a table that follows your specification, as its
marker says, and only while your specification is registered. So register the
specification first; {func}`~h5col.layers.unregister_hep` forgets its builders
along with it. To give your kind its own read-side class, set the builder's
`wrapper` to a subclass of {class}`~h5col.SearchIndex`, and
{attr}`Table.search_indexes <h5col.Table.search_indexes>` will hand out
instances of it.

For a kind you declare for list columns, write `accepts` to say yes to a list
column group, and read whatever members of the group the kind needs, such as
its `OFFSETS`. The index is then built with {meth}`ListColumn.add_search_index
<h5col.ListColumn.add_search_index>`.

If a builder raises an exception while an append is bringing the indexes up to
date, the append stops and commits nothing. Every index it had already started
on is given tokens that can never pass, and every other index stays as valid
as it was.

#### Accompanying datasets

A dataset without `KIND` in `SEARCH_INDEXES` is allowed only as an accompanying
dataset of some index, and the index says so with an object reference. `h5col`
accepts any object-reference attribute on an index of your kind for this,
holding a single reference or a 1-D array of them, so you can name the link as
your specification likes. The natural choice is one of its own attribute
names, like `EXAMPLE_EDGES` above.

A link attribute may not be a name from H5Col's reserved name catalog, such as
`VALUES`, which is how a `BITMAP` index points at its values, nor one of H5Col's
descriptive annotations, such as `units`. For any other attribute your builder
writes on the index or its accompanying datasets, h5col refuses the catalog
names, since those keep their meaning in every table.
{func}`~h5col.indexes.accompanying_datasets` lists what an index points at.

#### Without a builder

You can also put an index together yourself:

1. Create its dataset in `SEARCH_INDEXES`, with
   {func}`~h5col.datasets.create_column_dataset` for a rank-1 dataset or with
   h5py, and write `KIND` with {func}`~h5col.attrs.write_ascii_token_attr`.
   A table without indexes has no `SEARCH_INDEXES` group yet, so create it
   first with `table.group.require_group("SEARCH_INDEXES")`. Nothing on this
   path checks the dataset's name, so check it yourself with
   `reserved.validate_index_dataset_name(name, layers.reserved_names(table.group))`.
   Given the name alone, {func}`~h5col.reserved.validate_index_dataset_name`
   checks only H5Col's own reserved names.
2. Write the content.
3. Only then call {func}`~h5col.indexes.mark_index_current`, which gives the
   index the tokens of the table's current state. Writing the tokens before the
   content would let a half-written index pass the validity check.
4. Add it to the column's `SEARCH_INDEX_LIST` with
   {func}`~h5col.indexes.link_index`.

H5Col chunks its own index datasets at a fixed 64 KiB, far smaller than its
columns, because several of them grow with the number of chunks in the column
rather than with its rows. Pass `default_chunk_bytes=indexes.INDEX_CHUNK_BYTES`
to `create_column_dataset` to size yours the same way.
{meth}`~h5col.IndexSite.create_index` already does.

`h5col` cannot maintain an index it has no builder for, so an append or a
truncation leaves such an index to go stale.

### Datasets that are not columns

{func}`~h5col.datasets.create_column_dataset` is what `Table.create` and
`add_column` use to build every column. Call it yourself for a growable rank-1
dataset that is not one of the table's columns. A dataset inside a group your
specification defines, or the dataset of an index you put together without a
builder, as above.

## What h5col will not do

It will not write a marker attribute. Claiming that a table follows a
specification is a statement about the whole table's contents, and only the
producer of that table is in a position to make it.

It will not interpret anything a layered specification defines beyond the
scoping above and the builders you give it. The attributes are yours to read
and write. `h5col` builds, maintains and checks your indexes through your
builders, but its queries use only H5Col's own kinds, so answering questions
with yours is up to your implementation.
