# Creating datasets

```{eval-rst}
.. py:module:: h5col.datasets

.. versionadded:: 0.6.0
   Previously internal, in a private module.
```

A H5Col column is a rank-1 dataset that grows along its only axis, chunked,
with a user-defined fill value marking a missing row and a filter pipeline of
the producer's choosing. {func}`~h5col.datasets.create_column_dataset` builds
one, and it is what {meth}`Table.create <h5col.Table.create>` uses for every
column.

Doing this through h5py directly takes more care than it looks. h5py's
high-level `create_dataset` accepts only one compressor and decides the order
of the filters itself, so H5Col builds columns through the low-level
dataset-creation property list instead. And a fixed-length string fill value
handed to that property list in the obvious way stores a pointer in the file
rather than the characters — the dataset looks fine and its fill value is
garbage. This function gets both right.

To add a column, go through the table — {meth}`Table.create <h5col.Table.create>`
or {meth}`Table.add_column <h5col.Table.add_column>` — and that includes a
column a [layered specification](../guide/layered-specifications.md) defines.
Besides creating the dataset, they list the column in the table's
`column-order` and give it the table's row count.

Call `create_column_dataset` yourself for a growable rank-1 dataset that is
not one of the table's columns: the dataset of a search index whose kind your
specification defines, which lives in the table's `SEARCH_INDEXES` group, or a
dataset inside a group your specification defines. It gets the same default
chunk size as the columns unless you ask for another, and exactly the fill
value and filters you pass — the function chooses neither of those for you:

```python
from h5col import FilterPipeline, from_name
from h5col.datasets import create_column_dataset, extend_to

group = table.group.require_group("EXAMPLE_SIDECAR")
entries = create_column_dataset(
    group, "entries", "u8",
    fill_value=0,
    filters=FilterPipeline(["shuffle", from_name("zstd")]),
)
extend_to(entries, 3)
entries[:] = [17, 42, 99]
```

```{eval-rst}
.. autofunction:: h5col.datasets.create_column_dataset

.. autofunction:: h5col.datasets.extend_to
```

## The default chunk size

When no chunk size is given, the target is a share of the file's raw-data chunk
cache, kept within a floor and a ceiling. Columns are usually written once and
read many times, often from object storage, so chunks are deliberately large:
fewer chunks mean less metadata, better compression, and fewer, larger reads.

The names below are stable; the numbers they hold are a tuning choice and may
change in a later release. Code that needs a particular chunk size should ask
for it with `chunks=` rather than rely on the default.

```{eval-rst}
.. autofunction:: h5col.datasets.target_chunk_bytes

.. autofunction:: h5col.datasets.default_chunk_len

.. autodata:: h5col.datasets.MIN_CHUNK_BYTES

.. autodata:: h5col.datasets.MAX_CHUNK_BYTES

.. autodata:: h5col.datasets.CACHE_FRACTION
```
