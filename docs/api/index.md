# API reference

Everything documented here is importable from the top-level `h5col` package. The
pages group the public API by topic. Each entry's full documentation, including
the exceptions it can raise, is generated from the docstrings in the source.

Anything added after the first release carries a *New in version* note. An
entry without one has been there since 0.1.0. These pages are built from
`main`, so they may describe something no release has yet — check the note
against the version you installed, and see the [changelog](../about/changelog.md)
for the full history.

```{toctree}
:maxdepth: 1

table
inspecting
specs
types
filters
missing
indexes
query
layers
indexbuilder
attrs
datasets
exceptions
modules
```

## At a glance

Tables and columns:

```{eval-rst}
.. autosummary::

   h5col.Table
   h5col.Column
   h5col.ListColumn
```

Arrow interchange:

```{eval-rst}
.. autosummary::

   h5col.specs_from_arrow
```

Write-side specifications:

```{eval-rst}
.. autosummary::

   h5col.TableSpec
   h5col.ColumnSpec
   h5col.ListColumnSpec
   h5col.LeafValuesSpec
   h5col.StringValuesSpec
   h5col.NestedListSpec
```

Column datatypes:

```{eval-rst}
.. autosummary::

   h5col.FixedString
   h5col.ascii_token_dtype
   h5col.bool_dtype
   h5col.is_bool_dtype
   h5col.encode_bool
   h5col.decode_bool
   h5col.is_opaque_dtype
   h5col.opaque_fill_bytes
```

Filters:

```{eval-rst}
.. autosummary::

   h5col.FilterPipeline
   h5col.Filter
   h5col.Deflate
   h5col.Shuffle
   h5col.Fletcher32
   h5col.from_hdf5plugin
   h5col.from_name
   h5col.plugin_name
```

Inspecting a table:

```{eval-rst}
.. autosummary::

   h5col.TableInfo
   h5col.ColumnInfo
   h5col.IndexInfo
   h5col.Storage
   h5col.dataset_storage
   h5col.group_storage
```

Missing values:

```{eval-rst}
.. autosummary::

   h5col.recommended_fill
   h5col.is_missing
   h5col.validate_fill_outside_range
```

Search indexes:

```{eval-rst}
.. autosummary::

   h5col.SearchIndex
   h5col.ChunkMinMaxIndex
   h5col.SortedRowsIndex
   h5col.BitmapIndex
```

Layered specifications:

```{eval-rst}
.. autosummary::

   h5col.LayeredHEP
   h5col.register_hep
   h5col.IndexBuilder
   h5col.IndexSite
   h5col.register_index_builder
```

If a layered specification needs to write h5col-style attributes, the available
API is described on [their own page](attrs.md). Creating datasets the way h5col
creates columns has [a page too](datasets.md).

The query layer:

```{eval-rst}
.. autosummary::

   h5col.field
   h5col.Expression
   h5col.Selection
   h5col.QueryPlan
```

The exception family is on its [own page](exceptions.md), and the low-level
submodules (`h5col.arrow`, `h5col.indexes`, `h5col.lists`, `h5col.missing`,
`h5col.opaque`, `h5col.ordering`, `h5col.references`, `h5col.reserved`) on
[theirs](modules.md).
