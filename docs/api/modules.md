# Low-level modules

The submodules on this page are public, stable entry points below the
class-based API. They operate directly on h5py objects — most take a table group
or a dataset rather than a {class}`~h5col.Table` — and exist for tools that need
the convention's mechanics without the wrappers: validators, migration scripts,
readers in constrained environments, and implementations of a [specification
layered on H5Col](../guide/layered-specifications.md). Most users never need
them.

A few more have pages of their own. Two of them do jobs that cannot rely on
h5py defaults: `h5col.attrs` for [writing H5Col's attribute
datatypes](attrs.md), and `h5col.datasets` for [creating datasets the way H5Col
does](datasets.md). `h5col.indexbuilder` is for [building search indexes of any
kind](indexbuilder.md), `h5col.layers` is covered with [layered
specifications](layers.md), and `h5col.info` and `h5col.storage` with
[inspecting a table](inspecting.md).

## h5col.arrow

Builds the Arrow export behind {meth}`Table.to_arrow <h5col.Table.to_arrow>`
and {meth}`Column.to_arrow <h5col.Column.to_arrow>`. Needs the optional
`pyarrow` dependency; nothing else in the package imports it.

```{eval-rst}
.. automodule:: h5col.arrow
   :members:
   :no-index:
```

## h5col.missing

```{eval-rst}
.. automodule:: h5col.missing
   :members:
   :no-index:
```

## h5col.opaque

```{eval-rst}
.. automodule:: h5col.opaque
   :members:
   :no-index:
```

## h5col.ordering

```{eval-rst}
.. automodule:: h5col.ordering
   :members:
```

## h5col.references

```{eval-rst}
.. automodule:: h5col.references
   :members:
```

## h5col.reserved

```{eval-rst}
.. automodule:: h5col.reserved
   :members:
```

## h5col.lists

```{eval-rst}
.. automodule:: h5col.lists
   :members:
```

## h5col.indexes

```{eval-rst}
.. automodule:: h5col.indexes
   :members:
```
