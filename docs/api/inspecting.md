# Inspecting a table

What a table holds and what it costs. {meth}`Table.info <h5col.Table.info>`
returns the records below; {attr}`Column.storage <h5col.Column.storage>` and
{attr}`ListColumn.storage <h5col.ListColumn.storage>` return a measurement on
their own. The [inspecting a table](../guide/inspecting.md) chapter covers
usage.

## The report

```{eval-rst}
.. autoclass:: h5col.TableInfo
   :members:

.. autoclass:: h5col.ColumnInfo
   :members:

.. autoclass:: h5col.IndexInfo
   :members:
```

## Storage measurements

```{eval-rst}
.. autoclass:: h5col.Storage
   :members:

.. autofunction:: h5col.dataset_storage

.. autofunction:: h5col.group_storage
```
