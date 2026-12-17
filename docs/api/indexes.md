# Search indexes

Read-side wrappers over the index datasets stored under a table's
`SEARCH_INDEXES` group. They are returned by
{meth}`Table.build_index <h5col.Table.build_index>`,
{attr}`Table.search_indexes <h5col.Table.search_indexes>`, and
{attr}`Column.search_indexes <h5col.Column.search_indexes>` and
{attr}`ListColumn.search_indexes <h5col.ListColumn.search_indexes>`. The
[search indexes](../guide/indexes.md) chapter explains the three families
and the validity protocol. An index of a layered specification's kind
is wrapped in the class its [builder](indexbuilder.md) names, or in the plain
{class}`~h5col.SearchIndex`.

```{eval-rst}
.. autoclass:: h5col.SearchIndex
   :members:

.. autoclass:: h5col.ChunkMinMaxIndex
   :members:
   :show-inheritance:

.. autoclass:: h5col.SortedRowsIndex
   :members:
   :show-inheritance:

.. autoclass:: h5col.BitmapIndex
   :members:
   :show-inheritance:
```
