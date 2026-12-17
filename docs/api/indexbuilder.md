# Search-index builders

A builder says how one kind of search index is built, kept up to date and
checked. `h5col` takes care of everything every index has in common, and asks
the builder only for the content. H5Col's own `CHUNK_MINMAX`, `SORTED_ROWS` and
`BITMAP` are built this way, and a [specification layered on
H5Col](../guide/layered-specifications.md#search-indexes) gets the same
mechanism for its own kinds by registering a builder for each of them.

```{eval-rst}
.. py:module:: h5col.indexbuilder

.. autoclass:: h5col.IndexBuilder
   :members:

.. autoclass:: h5col.IndexSite
   :members:

.. autofunction:: h5col.register_index_builder

.. autofunction:: h5col.indexbuilder.unregister_index_builder

.. autofunction:: h5col.indexbuilder.registered_index_builders
```

The functions that build, link and maintain an index of any kind are in
{mod}`h5col.indexes`: {func}`~h5col.indexes.create_index`,
{func}`~h5col.indexes.index_builder`,
{func}`~h5col.indexes.accompanying_datasets`, and, for an index put together
without a builder, {func}`~h5col.indexes.mark_index_current` and
{func}`~h5col.indexes.link_index`.
