# Layered specifications

Another HEP specification may build on H5Col, giving table groups meaning of its
own. A table says it follows one by carrying that specification's *marker
attribute*, `<PREFIX>_VERSION`, whose value is the revision it follows.

The marker is what scopes the names. A name a layered specification defines is
reserved in a table group carrying its marker and is an ordinary producer name
anywhere else. Describing a specification to h5col with
{func}`~h5col.register_hep` is what lets h5col apply that scoping: refusing a
column or search-index dataset that would take over one of those names in a
table that follows the specification, refusing a producer attribute that would
take over one of its attribute names, and leaving all of them free in a table
that does not. The checks run as each object is written, so the marker has to
be on the group before the columns are created.

Nothing has to be registered. A table carrying a marker h5col knows nothing
about reads normally, and its layered names and kinds are left alone.

h5col implements this framework, and no particular specification built on it.
It never writes a marker attribute, and it interprets nothing a layered
specification defines beyond the scoping above.

## Describing one

```{eval-rst}
.. autoclass:: h5col.LayeredHEP
   :members:

.. autofunction:: h5col.register_hep

.. autofunction:: h5col.layers.unregister_hep

.. autofunction:: h5col.layers.registered_heps
```

## Reading a table

{attr}`Table.layered_heps <h5col.Table.layered_heps>` reports every marker a
table carries, whether or not h5col knows the specification.

```{eval-rst}
.. autofunction:: h5col.layers.marker_attributes

.. autofunction:: h5col.layers.active_heps

.. autofunction:: h5col.layers.reserved_names

.. autofunction:: h5col.layers.reserved_attribute_names
```

## Search-index kinds

Which kinds mean anything in a given table is a question about that table, not
about h5col. None of the kinds H5Col itself defines describes a list column, so
a list column carries a search index only on a table that follows a
specification declaring kinds for them — see
{func}`~h5col.indexes.validate_list_column_indexes` for how that is checked.

```{eval-rst}
.. autofunction:: h5col.layers.list_column_kinds

.. autofunction:: h5col.layers.unregistered_markers
```
