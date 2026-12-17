# Layered specifications

Another HEP specification may build on H5Col, giving table groups meaning of its
own. A table says it follows one by carrying that specification's *marker
attribute*, `<PREFIX>_VERSION`, whose value is the revision it follows.

The marker is what scopes the names. In a table group that carries a
specification's marker, the names that specification defines are reserved for
it. In any other table group they are ordinary names that anyone may use. For
h5col to apply this, the specification has to be described to it with
{func}`~h5col.register_hep`.

A reserved name is not off limits altogether, because it may still be used for
the purpose the specification gives it. So in a table that follows the
specification, a column may be named after one of the specification's columns,
but not after any of its attributes, groups or group members. An attribute may
be named after one of the specification's attributes. A search index is the one
place where none of the specification's names may appear: no dataset of an
index may take any of them. The chapter on [specifications layered on
H5Col](../guide/layered-specifications.md#what-registering-buys-you) shows this
with examples.

h5col checks these names as it creates each column and search index, so the
marker has to be on the table group before they are created.

Nothing has to be registered. A table carrying a marker h5col knows nothing
about reads normally, and its layered names and kinds are left alone.

h5col implements this framework, but not any particular specification built on
it. It never writes a marker attribute, and it interprets nothing a layered
specification defines beyond the scoping above. Beyond that, it builds,
maintains and checks indexes of the specification's kinds, through the
[builders](indexbuilder.md) the specification's implementation registers.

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

.. autofunction:: h5col.layers.reserved_column_names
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
