# Layered specifications

Another HEP specification may build on H5Col, giving table groups meaning of its
own. A table says it follows one by carrying that specification's *marker
attribute*, `<PREFIX>_VERSION`, whose value is the revision it follows.

The marker is what scopes the names. A name a layered specification defines is
reserved in a table group carrying its marker and is an ordinary producer name
anywhere else. Describing a specification to h5col with
{func}`~h5col.register_hep` is what lets h5col apply that scoping: refusing a
column, search-index dataset, or producer attribute that would take over one of
those names in a table that follows it, and leaving the same name free in a
table that does not.

Nothing has to be registered. A table carrying a marker h5col knows nothing
about reads normally, and its layered names and kinds are left alone.

h5col implements this framework but no specification is built on it. It never
writes a marker attribute, and it interprets nothing a layered specification
defines beyond the scoping above.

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
