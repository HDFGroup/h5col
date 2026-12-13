# Typed attributes

```{eval-rst}
.. py:module:: h5col.attrs

.. versionadded:: 0.6.0
   Previously internal, in a private module.
```

H5Col gives several of its attributes a particular HDF5 datatype rather than
leaving it to whatever h5py infers. A reserved token such as `CLASS` is a
scalar fixed-length ASCII string sized to its value plus a terminator; a row
count is a scalar `uint64`; a flag is the H5Col boolean enumeration.

Writing one of those by hand is easy to get subtly wrong. `attrs[name] = "x"`
stores a variable-length UTF-8 string rather than a token,
`attrs.create(name, np.bytes_(b"x"))` leaves off the byte for the terminator,
and `attrs.modify` keeps an existing attribute's datatype even when it is the
wrong one. Each shape therefore has a function here that writes it correctly,
and a reader that answers `None` rather than raising when the file does not
hold what it expected.

A specification [layered on H5Col](../guide/layered-specifications.md) needs
these to write its own attributes in the same shapes — including its
`<PREFIX>_VERSION` marker, which h5col will never write for it.

```python
from h5col import ascii_token_dtype
from h5col.attrs import read_str_attr, write_ascii_token_attr

write_ascii_token_attr(table.group, "EXAMPLE_VERSION", "1.0")
read_str_attr(table.group, "EXAMPLE_VERSION")   # '1.0'
```

## Writing

```{eval-rst}
.. autofunction:: h5col.attrs.write_ascii_token_attr

.. autofunction:: h5col.attrs.write_utf8_attr

.. autofunction:: h5col.attrs.write_utf8_array_attr

.. autofunction:: h5col.attrs.write_uint64_attr

.. autofunction:: h5col.attrs.write_bool_attr

.. autofunction:: h5col.attrs.write_extra_attributes
```

## Reading

Each reader answers `None` when the attribute is absent, which keeps a
malformed file readable far enough to be diagnosed instead of raising on the
first surprise. `read_uint64_attr` and `read_bool_attr` also answer `None` when
the attribute holds something that is not the shape asked for. The two string
readers do not check: they decode whatever is there, so a caller that must
distinguish a real string attribute from an integer that merely prints like one
should inspect the stored datatype itself.

```{eval-rst}
.. autofunction:: h5col.attrs.read_str_attr

.. autofunction:: h5col.attrs.read_str_array_attr

.. autofunction:: h5col.attrs.read_uint64_attr

.. autofunction:: h5col.attrs.read_bool_attr

.. autofunction:: h5col.attrs.has_attr
```
