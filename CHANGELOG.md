# Changelog

All notable changes to h5col are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims
to follow [Semantic Versioning](https://semver.org/).

## [0.6.0] - 2026-12-17

### Added

- **Support for specifications layered on top of H5Col.** Another
  specification can build on H5Col and give table groups meaning of its own. A
  table says it follows one by carrying a marker attribute named
  `<PREFIX>_VERSION`, and that marker is what scopes the specification's names:
  a name it defines is reserved inside a table carrying its marker, and is an
  ordinary name with no special meaning anywhere else.

  `Table.layered_heps` reports every marker a table carries, including
  specifications h5col knows nothing about. Listing what a table follows
  without knowing any of them in advance is what the marker is for. `info()`
  shows the same under *also follows*, and its `TableInfo` record carries them
  in the new field `layered_heps`. The field is keyword-only, so the fields
  `TableInfo` had in 0.5.0 keep their positions.

  Describing one with `LayeredHEP` and registering it with `register_hep()` is
  what lets h5col act on the scoping. In a table that follows the specification,
  a column may take one of its column names but none of its other names, and a
  search-index dataset may take none of them. Its attribute names are accepted
  as attributes, including through the `attributes=` of a column spec, since
  writing them is what the specification defines them for. Its column, group and
  member names do not stand in the way of an attribute of the same name, because
  attributes and datasets/groups are separate namespaces. The checks run as each
  object is written, so the marker has to be on the group before the columns are
  created. `h5col.layers` holds the rest — `unregister_hep()`,
  `registered_heps()`, `marker_attributes()`, `active_heps()`,
  `reserved_names()`, `reserved_column_names()`, `list_column_kinds()` and
  `unregistered_markers()`.

  h5col implements the framework and no particular specification built on it.
  It never writes a marker attribute, and interprets nothing a specification
  defines beyond the scoping above. The new [layered
  specifications](https://hdfgroup.github.io/h5col/guide/layered-specifications.html)
  chapter covers it.

- **`h5col.attrs`: the typed attribute helpers are public.** H5Col gives several
  of its attributes a particular HDF5 datatype where leaving to h5py defaults
  could easily get it subtly wrong. The writers and readers for each shape moved
  out of the private `h5col._hdf5` into a public module:
  `write_ascii_token_attr`, `write_utf8_attr`, `write_utf8_array_attr`,
  `write_uint64_attr`, `write_bool_attr`, `write_extra_attributes`,
  `read_str_attr`, `read_str_array_attr`, `read_uint64_attr`, `read_bool_attr`
  and `has_attr`.

  This is what a specification layered on H5Col needs to write its own
  attributes in the same shapes, including its `<PREFIX>_VERSION` marker, which
  `h5col` will never write for it.

- **`h5col.datasets`: creating datasets the way H5Col creates columns is
  public.** `create_column_dataset` builds a rank-1 dataset that grows along its
  only axis, chunked, with a user-defined fill value and a filter pipeline kept
  in the order given — through the low-level dataset-creation property list,
  since h5py's high-level `create_dataset` holds only one compressor and orders
  filters itself, and with the fixed-length string fill value stored as its
  characters rather than as a pointer. `extend_to` grows one. The default chunk
  policy is public alongside: `target_chunk_bytes`, `default_chunk_len`, and the
  constants `MIN_CHUNK_BYTES`, `MAX_CHUNK_BYTES` and `CACHE_FRACTION`.

  Columns, including those a specification layered on H5Col defines, are still
  added through `Table.create` and `Table.add_column`, which also record the
  column in the table. `create_column_dataset` is for a growable dataset that is
  not a column, such as the dataset of a search index whose kind a layered
  specification defines. It applies the same default chunk size as columns get
  unless asked for another, and exactly the fill value and filters passed in.
  The datatype may be given as a string such as `"f4"`, as h5py's own
  `create_dataset` allows, and a chunk size or initial length that is not a
  usable whole number of rows is refused with a `SchemaError` that says so. With
  this and `h5col.attrs`, nothing in the example notebooks imports from a
  private module any more.

- **A list column can carry a search index.** None of the four kinds H5Col
  defines describes a list column, so this needs a table following a layered
  specification that declares a kind for list columns. `validate()` now checks
  the convention's rule for it: the list column must be a direct child of the
  table group, every index it references must be of a declared kind, and a
  group or dataset nested inside a list column may not carry
  `SEARCH_INDEX_LIST` at all. A kind h5col cannot place is accepted when the
  table carries a marker h5col has not been told about, since that
  specification may well declare it. A kind defined by a registered
  specification that the table also follows is answered by that specification
  alone, and gets no such benefit.

  `ListColumn.search_indexes` reports what a list column references, `info()`
  lists it, and `SearchIndex.column` answers with the `ListColumn`. With a
  builder registered for the kind (see below), `ListColumn.add_search_index()`
  builds one.

- **Search indexes of any kind, through builders.** Every search index has the
  same outer form: a dataset in `SEARCH_INDEXES` with a `KIND` attribute and the
  validity tokens, and, optionally, accompanying datasets, which the index
  points to, with a reference to the index from its column. Only the content
  differs from kind to kind. The new `h5col.indexbuilder` module splits the two.
  A builder, a subclass of `IndexBuilder`, works out and stores the content of
  one kind. h5col does everything else, for every kind alike: it checks the
  names, creates `GENERATION` and `SEARCH_INDEXES`, writes `KIND`, `description`
  and the tokens in the order the convention requires, links the index from its
  column, and leaves nothing behind when a build fails, because the datasets
  stay unnamed until the index is complete.

  H5Col's own `CHUNK_MINMAX`, `SORTED_ROWS` and `BITMAP` are now built this way.
  A layered specification registers a builder for each of its kinds with
  `register_index_builder(prefix, builder)`, after `register_hep`. Each builder
  method is handed an `IndexSite`, also exported as `h5col.IndexSite`. It says
  where the index is and offers helpers for creating the index and its
  accompanying datasets, linking them, and writing fixed-length strings without
  cutting them short. `unregister_index_builder()` and
  `registered_index_builders()` in `h5col.indexbuilder` undo and list
  registrations.

  In a table that follows the specification, `Table.add_search_index()` then
  builds indexes of those kinds, with settings passed as `params`. Appends and
  truncations made with `maintain_indexes=True`, and `refresh_indexes()`, keep
  them up to date when the builder also implements `fits()` and `update()`; a
  builder with only `compute()` and `create()` builds indexes that are then
  left to go stale. `validate()` asks the builder to check them, and
  `Table.search_indexes` wraps them in the builder's own `SearchIndex` subclass
  if defined.

  New in `h5col.indexes`: `create_index()` builds an index of any kind,
  `index_builder()` finds the builder for a kind in a table,
  `accompanying_datasets()` lists what an index points at, and
  `mark_index_current()` and `link_index()` serve an implementation that puts
  an index together without a builder. `table_columns()` and
  `list_column_groups()` list a table's columns of both shapes and its list
  columns, and `validate_list_column_indexes()` checks the rule for indexes
  over list columns on its own.

- **An accompanying dataset is recognised through any object reference.** A
  dataset without `KIND` in `SEARCH_INDEXES` used to pass `validate()` only
  when an index pointed at it through an attribute named `VALUES`. An index of
  a kind H5Col does not define may now point at its accompanying datasets
  through any object-reference attribute, holding one reference or a 1-D
  array of them.

### Changed

- **`indexes.find_index_column()` can answer with a list column group**, since
  a list column may now claim an index. `indexes.column_datasets()` is
  unchanged and still returns only column datasets. The new
  `indexes.table_columns()` returns both shapes. `append(...,
  maintain_indexes=True)` considers both when deciding which indexes it may
  safely rebuild, so a file where a list column and a column dataset claim the
  same index — which the convention forbids and `validate()` reports — still
  has that index left alone rather than rebuilt against one of them.

- **`indexes.refresh_index()` needs the column that references the index.**
  Given any other column, it used to rebuild the index from that column's
  values and mark the result valid. It now raises `SchemaError`, and
  `ConformanceError` for an index two columns claim.

- **`refresh_indexes()` skips an index two columns claim** instead of raising.
  There is no right column to rebuild it against, so it is left stale, as
  `append(..., maintain_indexes=True)` already did, and `validate()` goes on
  reporting it.

- **Indexes that share an accompanying dataset are no longer rebuilt.**
  Rebuilding one of them rewrote data the other still relied on, and left the
  other passing the validity check over content that no longer described its
  column. Maintenance and `refresh_indexes()` now leave both alone to go
  stale, and `indexes.refresh_index()` refuses them with `SchemaError`.

- **Maintenance touches only indexes in `SEARCH_INDEXES`.** A column reference
  to a dataset elsewhere breaks rule 4, which `validate()` reports. Such a
  dataset is no longer rebuilt and given new tokens, which the check for
  leftover tokens, looking in `SEARCH_INDEXES` only, could not have seen.
  `indexes.refresh_index()` refuses one with `SchemaError`.

- **`indexes.create_chunk_minmax()`, `create_sorted_rows()` and
  `create_bitmap()` refuse a column from another table.** They used to build
  the index anyway and link it from that column, which left a reference from
  one table into another table's `SEARCH_INDEXES`, something the convention
  forbids. They now raise `SchemaError`.

- **The name checks take a table group's layered names.**
  `lists.validate_list_column_spec()` takes an optional second argument, the
  group the column will go into, and then also refuses a name a layered
  specification reserves there. `reserved.validate_column_name()` and
  `reserved.validate_index_dataset_name()` take the same names as an optional
  `layered` mapping. Called as in 0.5.0, all three check H5Col's own names
  only.

### Fixed

- **An interrupted append can no longer bring a stale index back to life.** An
  append with `maintain_indexes=True` that stops after rewriting an index, but
  before committing, leaves the index with the tokens of the state it was
  about to commit. A later append of the same number of rows committed
  exactly that state, and the index passed the validity check while
  describing other data, or only half its content. Before every append and
  truncation, h5col now looks for such leftover tokens and moves `GENERATION`
  past them first. A spurious increment like this can only disable indexes.

- **A rebuild that raises during an append leaves its indexes detectably
  stale.** The append stops without committing anything, and every index it
  had already started on is given tokens that can never pass. Before, those
  indexes kept the tokens of the state that was never committed.

- **A column's fill value is no longer changed silently on the way into the
  file.** NumPy converts a value to the column's datatype without complaint, so
  an `int8` column given the NumPy integer `np.int64(300)` stored 44, an integer
  column given 1.7 stored 1, and a list stored only its first element. The fill
  marks a missing row, so every genuine row holding the changed value then read
  back as missing. `Table.create` and `add_column` now raise `FillValueError`
  for a fill that cannot be stored exactly: an integer out of range or with a
  fraction, a float that would overflow to infinity, an opaque value of the
  wrong width, or anything that is not a single value. A float fill may still
  round to the nearest value the column can hold, as a float always does. A
  plain Python integer out of range used to fail with NumPy's `OverflowError`,
  and now raises `FillValueError` like the rest. A string such as `"5"` is no
  longer accepted as the fill value of an integer column.

- **A string fill value containing a NUL byte is refused.** HDF5 kept only the
  part before the NUL, so the stored fill no longer matched the same value
  written as a row. It now raises `FillValueError`.

- **Reading the row count of a file whose `NROWS` is an array raises
  `ConformanceError`** instead of a bare `TypeError` from NumPy. An
  array-valued `NROWS` or `GENERATION` is now treated as missing, so the
  problem is reported in H5Col's own terms, and `h5col.attrs.read_uint64_attr`
  answers `None` for one.

- **A column spec's extra `attributes` now reach a categorical or a list
  column.** They were validated against the reserved names and then written
  only for a plain column dataset, so passing `attributes=` with a
  `ListColumnSpec`, or with a `ColumnSpec` that declares `categories`, accepted
  the names but silently discarded their values. A list column's go on its
  group, beside `CLASS` and `KIND`; a categorical column's go on its dataset.
  Column creation now has a single exit that writes them for every shape of
  column, so the three cannot drift apart again.

- **A `KIND` attribute that does not decode as text is now reported as
  malformed** instead of passing validation as an unknown kind. `KIND` names a
  search-index family, and bytes that cannot be read as text name nothing.

### Removed

- **`FilterPipeline.to_h5py_kwargs()`**, deprecated in 0.5.0. It mapped a
  pipeline onto h5py's `create_dataset` filter keywords, which hold one
  compressor, in an order h5py chooses, with flags h5py chooses. Nothing in
  h5col has gone that way since 0.5.0 built every column from a
  dataset-creation property list. `FilterPipeline.apply()` is the replacement
  and has none of those limits.

## [0.5.0] - 2026-08-24

### Added

- **`Table.info()` reports table content with optional full information
  (storage, compression, metadata).** The result prints as an aligned block at a
  prompt and renders interactive guide with disclosure triangles in a Jupyter
  notebook. Both renderings draw on the same records, which stay reachable as
  `TableInfo`, `ColumnInfo` and `IndexInfo` for anyone who wants to inspect the
  information rather than just its pretty rendering.

  By default it reads object headers only: no column values, no stored sizes.
  `storage=True` adds the measurements, and `full=True` (includes
  `storage=True`) replaces the summary with a labelled block per column.

  It does not raise on a malformed file, since that is when content information
  may be valuable. What column property is missing is reported as absent.
  `Table` keeps its short `repr`, so a bare `table` shows the same one line in a
  notebook as at a prompt.

- **A column reports the filter plugin pipeline it was created with.**
  `Column.filters` gives it as a `FilterPipeline`, and `ListColumn.filters`
  gives one per dataset making up the column, keyed by path within its group.
  `FilterPipeline.from_dataset(ds)` does the same for any h5py dataset, and
  `FilterPipeline.from_dcpl(dcpl)` for a dataset-creation property list.

  What comes back is what HDF5 stored, which is not always what was declared: a
  plugin may add client data of its own while the dataset is created. A
  `Shuffle()` declared with no parameters reads back as `shuffle(4)` on a 4-byte
  column, because that is the element size the plugin recorded.

- **A column reports its bytes stored in the file.** `Column.storage` gives a
  `Storage` holding the bytes the values would occupy unfiltered, the bytes
  HDF5 wrote, and their ratio, e.g.: `<h5col.Storage 80.0 kB -> 30.6 kB (2.6x)>`.
  `ListColumn.storage` adds up the datasets making up the column, and
  `dataset_storage` / `group_storage` do the same for any h5py dataset or
  group.

  The ratio is `None`, printed as `—`, when there is nothing to divide. An empty
  column and one left entirely at its fill value both leave HDF5 with no chunks
  to allocate. Careful when invoking this report for a wide table in object
  store unless the file is cloud optimized.

- **Filter plugins can be named.** `from_name("zstd", 5)` builds a filter from
  the canonical name kept by The HDF Group's filter plugin registry, `plugin_name(id)`
  goes the other way, and a pipeline accepts bare names —
  `FilterPipeline(["shuffle", "zstd"])` — for plugin defaults. Names are lower
  case and matched exactly, as the registry specifies; an identifier the
  registry does not name answers `plugin_<id>`.

- **A filter reports whether it can run here.** `Filter.available` says whether
  the plugin implementing it is registered with the HDF5 library, and
  `Filter.can_encode` / `Filter.can_decode` say whether that plugin was built
  able to write and to read. A column that declares a missing plugin as a
  mandatory filter is now refused when it is created, with a message naming the
  plugin, rather than later when storing data. Marking the filter optional
  still works as HDF5 skips a filter it cannot apply and writes the column
  without it.

### Changed

- **Every column is created the same way.** Fixed-length string columns used to
  be built through h5py's high-level dataset API, which holds one compressor,
  puts the filters in an order of its own choosing, and drops per-filter
  optional flags. They now go through the dataset-creation property list like
  every other column, so a string column keeps the pipeline it was given.

- **A filter plugin prints its name and configuration data.** `repr(Deflate(4))`
  is now `deflate(4)` and a pipeline is `<h5col.FilterPipeline shuffle(4) |
  zstd(5)>`, rather than the generated dataclass forms naming every field.
  Configuration data (`cd_values[]`) are printed whole and undecoded, the values
  a plugin added to the ones it was given are not separated.

- **`FilterPipeline.to_h5py_kwargs()` is deprecated** and will be removed in a
  later release. Nothing in h5col creates datasets through h5py's filter
  keywords any more. Code calling h5py's `create_dataset` directly can keep
  using it for now. `FilterPipeline.apply()` is the replacement.

### Fixed

- **A string column's fill value is stored correctly.** h5py's low-level
  `set_fill_value` builds its HDF5 type from the NumPy dtype and hands the
  buffer over unconverted, so a fixed-length string fill went into the file as
  a pointer rather than as characters — silently, with no error. The value is
  now converted the way h5py's own high-level path converts it. (h5py pull
  request 2964 fixes the underlying bug.)

- **An oversized fill value is refused instead of truncated.** A fill wider
  than its column used to be quietly cut down to fit, so `b"WAY_TOO_LONG_VALUE"`
  became `b"WAY_TOO_"`. It now raises `OversizedStringError`, as an oversized
  row value already did.

## [0.4.0] - 2026-08-15

### Added

- **Arrow tables can be imported.** `Table.from_arrow(group, tbl)` writes a
  `pyarrow.Table` as a H5Col table, the inverse of the existing `to_arrow`
  export. Rows go in batch by batch, so importing a large table costs about
  one batch of memory rather than the whole of it.

  Arrow's type system is wider than H5Col's, and the difference is not
  approximated: a timestamp, date, time, duration, decimal, struct, map,
  union, opaque binary or fixed-size-list column is refused by name, with the
  alternative spelled out in the message.

  The harder mismatch is that Arrow marks a missing value with a null while
  H5Col marks one with a value from the column's own domain. Every column that
  can hold a null therefore gets a fill value, and a fill that already occurs
  in the data is refused — that combination would otherwise produce a
  conformant file whose rows read as missing when they are not. The check runs
  at every level of a list column, since a null element is stored the same way
  a null row is. A boolean column holding nulls is refused outright: the
  convention gives booleans no fill value to store them in.

  `specs_from_arrow(tbl)` returns the column specs the import would use, so
  they can be inspected and adjusted before anything is written. Chunking and
  filters have no Arrow equivalent and cannot be inferred at all, so this is
  the only way to set them. String widths and category label sets are read
  from the data, which is worth a look on a table you did not write.

  Field metadata under `h5col.` becomes the column's own annotations. Any
  other metadata is carried across as an ordinary HDF5 attribute, unless its
  name is one H5Col reserves or writes itself, which raises
  `ReservedNameError`.

  Needs the optional `pyarrow` dependency (`pip install h5col[arrow]`). A new
  guide chapter, [Writing an Arrow table into
  H5Col](https://hdfgroup.github.io/h5col/guide/from-arrow.html), covers all
  of this in prose.

- **Opaque columns work, and cross to Arrow and back.** An opaque column holds a
  fixed number of raw bytes per row. `h5col.opaque_fill_bytes` supplies the fill
  value recommendation: the ASCII marker `FILL` followed by rising byte values,
  so an eight-byte column's fill is `46 49 4c 4c 01 02 03 04` and reads as
  `FILL....` in a hex dump. No byte string can be reserved by being out of
  range, since any of them might be real data, so the aim is a value that is
  vanishingly unlikely rather than impossible. The rising tail is what makes it
  so. A counting byte sequence is something opaque data almost never has. The
  collision check applies as it does to every other datatype, so a column that
  does contain the pattern is still refused. Consumers read a fill value from
  the dataset creation property list and never recompute it, so this is a
  writer-side default: a file written this way is readable by anything
  conformant. Arrow's `fixed_size_binary[n]` maps to an `n`-byte opaque column
  exactly. Variable-length Arrow `binary` remains refused.

- `Column.units_vocabulary` reads the column's `units_vocabulary` attribute,
  which `ColumnSpec` could already write but nothing could read back.
  `ListColumn` has had the property since 0.1.0.

### Changed

- The API reference records when each entry arrived. Anything added after the
  first release carries a *New in version* note, and an entry without one has
  been there since 0.1.0. These pages are built from `main` and published as a
  single version, so that note is what tells you whether what you are reading
  exists in the release you installed.
- The documentation site shows the latest release in its navigation bar, read
  from this file, so a page built from `main` says which release it is ahead of.
- The documentation build now refuses a `versionadded` or `versionchanged` that
  names a version which is neither a release nor the one in development, or
  that sits below a numpydoc section — where Sphinx reads it as one more
  parameter and renders it alongside the real ones instead of as a note.

### Fixed

- A fill value that occurs in its own column was a dead end. `from_arrow`
  refused such a column and told the caller to supply a `ColumnSpec` with a
  different fill. But `specs_from_arrow` refused it too, so the advice could not
  be followed. A `uint8` column containing 255, or a `list<uint8>` containing
  one, was simply unimportable.

  Deciding a fill value has moved to where the table is written.
  `specs_from_arrow` now answers what the columns would look like and stops
  there, returning specs whose `fill_value` is unset, meaning the recommended
  value for the datatype, as it does everywhere else. The check itself is
  unchanged and still unskippable. It runs on write whichever way the specs
  arrived. The refusal also names a value that would work, found by walking
  inward from the limits of the datatype, where H5Col puts its recommendations
  for the same reason. Signed types skip their own minimum. The suggestion is
  offered rather than applied. A value absent from the data at hand is not the
  same as one outside the column's logical range, and picking silently would
  mean a later `append` could turn real rows into missing ones. Where nothing
  near the limits is free, the message says so and offers the remedy: widen the
  datatype.

- A `None` element written into a fixed-length string list leaf that declares
  no fill value was stored as empty bytes rather than refused. With no fill
  value to compare against, that element reads back as an empty string which is
  *present* — the row was written to say "missing" and says the opposite. Every
  other non-boolean leaf already raised in that situation; the check now covers
  all of them, so the two cannot drift apart again. Leaves `h5col` creates are
  unaffected, having always been given a fill value; this is reachable through a
  file whose leaf came from elsewhere.

- The Arrow export left the `ordered` flag of a categorical column's Arrow
  type at 0 even for an ordered categorical, recording the fact only in the
  `h5col.ordered` metadata key. A consumer reading the type rather than the
  metadata — which is where Arrow puts this — saw an unordered dictionary. The
  exported type now carries the flag, and `h5col.ordered` stays as the key
  that survives a Parquet round trip.
- The Arrow export dropped a scalar column's `units_vocabulary`. Only `units`,
  `description` and the valid range travelled, so the vocabulary the units were
  drawn from was lost on the way out. List columns were unaffected.
- `to_arrow` crashed on a column whose datatype Arrow has no type for, with
  `ArrowNotImplementedError: Unsupported numpy type 20` raised from inside
  pyarrow — on a table `h5col` itself wrote and `validate(deep=True)` passes.
  The convention lets a column dataset carry any HDF5 datatype, so opaque,
  compound, array and complex columns are all legitimate; they are now refused
  by name, saying which column it is and that the values are still readable
  through `read()` or the column's `dataset`. The same guard covers a list
  column's leaf values.

## [0.3.0] - 2026-08-11

### Added

- **Columns read by subscript.** `column[17:98]`, `column[-1]`,
  `column[[3, 1, 3]]` and `column[mask]` are `read_rows` with its defaults, so
  a row selection reads the way it does in h5py and NumPy. An integer key
  returns that row's value on its own — `numpy.ma.masked` when the row is
  missing — and every other key returns an array. Subscript has nowhere to put
  a keyword, so it always decodes and always masks; `read` and `read_rows`
  remain the forms that take `masked=False`.

  `len(column)` is the row count and iterating a column yields its decoded
  rows, reading the column once rather than once per row. Note that having a
  length makes a column with no rows falsy, as it does for a list or an h5py
  dataset, so `if column:` now asks whether the column has rows rather than
  whether the object exists.

  List columns accept the same keys, and gained `read_rows` to match.

  Note that `column[...]` and `column.dataset[...]` are not the same read. The
  second goes straight to h5py, so it skips decoding, ignores missing values,
  and can return rows above `NROWS` that `truncate` left behind as reserved
  storage.

- **List columns read only the rows asked for.** A list column's rows are
  reached through its `OFFSETS`, so reading a range means looking up where
  that range's values start and end and narrowing the child read to that span
  — recursively, so a nested list or a `STRING_VALUES` group narrows too.
  Scattered positions are served from the range that spans them, which is
  never wider than the column itself: rows near each other cost almost
  nothing, and rows at opposite ends cost what reading the column costs.

  Reading 50 rows of a 200,000-row list column pulls 251 values rather than a
  million, taking 1.5 ms rather than 79 ms. A single row costs 6 values.
  `Selection.read` no longer sends list columns down the read-whole path, so a
  query matching a few rows of a table with a list column went from 84 ms to
  1.6 ms, of which the list column is now a rounding error.

  `to_arrow` is unchanged and still reads the whole column: it saves no
  reading but skips building a Python list per row, which suits wanting most
  of a large column, where a range read suits wanting a small part of one.

- **Row selections take slices, boolean masks and negative positions.**
  `Column.read_rows`, `Column.to_arrow` and everything built on them accept a
  slice (`read_rows(slice(17, 98))`), a boolean array with one entry per row
  (`read_rows(col.is_missing())`), and positions counting back from the end
  (`read_rows([-1, -2])`) alongside the integer sequences they already took.

  A slice is read as a single hyperslab rather than going through the gather
  path, which had to sort the positions and scatter the result back into the
  caller's order — work that is pure overhead when the positions were a range
  to begin with. Reading a million contiguous rows from a two-million-row
  column drops from 6.9 ms to 1.3 ms, which is what the same read costs in
  h5py directly. Asking for half a column is now cheaper than asking for all
  of it; previously it was three times more expensive.

- Example notebook [Reading part of a
  table](https://hdfgroup.github.io/h5col/notebooks/08_reading_rows.html):
  subscript and `read_rows` over a 200,000-row table, with every HDF5 read
  counted so the saving is shown rather than asserted. Scalar columns fetch the
  chunks their rows land in — two rows at opposite ends cost two chunks, not
  the span; list columns are served from the range that spans the wanted rows,
  where reading fifty of them costs 251 values against a million. Also covers
  masked results from subscript, `masked=False` via `read_rows`, and the
  difference between `column[...]` and `column.dataset[...]`.

- **Every parameter of every public callable is documented.** An audit of the
  source found 114 public functions and methods whose docstring left at least
  one parameter of its signature undescribed — 207 parameters in all, of which
  86 were on callables the API reference renders. `Table.create` documented
  none of its ten; `Table.read` and `Column.read_rows` documented `masked` but
  not the parameters that decide what gets read. All of them now have a
  `Parameters` section covering the whole signature.

  Ruff's D417, which catches a `Parameters` section that covers only part of a
  signature, is switched off by the numpy docstring convention. It is now named
  explicitly in the lint configuration so it runs, and the gate fails if a
  parameter description goes missing again.

### Changed

- The version is declared in one place. `pyproject.toml` now takes it from
  `src/h5col/__init__.py` rather than repeating it, so the two cannot drift.
  A `release-check` workflow runs on `v*` tags and fails when the
  commit a tag points at does not report the version the tag claims, or when a
  release tag carries a pre-release version.
- The missing-value documentation no longer uses "sentinel". H5Col's marker for
  a missing row is simply the column's fill value. The reference pages keep the
  convention's own term, "the canonical missing-value test".
- The [Reading into
  Python](https://hdfgroup.github.io/h5col/guide/reading-into-python.html)
  chapter gained a "Reading part of a column" section, so row selection is no
  longer buried in a list of limitations, and its Arrow half is now titled to
  match its NumPy half rather than reading as the chapter's conclusion.

### Fixed

- A boolean mask passed to `read_rows` selected the wrong rows. The mask was
  cast to an integer dtype, turning it into a run of ones and zeros, so a mask
  marking rows 3, 7 and 9 read rows 1 and 0 over and over. A mask now selects
  the rows it marks, and one of the wrong length raises `IndexError` rather
  than being reinterpreted.
- Non-integer row positions were truncated silently — `read_rows([1.5])` read
  row 1. They now raise `TypeError`.

## [0.2.0] - 2026-08-10

### Added

- **Arrow export** — `Table.to_arrow()`, `Column.to_arrow()` and
  `Selection.to_arrow()`, behind the optional `pyarrow` dependency
  (`pip install h5col[arrow]`). This is the one representation that carries the
  whole H5Col data model, because NumPy has no type for three of the things
  H5Col stores:

  - missing rows become real Arrow nulls, so the fill value never reaches a
    consumer as data;
  - a categorical becomes a `DictionaryArray` of exactly the codes and labels
    already on disk, rather than being expanded to one label per row;
  - a list column keeps its nulls at every level of nesting, including an inner
    null no top-level mask can express.

  Numeric columns hand their data buffer to Arrow unchanged. Fixed-length
  string columns are converted to `large_string` — a fixed-width column has no
  offsets to lend — with the offsets computed by array arithmetic rather than a
  Python loop. Each column's `units`, `description`, `valid_min`, `valid_max`
  and (for categoricals) `ordered` attributes ride along as Arrow field
  metadata under an `h5col.` prefix, and survive a Parquet round trip.

  List columns are the case Arrow fits best, because H5Col already stores them
  in Arrow's layout. `OFFSETS` (uint64) is reinterpreted as Arrow's int64
  offsets without touching the memory, and a `STRING_VALUES` group's `CHARS`
  goes across as the string payload. Only the null masks are converted, from
  H5Col's byte per row to Arrow's bit. Against the Python `read()` at 200,000
  rows this is 19x for `list<float64>`, 33x for `list<string>` and 26x for
  `list<list<float64>>`.

- User guide chapter [Reading into
  Python](https://hdfgroup.github.io/h5col/guide/reading-into-python.html),
  covering what each column type hands back from `read()` and `to_arrow()`, why
  missing values arrive masked, `.tolist()` versus `list()`, which NumPy
  functions drop a mask, and where each form falls short.
- Example notebook [Exporting to
  Arrow](https://hdfgroup.github.io/h5col/notebooks/07_arrow_export.html):
  `to_arrow()` end to end — real nulls in place of fill values, categoricals as
  Arrow dictionaries, list columns with their nesting and null-versus-empty
  distinction intact, column attributes carried as field metadata, and the hop
  to pandas and Parquet.

### Changed

- **`read()` now returns masked arrays by default.** `Column.read`,
  `Column.read_rows`, `Table.read` and `Selection.read` take `masked=True`,
  and every scalar column comes back as a `numpy.ma.MaskedArray` whose mask
  marks its missing rows. Previously a missing row was handed back as the
  column's fill value with nothing to distinguish it from data, so a mean over
  a column with missing rows was silently wrong. Pass `masked=False` for the
  previous behaviour, unchanged.

  - Uniform across scalar columns: boolean columns, which H5Col forbids from
    declaring a fill, and columns that declare none still come back masked with
    an all-False mask, so code written over the returned dict never has to
    branch on whether a given column can be missing.
  - List columns are unchanged — ragged, so they cannot be masked arrays — and
    already spell a null row `None`. They accept `masked=` and ignore it.
  - `fill_value` is the column's own decoded fill value, so `read().filled()`
    reproduces `read(masked=False)` and any operation that drops the mask
    degrades to the previous behaviour rather than to NumPy's defaults
    (999999 for an int8 column, the string `N/A` for a string one).
  - Note that `list(...)` over a masked array yields `numpy.ma.masked` where
    `.tolist()` yields `None`, and that `np.concatenate`, `np.stack` and
    friends drop the mask silently — use the `np.ma.*` equivalents.
  - NumPy prints a masked array by spelling out each value rather than
    formatting for the dtype, so a `float32` column that displayed as
    `[21.4 27.9]` now displays as `[21.399999618530273 ...]`. The values are
    unchanged.

- String and categorical columns now decode into NumPy 2's
  `numpy.dtypes.StringDType` instead of a `dtype=object` array of Python
  strings. Categorical columns use its nullable form, since a missing row has
  no label to carry; categories whose labels are not strings keep an object
  array. For 400,000 short strings the decoded column costs 6.4 MB rather than
  25.8 MB of resident memory, and `Column.read` on that column drops from
  23 ms to 2 ms.
- `Column.categories` returns a `StringDType` array for string labels.
- The `S` to `StringDType` cast validates lazily, so a non-conformant
  producer's invalid UTF-8 now raises `UnicodeDecodeError` when the offending
  value is read out of the array rather than when the column is read.
- Minimum NumPy raised to 2.0, which introduced `StringDType`; the conda
  dependency on HDF5 raised to 2.1.
- The documentation workflow builds only when something the site is actually
  built from changes, rather than on every push.
- GitHub Actions updated to versions running on Node 24, clearing the Node 20
  deprecation warnings.

### Fixed

- Categorical decoding invented missing values. `decode_codes` read the fill
  value without confirming the `H5D_FILL_VALUE_USER_DEFINED` state, and mapped
  any code outside `[0, ncategories)` to `None`. A single column could then
  contradict itself — `read()` reporting a row as `None` while `is_missing()`
  and the query layer reported it present — on a file that passes
  `validate(deep=True)`. An unindexable code now raises `ConformanceError`, and
  a column declaring no fill value no longer has h5py's library default read as
  one.
- A `numpy.ma.MaskedArray` passed to `append()` had its mask ignored, so a
  masked row was written as whatever value sat beneath the mask. For a
  fixed-length string column that produced the literal characters `--`; for a
  numeric column it silently stored stale data as though it were real. A masked
  element now means the same as `None` on write.

## [0.1.0] - 2026-08-05

### Added

- **Tables** backed by HDF5 groups — create, open, append, read, and
  `truncate`, tracking the logical row count (`NROWS`).
- **Column datatypes** — numeric, fixed-length strings (oversized values raise
  `OversizedStringError`; never silently truncated), the H5Col boolean enum,
  and categorical columns (integer codes with a label mapping).
- **List columns** — `LIST_COLUMN` / `STRING_VALUES` with null masks and
  arbitrary nesting.
- **Filter pipelines** — `Filter` / `FilterPipeline` and the built-in
  `Deflate` / `Shuffle` / `Fletcher32`, plus adaptation of `hdf5plugin`
  filters, applied in declared order through the dataset-creation property list.
- **Search indexes** with validity tokens (`GENERATION` / `SOURCE_*`) —
  `CHUNK_MINMAX`, `SORTED_ROWS`, and `BITMAP`: build, refresh, and query
  primitives.
- **Query layer** — `field()` expressions and pyarrow-style DNF tuple filters,
  `Table.select` / `read(where=)` / `count`, with three-valued (Kleene)
  missing-value semantics matching Arrow, and an `explain` plan.
- **Conformance validation** — `validate()` and the semantic `validate(deep=True)`.
- Friendly `FixedString` handler for HDF5 fixed-length strings, and a full
  H5Col exception family rooted at `H5ColError`.
- `Column.read_rows(rows)` reads just the given rows, decoded, using
  coalesced chunk-aligned block reads. Rows may be in any order and may
  repeat.
- Documentation site under `docs/` (Sphinx, Markdown via MyST, pydata theme),
  published to GitHub Pages: getting-started pages, a user guide, the query
  syntax reference, the rendered example notebooks, and an API reference. The
  theme is restyled with self-hosted IBM Plex Sans/Mono (SIL OFL 1.1) and a
  deep-teal palette tuned for both light and dark schemes.
- Project logo, applied across the README, the documentation navbar and
  landing page, the favicon and Apple touch icon, and the `og:image` used for
  link previews.
- GitHub workflows: `ci.yml` runs the gate (tests, lint, format check, type
  check) on Linux and macOS; `docs.yml` builds the documentation on every push
  and pull request and deploys it to GitHub Pages from `main`.
- CI runs the gate on Windows as well as Linux and macOS, and the pixi lockfile
  pins `win-64` alongside `linux-64` and `osx-arm64`.
- CI and documentation build badges in the README.

## Known limitations

- `CHUNK_BLOOM` search indexes are deferred.
- Object references are written as `H5T_STD_REF_OBJ` rather than the
  convention's `H5T_STD_REF`, because h5py cannot yet create the unified type.
