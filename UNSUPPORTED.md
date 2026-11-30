# Unsupported constructs

The canonical list of pyspark surface that polarspark does not run, split by
*why*. Everything here fails **loudly** (`PolarsparkNotImplementedError`) —
nothing silently returns different results than Spark. Updated as coverage
grows; items move off this list, they never silently change behavior.

## 1. Cannot work (no faithful polars mapping exists)

| Construct | Why | Workaround |
|---|---|---|
| RDD API (`df.rdd`, `sparkContext`, `parallelize`) | polars has no row-level distributed collection | stay on the DataFrame API |
| `MapType` / `create_map` / `map_keys` / `map_values` | polars has no map dtype | `ArrayType(StructType([key, value]))` or a fixed-field struct |
| Structured Streaming (`readStream`, `writeStream`) | no streaming engine in polars | real Spark |
| `F.rand()` / `F.randn()` | can never produce the same rows as Spark (different RNG, no seed parity) — silent divergence by construction | generate randomness outside the shared pipeline |
| `input_file_name()` | polars does not track source file per row | derive from the path you scanned |
| Regex backreferences and lookaround (`\1`, `(?=`, `(?!`, `(?<=`, `(?<!`) in `rlike`/`regexp_*`/`split` | Rust regex engine has no such constructs | rewrite the pattern |
| `df.alias("a")` + qualified refs (`col("a.x")`) for self-joins | polars has no per-frame namespaces; duplicate names are illegal | rename columns before joining |
| Exact nondeterminism parity (row order after shuffle, tie-breaking in `first`/`row_number` ties, `monotonically_increasing_id` values) | Spark itself doesn't guarantee these | don't depend on them on either engine |

## 2. Accepted no-ops (performance hints that have no polars meaning)

These run and return correct results; they just do nothing:

`repartition`, `coalesce(n)`, `hint`, `broadcast`, `persist`/`unpersist`
(persist maps to polars plan caching), `master(...)`, `enableHiveSupport()`,
`spark.conf` keys we don't consume, `numPartitions` arguments.

`spark_partition_id()` returns 0 for every row (single "partition").

## 3. Known semantic divergences (deliberate, documented)

| Area | polarspark behavior | Spark behavior |
|---|---|---|
| ANSI mode | fidelity target is **non-ANSI** Spark 3.5: invalid casts give NULL | ANSI Spark raises |
| Integer overflow | polars errors or saturates depending on op | non-ANSI Spark wraps silently — if you relied on wrapping, that's a bug anyway |
| Case-insensitive column names | polarspark is always case-sensitive | Spark default resolves `ID` == `id` |
| Join with overlapping non-key columns (`join` inner/left/right/outer, `crossJoin`, self-joins) | `AnalysisException` when the join is built; rename or drop the column on one side first. Semi and anti joins are unaffected (they return only the left side's columns) | Spark keeps both same-named columns; `other["x"]` picks the right one, and only a plain-name reference (`"x"`) fails as ambiguous. Lifted by [ADR 0001](adr/0001-column-identity-and-hardening-plan.md) stage 6 |
| Join key read through one side after an outer join (`a.join(b, "id", "left").select(b["id"])`) | **silently** returns the merged key, never null | `b["id"]` is b's own key: null where b had no matching row. Select the merged `"id"` instead. Spec: `tests/test_spec_column_identity.py` §3 |
| Column reference taken from an unrelated frame (`a.select(b["x"])`) | **silently** resolves by name in `a` | `AnalysisException` (missing attribute), unless `b` was derived from `a`. Spec: `tests/test_spec_column_identity.py` §2 |
| `percentile_approx` / `approx_count_distinct` | different approximation algorithms; values agree only approximately | — |
| `spark.sql()` dialect | polars' SQL engine (PostgreSQL-flavored); most simple SELECT/GROUP BY/JOIN work, Spark-specific syntax (`LATERAL VIEW`, hints, `DISTRIBUTE BY`) does not | — |
| `agg({...})` with several entries | output columns in the dict's order | ordered by a Java hash map of the entries (PySpark passes the dict to the JVM as a map). Pass Columns, `agg(F.sum("x"), F.max("y"))`, for a fixed order on both |
| Names of unaliased `F.expr()` / `selectExpr()` expressions | polars' SQL naming: `selectExpr("i * 2")` is named `i` | Spark prints the parsed SQL: `(i * 2)`. Alias them (`"i * 2 AS j"`). Every other unaliased expression is named as Spark names it (`tests/test_default_names.py`) |
| Float formatting in `show()`/casts to string | minor formatting differences | — |
| Timestamps in `collect()` | naive datetimes holding **session-timezone** wall time | naive datetimes in the **driver OS** timezone — identical whenever driver TZ == session TZ (run drivers in UTC) |
| `TimestampNTZType` | collapses into `TimestampType` (both are naive polars datetimes) | distinct types |
| `cast(timestamp -> long)` | polars yields microseconds since epoch, Spark yields seconds | use `F.unix_timestamp()` instead, which is correct on both |
| Timestamps in CSV/JSON output | naive ISO strings without offset | session-tz offset suffix |
| `sample`, `randomSplit` | materialize eagerly; different rows than Spark for the same seed | — |

## 4. Not yet implemented (raise loudly today; implementable on demand)

- `join` on a Column condition (`df.a == other.b`) — needs polars `join_where`
  mapping; use `on="name"` / `on=[...]` for now
- Window frames other than: default, `rowsBetween(unboundedPreceding, currentRow)`,
  `rowsBetween(-n, 0)`, `rowsBetween(unbounded, unbounded)`;
  `rangeBetween` with numeric offsets. `nth_value` takes the same frames except
  `rowsBetween(-n, 0)`
- Running windows for aggregates other than sum/avg/min/max/count/first/last
- `posexplode`, `exceptAll`, `intersectAll`, `show(vertical=True)`
- Hash/crypto functions: `md5`, `sha1`, `sha2`, `crc32`, `hash`, `xxhash64`;
  `soundex`, `levenshtein` (candidates for a small rust plugin)
- `split` with a regex pattern or `limit` argument;
  multi-character pad in `lpad`/`rpad`
- Date format tokens without a chrono equivalent: week-of-month `W/F`,
  era `G`, quarter `Q` in format strings, `w` (week-year), zone-id `V/O/x`
- `write.partitionBy` (single-file writes), write mode `append`, `saveAsTable`,
  `insertInto`, ORC, JDBC, Delta (delta-rs planned), `struct<...>` in DDL strings
- `spark.udf.register`, `df.summary`,
  `df.stat.freqItems` / `crosstab` / `sampleBy` (corr/cov/approxQuantile work)

## Performance notes (supported, but mind the cost)

- `F.udf` runs row-wise Python via `map_elements` — correct but 10–100×
  slower than native expressions; it warns on use. Prefer `F.pandas_udf`,
  which maps to vectorized `map_batches` and stays fast.
- `groupBy().pivot()` without an explicit `values=` list scans the pivot
  column eagerly to discover values (Spark does the same).
- `sample`/`randomSplit`/`checkpoint`/`describe` materialize the frame.
- Every window spec with an `orderBy` costs one sort of the frame (Spark
  pays the same in its window exchange).
