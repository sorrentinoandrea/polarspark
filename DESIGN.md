# polarspark — a PySpark-compatible API on Polars

**Status:** draft v0.1 · 2026-07-12
**Goal:** run unmodified PySpark DataFrame code on Polars, so interactive / small-data
workloads (≲100M rows) get Polars speed while batch workloads keep running on real Spark —
without maintaining two implementations of the business logic.

---

## 1. Problem

- Spark is the standard for batch DataFrame processing, but JVM startup, task scheduling
  and shuffle overhead make it painfully slow for interactive use.
- Polars is 10–100× faster in that regime but has a different API.
- Writing pipelines twice (PySpark + Polars) doubles the maintenance cost and guarantees drift.

**Success criterion:** a pipeline written once against the `pyspark.sql` API produces
*identical results* on either engine, selected by a single switch at the entrypoint.

## 2. Prior art (read before building)

| Project | What it does | Why it doesn't solve this |
|---|---|---|
| `sqlframe` | PySpark DataFrame API → SQLGlot → SQL engines (DuckDB, Snowflake, BigQuery, …) | No Polars backend; SQL-generation architecture fits SQL engines, not Polars' expression API |
| `duckdb.experimental.spark` | Spark API compat layer shipped inside DuckDB | Engine is DuckDB, not Polars; coverage is partial |
| Ibis | One portable API, many backends (incl. Polars *and* PySpark) | Requires rewriting code in Ibis — violates "unmodified PySpark code" |
| Spark Connect | Client/server protocol; a server could be Polars-backed | Implementing a Spark Connect server is a much larger project |
| `pyspark.pandas` | pandas API on Spark | Opposite direction |

**Decision checkpoint before Phase 1:** if the *real* requirement is "fast local engine"
rather than "Polars specifically", evaluate `sqlframe` (DuckDB backend) first — it exists
today and DuckDB's interactive performance is in Polars' class. Build polarspark if
(a) Polars is a hard requirement, or (b) sqlframe's coverage/fidelity proves insufficient
for our pipelines. The differential test harness in §7 is engine-agnostic, so building it
first lets us evaluate sqlframe with the same tooling.

## 3. Core architecture

The mapping is natural because both engines are lazy:

| PySpark | Polars | polarspark shim |
|---|---|---|
| `DataFrame` (lazy plan) | `pl.LazyFrame` | `DataFrame` wraps a `LazyFrame` |
| `Column` (expression tree) | `pl.Expr` | `Column` becomes an `Expr` when an operation resolves it against its frame (ADR 0001 stage 5) |
| `F.*` functions | `pl.*` / expr methods | `functions.py` maps 1:1 where possible |
| Actions (`collect`, `show`, `count`, `toPandas`, `write`) | `.collect()` | trigger materialization |
| `SparkSession` | (none needed) | thin object holding config + catalog of temp views |
| `StructType` / `DataType` | `pl.Schema` / dtypes | bidirectional type mapping |
| `Window` spec | `.over()` / `rolling_*` / `cum_*` | `window.py` |
| `GroupedData` | `LazyFrame.group_by` | `group.py` |

```
polarspark/
  sql/
    session.py      SparkSession, Builder, catalog (temp views for spark.sql)
    dataframe.py    DataFrame, DataFrameNaFunctions, DataFrameStatFunctions
    group.py        GroupedData (groupBy/agg/pivot)
    column.py       Column (operators, when/otherwise, cast, alias, ...)
    functions.py    F.* (~400 functions in pyspark; tiered coverage, §6)
    types.py        StructType/StructField/ArrayType/... ↔ polars dtypes
    window.py       Window, WindowSpec (rowsBetween/rangeBetween)
    readwriter.py   DataFrameReader/Writer (parquet, csv, json, delta later)
  _semantics.py     Spark-fidelity shims: safe division, sort null order, regex, ...
  _errors.py        PySparkNotImplementedError with actionable messages
  testing/          differential harness (§7)
```

### Drop-in mechanism

Application code keeps importing `pyspark.sql`. One switch at the entrypoint:

```python
if os.environ.get("PIPELINE_ENGINE") == "polars":
    import polarspark
    polarspark.activate()          # registers polarspark.sql as sys.modules["pyspark.sql"] etc.
from pyspark.sql import SparkSession, functions as F   # resolves to either engine
```

`activate()` must run before any `pyspark` import and refuses (loudly) to run after.
Library code needs zero changes. Real pyspark being installed in the same env is fine —
activation just shadows the module entries for this process.

## 4. Semantic fidelity — the actual hard part

API shape is mechanical; *silent result divergence* is the project risk. Known gaps, each
needing a shim in `_semantics.py` plus a differential test:

1. **Division by zero:** Spark returns `NULL`; Polars returns `inf`/panics by int-div.
   Wrap `/` as `pl.when(rhs != 0).then(lhs / rhs)`.
2. **Sort null ordering:** Spark default = nulls first (asc) / last (desc); Polars default
   differs. Always pass explicit `nulls_last=` mapped from Spark rules; support
   `asc_nulls_last()` etc.
3. **NaN vs NULL:** Spark treats NaN > any float in ordering and NaN = NaN in joins/set-ops;
   Polars keeps IEEE semantics. Shim in sort/join keys for float columns (opt-in strictness
   level — full NaN fidelity costs performance, and most pipelines never hit it).
4. **Regex dialect:** Spark = Java regex; Polars = Rust `regex` (no backrefs, no lookaround).
   Translate common patterns; raise on untranslatable ones rather than mis-match.
5. **1-indexing:** `substring`, `instr`, `element_at` are 1-based in Spark. Adjust in shims.
6. **Case-insensitive column resolution:** Spark resolves `df["ID"]` to column `id`;
   Polars is case-sensitive. Resolve names through a case-insensitive lookup honoring
   `spark.sql.caseSensitive`.
7. **Duplicate column names:** legal in Spark (post-join), illegal in Polars. Adopt
   Polars' restriction; fail with a clear error at plan build time (this is a *good* error —
   duplicate columns are a bug factory in Spark too).
8. **Type coercion & overflow:** Spark implicitly widens and (non-ANSI mode) wraps on
   overflow; Polars is stricter. Implement Spark's coercion table in `cast`/binary-op shims;
   document that ANSI-mode Spark is the fidelity target (it errors like Polars does).
9. **Timestamps:** Spark `TimestampType` is session-timezone-relative; map to
   `pl.Datetime("us", tz)` using session config `spark.sql.session.timeZone`.
10. **UDFs:** `F.udf` → `map_elements` (slow but correct). Warn on use; `pandas_udf` can map
    to `map_batches` and stay fast.
11. **Order guarantees:** Spark guarantees no row order after shuffle ops; Polars is often
    stable. No shim needed, but the *test harness must compare order-insensitively* except
    after explicit `orderBy`.

**Principle: correct or loud.** Every unimplemented function/parameter raises
`NotImplementedError` naming the feature and the tracking issue. A wrapper that silently
returns different numbers than Spark is worse than no wrapper.

## 5. `spark.sql()` support

Out of scope for MVP. Later: SQLGlot-transpile Spark SQL → Polars' SQL dialect for the easy
subset; temp views registered via `createOrReplaceTempView` live in the session catalog and
map to `pl.SQLContext`. Pipelines that are mostly SQL-strings are better served by sqlframe.

## 6. API coverage strategy

pyspark.sql has ~400 functions and ~100 DataFrame methods; implementing everything up front
is a mistake. Instead:

1. **Usage scan first:** a small AST tool (`polarspark.testing.scan`) walks our real
   pipeline repos and inventories every pyspark attribute actually used → *that* is the
   coverage target, typically 60–100 symbols.
2. **Tier 1 (MVP):** select/withColumn(s)/filter/where, join (all types), groupBy+agg,
   orderBy, union(ByName), distinct/dropDuplicates, limit, drop/rename, when/otherwise,
   cast, lit, col, alias, arithmetic/comparison/boolean operators, ~50 top functions
   (string, date, math, agg), createDataFrame, read/write parquet+csv, collect/show/count/
   toPandas/toArrow.
3. **Tier 2:** Window functions, na.* / fillna/dropna, pivot, explode & friends,
   array/map/struct functions, remaining top-200 functions, UDFs.
4. **Tier 3:** spark.sql subset, streaming-shaped no-ops, partitioned writes, Delta via
   delta-rs.

## 7. Testing: differential by construction

The test suite is the product. Every operation gets a case that runs on **both** engines and
compares results:

```python
@both_engines
def test_groupby_sum(spark):          # `spark` is real SparkSession or polarspark's
    df = spark.createDataFrame([(1, "a"), (2, "a"), (None, "b")], "v INT, k STRING")
    out = df.groupBy("k").agg(F.sum("v").alias("s"))
    return out                        # harness collects both, compares order-insensitively
```

- Comparison: canonicalize to Arrow tables, sort by all columns, compare values *and* schema
  (Spark type ↔ declared polarspark type).
- Real PySpark needs a JVM — not present in this devcontainer. CI runs the differential
  suite in a JVM image; locally, tests run polars-side only against **recorded golden
  results** checked in from CI.
- Later: property-based fuzzing (hypothesis) generating random frames + operation chains,
  which is how the semantic gaps we *haven't* predicted get found.
- Pin a PySpark version as the fidelity reference (propose 3.5.x LTS); CI matrix adds
  versions as needed.

## 8. Performance guardrails

The wrapper must not eat Polars' advantage:

- Everything stays on `LazyFrame` until an action; shims compose `pl.Expr`s, never
  materialize per-op.
- No per-row Python except explicit UDFs (which warn).
- Benchmark suite (a few representative pipelines) tracked in CI: polarspark must stay
  within ~1.2× of hand-written Polars, and the wrapper build/translate overhead per query
  must stay < 1ms-class (it's just Python object wrapping).

## 9. Risks

| Risk | Mitigation |
|---|---|
| Long tail of semantic differences → silent wrong results | correct-or-loud principle; differential + fuzz testing; ANSI-Spark as fidelity target |
| Coverage treadmill (pyspark keeps adding API) | usage-scan-driven scope; NotImplementedError everywhere else |
| Duplicate effort vs sqlframe/duckdb ecosystem | §2 decision checkpoint before Phase 1 |
| `activate()` import-order footguns | refuse late activation; document entrypoint pattern; provide pytest plugin |
| Window/frame semantics mismatch (rangeBetween) | Tier 2, gated on dedicated differential tests before release |

## 10. Milestones

- **M0 (spike, done):** prove Column-wraps-Expr and DataFrame-wraps-LazyFrame compose —
  see `spike/poc.py`.
- **M1:** Tier 1 API + differential harness + CI with real PySpark; run one real pipeline
  end-to-end on both engines.
- **M2:** usage scan over our pipeline repos; close the gap it reports; Tier 2 window/na.
- **M3:** benchmarks, docs, `activate()` hardening, internal release.
