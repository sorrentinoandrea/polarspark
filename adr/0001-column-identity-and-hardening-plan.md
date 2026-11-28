# 0001 — Column identity and the adapter hardening plan

- **Status:** Accepted; when internal names are stored in the plan is refined by [0004](0004-identity-before-internal-names.md)
- **Date:** 2026-11-28
- **Related:** [0002](0002-adapter-hardening-roadmap.md) (roadmap; this is its active track), [DESIGN.md](../DESIGN.md) §4 (semantic fidelity), [UNSUPPORTED.md](../UNSUPPORTED.md)

## Context

polarspark wraps a `pl.LazyFrame` in `DataFrame` and a finished `pl.Expr` in `Column`.
Every column reference is a plain name (`pl.col("x")`). Polars has no per-frame
namespaces and forbids duplicate column names. Spark has both: every column carries an
identity, so `a["x"]` and `b["x"]` stay distinct after a join.

This is the gap real pipelines hit first. Three concrete problems follow from it.

### 1. A silent wrong result exists today

```python
joined = a.join(b, on="id")      # a and b both have a non-key column "name"
joined.select(b["name"])         # Spark: b's name. polarspark: a's name.
```

`DataFrame.__getitem__` and `__getattr__` return `Column(pl.col(name))` with no link to the
frame they came from. Polars renames b's copy to `name_right`, so the plain lookup finds a's
column. This violates the "correct or loud" principle. No test covers it: the join tests in
`tests/test_differential.py` only share the key column.

DESIGN.md §4.7 already says duplicate names should fail at plan time. The implementation
uses Polars' `_right` suffix instead.

### 2. The common Spark join style cannot run

```python
a.join(b, a.id == b.aid).select(a.x, b.y)
df.alias("p").join(df.alias("c"), F.col("p.id") == F.col("c.parent_id"))
```

Both fail loudly today (Column-condition joins raise; `alias()` is a no-op). Both need
column identity before they can be implemented at all.

### 3. The local test oracle is missing

`run_differential` in `src/polarspark/testing.py` only executes the polars side when no JVM
is available, and compares nothing. The dev container has no Java. A run inside the
container therefore reports green without checking fidelity; only CI compares against real
Spark. Any developer or coding agent working in the container can believe work is done
when it is not.

## Decision

Adopt Spark's own model of column identity, implemented in the Python layer, delivered in
stages. Fix the oracle and the silent bug first.

### The model

- **Every column gets an ID.** Each `DataFrame` keeps an ordered list of output columns:
  `(id, display_name, qualifier)`. In the LazyFrame each column lives under a unique
  internal name such as `name#12`, so Polars never sees a duplicate.
- **Bound references match by ID.** `b["name"]` points at that exact column wherever it
  flows, so it survives joins, filters and passthrough selects.
- **Plain names resolve when an operation runs.** `F.col("name")` is resolved against the
  frame it is used on. A name matching two columns raises Spark's ambiguity error.
  Case-insensitive lookup (`spark.sql.caseSensitive=false`) lives in this same resolver.
- **Aliases set the qualifier.** After `df.alias("a")`, `F.col("a.x")` checks qualifiers
  before struct fields, which is Spark's resolution order.
- **Self-joins give the right side fresh IDs,** as Spark's analyzer does. This is what makes
  the aliased self-join work. Unqualified bound refs into an ambiguous self-join raise.
- **Actions restore display names.** Rows, pandas and Arrow allow duplicate column names,
  so `collect`, `show`, `toPandas` and `toArrow` can match Spark. Writers raise on duplicates,
  as Spark does.
- **Column conditions become joins.** Equality conjuncts between the two sides map to
  Polars `left_on`/`right_on`. Remaining predicates go through `join_where` for inner joins.
  Non-equi predicates on outer joins stay unsupported and raise.

### Stages

Each stage is a separate reviewable change. The full suite must be green against real
Spark at the end of every stage.

1. **Oracle.** Add a Java 17 runtime to `.devcontainer/Dockerfile`. Make `run_differential`
   report a skip, not a pass, when Spark is unavailable, so a green run always means
   "matches Spark".
2. **Stopgap.** Raise `AnalysisException` at join time when non-key columns overlap. This
   removes the silent wrong result immediately. Update UNSUPPORTED.md §3 accordingly.
3. **Spec as tests.** Write differential tests for every namespace case and mark them
   `xfail(strict=True)` with a reason: bound refs after joins, Column-condition joins,
   aliased self-joins, ambiguous plain names, outer-join key columns accessed through the
   right frame, case-insensitive names. Real Spark supplies every expected result.
   **This stage is the spec and gets the closest human review.**
4. **Column IDs.** Add the output-column list and unique internal names to `DataFrame`, and
   restore display names at actions. No observable behavior change.
5. **Deferred Columns.** Make `Column` resolve against a frame when an operation runs.
   Keep a fallback that resolves plain names exactly as today, so `functions.py`,
   `window.py` and `group.py` migrate one module at a time with the suite green between
   modules. **Review the new `Column` class once before the mechanical migration starts.**
6. **Features.** Qualifiers, fresh IDs for self-joins, Column-condition joins,
   case-insensitive lookup. Each turns some stage-3 `xfail`s into passes; remove the marker
   in the same change.

### Working rules (for humans and coding agents)

- Never edit, delete or `xfail` an existing test to get a green run without stating why in
  the change description.
- Never hand-write an expected result. Real Spark produces it.
- Move items off UNSUPPORTED.md as they start working, in the same change.
- Keep DESIGN.md §8 performance guardrails. Deferred resolution adds Python work per
  operation, never per row, and must not change the Polars plan beyond renames.
- Record any change to this plan as a new ADR that supersedes this one.

## Alternatives considered

### Temporary alias view (rejected)

Leave `Column` as a finished `pl.Expr`. Bound refs compile to internal names; before each
operation the frame adds temporary aliases for every unambiguous display name and every
qualified name, so plain-name expressions resolve unchanged. Ambiguity is detected from
`expr.meta.root_names()`.

This avoids touching `functions.py`, which was its whole advantage. Rejected because:
- it is a hidden invariant every operation must respect, and a later change that does not
  know about it can break resolution without a failing test;
- star expansion, window columns, explode and pivot each need special handling;
- it would eventually be replaced by the full model, so we would pay twice.

With an LLM doing most of the mechanical migration, the typing it saved is no longer the
main cost. Review and correctness are, and the full model is easier to review because each
piece mirrors a documented Spark concept.

### Writing our own engine (rejected)

Most UNSUPPORTED.md entries are not engine limits. They are either impossible on any engine
(RNG and row-order parity), fixable in this Python layer (namespaces, case sensitivity), or
missing kernels that a Polars expression plugin in Rust can supply. Only `MapType`,
streaming and the RDD API truly need a different engine. A full engine is a multi-year,
team-sized project. Existing Rust projects on DataFusion, such as Sail and Comet, already
cover that route.

### Spark-exact Rust kernels (deferred, separate track)

A Polars plugin crate with Spark-exact `hash`/`xxhash64`, `approx_count_distinct`,
Java-compatible regex via `fancy-regex`, and Java date-format tokens. Independent of this
decision; can start any time after stage 1, since it needs the same oracle. Ship it as a
separate maturin-built package so polarspark stays pure Python. Would get its own ADR.

## Consequences

- Positive: removes a silent wrong result; unlocks the most common Spark join style,
  aliased self-joins and case-insensitive names; brings the implementation in line with
  DESIGN.md §4.6 and §4.7.
- Negative: the largest refactor polarspark has had; `Column` gains a resolution step;
  internal names (`x#12`) appear in Polars plans and error messages unless translated back.
- Follow-up: once stage 6 lands, revisit UNSUPPORTED.md §1 and §3 entries for `alias`,
  duplicate columns, join suffixes and case sensitivity.

## Side note: `input_file_name()`

Listed as "cannot work", but Polars (1.42.1 in `uv.lock`) supports `include_file_paths` on
parquet, CSV and NDJSON scans. It is implementable as a hidden column added at scan time,
excluded from star expansion, formatted as a `file://` URI like Spark. Independent of this
plan.
