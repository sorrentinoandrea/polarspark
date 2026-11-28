# 0004 — Column identity before internal names: the plan keeps display names until stage 6

- **Status:** Proposed (accepted when the stage 4 branch, `column-ids`, merges)
- **Date:** 2026-11-28
- **Related:** [0001](0001-column-identity-and-hardening-plan.md) (refines its storage of internal names), [0003](0003-column-identity-delivery-plan.md) (PR 3)

## Context

ADR 0001's model stores every column in the Polars plan under a unique internal name such
as `name#12`, "so Polars never sees a duplicate", and stage 4 adds those names.

Until stage 6, no frame can hold two columns with the same display name: the join stopgap
raises first, and Polars forbids duplicates anyway. Meanwhile every operation still builds
plain-name expressions (`pl.col("name")`), and stage 5's fallback keeps doing so for code
not yet migrated. With internal names stored, each such operation needs a display-name view
of the plan and a rename back: two rename nodes per operation, for no functional gain.

Measured with Polars 1.42.1 on a 20-column frame, a rename pair around every operation
raised the time to plan and run a 50-operation chain from 0.8 ms to about 3 ms, and a
200-operation chain from 4.8 ms to 9–33 ms. Filters and column selection still reached a
Parquet scan through the renames, so the cost is planning time per query, not per row.

## Decision

- **The Polars plan keeps display names** while they are unique, which holds through
  stages 4 and 5. Stage-4 plans are identical to the plans before it.
- **Identity lives beside the plan.** `DataFrame._cols` lists the output columns in order
  as `(id, name)`. A column keeps its id while it passes through an operation unchanged
  and gets a fresh one when an operation computes, aliases or renames it, following
  Spark's analyzer:
  - row-level operations (filter, sort, limit, offset, distinct, dropDuplicates, sample,
    cache, union, subtract, intersect, dropna) keep every id;
  - `select` keeps the ids of bare column selections (`"x"`, `df["x"]`, `"*"`); aliases
    and expressions are new;
  - `withColumn`, `withColumnRenamed`, `fillna` and `replace` give new ids only to the
    columns they write; `toDF` gives all new ids;
  - grouping keys that are bare columns keep their ids; aggregates are new;
  - a USING join's merged key keeps the left key's id, the right key's for right joins,
    and gets a new id for full outer joins; other columns keep their side's ids.

  `tests/test_column_ids.py` checks these rules against the expression ids of Spark's
  analyzed plan.
- **Internal names exist but are not stored.** `_Col.internal` gives `name#id` and
  `DataFrame._internal_plan()` renames the plan to them.
- **Stage 6 stores internal names** for any frame whose display names stop being unique,
  and translates at the boundaries where display names are needed (actions, writers,
  temp views, legacy expressions).
- **No qualifier field yet.** Nothing sets one until `DataFrame.alias()` does in stage 6,
  which adds it to `_Col`.

## Alternatives considered

### Store internal names from stage 4, as 0001 describes (rejected)

It changes every plan for no behavior a user can see before stage 6, and costs the
planning time measured above. Stage 6 still pays the rename at its boundaries, but only
for frames that actually hold duplicates.

## Consequences

- Stage 4 has no observable behavior change: same plans, same `explain()` output, same
  error timing. Wrapper overhead grows by about 3 µs per operation (building a
  50-operation pipeline: 0.22 ms before, 0.36 ms after).
- Stage 5 resolves a column reference by id to that column's display name, which is
  unambiguous while names are unique.
- Stage 6 carries the switch to stored internal names; its PRs must cover the boundary
  translation and the frames that need it.
