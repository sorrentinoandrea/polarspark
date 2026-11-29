# 0003 — Column identity delivery plan: one pull request per stage

- **Status:** Accepted
- **Date:** 2026-11-28
- **Related:** [0001](0001-column-identity-and-hardening-plan.md) (the stages this delivers; refines, does not supersede), [0002](0002-adapter-hardening-roadmap.md) (roadmap)

## Context

ADR 0001 splits the column identity work into six stages and requires each to be a
separate reviewable change with the full suite green against real Spark. It does not say
how stages map to branches and merges, and two stages are too large for one review:
stage 5 migrates every module that builds columns (`functions.py` alone is about 1,160
lines), and stage 6 bundles four independent features.

Stage 1 (local Spark oracle) is done: it landed on `main` as `ec3188d`.

polarspark has one developer. GitHub does not let a pull request's author approve it, so
there is no approval step; the gate before merging is CI against real Spark.

## Decision

Deliver the remaining stages as eight or more branches, each merged into `main` on its
own, in this order:

| PR | Stage (0001) | Scope | Why it is separate | Status |
|---|---|---|---|---|
| 1 | 2 — Stopgap | Raise `AnalysisException` at join time when non-key columns overlap; update UNSUPPORTED.md §3 | Small; removes today's silent wrong result now instead of after the refactor | Done |
| 2 | 3 — Spec as tests | Differential tests for every namespace case, marked `xfail(strict=True)` with a reason | Tests only, no production code; 0001 flags it for the closest review | Done: `tests/test_spec_column_identity.py` |
| 3 | 4 — Column IDs | Output-column list with ids in `DataFrame`, propagated as Spark's analyzer does; internal names defined but not yet stored in the plan ([0004](0004-identity-before-internal-names.md)) | Must change no observable behavior, which is only checkable in isolation | Done |
| 4 | 5a — `Column` class | The new deferred-resolution `Column`, with the fallback that resolves plain names as today | 0001 requires one review of this class before the mechanical migration | Done: `Column` and `DataFrame._reference`; `F.col` and `F.when` moved with it |
| 5 | 5b — Migrate `functions.py` | Move `functions.py` onto the new `Column` | Largest module; suite green before the next one starts | Done: `_agg` sources and window-function arguments stay polars expressions until PRs 6 and 7; `F.expr` stays one by design |
| 6 | 5b — Migrate `window.py` | Move `window.py` onto the new `Column` | One module per PR shows exactly where a break came from | Done: window keys, window-function arguments and `_agg` sources are Columns, resolved against the frame when select/withColumn applies the window; pivot resolves its `_agg` source against its frame too |
| 7 | 5b — Migrate `group.py` | Move `group.py` onto the new `Column` | Same | Done: grouping keys are Columns, resolved against the frame by each operation (a key that is no expression on its own still raises at `groupBy()`); `agg()` resolves its Columns against the frame; `sum()`/`avg()`/`min()`/`max()` and `pivot()` build column references. Stage 5 is done |
| 8+ | 6 — Features | One PR each: qualifiers, fresh IDs for self-joins, Column-condition joins, case-insensitive lookup | Each turns some stage-3 `xfail`s into passes; remove those markers in the same PR | Next |

Rules for every PR:

- Work on a feature branch, never directly on `main`.
- Merge only when the full suite is green against real Spark: locally in the dev container,
  and in CI, which sets `POLARSPARK_REQUIRE_SPARK=1` so a missing Spark fails instead of
  skipping.
- Merge by fast-forward or through a GitHub pull request, whichever is convenient. No
  approval is required.
- Update the Status column here in the PR that changes it.

## Alternatives considered

### One pull request for all of 0001 (rejected)

It would touch most of `src/polarspark/sql/` at once, too much to review carefully, and a
failure would not point at a stage. It also contradicts 0001's own rule that each stage is
a separate reviewable change.

### One long-lived branch with a commit per stage, merged at the end (rejected)

It keeps per-stage review, but the stopgap fix would wait for the whole refactor, and
nothing would reach `main` until the end, so CI would not confirm each stage as it landed.

## Consequences

- `main` passes through intermediate states. They are acceptable: after PR 1, joins with
  overlapping column names fail loudly instead of answering wrongly ("correct or loud"),
  and the strict `xfail`s from PR 2 keep the suite green while features are missing.
- The stage-6 count is not fixed; a feature that proves larger than expected may split
  further without a new ADR.
- When the last PR merges, mark the column identity track done in 0002 and pick the next
  track there.
