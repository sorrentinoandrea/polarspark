# 0002 — Adapter hardening roadmap

- **Status:** Accepted
- **Date:** 2026-11-28
- **Related:** [0001](0001-column-identity-and-hardening-plan.md), [DESIGN.md](../DESIGN.md), [UNSUPPORTED.md](../UNSUPPORTED.md)

## Context

Reviewing polarspark against real PySpark usage surfaced several independent hardening
tracks. Doing them in parallel would spread review attention thin, and most of them depend
on a working local test oracle. This record lists every track identified so far and fixes
the order.

## Decision

Work on **column identity only** until it is done. Defer every other track. A deferred
track starts with its own ADR, which links back here.

| Track | Status | Notes |
|---|---|---|
| Local Spark oracle | **Done**, stage 1 of 0001 | Java 17 in the dev container; missing Spark reports skip, not pass; CI sets `POLARSPARK_REQUIRE_SPARK=1` so a missing Spark fails there. Every other track depends on it. |
| Join stopgap | **Active**, stage 2 of 0001 | Raise on overlapping non-key columns; removes a silent wrong result. |
| Column identity | **Active**, [0001](0001-column-identity-and-hardening-plan.md) | Spark-style column IDs, deferred resolution, qualifiers, Column-condition joins, case-insensitive names. |
| Spark-exact Rust kernels | Deferred | Polars plugin crate: `hash`/`xxhash64`, `approx_count_distinct`, Java-compatible regex, Java date tokens, `levenshtein`/`soundex`. Separate maturin package. |
| `input_file_name()` | Deferred | Implementable via Polars `include_file_paths` on scans; hidden column, `file://` URI format. |
| Fuzz testing | Deferred | DESIGN.md §7: hypothesis-generated frames and operation chains, run differentially. Finds the divergences nobody predicted. |
| Usage scan | Deferred | DESIGN.md §6: inventory pyspark symbols our pipelines actually use; that list, not UNSUPPORTED.md, sets coverage priority. |
| Remaining semantic gaps | Deferred | NaN ordering and join equality, type coercion table, unsupported window frames (UNSUPPORTED.md §4). |
| Performance guardrails | Deferred | DESIGN.md §8 benchmark suite does not exist yet; needed before deferred Column resolution ships widely. |
| CI fidelity | Deferred | Golden results or a pinned Spark version matrix so comparisons are repeatable outside CI. |

Not tracks: RNG parity, row-order parity, `MapType`, streaming and the RDD API. These are
engine limits or impossible on any engine; they stay on UNSUPPORTED.md §1.

## Consequences

- Review effort concentrates on one change stream at a time.
- Known gaps stay open longer. They remain loud (`PolarsparkNotImplementedError`) except
  the join suffix case, which the stopgap closes first.
- When 0001 completes, pick the next track here and update this table. Likely order:
  performance guardrails, usage scan, fuzz testing, then kernels and semantic gaps as the
  scan and fuzzer dictate.
