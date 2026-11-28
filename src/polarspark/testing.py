"""Differential-testing helpers: run the same pipeline on polarspark and real
PySpark and assert the results match (order-insensitive, float-tolerant)."""

from __future__ import annotations

import math
from typing import Any, Callable


def rows_of(df: Any) -> tuple[list[str], list[tuple]]:
    """Engine-agnostic collect: (column names, list of value tuples)."""
    collected = df.collect()
    columns = df.columns
    return list(columns), [tuple(r) for r in collected]


def _normalize(v: Any) -> Any:
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        return round(v, 9)
    if isinstance(v, list):
        return tuple(_normalize(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, _normalize(x)) for k, x in v.items()))
    return v


def _sort_key(row: tuple) -> str:
    return repr(tuple(_normalize(v) for v in row))


def assert_same_result(
    got_df: Any, expected_df: Any, ordered: bool = False, float_tol: float = 1e-6
) -> None:
    got_cols, got = rows_of(got_df)
    exp_cols, exp = rows_of(expected_df)
    assert got_cols == exp_cols, f"column mismatch: {got_cols} != {exp_cols}"
    assert len(got) == len(exp), f"row count mismatch: {len(got)} != {len(exp)}"
    if not ordered:
        got = sorted(got, key=_sort_key)
        exp = sorted(exp, key=_sort_key)
    for i, (g, e) in enumerate(zip(got, exp)):
        assert len(g) == len(e), f"row {i}: arity {len(g)} != {len(e)}"
        for j, (gv, ev) in enumerate(zip(g, e)):
            _assert_value(gv, ev, f"row {i} col {got_cols[j]}", float_tol)


def _assert_value(gv: Any, ev: Any, where: str, tol: float) -> None:
    if isinstance(gv, list) and isinstance(ev, list):
        assert len(gv) == len(ev), f"{where}: list length {len(gv)} != {len(ev)}"
        for k, (g2, e2) in enumerate(zip(gv, ev)):
            _assert_value(g2, e2, f"{where}[{k}]", tol)
        return
    if isinstance(gv, float) and isinstance(ev, float):
        if math.isnan(gv) and math.isnan(ev):
            return
        assert gv == ev or abs(gv - ev) <= tol * max(1.0, abs(ev)), (
            f"{where}: {gv} != {ev}"
        )
        return
    # int/float cross-engine width differences (e.g. count) compare by value
    if isinstance(gv, (int, float)) and isinstance(ev, (int, float)) \
            and not isinstance(gv, bool) and not isinstance(ev, bool):
        assert gv == ev, f"{where}: {gv} != {ev}"
        return
    assert gv == ev, f"{where}: {gv!r} != {ev!r}"


def run_differential(
    build: Callable[[Any, Any, Any], Any],
    polars_session: Any,
    spark_session: Any | None,
    ordered: bool = False,
) -> None:
    """build(spark, F, Window) -> DataFrame, executed on both engines.

    With no spark_session (no JVM), the polars side still runs, so a crash
    there fails the test, but the test is then skipped rather than passed:
    nothing was compared, so a green run must never come from this path.
    """
    from polarspark.sql import Window as PWindow
    from polarspark.sql import functions as PF

    got = build(polars_session, PF, PWindow)
    if spark_session is None:
        got.collect()
        import pytest

        pytest.skip("no Spark session: polars side ran, result not compared")
    from pyspark.sql import Window as SWindow  # type: ignore[import-not-found]
    from pyspark.sql import functions as SF

    expected = build(spark_session, SF, SWindow)
    assert_same_result(got, expected, ordered=ordered)
