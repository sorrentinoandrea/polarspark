"""Spark window functions on polars.

Strategy: Spark guarantees no row order after wide transformations, so we are
free to sort the whole frame by (partition keys, order keys) — the same thing
Spark's window exchange does — and then evaluate everything with polars
`.over(partition)`, where cumulative/positional expressions see rows in window
order. Ranking functions become int_range / distinct-count tricks; running
aggregates become cum_*; Spark's default RANGE frame (which includes peer rows,
i.e. order-key ties) is recovered by broadcasting the value at the last peer of
each tie group.

Frames supported:
- default (orderBy present): RANGE unboundedPreceding..currentRow
- rowsBetween(unboundedPreceding, currentRow)
- rowsBetween(unboundedPreceding, unboundedFollowing) / no orderBy
- rowsBetween(-n, 0) for sum/min/max/avg (rolling)
Anything else raises (see UNSUPPORTED.md).
"""

from __future__ import annotations

import copy
import sys
from typing import Any

import polars as pl

from polarspark.errors import unsupported
from polarspark.sql.column import Column, col_or_lit, sql_of

__all__ = ["Window", "WindowSpec"]


class WindowSpec:
    def __init__(self):
        self._partition: list[pl.Expr] = []
        # (expr, descending, nulls_last)
        self._order: list[tuple[pl.Expr, bool, bool]] = []
        self._frame: tuple[str, int, int] | None = None  # ("rows"|"range", start, end)
        # Spark's SQL text for the keys, for the window's generated column name
        self._partition_sql: list[str] = []
        self._order_sql: list[str] = []

    def _copy(self) -> "WindowSpec":
        s = WindowSpec()
        s._partition = list(self._partition)
        s._order = list(self._order)
        s._frame = self._frame
        s._partition_sql = list(self._partition_sql)
        s._order_sql = list(self._order_sql)
        return s

    def partitionBy(self, *cols: Any) -> "WindowSpec":
        s = self._copy()
        cols = _flatten(cols)
        s._partition = [col_or_lit(c) for c in cols]
        s._partition_sql = [sql_of(c) for c in cols]
        return s

    def orderBy(self, *cols: Any) -> "WindowSpec":
        s = self._copy()
        order, order_sql = [], []
        for c in _flatten(cols):
            if isinstance(c, Column):
                desc, nl = c._sort if c._sort is not None else (False, False)
                order.append((c.expr, desc, nl))
                order_sql.append(c._sql_text() if c._sort is not None
                                 else f"{c._sql_text()} ASC NULLS FIRST")
            else:
                order.append((pl.col(c), False, False))
                order_sql.append(f"{c} ASC NULLS FIRST")
        s._order, s._order_sql = order, order_sql
        return s

    def rowsBetween(self, start: int, end: int) -> "WindowSpec":
        s = self._copy()
        s._frame = ("rows", start, end)
        return s

    def rangeBetween(self, start: int, end: int) -> "WindowSpec":
        s = self._copy()
        s._frame = ("range", start, end)
        return s


class Window:
    unboundedPreceding: int = -sys.maxsize
    unboundedFollowing: int = sys.maxsize
    currentRow: int = 0

    @staticmethod
    def partitionBy(*cols: Any) -> WindowSpec:
        return WindowSpec().partitionBy(*cols)

    @staticmethod
    def orderBy(*cols: Any) -> WindowSpec:
        return WindowSpec().orderBy(*cols)

    @staticmethod
    def rowsBetween(start: int, end: int) -> WindowSpec:
        return WindowSpec().rowsBetween(start, end)

    @staticmethod
    def rangeBetween(start: int, end: int) -> WindowSpec:
        return WindowSpec().rangeBetween(start, end)


def _flatten(cols: tuple) -> list:
    out = []
    for c in cols:
        if isinstance(c, (list, tuple)):
            out.extend(c)
        else:
            out.append(c)
    return out


def apply_window(col: Column, spec: WindowSpec) -> Column:
    """Column.over(spec): defer to DataFrame resolution (needs a frame sort)."""
    if not isinstance(spec, WindowSpec):
        raise TypeError(f"over() expects a WindowSpec, got {type(spec).__name__}")
    marked = copy.copy(col)
    marked._window = (spec, col)
    marked._sql = f"{col._sql_text()} OVER ({_spec_sql(spec, col)})"
    marked._top = None
    return marked


_ROWS_TO_CURRENT = {"row_number", "rank", "dense_rank", "percent_rank", "ntile"}


def _spec_sql(spec: WindowSpec, inner: Column) -> str:
    """The OVER (...) text Spark prints for this window and function."""
    parts = []
    if spec._partition_sql:
        parts.append("PARTITION BY " + ", ".join(spec._partition_sql))
    if spec._order_sql:
        parts.append("ORDER BY " + ", ".join(spec._order_sql))
    parts.append(_frame_sql(spec, inner))
    return " ".join(parts)


def _frame_sql(spec: WindowSpec, inner: Column) -> str:
    kind = getattr(inner, "_wf_kind", None)
    if kind in _ROWS_TO_CURRENT:
        return "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"
    if kind == "cume_dist":
        return "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"
    if kind in ("lag", "lead"):
        n = inner._wf_args[1] if kind == "lead" else -inner._wf_args[1]
        return f"ROWS BETWEEN {n} FOLLOWING AND {n} FOLLOWING"
    if spec._frame is not None:
        unit, start, end = spec._frame
        return f"{unit.upper()} BETWEEN {_bound_sql(start)} AND {_bound_sql(end)}"
    if spec._order:
        return "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"
    return "ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING"


def _bound_sql(v: int) -> str:
    # Spark prints offsets as FOLLOWING, negative ones included (-2 FOLLOWING)
    if v <= Window.unboundedPreceding:
        return "UNBOUNDED PRECEDING"
    if v >= Window.unboundedFollowing:
        return "UNBOUNDED FOLLOWING"
    return "CURRENT ROW" if v == 0 else f"{v} FOLLOWING"


# --- resolution, called from DataFrame ------------------------------------------


def sort_for_window(lf: pl.LazyFrame, spec: WindowSpec) -> pl.LazyFrame:
    """Sort the frame so window order == row order within each partition."""
    if not spec._order:
        return lf
    by = [e for e, _, _ in spec._order]
    desc = [d for _, d, _ in spec._order]
    nl = [n for _, _, n in spec._order]
    if spec._partition:
        by = spec._partition + by
        desc = [False] * len(spec._partition) + desc
        nl = [False] * len(spec._partition) + nl
    return lf.sort(by=by, descending=desc, nulls_last=nl, maintain_order=True)


def window_expr(wcol: Column) -> pl.Expr:
    """Build the polars expression for a window-marked Column (frame pre-sorted)."""
    spec, inner = wcol._window
    part = spec._partition if spec._partition else [pl.lit(1)]

    kind = getattr(inner, "_wf_kind", None)
    if kind is not None:
        e = _ranking_expr(kind, inner._wf_args, spec)
    else:
        e = _agg_window_expr(inner, spec)
    e = e.over(part)
    name = wcol._alias_name or wcol._output_name() or _default_name(inner)
    return e.alias(name)


def _default_name(inner: Column) -> str:
    kind = getattr(inner, "_wf_kind", None)
    if kind:
        return kind
    try:
        return inner.expr.meta.output_name()
    except Exception:  # noqa: BLE001
        return "window"


def _order_struct(spec: WindowSpec) -> pl.Expr:
    return pl.struct([e.alias(f"_o{i}") for i, (e, _, _) in enumerate(spec._order)])


def _require_order(spec: WindowSpec, what: str) -> None:
    if not spec._order:
        raise ValueError(f"{what} requires an ordered window (Window.orderBy), same as Spark")


def _rn() -> pl.Expr:
    return pl.int_range(pl.len(), dtype=pl.Int64) + 1


def _ranking_expr(kind: str, args: tuple, spec: WindowSpec) -> pl.Expr:
    _require_order(spec, kind)
    ok = _order_struct(spec)
    rn = _rn()
    n = pl.len()

    if kind == "row_number":
        return rn.cast(pl.Int32)
    if kind == "rank":
        return (
            pl.when(ok.is_first_distinct()).then(rn).otherwise(None)
            .forward_fill().cast(pl.Int32)
        )
    if kind == "dense_rank":
        return ok.is_first_distinct().cum_sum().cast(pl.Int32)
    if kind == "percent_rank":
        rank = pl.when(ok.is_first_distinct()).then(rn).otherwise(None).forward_fill()
        return (
            pl.when(n > 1).then((rank - 1).cast(pl.Float64) / (n - 1))
            .otherwise(pl.lit(0.0))
        )
    if kind == "cume_dist":
        last_peer_rn = (
            pl.when(ok.is_last_distinct()).then(rn).otherwise(None).backward_fill()
        )
        return last_peer_rn.cast(pl.Float64) / n
    if kind == "ntile":
        (buckets,) = args
        q, r = n // buckets, n % buckets
        in_big = rn <= (q + 1) * r
        big = (rn - 1) // (q + 1) + 1
        small = r + (rn - 1 - (q + 1) * r) // q + 1
        return (
            pl.when(q == 0).then(rn)
            .when(in_big).then(big)
            .otherwise(small)
            .cast(pl.Int32)
        )
    if kind in ("lag", "lead"):
        e, offset, default = args
        shift = offset if kind == "lag" else -offset
        if default is None:
            return e.shift(shift)
        return e.shift(shift, fill_value=default)
    if kind == "nth_value":
        e, k = args
        return pl.when(_rn() >= k).then(e.get(k - 1)).otherwise(None)
    unsupported(f"window function {kind}")
    raise AssertionError("unreachable")


def _agg_window_expr(inner: Column, spec: WindowSpec) -> pl.Expr:
    frame = spec._frame
    ordered = bool(spec._order)

    whole_partition = (
        not ordered
        or frame == ("rows", Window.unboundedPreceding, Window.unboundedFollowing)
        or frame == ("range", Window.unboundedPreceding, Window.unboundedFollowing)
    )
    if whole_partition:
        return inner.expr  # .over(part) appended by caller broadcasts the scalar

    agg = getattr(inner, "_agg", None)
    if agg is None:
        unsupported(
            "this expression over an ordered window",
            "only sum/avg/min/max/count/first/last support running windows",
        )
    op, src = agg

    if frame is None or frame == ("range", Window.unboundedPreceding, Window.currentRow):
        running = _running(op, src)
        # RANGE frame includes peers (order-key ties): every row takes the running
        # value at the LAST row of its tie group. Broadcast via row indices, not
        # value fills — the running value itself may legitimately be null.
        ok = _order_struct(spec)
        idx = pl.int_range(pl.len())
        last_peer_idx = (
            pl.when(ok.is_last_distinct()).then(idx).otherwise(None).backward_fill()
        )
        return running.gather(last_peer_idx)
    if frame == ("rows", Window.unboundedPreceding, Window.currentRow):
        return _running(op, src)
    if frame[0] == "rows" and frame[1] > Window.unboundedPreceding and frame[2] == 0:
        return _rolling(op, src, -frame[1] + 1)
    unsupported(
        f"window frame {frame}",
        "supported: default, rowsBetween(unbounded, current), "
        "rowsBetween(-n, 0), unbounded..unbounded",
    )
    raise AssertionError("unreachable")


def _running(op: str, src: pl.Expr) -> pl.Expr:
    # cum_* leave null at null positions; Spark's running aggregates skip nulls
    # (forward-fill) and are NULL only while no non-null value has been seen yet.
    seen = src.cum_count() > 0

    def skip_nulls(e: pl.Expr) -> pl.Expr:
        return pl.when(seen).then(e.forward_fill()).otherwise(pl.lit(None))

    if op == "sum":
        return skip_nulls(src.cum_sum())
    if op == "min":
        return skip_nulls(src.cum_min())
    if op == "max":
        return skip_nulls(src.cum_max())
    if op == "count":
        return src.cum_count().cast(pl.Int64)
    if op == "avg":
        return skip_nulls(src.cum_sum().cast(pl.Float64).forward_fill() / src.cum_count())
    if op == "first":
        return src.first()
    if op == "last":
        return src
    unsupported(f"running window aggregate {op!r}")
    raise AssertionError("unreachable")


def _rolling(op: str, src: pl.Expr, window: int) -> pl.Expr:
    if op == "sum":
        return src.rolling_sum(window, min_samples=1)
    if op == "min":
        return src.rolling_min(window, min_samples=1)
    if op == "max":
        return src.rolling_max(window, min_samples=1)
    if op == "avg":
        return src.rolling_mean(window, min_samples=1)
    unsupported(f"sliding window aggregate {op!r}", "supported: sum/min/max/avg")
    raise AssertionError("unreachable")
