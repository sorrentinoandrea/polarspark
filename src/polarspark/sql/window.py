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

A WindowSpec's keys, a window function's column argument and an aggregate's
`_agg` source are inputs (column.py): Columns, or literals. They resolve
against the DataFrame the window runs on, when select/withColumn applies the
window (`window_column`). Here `df` is that DataFrame; `frame` is the window
frame (rows/range bounds).
"""

from __future__ import annotations

import copy
import sys
from typing import Any, NamedTuple

import polars as pl

from polarspark.errors import unsupported
from polarspark.sql.column import Column, column_arg, null_literal, resolve_input, sql_of

__all__ = ["Window", "WindowSpec"]


class WindowSpec:
    def __init__(self):
        self._partition: list[Any] = []  # inputs
        # (input, descending, nulls_last)
        self._order: list[tuple[Any, bool, bool]] = []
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
        s._partition = [column_arg(c) for c in cols]
        s._partition_sql = [sql_of(c) for c in cols]
        return s

    def orderBy(self, *cols: Any) -> "WindowSpec":
        s = self._copy()
        order, order_sql = [], []
        for c in _flatten(cols):
            if not isinstance(c, (Column, str)):
                raise TypeError(f"orderBy expects Columns or column names, got {type(c).__name__}")
            sort = c._sort if isinstance(c, Column) else None
            desc, nl = sort if sort is not None else (False, False)
            order.append((column_arg(c), desc, nl))
            order_sql.append(sql_of(c) if sort is not None else f"{sql_of(c)} ASC NULLS FIRST")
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

    def _resolve(self, df: Any) -> "_Window":
        return _Window(
            [resolve_input(p, df) for p in self._partition],
            [(resolve_input(o, df), desc, nl) for o, desc, nl in self._order],
            self._frame,
        )


class _Window(NamedTuple):
    """A WindowSpec with its keys resolved against the DataFrame it runs on."""

    partition: list[pl.Expr]
    order: list[tuple[pl.Expr, bool, bool]]  # (expr, descending, nulls_last)
    frame: tuple[str, int, int] | None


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


def window_column(lf: pl.LazyFrame, wcol: Column, df: Any) -> tuple[pl.LazyFrame, pl.Expr]:
    """A window-marked Column on `lf`, which extends `df`'s plan: `lf` sorted
    into window order, and the column's expression on it. The column's
    inputs resolve against `df`."""
    spec, inner = wcol._window
    w = spec._resolve(df)
    return _sort_for_window(lf, w), _window_expr(wcol, inner, w, df)


def _sort_for_window(lf: pl.LazyFrame, w: _Window) -> pl.LazyFrame:
    """Sort the frame so window order == row order within each partition."""
    if not w.order:
        return lf
    by = [e for e, _, _ in w.order]
    desc = [d for _, d, _ in w.order]
    nl = [n for _, _, n in w.order]
    if w.partition:
        by = w.partition + by
        desc = [False] * len(w.partition) + desc
        nl = [False] * len(w.partition) + nl
    return lf.sort(by=by, descending=desc, nulls_last=nl, maintain_order=True)


def _window_expr(wcol: Column, inner: Column, w: _Window, df: Any) -> pl.Expr:
    """The polars expression for a window-marked Column (frame pre-sorted)."""
    part = w.partition if w.partition else [pl.lit(1)]

    kind = getattr(inner, "_wf_kind", None)
    if kind is not None:
        e = _ranking_expr(kind, inner._wf_args, w, df)
    else:
        e = _agg_window_expr(inner, w, df)
    # apply_window always sets _sql, so a windowed column always has a name
    return e.over(part).alias(wcol._alias_name or wcol._output_name())


def _order_struct(w: _Window) -> pl.Expr:
    return pl.struct([e.alias(f"_o{i}") for i, (e, _, _) in enumerate(w.order)])


def _require_order(w: _Window, what: str) -> None:
    if not w.order:
        raise ValueError(f"{what} requires an ordered window (Window.orderBy), same as Spark")


def _rn() -> pl.Expr:
    return pl.int_range(pl.len(), dtype=pl.Int64) + 1


def _ranking_expr(kind: str, args: tuple, w: _Window, df: Any) -> pl.Expr:
    _require_order(w, kind)
    ok = _order_struct(w)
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
        return _last_peer_rn(ok, rn).cast(pl.Float64) / n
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
        source, offset, default = args
        e = resolve_input(source, df)
        shift = offset if kind == "lag" else -offset
        if default is None:
            return e.shift(shift)
        return e.shift(shift, fill_value=default)
    if kind == "nth_value":
        source, k = args
        # the partition's k-th value (null when it has fewer rows), for the
        # rows whose frame reaches the k-th row
        nth = resolve_input(source, df).get(k - 1, null_on_oob=True)
        if _whole_partition(w.frame):
            return nth
        if w.frame == ("rows", Window.unboundedPreceding, Window.currentRow):
            reached = rn >= k
        elif w.frame in (None, ("range", Window.unboundedPreceding, Window.currentRow)):
            reached = _last_peer_rn(ok, rn) >= k  # a RANGE frame takes in the row's peers
        else:
            unsupported(
                f"nth_value over window frame {w.frame}",
                "supported: default, rowsBetween(unbounded, current), unbounded..unbounded",
            )
        return pl.when(reached).then(nth).otherwise(None)
    unsupported(f"window function {kind}")
    raise AssertionError("unreachable")


def _whole_partition(frame: tuple[str, int, int] | None) -> bool:
    return frame in (("rows", Window.unboundedPreceding, Window.unboundedFollowing),
                     ("range", Window.unboundedPreceding, Window.unboundedFollowing))


def _last_peer_rn(ok: pl.Expr, rn: pl.Expr) -> pl.Expr:
    """Each row's last peer's row number, where its RANGE ... CURRENT ROW frame ends."""
    return pl.when(ok.is_last_distinct()).then(rn).otherwise(None).backward_fill()


def _agg_window_expr(inner: Column, w: _Window, df: Any) -> pl.Expr:
    frame = w.frame
    ordered = bool(w.order)

    if not ordered or _whole_partition(frame):
        return inner._resolve(df)  # .over(part) appended by caller broadcasts the scalar

    agg = getattr(inner, "_agg", None)
    if agg is None:
        unsupported(
            "this expression over an ordered window",
            "only sum/avg/min/max/count/first/last support running windows",
        )
    op, source = agg
    src = resolve_input(source, df)

    if frame is None or frame == ("range", Window.unboundedPreceding, Window.currentRow):
        running = _running(op, src)
        if op == "first":
            # one value per partition (each frame starts at its first row), so
            # peers change nothing, and a single value cannot be gathered from
            return running
        # RANGE frame includes peers (order-key ties): every row takes the running
        # value at the LAST row of its tie group. Broadcast via row indices, not
        # value fills — the running value itself may legitimately be null.
        ok = _order_struct(w)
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


def _null_extremum(op: str, src: pl.Expr) -> bool:
    """min/max of F.lit(None): NULL for every row, of Spark's void type.
    polars has no cum_min/rolling_min for its Null type. (sum and avg read
    a NULL literal as a double: functions._double_if_null.)"""
    return op in ("min", "max") and null_literal(src)


def _running(op: str, src: pl.Expr) -> pl.Expr:
    if _null_extremum(op, src):
        return src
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
    if _null_extremum(op, src):
        return src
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
