"""GroupedData: groupBy/agg/pivot on polars group_by."""

from __future__ import annotations

from typing import Any

import polars as pl

from polarspark.errors import unsupported
from polarspark.sql.column import Column, resolve_input

_DICT_AGGS = {
    "avg": "avg", "mean": "avg", "sum": "sum", "min": "min", "max": "max",
    "count": "count", "first": "first", "last": "last",
    "collect_list": "collect_list", "collect_set": "collect_set",
    "stddev": "stddev", "variance": "variance",
}


class GroupedData:
    def __init__(self, df, keys: list[Any]):
        self._df = df
        self._keys = keys  # list of pl.Expr

    def _grouped(self):
        return self._df._plan.group_by(self._keys, maintain_order=False)

    def _result(self, aggs: list[pl.Expr]):
        from polarspark.sql.dataframe import _output_names

        # grouping keys that are bare columns keep their identity; aggregates are new
        return self._df._derive(
            self._grouped().agg(aggs),
            keep=self._df._selected_names(self._keys),
            names=_output_names(self._keys + aggs),
        )

    def agg(self, *exprs: Any) -> Any:
        from polarspark.sql import functions as F

        if len(exprs) == 1 and isinstance(exprs[0], dict):
            cols = [
                getattr(F, _DICT_AGGS[fn])(c).alias(f"{_DICT_AGGS[fn]}({c})")
                for c, fn in exprs[0].items()
                if fn in _DICT_AGGS or unsupported(f"agg dict function {fn!r}")
            ]
        else:
            cols = list(exprs)
        aggs = []
        for c in cols:
            if not isinstance(c, Column):
                raise TypeError(f"agg() expects Columns, got {type(c).__name__}")
            if c._window is not None:
                raise TypeError("window expressions are not allowed in agg()")
            aggs.append(c._named_expr())
        return self._result(aggs)

    def count(self):
        return self._result([pl.len().cast(pl.Int64).alias("count")])

    def _simple(self, op: str, cols: tuple[str, ...]):
        names = list(cols) if cols else [
            n for n, dt in self._df._plan.collect_schema().items() if dt.is_numeric()
        ]
        fn = {"avg": pl.Expr.mean, "sum": pl.Expr.sum,
              "min": pl.Expr.min, "max": pl.Expr.max}[op]
        aggs = [fn(pl.col(n)).alias(f"{op}({n})") for n in names]
        return self._result(aggs)

    def avg(self, *cols: str):
        return self._simple("avg", cols)

    mean = avg

    def sum(self, *cols: str):  # noqa: A003
        return self._simple("sum", cols)

    def min(self, *cols: str):  # noqa: A003
        return self._simple("min", cols)

    def max(self, *cols: str):  # noqa: A003
        return self._simple("max", cols)

    def pivot(self, pivot_col: str, values: list | None = None) -> "PivotedData":
        return PivotedData(self, pivot_col, values)


class PivotedData:
    """groupBy(...).pivot(col).agg(single-agg), rewritten as one conditional
    aggregation per pivot value — stays lazy (when values are given) and keeps
    Spark's NULL-for-empty-cell semantics, which polars' own pivot does not."""

    def __init__(self, grouped: GroupedData, pivot_col: str, values: list | None):
        self._g, self._col, self._values = grouped, pivot_col, values

    def agg(self, expr: Column) -> Any:
        op_src = expr._agg
        if op_src is None:
            unsupported("pivot().agg with this expression",
                        "use a single F.sum/min/max/avg/count/first/last(col)")
        op, source = op_src
        g = self._g
        src = resolve_input(source, g._df)
        values = self._values
        if values is None:
            # Spark also scans to discover pivot values, then sorts them
            values = (
                g._df._plan.select(pl.col(self._col).unique().drop_nulls())
                .collect().to_series().sort().to_list()
            )
        aggs = []
        for v in values:
            rows = pl.col(self._col) == v
            aggs.append(_pivot_agg(op, src.filter(rows), rows).alias(str(v)))
        return g._result(aggs)


def _pivot_agg(op: str, cell: pl.Expr, rows: pl.Expr) -> pl.Expr:
    """The aggregate of one pivot cell: `cell` is the source filtered to the
    cell's `rows`. A cell with no rows is NULL, as in Spark, for count too."""
    if op == "sum":
        return pl.when(cell.count() > 0).then(cell.sum()).otherwise(pl.lit(None))
    if op == "avg":
        return cell.mean()
    if op == "min":
        return cell.min()
    if op == "max":
        return cell.max()
    if op == "count":
        return pl.when(rows.any()).then(cell.count().cast(pl.Int64))
    if op == "first":
        return cell.first()
    if op == "last":
        return cell.last()
    unsupported(f"pivot aggregate {op!r}")
    raise AssertionError("unreachable")
