"""GroupedData: groupBy/agg/pivot on polars group_by.

The grouping keys are Columns, like the aggregates passed to agg(). Each
operation (agg, count, sum, pivot().agg, ...) resolves them against the
grouped DataFrame when it runs, as select resolves its Columns. A key that is
no expression on its own (a windowed column, a window function) still raises
at groupBy().
"""

from __future__ import annotations

from typing import Any

import polars as pl

from polarspark.errors import AnalysisException, unsupported
from polarspark.sql.column import Column, ref_column, resolve_input

_DICT_AGGS = {
    "avg": "avg", "mean": "avg", "sum": "sum", "min": "min", "max": "max",
    "count": "count", "first": "first", "last": "last",
    "collect_list": "collect_list", "collect_set": "collect_set",
    "stddev": "stddev", "variance": "variance",
}


class GroupedData:
    def __init__(self, df, cols: list[Any]):
        """`cols`: the groupBy arguments, Columns or column names."""
        self._df = df
        self._keys = [_key(df, c) for c in cols]

    def _result(self, aggs: list[pl.Expr]):
        from polarspark.sql.dataframe import _output_names

        df = self._df
        keys = [k._named_expr(df) for k in self._keys]
        # grouping keys that are bare columns keep their identity; aggregates are new
        return df._derive(
            df._plan.group_by(keys, maintain_order=False).agg(aggs),
            keep=df._selected_names(keys),
            names=_output_names(keys + aggs),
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
            aggs.append(c._named_expr(self._df))
        return self._result(aggs)

    def count(self):
        return self._result([pl.len().cast(pl.Int64).alias("count")])

    def _simple(self, op: str, cols: tuple[str, ...]):
        """sum("x") and the like: F.sum("x") per column, as Spark's aggregates
        (a sum of only NULLs is NULL). Spark takes numeric columns only."""
        from polarspark.sql import functions as F

        df = self._df
        schema = df._plan.collect_schema()
        for n in cols:
            if not isinstance(n, str):
                raise TypeError(f"{op}() takes column names, got {type(n).__name__}")
            # a missing column fails when the plan runs, as everywhere else
            if n in schema and not schema[n].is_numeric():
                raise AnalysisException(
                    f'"{n}" is not a numeric column. '
                    "Aggregation function can only be applied on a numeric column.")
        # named columns resolve by name; with none, every numeric column of the frame
        sources = [ref_column(n) for n in cols] if cols else [
            ref_column(c.name, c.id)
            for c, dt in zip(df._cols, schema.dtypes()) if dt.is_numeric()
        ]
        return self.agg(*[getattr(F, op)(s) for s in sources])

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


def _key(df: Any, c: Any) -> Column:
    """A groupBy argument as a key Column. One that is no expression on its
    own raises now, at groupBy(), instead of when an operation resolves it."""
    key = df._to_column(c)
    key._require_expression()
    return key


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
        df = g._df
        src = resolve_input(source, df)
        pivot = ref_column(self._col)
        values = self._values
        if values is None:
            # Spark also scans to discover pivot values, then sorts them
            values = (
                df._plan.select(pivot._resolve(df).unique().drop_nulls())
                .collect().to_series().sort().to_list()
            )
        aggs = []
        for v in values:
            rows = pivot._resolve(df) == v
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
