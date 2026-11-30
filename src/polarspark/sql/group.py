"""GroupedData: groupBy/agg/pivot on polars group_by.

The grouping keys are Columns, like the aggregates passed to agg(). Each
operation (agg, count, sum, pivot().agg, ...) resolves them against the
grouped DataFrame when it runs, as select resolves its Columns. A key that is
no expression on its own (a windowed column, a window function) still raises
at groupBy().
"""

from __future__ import annotations

import datetime as _dt
from typing import Any

import polars as pl

from polarspark.errors import AnalysisException, unsupported
from polarspark.sql.column import Column, lit_sql, ref_column, resolve_input

# agg({column: function}): the function names Spark accepts that polarspark
# has, lowercased, and the aggregate each one calls. Spark maps a few names
# itself (RelationalGroupedDataset.strToExpr); any other one is the SQL
# function of that name. The result is named function(column) after the
# function called, as Spark names it.
_DICT_AGGS = {
    "avg": "avg", "average": "avg", "mean": "avg",
    "stddev": "stddev", "std": "stddev",
    "count": "count", "size": "count",
    "array_agg": "collect_list",
    **{fn: fn for fn in (
        "sum", "min", "max", "first", "last", "collect_list", "collect_set",
        "stddev_samp", "stddev_pop", "variance", "var_samp", "var_pop", "skewness",
        "kurtosis", "median", "mode", "any_value", "bool_and", "every",
        "bool_or", "some", "count_if", "approx_count_distinct")},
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
        if len(exprs) == 1 and isinstance(exprs[0], dict):
            cols = [_dict_agg(c, fn) for c, fn in exprs[0].items()]
        else:
            cols = list(exprs)
        aggs = []
        for c in cols:
            if not isinstance(c, Column):
                raise TypeError(f"agg() expects Columns, got {type(c).__name__}")
            if c._window is not None:
                raise TypeError("window expressions are not allowed in agg()")
            e = c._named_expr(self._df)
            # polars gives a key expression's values per group as a list; they
            # are all the same value, Spark's result
            aggs.append(e.first() if check_aggregated(c, self._keys, self._df) else e)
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


def _dict_agg(name: str, fn: str) -> Column:
    """agg({name: fn}) for one column: Spark's aggregate, named as Spark names it."""
    from polarspark.sql import functions as F

    call = _DICT_AGGS.get(fn.lower())
    if call is None:
        unsupported(f"agg dict function {fn!r}")
    if call == "count" and name == "*":
        return F.count("*")  # Spark counts rows: count(1)
    return getattr(F, call)(name).alias(f"{call}({name})")


def check_aggregated(col: Column, keys: list[Column], df: Any) -> bool:
    """Spark's rule for aggregations: outside aggregate functions, a column
    may only be used as (part of) a grouping key. Raise AnalysisException
    otherwise, as Spark does; with no keys every reference must be aggregated.
    Return whether `col` uses a key outside aggregates.

    A finished polars expression (F.expr) is not checked: it has no Column
    tree to look into.
    """
    resolved_keys = [k._resolve(df).meta.undo_aliases() for k in keys]
    computed_keys = [e for e in resolved_keys if not e.meta.is_column()]

    def is_key(node: Column) -> bool:
        e = node._resolve(df).meta.undo_aliases()
        return any(e.meta.eq(k) for k in resolved_keys)

    uses_keys = False
    seen: set[int] = set()
    stack = [col]
    while stack:
        node = stack.pop()
        if id(node) in seen or node._aggregates:
            continue
        seen.add(id(node))
        if node._ref is not None:
            if not is_key(node):
                raise _missing_aggregation(node._ref.name, grouped=bool(keys))
            uses_keys = True
        # a computed column that is a grouping key expression, such as i + 1
        elif computed_keys and node._build is not None and is_key(node):
            uses_keys = True
        elif node._build is not None:
            stack.extend(i for i in node._inputs if isinstance(i, Column))
    return uses_keys


def _missing_aggregation(name: str, grouped: bool) -> AnalysisException:
    if not grouped:
        return AnalysisException(
            "[MISSING_GROUP_BY] The query does not include a GROUP BY clause. Add GROUP BY "
            f'or turn it into the window functions using OVER clauses (column "{name}").')
    return AnalysisException(
        f'[MISSING_AGGREGATION] The non-aggregating expression "{name}" is based on columns '
        "which are not participating in the GROUP BY clause.")


def _key(df: Any, c: Any) -> Column:
    """A groupBy argument as a key Column. One that is no expression on its
    own raises now, at groupBy(), instead of when an operation resolves it."""
    key = df._to_column(c)
    key._require_expression()
    return key


class PivotedData:
    """groupBy(...).pivot(col).agg(aggregates), rewritten as one conditional
    aggregation per pivot value and aggregate — stays lazy (when values are
    given) and keeps Spark's NULL-for-empty-cell semantics, which polars' own
    pivot does not."""

    def __init__(self, grouped: GroupedData, pivot_col: str, values: list | None):
        self._g, self._col, self._values = grouped, pivot_col, values

    def agg(self, *exprs: Column) -> Any:
        if not exprs:
            raise TypeError("agg() expects at least one Column")
        for expr in exprs:
            if not isinstance(expr, Column):
                raise TypeError(f"agg() expects Columns, got {type(expr).__name__}")
            if expr._window is not None:
                # the windowed column keeps its aggregate's marker: it must not pass
                raise AnalysisException(
                    f"Aggregate expression required for pivot, but '{expr._sql_text()}' "
                    "did not appear in any aggregate function.")
            if expr._agg is None:
                unsupported("pivot().agg with this expression",
                            "use F.sum/min/max/avg/count/first/last(col)")
        g = self._g
        df = g._df
        # (op, source, name) per aggregate; Spark names a cell value_name
        # when there are several aggregates, after the value alone otherwise
        cells = [(e._agg[0], resolve_input(e._agg[1], df), e._output_name()) for e in exprs]
        pivot = ref_column(self._col)
        values = self._values
        if values is None:
            # Spark also scans to discover pivot values, then sorts them,
            # NULL (a pivot value too) first
            values = (
                df._plan.select(pivot._resolve(df).unique())
                .collect().to_series().sort().to_list()
            )
        aggs = []
        for v in values:
            column = pivot._resolve(df)
            rows = column.is_null() if v is None else column == v
            for op, src, name in cells:
                label = _pivot_name(v) if len(cells) == 1 else f"{_pivot_name(v)}_{name}"
                aggs.append(_pivot_agg(op, src.filter(rows), rows).alias(label))
        return g._result(aggs)


def _pivot_name(v: Any) -> str:
    """A pivot value as Spark names its column: the value cast to a string."""
    if v is None:
        return "null"
    if isinstance(v, (bool, float)):
        return lit_sql(v)  # true/false; Java's double text, as 1.0E10
    if isinstance(v, _dt.datetime):
        text = v.strftime("%Y-%m-%d %H:%M:%S")
        return (text + f".{v.microsecond:06d}".rstrip("0")) if v.microsecond else text
    return str(v)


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
