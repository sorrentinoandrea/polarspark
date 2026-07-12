"""M0 spike: prove the polarspark core architecture composes.

Column wraps pl.Expr, DataFrame wraps pl.LazyFrame, F.* maps to polars —
then unmodified PySpark-style code runs end to end, lazily, on polars.
"""

from __future__ import annotations

import polars as pl

# --- Column: wraps a pl.Expr, exposes PySpark's operator surface ------------


class Column:
    def __init__(self, expr: pl.Expr):
        self._expr = expr

    # arithmetic / comparison — Spark semantics where they differ
    def __add__(self, other):
        return Column(self._expr + _expr(other))

    def __mul__(self, other):
        return Column(self._expr * _expr(other))

    def __truediv__(self, other):
        rhs = _expr(other)
        # Spark: x / 0 -> NULL (polars would give inf or raise)
        return Column(pl.when(rhs != 0).then(self._expr / rhs).otherwise(None))

    def __gt__(self, other):
        return Column(self._expr > _expr(other))

    def __eq__(self, other):  # type: ignore[override]
        return Column(self._expr == _expr(other))

    def __and__(self, other):
        return Column(self._expr & _expr(other))

    def __invert__(self):
        return Column(~self._expr)

    def alias(self, name: str) -> "Column":
        return Column(self._expr.alias(name))

    def cast(self, dtype: str) -> "Column":
        return Column(self._expr.cast(_SPARK_TYPES[dtype]))

    def isNull(self) -> "Column":
        return Column(self._expr.is_null())

    def otherwise(self, value) -> "Column":
        return Column(self._expr.otherwise(_expr(value)))


def _expr(v) -> pl.Expr:
    """Accept Column, literal, or column-name string — like Spark does."""
    if isinstance(v, Column):
        return v._expr
    return pl.lit(v)


_SPARK_TYPES = {
    "int": pl.Int32,
    "long": pl.Int64,
    "double": pl.Float64,
    "string": pl.String,
}


# --- functions: the F.* namespace -------------------------------------------


class functions:
    @staticmethod
    def col(name: str) -> Column:
        return Column(pl.col(name))

    @staticmethod
    def lit(v) -> Column:
        return Column(pl.lit(v))

    @staticmethod
    def sum(c) -> Column:
        return Column(_as_col(c)._expr.sum())

    @staticmethod
    def avg(c) -> Column:
        return Column(_as_col(c)._expr.mean())

    @staticmethod
    def count(c) -> Column:
        return Column(_as_col(c)._expr.count())

    @staticmethod
    def upper(c) -> Column:
        return Column(_as_col(c)._expr.str.to_uppercase())

    @staticmethod
    def when(condition: Column, value) -> Column:
        return Column(pl.when(condition._expr).then(_expr(value)))


def _as_col(c) -> Column:
    return c if isinstance(c, Column) else functions.col(c)


# --- DataFrame: wraps a pl.LazyFrame -----------------------------------------


class GroupedData:
    def __init__(self, lf: pl.LazyFrame, keys: list[str]):
        self._lf, self._keys = lf, keys

    def agg(self, *cols: Column) -> "DataFrame":
        return DataFrame(self._lf.group_by(self._keys).agg(c._expr for c in cols))


class DataFrame:
    def __init__(self, lf: pl.LazyFrame):
        self._lf = lf

    def select(self, *cols) -> "DataFrame":
        return DataFrame(self._lf.select(_as_col(c)._expr for c in cols))

    def withColumn(self, name: str, col: Column) -> "DataFrame":
        return DataFrame(self._lf.with_columns(col._expr.alias(name)))

    def filter(self, cond: Column) -> "DataFrame":
        return DataFrame(self._lf.filter(cond._expr))

    where = filter

    def groupBy(self, *keys: str) -> GroupedData:
        return GroupedData(self._lf, list(keys))

    def join(self, other: "DataFrame", on: str, how: str = "inner") -> "DataFrame":
        return DataFrame(self._lf.join(other._lf, on=on, how=how))

    def orderBy(self, *keys: str) -> "DataFrame":
        # Spark default: ascending, nulls first
        return DataFrame(self._lf.sort(list(keys), nulls_last=False))

    # actions --------------------------------------------------------------
    def count(self) -> int:
        return self._lf.select(pl.len()).collect().item()

    def collect(self):
        return self._lf.collect().rows()

    def show(self, n: int = 20) -> None:
        print(self._lf.limit(n).collect())

    def explain(self) -> None:
        print(self._lf.explain())


class SparkSession:
    class builder:
        @staticmethod
        def getOrCreate() -> "SparkSession":
            return SparkSession()

        appName = master = classmethod(lambda cls, _: cls)

    def createDataFrame(self, data, schema: list[str]) -> DataFrame:
        return DataFrame(pl.LazyFrame(data, schema=schema, orient="row"))


# --- the actual test: unmodified PySpark-style code --------------------------

if __name__ == "__main__":
    F = functions
    spark = SparkSession.builder.appName("spike").getOrCreate()

    orders = spark.createDataFrame(
        [
            (1, "alice", "widget", 3, 2.50),
            (2, "bob", "widget", 1, 2.50),
            (3, "alice", "gadget", 2, 10.00),
            (4, "carol", "gadget", None, 10.00),
            (5, "bob", "gizmo", 5, 0.99),
        ],
        ["order_id", "customer", "product", "qty", "price"],
    )
    prices = spark.createDataFrame(
        [("widget", "toys"), ("gadget", "tools"), ("gizmo", "toys")],
        ["product", "category"],
    )

    result = (
        orders
        .withColumn("revenue", F.col("qty") * F.col("price"))
        .withColumn(
            "size",
            F.when(F.col("qty") > 2, "bulk").otherwise("single"),
        )
        .withColumn("unit_check", F.col("price") / F.lit(0))  # Spark: NULL, not inf
        .join(prices, on="product", how="inner")
        .filter(~F.col("revenue").isNull())
        .groupBy("customer", "category")
        .agg(
            F.sum(F.col("revenue")).alias("total_revenue"),
            F.count("order_id").alias("n_orders"),
        )
        .orderBy("customer")
    )

    result.show()
    # carol's null-qty row is filtered; bob's widget+gizmo are both "toys" -> 3 groups
    assert result.count() == 3
    rows = dict(((r[0], r[1]), r[2]) for r in result.collect())
    assert rows[("alice", "toys")] == 7.5
    assert rows[("alice", "tools")] == 20.0
    assert rows[("bob", "toys")] == 2.5 + 4.95

    # division-by-zero shim: Spark returns NULL
    dz = orders.select((F.col("price") / F.lit(0)).alias("x")).collect()
    assert all(r[0] is None for r in dz), dz

    print("\nAll spike assertions passed — architecture composes.")
