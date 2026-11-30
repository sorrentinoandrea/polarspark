"""Deferred Column resolution (ADR 0001 stage 5): a Column becomes a polars
expression when an operation runs, resolved against that operation's frame.

Results Spark defines are compared with Spark (`check`). The other tests check
the mechanism: what each kind of reference resolves to, and that resolving
gives the same polars expression as building it directly did.
"""

import functools
import operator

import polars as pl
import pytest

from polarspark.sql.column import computed_column, ref_column


def _df(spark):
    return spark.createDataFrame([(1, "a", 2.0), (2, None, None)], "id INT, k STRING, v DOUBLE")


# --- references ------------------------------------------------------------------------------

def test_bound_reference_resolves_by_id_to_the_frames_name(ps):
    df = _df(ps)
    v = df._cols[2]
    # Only the id identifies the column: the frame supplies its name (ADR 0004).
    assert ref_column("taken_as", v.id)._resolve(df).meta.eq(pl.col("v"))


def test_bound_reference_to_another_frames_column_resolves_by_name(ps):
    a, b = _df(ps), _df(ps)
    assert b["k"]._ref.id not in {c.id for c in a._cols}
    assert b["k"]._resolve(a).meta.eq(pl.col("k"))


def test_plain_name_resolves_by_name(ps):
    from polarspark.sql import functions as F

    assert F.col("k")._resolve(_df(ps)).meta.eq(pl.col("k"))


def test_fallback_resolves_every_reference_by_name(ps):
    df = _df(ps)
    assert df["k"].expr.meta.eq(pl.col("k"))
    assert (df.v + df["id"]).expr.meta.eq(pl.col("v") + pl.col("id"))


def test_bound_references_after_a_join(check):
    def build(s, F, W):
        a = _df(s)
        b = s.createDataFrame([(1, 10), (3, 30)], "id INT, w INT")
        j = a.join(b, "id", "left")
        return j.filter(a.v.isNotNull() | b["w"].isNull()).select(
            a["k"], (b.w * 2).alias("w2"), F.when(b.w > 5, a.k).otherwise("none").alias("c"))
    check(build)


def test_bound_references_in_windows_after_a_join(check):
    def build(s, F, W):
        a = s.createDataFrame(
            [(1, "a", 2.0), (2, "a", None), (3, "b", 4.0), (4, "a", 1.0), (5, "b", 3.0)],
            "id INT, k STRING, v DOUBLE")
        b = s.createDataFrame([(1, 10), (2, 30), (3, 20), (4, 20), (5, 10)], "id INT, w INT")
        j = a.join(b, "id")
        w = W.partitionBy(a.k).orderBy(b.w.desc())
        return j.select(
            a.id,
            F.row_number().over(w).alias("r"),
            F.lag(b["w"], 1, 0).over(w).alias("l"),
            F.nth_value(a.v, 2).over(w).alias("n"),
            F.sum(a.v + b.w).over(W.orderBy(b.w)).alias("s"),
            F.max(b.w).over(W.partitionBy(a["k"])).alias("m"),
        )
    check(build)


def test_window_inputs_resolve_against_the_frame(ps):
    # Keys, window-function arguments and aggregate sources bound by id only:
    # resolving by plain name would look for a column "taken_as" and fail.
    from polarspark.sql import Window as W
    from polarspark.sql import functions as F

    df = _df(ps)
    i, k, v = (ref_column("taken_as", c.id) for c in df._cols)

    def windows(i, k, v):
        w = W.partitionBy(k).orderBy(i.desc())
        return df.select(F.lag(v).over(w), F.nth_value(v, 1).over(w), F.sum(v).over(w),
                         F.max(v).over(W.partitionBy(k)))

    assert windows(i, k, v).collect() == windows(F.col("id"), "k", "v").collect()
    def pivot(v):  # groupBy row order is not fixed
        return sorted(df.groupBy("k").pivot("id", [1, 2]).agg(F.sum(v)).collect(), key=str)

    assert pivot(v) == pivot("v")


def test_bound_references_in_groups_after_a_join(check):
    def build(s, F, W):
        a = s.createDataFrame(
            [(1, "a", 2.0), (2, "a", None), (3, "b", 4.0), (4, "a", 1.0), (5, "b", 3.0)],
            "id INT, k STRING, v DOUBLE")
        b = s.createDataFrame([(1, 10), (2, 30), (3, 20), (4, 20), (5, 10)], "id INT, w INT")
        j = a.join(b, "id")
        grouped = j.groupBy(a.k, b["w"])
        by_k = (j.groupBy(a["k"]).agg(F.sum(a.v + b.w).alias("s"), F.max(b.w).alias("m"))
                .join(j.groupBy(a.k).pivot("w", [10, 20]).agg(F.max(a.v)), "k"))
        return (grouped.agg(F.count(a.v).alias("n"), F.avg(b.w).alias("aw"))
                .join(grouped.count(), ["k", "w"])
                .join(j.groupBy(b.w).max("v"), "w")
                .join(by_k, "k"))
    check(build)


def test_group_inputs_resolve_against_the_frame(ps):
    # Keys, aggregates, and the columns of sum()/avg()/... with no names bound
    # by id only: resolving by plain name would look for "taken_as" and fail.
    from polarspark.sql import functions as F

    df = _df(ps)
    i, k, v = (ref_column("taken_as", c.id) for c in df._cols)

    def rows(out):  # groupBy row order is not fixed
        return sorted(out.collect(), key=str)

    def groups(i, k, v):
        g = df.groupBy(k)
        return [rows(g.agg(F.sum(v), F.max(i))), rows(g.count()), rows(g.avg()),
                rows(g.pivot("id", [1, 2]).agg(F.sum(v))),
                rows(df.groupBy(F.upper(k), v).agg({"id": "max"}))]

    assert groups(i, k, v) == groups(F.col("id"), "k", "v")


# --- trees ------------------------------------------------------------------------------------

def test_function_arguments_resolve_against_the_frame(ps):
    from polarspark.sql import functions as F

    df = _df(ps)
    bound = ref_column("taken_as", df._cols[1].id)  # df's column k, by id only
    assert F.upper(bound)._resolve(df).meta.eq(pl.col("k").str.to_uppercase())
    assert F.concat_ws("-", bound, "k")._resolve(df).meta.eq(
        pl.concat_str([pl.col("k"), pl.col("k")], separator="-", ignore_nulls=True))


def test_functions_operators_and_finished_expressions_combine(check):
    # F.expr stays a finished polars expression (polars parses the SQL); F.*
    # functions and Column operators defer. Each kind can be the other's input.
    def build(s, F, W):
        df = _df(s)
        return df.select(
            (F.abs(df.v + 1) * df["id"]).alias("x"),
            F.when(F.abs("v") > 1, df.k).when(df.id == 2, "two").alias("w"),
            (F.coalesce(df.v, F.lit(0.0)) - F.col("id")).between(0, F.col("v")).alias("b"),
            (F.expr("id + 1") * F.sqrt(df.v)).alias("e"),
            F.upper(F.expr("k")).alias("u"),
        )
    check(build)


def test_deep_expression_resolves_without_recursion(ps):
    df = _df(ps)
    deep = functools.reduce(operator.add, [df.v] * 5000)  # well past the recursion limit
    assert deep._resolve(df).meta.eq(functools.reduce(operator.add, [pl.col("v")] * 5000))


def test_shared_subexpressions_resolve_once(ps):
    calls = []

    def add(a, b):
        calls.append(1)
        return a + b

    df = _df(ps)
    c = df.v
    for _ in range(30):
        c = computed_column(add, c, c)  # 2**30 paths through 31 distinct nodes
    c._resolve(df)
    assert len(calls) == 30


# --- errors keep their timing -------------------------------------------------------------------

def test_columns_without_an_expression_raise_when_used(ps):
    # Raised when the larger expression is built, as before deferral. Spark
    # allows arithmetic on a windowed column; polarspark does not yet.
    from polarspark.sql import Window
    from polarspark.sql import functions as F

    with pytest.raises(TypeError, match=r"must be used with \.over"):
        F.row_number() + 1
    with pytest.raises(TypeError, match="windowed column"):
        F.sum("v").over(Window.orderBy("id")) * 2
    with pytest.raises(TypeError, match="can only follow F.when"):
        F.col("v").otherwise(0)
    # window keys and window-function arguments
    with pytest.raises(TypeError, match=r"must be used with \.over"):
        Window.orderBy(F.rank())
    with pytest.raises(TypeError, match="windowed column"):
        Window.partitionBy(F.sum("v").over(Window.orderBy("id")))
    with pytest.raises(TypeError, match=r"must be used with \.over"):
        F.lag(F.row_number())
    with pytest.raises(TypeError, match="Columns or column names"):
        Window.orderBy(1)
    # a window function with .over() is a windowed column like any other
    ranked = F.rank().over(Window.orderBy("id"))
    with pytest.raises(TypeError, match="windowed column"):
        _df(ps).groupBy(ranked)
    with pytest.raises(TypeError, match="windowed column"):
        F.sum(ranked)
