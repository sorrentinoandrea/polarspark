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
