"""Differential tests for the second coverage tranche: higher-order functions,
pandas_udf, unpivot, toDF, stat, boolean aggregates."""

import pytest

DATA = [
    (1, "a", [1, 2, 3], 1.5),
    (2, "b", [4, None, 6], 2.5),
    (3, "a", [], None),
    (4, "b", None, 4.0),
]
SCHEMA = "id INT, k STRING, xs ARRAY<INT>, v DOUBLE"


def _df(spark):
    return spark.createDataFrame(DATA, SCHEMA)


def test_higher_order_transform_filter(check):
    check(lambda s, F, W: _df(s).select(
        "id",
        F.transform("xs", lambda x: x * 10).alias("t"),
        F.filter("xs", lambda x: x > 1).alias("f"),
    ))


def test_higher_order_exists_forall(check):
    check(lambda s, F, W: _df(s).select(
        "id",
        F.exists("xs", lambda x: x > 2).alias("e"),
        F.forall("xs", lambda x: x > 0).alias("fa"),
    ))


def test_array_remove_compact(check):
    check(lambda s, F, W: _df(s).select(
        "id",
        F.array_remove("xs", 4).alias("rm"),
        F.array_compact("xs").alias("cp"),
    ))


def test_bool_aggregates(check):
    check(lambda s, F, W: _df(s).groupBy("k").agg(
        F.bool_and(F.col("v") > 2).alias("ba"),
        F.bool_or(F.col("v") > 2).alias("bo"),
        F.count_if(F.col("v") > 2).alias("ci"),
        F.any_value(F.col("v"), True).alias("av"),
    ))


def test_unpivot(check):
    def build(s, F, W):
        df = s.createDataFrame([(1, 10.0, 20.0), (2, 30.0, 40.0)],
                               "id INT, a DOUBLE, b DOUBLE")
        return df.unpivot("id", ["a", "b"], "var", "val")
    check(build)


def test_todf(check):
    check(lambda s, F, W: _df(s).select("id", "k").toDF("i", "key"))


def test_transform_method(check):
    def build(s, F, W):
        def add_double(df):
            return df.withColumn("v2", F.col("v") * 2)
        return _df(s).select("id", "v").transform(add_double)
    check(build)


def test_pandas_udf(check):
    def build(s, F, W):
        import pandas as pd

        if hasattr(F, "pandas_udf"):
            @F.pandas_udf(returnType="double")
            def plus_one(x: pd.Series) -> pd.Series:
                return x + 1.0

            return _df(s).select("id", plus_one(F.col("v")).alias("p1"))
        raise AssertionError("no pandas_udf")
    check(build)


def test_stat_corr_cov(ps, real_spark):
    import math
    data = [(1, 1.0, 2.0), (2, 2.0, 3.9), (3, 3.0, 6.1), (4, 4.0, 8.0)]
    schema = "id INT, x DOUBLE, y DOUBLE"
    p = ps.createDataFrame(data, schema)
    got_corr = p.stat.corr("x", "y")
    got_cov = p.stat.cov("x", "y")
    if real_spark is None:
        assert 0.99 < got_corr <= 1.0
        pytest.skip("no Spark session: polars side ran, result not compared")
    sdf = real_spark.createDataFrame(data, schema)
    assert math.isclose(got_corr, sdf.stat.corr("x", "y"), rel_tol=1e-9)
    assert math.isclose(got_cov, sdf.stat.cov("x", "y"), rel_tol=1e-9)
