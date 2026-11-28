"""Column identity (ADR 0001 stage 4): which output columns keep an input
column's identity, checked against the expression ids of Spark's analyzed plan.

Nothing reads these ids yet; stage 5 matches bound references by them, so a
column must keep its id exactly where Spark keeps its attribute.
"""

import pytest

from polarspark.sql import dataframe as pdf


def _spark_ids(df):
    out = df._jdf.queryExecution().analyzed().output()
    return [(out.apply(i).name(), out.apply(i).exprId().id()) for i in range(out.size())]


def _polarspark_ids(df):
    return [(c.name, c.id) for c in df._cols]


def _lineage(out, inputs, ids):
    """For each output column, the input column it still is, or "new"."""
    origin = {}
    for label, df in inputs.items():
        for name, i in ids(df):
            origin.setdefault(i, f"{label}.{name}")
    return [(name, origin.get(i, "new")) for name, i in ids(out)]


@pytest.fixture()
def same_lineage(ps, real_spark):
    def _check(build):
        if real_spark is None:
            pytest.skip("column ids are compared against Spark's analyzed plan")
        from pyspark.sql import Window as SW
        from pyspark.sql import functions as SF

        from polarspark.sql import Window as PW
        from polarspark.sql import functions as PF

        expected = _lineage(*build(real_spark, SF, SW), _spark_ids)
        got = _lineage(*build(ps, PF, PW), _polarspark_ids)
        assert got == expected

    return _check


def _a(s):
    return s.createDataFrame([(1, "x", 2), (2, None, None)], "id INT, name STRING, v INT")


def _b(s):
    return s.createDataFrame([(1, 5), (3, 6)], "id INT, w INT")


# Each build returns (output frame, {label: input frame}); an input must be the
# same object the output was built from, so builds create their inputs once.
def _from_a(op):
    def build(s, F, W):
        a = _a(s)
        return op(a, F, W), {"a": a}
    return build


def _from_ab(op):
    def build(s, F, W):
        a, b = _a(s), _b(s)
        return op(a, b, F, W), {"a": a, "b": b}
    return build


CASES = {
    "filter": _from_a(lambda a, F, W: a.filter(F.col("v") > 0)),
    "orderBy": _from_a(lambda a, F, W: a.orderBy("v")),
    "limit": _from_a(lambda a, F, W: a.limit(1)),
    "offset": _from_a(lambda a, F, W: a.offset(1)),
    "distinct": _from_a(lambda a, F, W: a.distinct()),
    "dropDuplicates": _from_a(lambda a, F, W: a.dropDuplicates(["id"])),
    "sample": _from_a(lambda a, F, W: a.sample(1.0)),
    "cache": _from_a(lambda a, F, W: a.cache()),
    "alias": _from_a(lambda a, F, W: a.alias("t")),
    "select bare, alias, expression": _from_a(lambda a, F, W: a.select(
        "id", F.col("name").alias("n"), (F.col("v") + 1).alias("v1"))),
    "select star": _from_a(lambda a, F, W: a.select("*")),
    "select getitem": _from_a(lambda a, F, W: a.select(a["v"], a.id)),
    "select alias to same name": _from_a(lambda a, F, W: a.select(F.col("v").alias("v"))),
    "select explode": _from_a(lambda a, F, W: a.select(
        "id", F.explode(F.array("v", "v")).alias("e"))),
    "withColumn new": _from_a(lambda a, F, W: a.withColumn("z", F.lit(1))),
    "withColumn replace": _from_a(lambda a, F, W: a.withColumn("v", F.col("v") + 1)),
    "withColumn window": _from_a(lambda a, F, W: a.withColumn(
        "rn", F.row_number().over(W.orderBy("id")))),
    "withColumnRenamed": _from_a(lambda a, F, W: a.withColumnRenamed("v", "vv")),
    "withColumnsRenamed": _from_a(lambda a, F, W: a.withColumnsRenamed({"v": "vv", "id": "i"})),
    "drop": _from_a(lambda a, F, W: a.drop("name")),
    "toDF": _from_a(lambda a, F, W: a.toDF("x", "y", "z")),
    "groupBy agg": _from_a(lambda a, F, W: a.groupBy("id").agg(F.sum("v").alias("s"))),
    "groupBy aliased key": _from_a(lambda a, F, W: a.groupBy(F.col("id").alias("k")).count()),
    "groupBy count": _from_a(lambda a, F, W: a.groupBy("name").count()),
    "groupBy max": _from_a(lambda a, F, W: a.groupBy("id").max("v")),
    "global agg": _from_a(lambda a, F, W: a.agg(F.max("v").alias("m"))),
    "unpivot": _from_a(lambda a, F, W: a.select("id", "v").unpivot("id", ["v"], "k", "val")),
    "fillna scalar": _from_a(lambda a, F, W: a.fillna(0)),
    "fillna subset": _from_a(lambda a, F, W: a.fillna(0, ["v"])),
    "fillna dict": _from_a(lambda a, F, W: a.fillna({"name": "?"})),
    "dropna": _from_a(lambda a, F, W: a.dropna()),
    "replace": _from_a(lambda a, F, W: a.replace(1, 9)),
    "describe": _from_a(lambda a, F, W: a.describe()),
    "chain": _from_a(lambda a, F, W: a.filter(F.col("id") > 0)
                     .withColumn("z", F.col("v") * 2).select("id", "z").orderBy("z")),
    "inner join": _from_ab(lambda a, b, F, W: a.join(b, "id")),
    "left join": _from_ab(lambda a, b, F, W: a.join(b, "id", "left")),
    "right join": _from_ab(lambda a, b, F, W: a.join(b, "id", "right")),
    "full outer join": _from_ab(lambda a, b, F, W: a.join(b, "id", "full_outer")),
    "semi join": _from_ab(lambda a, b, F, W: a.join(b, "id", "left_semi")),
    "anti join": _from_ab(lambda a, b, F, W: a.join(b, "id", "left_anti")),
    "cross join": _from_ab(lambda a, b, F, W: a.select("name").crossJoin(b)),
    "union": _from_a(lambda a, F, W: a.union(a.select("id", "name", "v"))),
    "unionByName": _from_a(lambda a, F, W: a.unionByName(a.select("v", "name", "id"))),
    "unionByName missing": _from_ab(
        lambda a, b, F, W: a.unionByName(b, allowMissingColumns=True)),
    "subtract": _from_a(lambda a, F, W: a.subtract(a.limit(1))),
    "intersect": _from_a(lambda a, F, W: a.intersect(a.limit(1))),
}


@pytest.mark.parametrize("op", CASES)
def test_column_identity_matches_spark(same_lineage, op):
    same_lineage(CASES[op])


def test_sources_get_distinct_ids(ps):
    first, second = _a(ps), _a(ps)
    ids = [c.id for c in first._cols + second._cols]
    assert len(set(ids)) == len(ids)


def test_internal_plan_names_are_unique_and_hold_the_same_data(ps):
    from polarspark.sql import functions as F

    df = _a(ps).withColumn("z", F.col("v") * 2)
    internal = df._internal_plan()
    names = internal.collect_schema().names()
    assert names == [f"{c.name}#{c.id}" for c in df._cols]
    assert len(set(names)) == len(names)
    assert internal.collect().rows() == df._plan.collect().rows()


def test_invariant_check_catches_a_wrong_column_list(ps):
    df = _a(ps)
    with pytest.raises(AssertionError, match="does not match"):
        pdf.DataFrame._of(df._plan, df._cols[:-1], ps)
    same_id_twice = [df._cols[0], df._cols[0]._replace(name="v")]
    with pytest.raises(AssertionError, match="duplicate column ids"):
        pdf.DataFrame._of(df._plan.select("id", "v"), same_id_twice, ps)
