"""Spec for column identity (ADR 0001 stage 3).

Every expected result here comes from real Spark: `spec` compares a pipeline's
result, `spec_raises` requires both engines to raise AnalysisException. Cases
polarspark gets wrong today carry `@gap(...)`, a strict xfail: when a later
stage makes one pass, the run fails until that stage removes the marker.
Unmarked cases already pass and must keep passing through the refactor.

Without Spark these tests skip: polarspark alone cannot say what is correct.
"""

import pytest

from polarspark.errors import AnalysisException as PolarsparkAnalysisException
from polarspark.testing import assert_same_result, rows_of


def gap(reason: str):
    # raises=Exception: pytest.fail() (a broken Spark side, see below) is not an
    # Exception, so it fails the test instead of counting as the expected failure.
    return pytest.mark.xfail(strict=True, raises=Exception, reason=reason)


def _describe(e: Exception) -> str:
    lines = str(e).strip().splitlines()
    return f"{type(e).__name__}: {lines[0] if lines else ''}"


def _engines(ps, real_spark):
    if real_spark is None:
        pytest.skip("spec tests need real Spark for the expected result")
    from pyspark.sql import Window as SW
    from pyspark.sql import functions as SF

    from polarspark.sql import Window as PW
    from polarspark.sql import functions as PF

    return (real_spark, SF, SW), (ps, PF, PW)


@pytest.fixture()
def spec(ps, real_spark):
    """spec(build, ordered=False): polarspark must return what Spark returns."""

    def _spec(build, ordered: bool = False):
        spark_side, polars_side = _engines(ps, real_spark)
        try:
            expected = build(*spark_side)
            rows_of(expected)
        except Exception as e:
            pytest.fail(f"Spark side failed, so there is no expected result: {_describe(e)}")
        assert_same_result(build(*polars_side), expected, ordered=ordered)

    return _spec


@pytest.fixture()
def spec_raises(ps, real_spark):
    """spec_raises(build, then=None): Spark raises AnalysisException, so must we.

    With `then`, build(...) must succeed on Spark and then(frame, F) must raise;
    without it, build(...) itself must raise. Raising at collect() also counts.
    """
    from pyspark.errors import AnalysisException as SparkAnalysisException

    def _collect(frame):
        if frame is not None:
            frame.collect()

    def _step_under_test(build, then, engine):
        # With `then`, the build runs here and must succeed: only the returned
        # step may raise. Otherwise the whole pipeline is the step.
        session, F, W = engine
        if then is None:
            return lambda: _collect(build(session, F, W))
        frame = build(session, F, W)
        return lambda: _collect(then(frame, F))

    def _spec_raises(build, then=None):
        spark_side, polars_side = _engines(ps, real_spark)
        try:
            spark_step = _step_under_test(build, then, spark_side)
        except Exception as e:
            pytest.fail(f"Spark side failed before the step under test: {_describe(e)}")
        try:
            spark_step()
        except SparkAnalysisException:
            pass
        except Exception as e:
            pytest.fail(f"Spark raised {_describe(e)}, not AnalysisException")
        else:
            pytest.fail("Spark did not raise, so this spec is wrong")
        polars_step = _step_under_test(build, then, polars_side)
        try:
            polars_step()
        except PolarsparkAnalysisException:
            return
        raise AssertionError("polarspark did not raise AnalysisException")

    return _spec_raises


def _a(s):
    return s.createDataFrame([(1, "a1"), (2, "a2")], "id INT, name STRING")


def _b(s):
    return s.createDataFrame([(1, "b1"), (3, "b3")], "id INT, name STRING")


def _tree(s):
    return s.createDataFrame(
        [(1, None, "root"), (2, 1, "kid"), (3, 1, "kid2")],
        "id INT, parent_id INT, name STRING",
    )


def _ab(s, how="inner"):
    """a and b share the non-key column `name`, so each side's copy needs an identity."""
    a, b = _a(s), _b(s)
    return a, b, a.join(b, "id", how)


STOPGAP = "join with overlapping non-key columns raises (ADR 0001 stage 2 stopgap)"
COLUMN_JOIN = "joins on a Column condition are not implemented"
ALIAS = "DataFrame.alias() is a no-op: no qualifiers"
CASE = "column names are case-sensitive; Spark's default is case-insensitive"


# --- 1. Bound references after a join -----------------------------------------------------

@gap(STOPGAP)
def test_bound_refs_select_each_side(spec):
    def build(s, F, W):
        a, b, j = _ab(s)
        return j.select(a["name"], b["name"])
    spec(build)


@gap(STOPGAP)
def test_bound_ref_in_filter(spec):
    def build(s, F, W):
        a, b, j = _ab(s)
        return j.filter(b["name"] == "b1").select("id", a["name"])
    spec(build)


@gap(STOPGAP)
def test_bound_ref_in_expression(spec):
    def build(s, F, W):
        a, b, j = _ab(s)
        return j.withColumn("bn", F.upper(b["name"])).select("id", "bn")
    spec(build)


@gap(STOPGAP)
def test_drop_by_bound_ref_drops_one_side(spec):
    def build(s, F, W):
        a, b, j = _ab(s)
        return j.drop(b["name"])
    spec(build)


@gap(STOPGAP)
def test_drop_by_plain_name_drops_both_sides(spec):
    spec(lambda s, F, W: _ab(s)[2].drop("name"))


@gap(STOPGAP)
def test_star_keeps_both_copies(spec):
    spec(lambda s, F, W: _ab(s)[2].select("*"))


def test_bound_ref_without_overlap(spec):
    def build(s, F, W):
        a = _a(s)
        c = s.createDataFrame([(1, 10), (2, 20)], "id INT, score INT")
        return a.join(c, "id").select(a["name"], c["score"])
    spec(build)


def test_right_frame_ref_to_inner_join_key(spec):
    def build(s, F, W):
        a, b = _a(s), _b(s).withColumnRenamed("name", "bname")
        return a.join(b, "id").select(b["id"])
    spec(build)


# --- 2. Bound references to other frames, without a join ----------------------------------

def test_ref_from_parent_after_filter(spec):
    def build(s, F, W):
        a = _a(s)
        return a.filter(a["id"] > 1).select(a["name"])
    spec(build)


def test_ref_from_parent_after_with_column(spec):
    def build(s, F, W):
        a = _a(s)
        return a.withColumn("z", F.lit(1)).select(a["name"], "z")
    spec(build)


def test_ref_from_parent_after_group_by(spec):
    def build(s, F, W):
        a = _a(s)
        return a.groupBy("id").count().select(a["id"])
    spec(build)


@gap("column refs carry no frame identity: b['name'] resolves by name in a")
def test_ref_from_unrelated_frame_raises(spec_raises):
    def build(s, F, W):
        a, b = _a(s), _b(s)
        return a.select(b["name"])
    spec_raises(build)


# --- 3. Outer-join keys through either frame ------------------------------------------------
# A USING join merges the key into one column, but a["id"] and b["id"] still
# mean each side's own key: null where that side had no matching row.

def _ab_keys_only(s, how):
    a, b = _a(s), _b(s).withColumnRenamed("name", "bname")
    return a, b, a.join(b, "id", how)


@gap("a['id'] and b['id'] both resolve to the merged key column")
def test_full_outer_key_through_each_side(spec):
    def build(s, F, W):
        a, b, j = _ab_keys_only(s, "full_outer")
        return j.select("id", a["id"].alias("a_id"), b["id"].alias("b_id"))
    spec(build)


@gap("b['id'] resolves to the merged key, not b's (null where b has no row)")
def test_left_join_key_through_right_side(spec):
    def build(s, F, W):
        a, b, j = _ab_keys_only(s, "left")
        return j.select("id", b["id"].alias("b_id"))
    spec(build)


@gap("a['id'] resolves to the merged key, not a's (null where a has no row)")
def test_right_join_key_through_left_side(spec):
    def build(s, F, W):
        a, b, j = _ab_keys_only(s, "right")
        return j.select("id", a["id"].alias("a_id"))
    spec(build)


# --- 4. Ambiguous plain names ----------------------------------------------------------------

@gap(STOPGAP)
def test_ambiguous_name_in_select_raises(spec_raises):
    spec_raises(lambda s, F, W: _ab(s)[2], lambda j, F: j.select("name"))


@gap(STOPGAP)
def test_ambiguous_name_in_filter_raises(spec_raises):
    spec_raises(lambda s, F, W: _ab(s)[2], lambda j, F: j.filter(F.col("name") == "a1"))


@gap(STOPGAP)
def test_ambiguous_name_in_group_by_raises(spec_raises):
    spec_raises(lambda s, F, W: _ab(s)[2], lambda j, F: j.groupBy("name").count())


@gap(CASE)
def test_ambiguous_name_differing_only_in_case_raises(spec_raises):
    def build(s, F, W):
        return _a(s).join(_b(s).withColumnRenamed("name", "NAME"), "id")
    spec_raises(build, lambda j, F: j.select("name"))


@gap(STOPGAP)
def test_unaliased_self_join_ref_raises(spec_raises):
    def build(s, F, W):
        t = _tree(s)
        return t, t.join(t, "id")
    spec_raises(lambda s, F, W: build(s, F, W), lambda tj, F: tj[1].select(tj[0]["name"]))


# --- 5. Joins on a Column condition ------------------------------------------------------------

@gap(COLUMN_JOIN)
def test_column_condition_keeps_both_keys(spec):
    def build(s, F, W):
        a, b = _a(s), _b(s)
        return a.join(b, a["id"] == b["id"])
    spec(build)


@gap(COLUMN_JOIN)
def test_column_condition_select_each_side(spec):
    def build(s, F, W):
        a, b = _a(s), _b(s)
        return a.join(b, a.id == b.id).select(a.id, b.name)
    spec(build)


@gap(COLUMN_JOIN)
def test_column_condition_left_join(spec):
    def build(s, F, W):
        a, b = _a(s), _b(s)
        return a.join(b, a.id == b.id, "left").select(a.id, b.id, b.name)
    spec(build)


@gap("a list of Column conditions fails with a raw ValueError, not even the "
     "unsupported error")
def test_column_condition_list_is_anded(spec):
    def build(s, F, W):
        a, b = _a(s), _b(s)
        return a.join(b, [a.id == b.id, a.name != b.name]).select(a.name, b.name)
    spec(build)


@gap(COLUMN_JOIN)
def test_column_condition_non_equi(spec):
    def build(s, F, W):
        a, b = _a(s), _b(s)
        return a.join(b, a.id < b.id).select(a.id.alias("aid"), b.id.alias("bid"))
    spec(build)


@gap(COLUMN_JOIN)
def test_column_condition_semi_join(spec):
    def build(s, F, W):
        a, b = _a(s), _b(s)
        return a.join(b, a.id == b.id, "left_semi")
    spec(build)


@gap(COLUMN_JOIN)
def test_unaliased_self_join_on_condition_raises(spec_raises):
    def build(s, F, W):
        t = _tree(s)
        return t.join(t, t.id == t.parent_id)
    spec_raises(build)


# --- 6. Aliases and qualified names ---------------------------------------------------------

@gap(f"{ALIAS}; {COLUMN_JOIN}")
def test_aliased_self_join(spec):
    def build(s, F, W):
        t = _tree(s)
        return t.alias("p").join(t.alias("c"), F.col("p.id") == F.col("c.parent_id")).select(
            F.col("p.name").alias("parent"), F.col("c.name").alias("child")
        )
    spec(build)


@gap(ALIAS)
def test_qualified_names_on_one_frame(spec):
    spec(lambda s, F, W: _tree(s).alias("p").select("p.id", "p.name"))


@gap(ALIAS)
def test_qualified_name_in_filter(spec):
    spec(lambda s, F, W: _tree(s).alias("p").filter(F.col("p.name") == "kid"))


@gap(f"{ALIAS}; {COLUMN_JOIN}")
def test_qualified_star(spec):
    def build(s, F, W):
        t = _tree(s)
        return t.alias("p").join(t.alias("c"), F.col("p.id") == F.col("c.parent_id")).select("c.*")
    spec(build)


# --- 7. Case-insensitive names (Spark default: spark.sql.caseSensitive=false) ---------------

@gap(CASE)
def test_case_insensitive_select_keeps_typed_name(spec):
    spec(lambda s, F, W: _a(s).select("ID", "Name"))


@gap(CASE)
def test_case_insensitive_col_in_filter(spec):
    spec(lambda s, F, W: _a(s).filter(F.col("NAME") == "a1"))


@gap(CASE)
def test_case_insensitive_getitem(spec):
    def build(s, F, W):
        a = _a(s)
        return a.select(a["NAME"])
    spec(build)


@gap(CASE)
def test_case_insensitive_with_column_replaces(spec):
    spec(lambda s, F, W: _a(s).withColumn("NAME", F.lit("x")))


@gap(CASE)
def test_case_insensitive_drop(spec):
    spec(lambda s, F, W: _a(s).drop("NAME"))


@gap(CASE)
def test_case_insensitive_join_key(spec):
    def build(s, F, W):
        b = _b(s).withColumnRenamed("id", "ID").withColumnRenamed("name", "bname")
        return _a(s).join(b, "Id")
    spec(build)


@gap(CASE)
def test_case_insensitive_group_by(spec):
    spec(lambda s, F, W: _a(s).groupBy("ID").count())


@gap(CASE)
def test_case_insensitive_order_by(spec):
    spec(lambda s, F, W: _a(s).orderBy(F.col("ID").desc()), ordered=True)


@gap(CASE)
def test_case_insensitive_alias_lookup(spec):
    spec(lambda s, F, W: _a(s).select(F.col("id").alias("X"), "name").select("x"))


def test_names_differing_only_in_case_survive_a_join(spec):
    spec(lambda s, F, W: _a(s).join(_b(s).withColumnRenamed("name", "NAME"), "id"))
