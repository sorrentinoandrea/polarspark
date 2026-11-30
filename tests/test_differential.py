"""Every case builds the same pipeline on polarspark and real PySpark and
compares results. Without a JVM the polars side still executes, then the
test is skipped."""

import datetime as _dt

import pytest

ORDERS = [
    (1, "alice", "widget", 3, 2.50),
    (2, "bob", "widget", 1, 2.50),
    (3, "alice", "gadget", 2, 10.00),
    (4, "carol", "gadget", None, 10.00),
    (5, "bob", "gizmo", 5, 0.99),
    (6, "dave", "widget", 0, None),
]
ORDERS_SCHEMA = "order_id INT, customer STRING, product STRING, qty INT, price DOUBLE"


def _orders(spark):
    return spark.createDataFrame(ORDERS, ORDERS_SCHEMA)


# --- projection & arithmetic ---------------------------------------------------

def test_select_arithmetic(check):
    check(lambda s, F, W: _orders(s).select(
        "order_id",
        (F.col("qty") * F.col("price")).alias("revenue"),
        (F.col("qty") + 1).alias("q1"),
        (F.col("qty") - F.lit(2)).alias("q2"),
        (-F.col("qty")).alias("neg"),
    ))


def test_division_by_zero_is_null(check):
    check(lambda s, F, W: _orders(s).select(
        "order_id",
        (F.col("price") / F.col("qty")).alias("unit"),
        (F.col("qty") % 2).alias("m2"),
        (F.col("qty") % F.lit(0)).alias("mz"),
    ))


def test_division_returns_double(check):
    check(lambda s, F, W: _orders(s).select(
        (F.col("order_id") / 2).alias("half"),
    ))


def test_when_otherwise(check):
    check(lambda s, F, W: _orders(s).select(
        "order_id",
        F.when(F.col("qty") > 2, "bulk")
         .when(F.col("qty") == 2, "pair")
         .otherwise("single").alias("size"),
        F.when(F.col("qty") > 100, "huge").alias("no_otherwise"),
    ))


def test_cast(check):
    check(lambda s, F, W: _orders(s).select(
        F.col("qty").cast("double").alias("qd"),
        F.col("price").cast("int").alias("pi"),
        F.col("order_id").cast("string").alias("os"),
        F.col("customer").cast("int").alias("bad_cast"),  # -> NULL both engines
    ))


def test_comparison_and_boolean(check):
    check(lambda s, F, W: _orders(s).select(
        "order_id",
        (F.col("qty") > 2).alias("gt"),
        (F.col("qty") <= 2).alias("le"),
        ((F.col("qty") > 1) & (F.col("price") > 1)).alias("both"),
        ((F.col("qty") > 1) | (F.col("price") > 1)).alias("either"),
        (~(F.col("qty") > 1)).alias("neg"),
        F.col("qty").eqNullSafe(F.lit(None)).alias("ns"),
    ))


def test_null_predicates(check):
    check(lambda s, F, W: _orders(s).select(
        "order_id",
        F.col("qty").isNull().alias("qn"),
        F.col("qty").isNotNull().alias("qnn"),
        F.coalesce(F.col("qty"), F.lit(-1)).alias("co"),
        F.nvl(F.col("price"), F.lit(0.0)).alias("nv"),
        # F.nullif omitted: pyspark 3.5's own nullif throws "Invalid call to
        # dataType on unresolved object" here; covered by unit tests instead
    ))


def test_isin_between(check):
    check(lambda s, F, W: _orders(s).select(
        "order_id",
        F.col("customer").isin("alice", "bob").alias("ab"),
        F.col("qty").between(1, 3).alias("btw"),
    ))


# --- filter / distinct / limit ----------------------------------------------------

def test_filter(check):
    check(lambda s, F, W: _orders(s).filter(F.col("qty") > 1).select("order_id"))


def test_filter_nulls_dropped(check):
    # Spark filter drops NULL predicate rows
    check(lambda s, F, W: _orders(s).filter(F.col("qty") < 100).select("order_id"))


def test_distinct(check):
    check(lambda s, F, W: _orders(s).select("customer").distinct())


def test_drop_duplicates_subset(check):
    check(lambda s, F, W: _orders(s)
          .dropDuplicates(["customer"]).select("customer"))


def test_limit_orderby(check):
    check(lambda s, F, W: _orders(s).orderBy("order_id").limit(3).select("order_id"),
          ordered=True)


# --- sorting -------------------------------------------------------------------------

def test_orderby_nulls(check):
    check(lambda s, F, W: _orders(s).orderBy("qty").select("order_id", "qty"),
          ordered=True)


def test_orderby_desc(check):
    check(lambda s, F, W: _orders(s)
          .orderBy(F.col("qty").desc(), F.col("order_id"))
          .select("order_id", "qty"), ordered=True)


def test_orderby_ascending_flag(check):
    check(lambda s, F, W: _orders(s)
          .orderBy(["qty", "order_id"], ascending=[False, True])
          .select("order_id"), ordered=True)


# --- groupBy / agg ----------------------------------------------------------------------

def test_groupby_aggregates(check):
    check(lambda s, F, W: _orders(s).groupBy("customer").agg(
        F.sum("qty").alias("sq"),
        F.avg("price").alias("ap"),
        F.min("qty").alias("mn"),
        F.max("qty").alias("mx"),
        F.count("qty").alias("cq"),
        F.count("*").alias("cs"),
    ))


def test_sum_all_null_group_is_null(check):
    check(lambda s, F, W: _orders(s)
          .filter(F.col("customer") == "carol")
          .groupBy("customer").agg(F.sum("qty").alias("s")))


def test_count_distinct(check):
    check(lambda s, F, W: _orders(s).groupBy("customer").agg(
        F.countDistinct("product").alias("cd"),
    ))


def test_global_agg(check):
    check(lambda s, F, W: _orders(s).agg(
        F.sum("qty").alias("s"), F.max("price").alias("m")))


def _literal_and_expression_aggregates(F):
    # count(1) counts rows and sum(1) adds 1 per row, as in Spark (polars
    # evaluates a literal once); count takes any column expression
    return [
        F.count(F.lit(1)), F.count(F.lit(None)), F.sum(F.lit(1)), F.avg(F.lit(2.0)),
        F.max(F.lit(3) + 1), F.count(F.col("qty")), F.count(F.col("qty") + F.col("price")),
        F.count(F.when(F.col("price") > 2, 1)),
        F.collect_list(F.lit(1)), F.collect_set(F.lit(1)), F.product(F.lit(2)),
        F.count_if(F.lit(True)), F.stddev(F.lit(1.0)), F.variance(F.lit(2)),
        F.stddev_pop(F.lit(1.0)), F.sum_distinct(F.lit(2)), F.count_distinct(F.lit(1), "qty"),
        F.first(F.lit(1), True), F.median(F.lit(5)), F.mode(F.lit(4)), F.bool_and(F.lit(True)),
        F.covar_pop(F.lit(3), "price"),
    ]


def test_aggregates_of_literals_and_expressions(check):
    check(lambda s, F, W: _orders(s).agg(*_literal_and_expression_aggregates(F)))


def test_statistics_that_divide_by_zero_are_null(check):
    # Spark's x / 0 is NULL: a constant input (widget and gadget prices) or a
    # group with fewer than two pairs gives NULL where polars gives NaN, or
    # 0.0 for covar_samp. A NaN input still gives NaN.
    def build(s, F, W):
        nan = F.when(F.col("order_id") == 1, F.lit(float("nan"))).otherwise(F.col("price"))
        return _orders(s).groupBy("product").agg(
            F.skewness("price"), F.kurtosis("price"), F.corr("qty", "price"),
            F.covar_samp("qty", "price"), F.skewness(F.lit(0.1)).alias("const"),
            F.skewness(nan).alias("skew_nan"), F.corr("qty", nan).alias("corr_nan"),
        )
    check(build)


def test_grouped_aggregates_of_literals_and_expressions(check):
    check(lambda s, F, W: _orders(s).groupBy("product").agg(
        *_literal_and_expression_aggregates(F)))


def test_stddev_variance(check):
    check(lambda s, F, W: _orders(s).agg(
        F.stddev("price").alias("sd"),
        F.stddev_pop("price").alias("sdp"),
        F.variance("price").alias("v"),
        F.var_pop("price").alias("vp"),
    ))


def test_collect_list_sorted(check):
    check(lambda s, F, W: _orders(s)
          .orderBy("order_id")
          .groupBy("customer").agg(F.collect_list("product").alias("ps")))


def test_first_last_ignorenulls(check):
    check(lambda s, F, W: _orders(s).orderBy("order_id").groupBy("customer").agg(
        F.first("qty").alias("f"),
        F.first("qty", ignorenulls=True).alias("fn"),
    ))


def test_groupby_count(check):
    check(lambda s, F, W: _orders(s).groupBy("product").count())


def test_agg_dict(check):
    check(lambda s, F, W: _orders(s).groupBy("customer").agg({"qty": "sum"}))


_DICT_FUNCTION_COLUMN = {
    **dict.fromkeys(["sum", "avg", "average", "mean", "min", "MAX", "count", "size", "stddev",
                     "std", "stddev_samp", "stddev_pop", "variance", "var_samp", "var_pop",
                     "skewness", "kurtosis", "median", "approx_count_distinct"], "qty"),
    # order-dependent results: a column with one value per product
    **dict.fromkeys(["first", "last", "collect_list", "array_agg", "collect_set",
                     "any_value", "mode"], "product"),
    **dict.fromkeys(["bool_and", "every", "bool_or", "some", "count_if"], "big"),
}


@pytest.mark.parametrize("fn", sorted(_DICT_FUNCTION_COLUMN))
def test_agg_dict_functions(check, fn):
    # Spark's names: mean is avg, std is stddev, size is count; others as called
    check(lambda s, F, W: _orders(s).withColumn("big", F.col("qty") > 1)
          .groupBy("product").agg({_DICT_FUNCTION_COLUMN[fn]: fn}))


def test_agg_dict_counts_rows(check):
    # (one entry per dict: Spark orders several by a Java HashMap, polarspark
    # keeps the dict's order)
    check(lambda s, F, W: _orders(s).groupBy("product").agg({"*": "count"}))
    check(lambda s, F, W: _orders(s).agg({"*": "COUNT"}))


@pytest.mark.parametrize("op", ["sum('qty')", "sum()", "avg('qty', 'price')", "mean('price')",
                                "min()", "max('qty')"])
def test_grouped_shorthand_aggregates(check, op):
    # carol's qty is only NULL, so each aggregate of it is NULL (polars' sum is 0)
    check(lambda s, F, W: eval(f"_orders(s).groupBy('customer').{op}"))  # noqa: S307


def test_grouped_shorthand_with_a_numeric_key(check):
    # with no names, every numeric column is aggregated, the grouping key too
    check(lambda s, F, W: _orders(s).groupBy("qty").sum())


@pytest.mark.parametrize("agg", [
    "F.col('price')", "(F.col('price') + 1).alias('x')", "F.sum('qty') + F.col('price')",
    "F.udf(lambda x: x, 'double')('price')",
])
@pytest.mark.parametrize("grouped", [True, False])
def test_agg_requires_aggregates_or_keys(spec_raises, agg, grouped):
    # polars would collect the column's values into a list per group (or keep
    # every row when there is no groupBy); Spark refuses
    def build(s, F, W):
        df = _orders(s)
        return (df.groupBy("customer") if grouped else df).agg(eval(agg))  # noqa: S307
    spec_raises(build)


def test_agg_of_literals_and_aggregates(check):
    check(lambda s, F, W: _orders(s).groupBy("customer").agg(
        F.lit(1), (F.sum("qty") * 2).alias("s2"), (F.max("qty") + F.min("price")).alias("m")))
    check(lambda s, F, W: _orders(s).agg(F.lit(1), F.sum("qty")))


def test_agg_of_key_expressions(check):
    # outside aggregates, a key, a key expression or a key under an alias is
    # one value per group (polars would give each group's values as a list)
    check(lambda s, F, W: _orders(s).groupBy("customer", F.col("qty") % 2).agg(
        F.upper("customer"), ((F.col("qty") % 2) * 10).alias("m"),
        F.concat("customer", F.max("price").cast("string")).alias("c")))
    check(lambda s, F, W: _orders(s).groupBy(F.col("order_id").alias("o"))
          .agg((F.col("order_id") * 2).alias("o2")))


@pytest.mark.parametrize("op", ["sum", "avg", "mean", "min", "max"])
def test_grouped_shorthand_takes_numeric_columns_only(spec_raises, op):
    spec_raises(lambda s, F, W: getattr(_orders(s).groupBy("customer"), op)("qty", "product"))


# --- joins ----------------------------------------------------------------------------------

CATS = [("widget", "toys"), ("gadget", "tools"), ("doohickey", "misc")]


def _cats(spark):
    return spark.createDataFrame(CATS, "product STRING, category STRING")


def test_join_inner(check):
    check(lambda s, F, W: _orders(s).join(_cats(s), on="product", how="inner")
          .select("order_id", "category"))


def test_join_left(check):
    check(lambda s, F, W: _orders(s).join(_cats(s), on="product", how="left")
          .select("order_id", "category"))


def test_join_outer(check):
    check(lambda s, F, W: _orders(s).join(_cats(s), on="product", how="outer")
          .select("product", "order_id", "category"))


def test_join_semi_anti(check):
    check(lambda s, F, W: _orders(s).join(_cats(s), on="product", how="left_semi")
          .select("order_id"))
    check(lambda s, F, W: _orders(s).join(_cats(s), on="product", how="left_anti")
          .select("order_id"))


@pytest.mark.parametrize(
    "how", ["inner", "left", "right", "outer", "left_semi", "left_anti"]
)
@pytest.mark.parametrize("on", [["product", "customer"], ["customer", "product"]])
def test_join_output_column_order(check, how, on):
    # No select(): the output column order itself is under test. In ORDERS,
    # customer comes before product, so one `on` order differs from it.
    def build(s, F, W):
        prefs = s.createDataFrame(
            [("widget", "alice", "gift"), ("gizmo", "bob", "rush"), ("gadget", "erin", "none")],
            "product STRING, customer STRING, note STRING",
        )
        return _orders(s).join(prefs, on=on, how=how)
    check(build)


def test_union_after_join_lines_up_by_position(check):
    # union() matches columns by position, so it depends on the join's order.
    def build(s, F, W):
        joined = _orders(s).join(_cats(s), on="product")
        spelled_out = joined.select(
            "product", "order_id", "customer", "qty", "price", "category"
        )
        return joined.union(spelled_out)
    check(build)


def test_cross_join(check):
    check(lambda s, F, W: _orders(s).select("order_id").crossJoin(
        _cats(s).select("category")))


# Overlapping non-key columns raise until column identity lands (ADR 0001 stage 6).
# Spark accepts these joins, so the raise cases have no Spark result to compare.

def _named(spark, label):
    return spark.createDataFrame([(1, f"{label}-name")], "id INT, name STRING")


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "full_outer"])
def test_join_overlapping_non_key_column_raises(ps, how):
    from polarspark.errors import AnalysisException

    a, b = _named(ps, "a"), _named(ps, "b")
    with pytest.raises(AnalysisException, match=r"join: column\(s\) \['name'\]"):
        a.join(b, on="id", how=how)
    with pytest.raises(AnalysisException, match=r"\['name'\]"):
        a.join(b, on=["id"], how=how)


def test_self_join_raises(ps):
    from polarspark.errors import AnalysisException

    a = _named(ps, "a")
    with pytest.raises(AnalysisException, match=r"\['name'\]"):
        a.join(a, on="id")


def test_cross_join_overlapping_columns_raises(ps):
    from polarspark.errors import AnalysisException

    a, b = _named(ps, "a"), _named(ps, "b")
    with pytest.raises(AnalysisException, match=r"crossJoin: column\(s\) \['id', 'name'\]"):
        a.crossJoin(b)
    with pytest.raises(AnalysisException, match=r"\['id', 'name'\]"):
        a.join(b, how="cross")


def test_join_semi_anti_allow_overlapping_columns(check):
    for how in ("left_semi", "left_anti"):
        check(lambda s, F, W: _orders(s).join(
            _cats(s).withColumn("qty", F.lit(1)), on="product", how=how)
            .select("order_id", "product", "qty"))


def test_join_after_rename_matches_spark(check):
    def build(s, F, W):
        a = _orders(s).select("order_id", "product", "qty")
        b = _orders(s).select("product", "qty").withColumnRenamed("qty", "other_qty")
        return a.join(b, on="product").select("order_id", "qty", "other_qty")
    check(build)


# --- set ops ------------------------------------------------------------------------------------

def test_union(check):
    check(lambda s, F, W: _orders(s).select("order_id").union(
        _orders(s).select("order_id")))


def test_union_by_name(check):
    check(lambda s, F, W: _orders(s).select("order_id", "customer").unionByName(
        _orders(s).select("customer", "order_id")))


def test_subtract_intersect(check):
    check(lambda s, F, W: _orders(s).select("customer").subtract(
        s.createDataFrame([("alice",)], "customer STRING")))
    check(lambda s, F, W: _orders(s).select("customer").intersect(
        s.createDataFrame([("alice",), ("zed",)], "customer STRING")))


# --- strings ---------------------------------------------------------------------------------------

def test_string_functions(check):
    check(lambda s, F, W: _orders(s).select(
        F.upper("customer").alias("u"),
        F.lower(F.col("product")).alias("l"),
        F.length("customer").alias("len"),
        F.concat(F.col("customer"), F.lit("-"), F.col("product")).alias("c"),
        F.concat_ws("_", "customer", "product").alias("cw"),
        F.substring("customer", 2, 3).alias("sub"),
        F.instr(F.col("customer"), "li").alias("i"),
        F.initcap("customer").alias("ic"),
        F.reverse(F.col("customer")).alias("rev"),
        F.lpad("customer", 8, "*").alias("lp"),
        F.rpad("customer", 3, "x").alias("rp"),
        F.repeat(F.col("product"), 2).alias("rep"),
        F.trim(F.lit("  x  ")).alias("t"),
    ))


# Non-ASCII text (positions count characters, not bytes), empty substrings, NULLs,
# lengths <= 0 and start positions before, inside and past the string.
_SEARCH_ROWS = [
    ("éab", "a", 2, 1), ("Abcd", "", 0, 3), (None, "a", 1, 1), ("xyz", None, -1, 0),
    ("aXa", "a", 9, 2), ("aXa", "a", None, None), (None, None, 1, None), ("ééaé", "é", 2, -1),
    ("abc", "", 2, 0), ("abc", "", 2, 9), ("abc", "a", 1, 9), ("", "", 1, 1), ("", "a", 1, 1),
]


def _search(spark):
    return spark.createDataFrame(_SEARCH_ROWS, "s STRING, sub STRING, n INT, st INT")


def test_left_right_take_columns(check):
    check(lambda s, F, W: _search(s).select(
        "s", "n",
        F.left("s", "n").alias("l"),
        F.right("s", "n").alias("r"),
        F.left(F.col("s"), F.lit(2)).alias("l2"),
        F.right("s", F.lit(2)).alias("r2"),
    ))


def test_position_takes_columns(check):
    check(lambda s, F, W: _search(s).select(
        "s", "sub", "st",
        F.position("sub", "s").alias("p"),
        F.position("sub", "s", "st").alias("ps"),
        F.position(F.lit("é"), F.col("s"), F.lit(2)).alias("pl"),
    ))


def test_instr_locate_count_characters(check):
    check(lambda s, F, W: _search(s).select(
        "s",
        F.instr("s", "a").alias("i"),
        F.instr("s", "é").alias("ie"),
        F.instr("s", "").alias("i0"),
        F.locate("a", "s").alias("l"),
        F.locate("a", "s", 2).alias("l2"),
        F.locate("é", "s", 2).alias("le"),
        F.locate("a", "s", 0).alias("l0"),
        F.locate("", "s", 3).alias("lx"),
    ))


def test_string_predicate_functions_take_columns(check):
    check(lambda s, F, W: _search(s).select(
        "s", "sub",
        F.startswith("s", "sub").alias("sw"),
        F.endswith("s", "sub").alias("ew"),
        F.contains("s", "sub").alias("ct"),
        F.startswith(F.col("s"), F.lit("a")).alias("swl"),
    ))


def test_regex(check):
    check(lambda s, F, W: _orders(s).select(
        F.regexp_replace("customer", "[aeiou]", "#").alias("rr"),
        F.regexp_extract("customer", "([a-z])([a-z]*)", 1).alias("re1"),
        F.regexp_extract("customer", "(xyz)", 1).alias("re_none"),
        F.col("customer").rlike("^[ab]").alias("rl"),
        F.col("customer").like("a%").alias("lk"),
        F.split(F.col("customer"), "l").alias("sp"),
    ))


def test_string_predicates(check):
    check(lambda s, F, W: _orders(s).select(
        F.col("customer").startswith("a").alias("sw"),
        F.col("customer").endswith("e").alias("ew"),
        F.col("customer").contains("li").alias("ct"),
    ))


# --- math -----------------------------------------------------------------------------------------------

def test_math_functions(check):
    check(lambda s, F, W: _orders(s).select(
        F.abs(F.col("qty") - 3).alias("a"),
        F.sqrt("price").alias("sq"),
        F.exp(F.lit(1.0)).alias("e"),
        F.log(F.col("price")).alias("lg"),
        F.log10("price").alias("l10"),
        F.pow("qty", F.lit(2)).alias("p"),
        F.ceil("price").alias("ce"),
        F.floor("price").alias("fl"),
        F.round(F.col("price"), 1).alias("r1"),
        F.round(F.lit(2.5)).alias("r_half"),      # HALF_UP: 3
        F.round(F.lit(3.5)).alias("r_half2"),     # HALF_UP: 4 (banker's would say 4 too; 2.5 is the tell)
        F.signum(F.col("qty") - 3).alias("sg"),
        F.greatest("qty", "order_id").alias("g"),
        F.least("qty", "order_id").alias("l"),
    ))


# --- window functions ----------------------------------------------------------------------------------------

def test_window_ranking(check):
    def build(s, F, W):
        w = W.partitionBy("customer").orderBy(F.col("price").desc(), "order_id")
        return _orders(s).select(
            "order_id",
            F.row_number().over(w).alias("rn"),
            F.rank().over(w).alias("rk"),
            F.dense_rank().over(w).alias("dr"),
            F.percent_rank().over(w).alias("pr"),
        )
    check(build)


def test_window_rank_ties(check):
    def build(s, F, W):
        w = W.orderBy("price")
        return _orders(s).select(
            "order_id",
            F.rank().over(w).alias("rk"),
            F.dense_rank().over(w).alias("dr"),
            F.cume_dist().over(w).alias("cd"),
        )
    check(build)


def test_window_lag_lead(check):
    def build(s, F, W):
        w = W.partitionBy("customer").orderBy("order_id")
        return _orders(s).select(
            "order_id",
            F.lag("price", 1).over(w).alias("lg"),
            F.lead("price", 1).over(w).alias("ld"),
            F.lag("price", 1, 0.0).over(w).alias("lgd"),
        )
    check(build)


def test_window_running_agg(check):
    def build(s, F, W):
        w = W.partitionBy("customer").orderBy("order_id")
        return _orders(s).select(
            "order_id",
            F.sum("qty").over(w).alias("run_sum"),
            F.count("qty").over(w).alias("run_cnt"),
            F.max("price").over(w).alias("run_max"),
        )
    check(build)


def test_window_range_frame_ties(check):
    # order by a column with duplicates: RANGE default frame includes peers
    def build(s, F, W):
        w = W.orderBy("product")
        return _orders(s).select(
            "order_id",
            F.sum("qty").over(w).alias("range_sum"),
        )
    check(build)


def test_window_whole_partition(check):
    def build(s, F, W):
        w = W.partitionBy("customer")
        return _orders(s).select(
            "order_id",
            F.sum("qty").over(w).alias("part_sum"),
            F.avg("price").over(w).alias("part_avg"),
        )
    check(build)


def test_window_running_first_and_last(check):
    # first is the partition's first value in window order, NULL included
    # (carol's qty); last is the value at the row's last peer (price ties)
    def build(s, F, W):
        by_price = W.orderBy("price", "order_id")
        ties = W.partitionBy("product").orderBy("price")
        return _orders(s).select(
            "order_id",
            F.first("qty").over(W.partitionBy("customer").orderBy("order_id")).alias("f"),
            F.first(F.col("qty") * 2).over(by_price).alias("f2"),
            F.first("customer").over(W.partitionBy("product").orderBy("price", "order_id")
                                     .rangeBetween(W.unboundedPreceding, W.currentRow)).alias("fr"),
            F.first(F.lit(7)).over(ties).alias("f7"),
            F.first("qty").over(W.orderBy(F.col("order_id").desc())).alias("fd"),
            F.last("price").over(ties).alias("l"),
        )
    check(build)


def test_window_rows_frame(check):
    def build(s, F, W):
        w = (W.partitionBy("customer").orderBy("order_id")
             .rowsBetween(W.unboundedPreceding, W.currentRow))
        return _orders(s).select(
            "order_id", F.sum("qty").over(w).alias("rs"))
    check(build)


def test_window_sliding(check):
    def build(s, F, W):
        w = W.orderBy("order_id").rowsBetween(-1, 0)
        return _orders(s).select(
            "order_id", F.sum("price").over(w).alias("s2"))
    check(build)


def test_window_ntile(check):
    def build(s, F, W):
        w = W.orderBy("order_id")
        return _orders(s).select("order_id", F.ntile(4).over(w).alias("nt"))
    check(build)


def test_window_nth_value(check):
    # NULL where the frame has fewer than n rows (a partition shorter than n,
    # the first rows of a running frame); the default RANGE frame takes in the
    # row's peers (price ties); an unbounded frame gives every row the value
    def build(s, F, W):
        by_customer = W.partitionBy("customer").orderBy("order_id")
        by_price = W.orderBy("price")
        return _orders(s).select(
            "order_id",
            F.nth_value("qty", 2).over(by_customer).alias("n2"),
            F.nth_value("price", 2).over(by_price).alias("tie2"),
            F.nth_value("price", 4).over(by_price).alias("tie4"),
            F.nth_value("order_id", 9).over(by_price).alias("past_end"),
            F.nth_value(F.col("qty") * 2, 2).over(
                by_customer.rowsBetween(W.unboundedPreceding, W.currentRow)).alias("rows"),
            F.nth_value("qty", 2).over(
                by_customer.rowsBetween(W.unboundedPreceding, W.unboundedFollowing)).alias("all"),
            F.nth_value("product", 3).over(
                W.orderBy("product").rangeBetween(W.unboundedPreceding, W.unboundedFollowing)
            ).alias("range_all"),
        )
    check(build)


def test_window_nth_value_sliding_frame_is_unsupported(ps):
    from polarspark.errors import PolarsparkNotImplementedError
    from polarspark.sql import Window as W
    from polarspark.sql import functions as F

    w = W.orderBy("order_id").rowsBetween(-1, 0)
    with pytest.raises(PolarsparkNotImplementedError, match="nth_value over window frame"):
        _orders(ps).select(F.nth_value("qty", 2).over(w))


def test_window_aggregates_of_literals(check):
    # count(*) and literal sources over ordered windows: running, with peers
    # (product ties), sliding, and over a whole partition
    def build(s, F, W):
        running = W.partitionBy("customer").orderBy("price")
        return _orders(s).select(
            "order_id",
            F.count("*").over(running).alias("c_star"),
            F.count(F.lit(1)).over(running).alias("c1"),
            F.count(F.col("qty") + 1).over(running).alias("cq"),
            F.sum(F.lit(1)).over(W.orderBy("product")).alias("s1"),
            F.sum(F.lit(2)).over(W.orderBy("order_id").rowsBetween(-1, 0)).alias("slide"),
            F.count(F.lit(1)).over(W.partitionBy("product")).alias("part"),
            F.sum(F.lit(None)).over(running).alias("sum_null"),
            F.avg(F.lit(None)).over(W.orderBy("order_id").rowsBetween(-1, 0)).alias("avg_null"),
            F.min(F.lit(None)).over(running).alias("min_null"),
            F.max(F.lit(None)).over(W.orderBy("order_id").rowsBetween(-2, 0)).alias("max_null"),
        )
    check(build)


def test_null_literal_aggregate_types(ps, real_spark):
    # Spark sums and averages a NULL literal as a double; min/max keep its void type
    if real_spark is None:
        pytest.skip("types are compared against Spark")
    from polarspark.sql import Window as PW
    from polarspark.sql import functions as PF
    from pyspark.sql import Window as SW
    from pyspark.sql import functions as SF

    def types(s, F, W):
        running = W.partitionBy("customer").orderBy("price")
        return _orders(s).select(
            F.sum(F.lit(None)).over(running), F.avg(F.lit(None)).over(running),
            F.min(F.lit(None)).over(running),
        ).dtypes + _orders(s).groupBy("product").agg(
            F.sum(F.lit(None)), F.avg(F.lit(None)), F.max(F.lit(None))).dtypes

    assert types(ps, PF, PW) == types(real_spark, SF, SW)


# --- dates -----------------------------------------------------------------------------------------------------

DATES = [("2024-01-15",), ("2024-02-29",), ("2023-12-31",), (None,)]


def test_date_functions(check):
    def build(s, F, W):
        df = s.createDataFrame(DATES, "d STRING")
        dd = F.to_date(F.col("d"))
        return df.select(
            dd.alias("dt"),
            F.year(dd).alias("y"),
            F.month(dd).alias("m"),
            F.dayofmonth(dd).alias("dom"),
            F.dayofweek(dd).alias("dow"),
            F.dayofyear(dd).alias("doy"),
            F.quarter(dd).alias("q"),
            F.date_add(dd, 10).alias("plus10"),
            F.date_sub(dd, 10).alias("minus10"),
            F.datediff(F.to_date(F.lit("2024-06-01")), dd).alias("dd"),
            F.add_months(dd, 2).alias("am"),
            F.last_day(dd).alias("ld"),
            F.trunc(dd, "month").alias("tm"),
            F.date_format(dd, "yyyy/MM/dd").alias("fmt"),
        )
    check(build)


def test_timestamp_functions(check):
    def build(s, F, W):
        df = s.createDataFrame([("2024-03-15 10:30:45",), (None,)], "t STRING")
        ts = F.to_timestamp(F.col("t"))
        return df.select(
            ts.alias("ts"),
            F.hour(ts).alias("h"),
            F.minute(ts).alias("mi"),
            F.second(ts).alias("sc"),
            F.date_trunc("hour", ts).alias("th"),
            F.unix_timestamp(F.col("t")).alias("ux"),
            F.from_unixtime(F.lit(1700000000)).alias("fu"),
        )
    check(build)


# --- arrays -----------------------------------------------------------------------------------------------------

def test_array_functions(check):
    def build(s, F, W):
        df = _orders(s)
        arr = F.array(F.col("qty"), F.col("order_id"))
        return df.select(
            arr.alias("a"),
            F.size(arr).alias("sz"),
            F.array_contains(arr, 3).alias("has3"),
            F.sort_array(arr).alias("sorted"),
            F.element_at(arr, 1).alias("e1"),
            F.element_at(arr, -1).alias("em1"),
            F.array_max(arr).alias("amx"),
            F.array_join(arr.cast("array<string>"), ",").alias("aj"),
        )
    check(build)


def test_explode(check):
    def build(s, F, W):
        df = s.createDataFrame(
            [(1, ["a", "b"]), (2, []), (3, None), (4, ["c"])],
            "id INT, xs ARRAY<STRING>")
        return df.select("id", F.explode("xs").alias("x"))
    check(build)


def test_explode_outer(check):
    def build(s, F, W):
        df = s.createDataFrame(
            [(1, ["a", "b"]), (2, []), (3, None)],
            "id INT, xs ARRAY<STRING>")
        return df.select("id", F.explode_outer("xs").alias("x"))
    check(build)


def test_collect_set(check):
    def build(s, F, W):
        return (_orders(s).groupBy("customer")
                .agg(F.sort_array(F.collect_set("product")).alias("ps")))
    check(build)


# --- structs -------------------------------------------------------------------------------------------------------

def test_struct(check):
    def build(s, F, W):
        df = _orders(s)
        return df.select(
            F.struct(F.col("customer"), F.col("qty")).alias("st"),
        ).select(
            F.col("st").getField("customer").alias("c"),
            F.col("st")["qty"].alias("q"),
        )
    check(build)


# --- na functions -----------------------------------------------------------------------------------------------------

def test_fillna(check):
    check(lambda s, F, W: _orders(s).fillna(0))
    check(lambda s, F, W: _orders(s).fillna({"qty": -1, "price": -2.0}))
    check(lambda s, F, W: _orders(s).fillna(0, subset=["qty"]))


def test_dropna(check):
    check(lambda s, F, W: _orders(s).dropna())
    check(lambda s, F, W: _orders(s).dropna(how="all"))
    check(lambda s, F, W: _orders(s).dropna(subset=["qty"]))
    check(lambda s, F, W: _orders(s).dropna(thresh=5))


def test_replace(check):
    check(lambda s, F, W: _orders(s).replace("alice", "ALICE"))
    check(lambda s, F, W: _orders(s).replace({1: 100, 5: 500}, subset=["qty"]))


# --- pivot / misc ---------------------------------------------------------------------------------------------------------

def test_pivot(check):
    check(lambda s, F, W: _orders(s).groupBy("customer")
          .pivot("product", ["widget", "gadget"]).agg(F.sum("qty")))


@pytest.mark.parametrize("agg", ["count('qty')", "count('*')", "count(F.lit(1))", "count(F.col('qty') + 1)"])
def test_pivot_count(check, agg):
    # a cell with no rows is NULL (bob has no gadget, "none" matches nothing);
    # a cell whose values are all NULL counts 0 (carol's gadget qty)
    check(lambda s, F, W: _orders(s).groupBy("customer")
          .pivot("product", ["widget", "gadget", "none"]).agg(eval("F." + agg)))  # noqa: S307


PIVOT_VALUES = [
    (1, "a", True, "x", 1e10, _dt.datetime(2024, 1, 2, 3, 4, 5, 120000), _dt.date(2024, 1, 2)),
    (2, "a", False, None, 0.5, _dt.datetime(2024, 1, 2), _dt.date(2024, 3, 1)),
    (3, "b", None, "y", 0.5, _dt.datetime(2024, 1, 2), None),
]


@pytest.mark.parametrize("col", ["b", "p", "f", "t", "d"])
@pytest.mark.parametrize("values", [None, "listed"])
def test_pivot_values_are_named_as_spark_casts_them(check, col, values):
    # each value's column is the value cast to a string (true, 1.0E10, the
    # timestamp's text); NULL is a pivot value too, named null, sorted first
    def build(s, F, W):
        df = s.createDataFrame(PIVOT_VALUES, "id INT, k STRING, b BOOLEAN, p STRING, f DOUBLE, "
                               "t TIMESTAMP, d DATE")
        listed = sorted((r[0] for r in df.select(col).distinct().collect()),
                        key=lambda v: (v is not None, v), reverse=True)
        return df.groupBy("k").pivot(col, listed if values else None).agg(F.sum("id"))
    check(build)


def test_pivot_several_aggregates(check):
    # one column per value and aggregate, named value_aggregate (an alias names
    # the aggregate); with one aggregate the value alone, even when aliased
    check(lambda s, F, W: _orders(s).groupBy("customer").pivot("product", ["widget", "gadget"])
          .agg(F.sum("qty"), F.max("price").alias("m"), F.count("*")))
    check(lambda s, F, W: _orders(s).groupBy("customer").pivot("product")
          .agg(F.avg("qty").alias("a"), F.first("order_id")))
    check(lambda s, F, W: _orders(s).groupBy("customer").pivot("product", ["widget"])
          .agg(F.sum("qty").alias("s")))


def test_pivot_of_a_window_raises(spec_raises):
    spec_raises(lambda s, F, W: _orders(s).groupBy("customer").pivot("product", ["widget"])
                .agg(F.sum("qty").over(W.orderBy("order_id"))))


def test_with_column_renamed(check):
    check(lambda s, F, W: _orders(s).withColumnRenamed("qty", "quantity")
          .withColumnRenamed("missing", "x").select("order_id", "quantity"))


def test_drop_columns(check):
    check(lambda s, F, W: _orders(s).drop("qty", "missing_col").limit(2)
          .select("order_id", "customer", "product", "price"))
