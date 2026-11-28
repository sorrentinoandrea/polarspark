"""Default output names of unaliased expressions, compared against Spark.

Spark names an unaliased expression after its SQL text (`max(v)`, `(v + 1)`,
`CAST(v AS STRING)`); these must match, or `df.columns`, `Row` fields and
written headers differ from Spark.
"""

import datetime

import pytest

DATA = [
    (1, 2.5, "Ab c", True, [1, 2, None], 10, "2024-03-15", "2024-03-15 10:30:00"),
    (2, None, None, False, [], None, "2024-12-01", "2024-12-01 00:00:05"),
]
SCHEMA = (
    "i INT, d DOUBLE, s STRING, b BOOLEAN, arr ARRAY<INT>, n INT, ds STRING, tss STRING"
)


def _df(spark, F):
    return spark.createDataFrame(DATA, SCHEMA).select(
        "*",
        F.to_date("ds").alias("dt"),
        F.to_timestamp("tss").alias("ts"),
        F.struct(F.col("i").alias("a"), F.col("s").alias("t")).alias("st"),
    )


# Each entry is Python source evaluated with F (functions) and df in scope.
EXPRESSIONS = [
    # columns, literals, operators
    "F.col('i')", "df.i", "df['s']", "F.lit(1)", "F.lit(2.5)", "F.lit('x')", "F.lit(True)",
    "F.lit(None)", "F.col('i') + 1", "1 + F.col('i')", "F.col('i') - F.col('n')", "10 - F.col('i')",
    "F.col('i') * 2", "2 * F.col('i')", "F.col('i') / 2", "2 / F.col('i')", "F.col('i') % 2",
    "F.col('i') ** 2", "-F.col('i')", "(F.col('i') + 1) * F.col('n')",
    "F.col('i') == 1", "F.col('i') != 1", "F.col('i') < 1", "F.col('i') <= 1",
    "F.col('i') > 1", "F.col('i') >= 1", "F.col('s') == 'x'", "F.col('i').eqNullSafe(1)",
    "(F.col('i') > 1) & F.col('b')", "(F.col('i') > 1) | F.col('b')", "~F.col('b')",
    "F.col('i').isNull()", "F.col('i').isNotNull()",
    "F.col('i').isin(1, 2)", "F.col('i').between(1, 3)",
    "F.col('s').like('A%')", "F.col('s').ilike('a%')", "F.col('s').rlike('^A')",
    "F.col('s').startswith('A')", "F.col('s').endswith('c')", "F.col('s').contains('b')",
    "F.col('s').substr(1, 2)", "F.col('arr').getItem(0)", "F.col('arr')[1]",
    "F.col('st').getField('a')", "F.col('st')['t']", "F.col('st').a",
    "F.col('i').cast('string')", "F.col('i').cast('bigint')", "F.col('s').cast('int')",
    "F.col('i').cast('double')", "F.col('ds').cast('date')", "F.col('i').astype('float')",
    "F.col('i').bitwiseAND(3)", "F.col('i').bitwiseOR(3)", "F.col('i').bitwiseXOR(3)",
    "F.col('i').asc()", "F.col('i').desc()",
    "F.when(F.col('i') > 1, 1)", "F.when(F.col('i') > 1, 1).otherwise(0)",
    "F.when(F.col('i') > 1, 'big').when(F.col('i') > 0, 'small').otherwise('none')",
    # core functions
    "F.coalesce('n', F.lit(0))", "F.isnull('n')", "F.isnan('d')", "F.nanvl('d', F.lit(0.0))",
    "F.nvl('n', F.lit(0))", "F.ifnull('n', F.lit(0))",
    "F.greatest('i', 'n')", "F.least('i', 'n')",
    "F.monotonically_increasing_id()", "F.spark_partition_id()",
    # math
    "F.abs('i')", "F.sqrt('i')", "F.cbrt('i')", "F.exp('i')", "F.log('d')", "F.log(2.0, 'd')",
    "F.ln('d')", "F.log10('d')", "F.log2('d')", "F.log1p('d')", "F.pow('i', 2)",
    "F.power('i', 2)", "F.round('d')", "F.round('d', 1)", "F.bround('d')", "F.bround('d', 1)",
    "F.ceil('d')", "F.ceiling('d')", "F.floor('d')", "F.signum('i')", "F.sign('i')",
    "F.sin('d')", "F.cos('d')", "F.tan('d')", "F.asin('d')", "F.acos('d')", "F.atan('d')",
    "F.sinh('d')", "F.cosh('d')", "F.tanh('d')", "F.atan2('d', 'i')", "F.degrees('d')",
    "F.radians('d')", "F.hypot('d', 'i')", "F.factorial('i')",
    # strings
    "F.upper('s')", "F.lower('s')", "F.initcap('s')", "F.length('s')", "F.char_length('s')",
    "F.character_length('s')", "F.trim('s')", "F.ltrim('s')", "F.rtrim('s')",
    "F.lpad('s', 6, '*')", "F.rpad('s', 6, '*')", "F.concat('s', 's')",
    "F.concat_ws('-', 's', 's')", "F.format_string('%s-%d', 's', 'i')", "F.split('s', ' ')",
    "F.regexp_replace('s', 'b', 'x')", "F.regexp_extract('s', '(A)', 1)",
    "F.substring('s', 1, 2)", "F.instr('s', 'b')", "F.locate('b', 's')", "F.locate('b', 's', 2)",
    "F.position(F.lit('b'), 's')", "F.position(F.lit('b'), 's', F.lit(2))",
    "F.left('s', F.lit(2))", "F.right('s', F.lit(2))",
    "F.translate('s', 'Ab', 'xy')", "F.repeat('s', 2)",
    "F.reverse('s')", "F.ascii('s')", "F.startswith('s', F.lit('A'))",
    "F.endswith('s', F.lit('c'))", "F.contains('s', F.lit('b'))",
    "F.octet_length('s')", "F.bit_length('s')", "F.base64('s')",
    "F.unbase64('s')", "F.hex('s')",
    # dates and timestamps
    "F.to_date('ds')", "F.to_date('ds', 'yyyy-MM-dd')", "F.to_timestamp('tss')",
    "F.to_timestamp('tss', 'yyyy-MM-dd HH:mm:ss')", "F.date_format('dt', 'yyyy/MM')",
    "F.year('dt')", "F.quarter('dt')", "F.month('dt')", "F.dayofmonth('dt')", "F.day('dt')",
    "F.dayofyear('dt')", "F.hour('ts')", "F.minute('ts')", "F.second('ts')",
    "F.dayofweek('dt')", "F.weekday('dt')", "F.weekofyear('dt')", "F.date_add('dt', 3)",
    "F.dateadd('dt', 3)", "F.date_sub('dt', 3)", "F.datediff('dt', 'dt')",
    "F.date_diff('dt', 'dt')", "F.add_months('dt', 2)", "F.months_between('dt', 'dt')",
    "F.last_day('dt')", "F.trunc('dt', 'month')", "F.date_trunc('month', 'ts')",
    "F.next_day('dt', 'Mon')", "F.unix_timestamp('tss')",
    "F.unix_timestamp('tss', 'yyyy-MM-dd HH:mm:ss')", "F.from_unixtime('i')",
    "F.from_unixtime('i', 'yyyy')", "F.timestamp_seconds('i')",
    "F.to_utc_timestamp('ts', 'America/New_York')",
    "F.from_utc_timestamp('ts', 'America/New_York')", "F.make_date('i', 'i', 'i')",
    # arrays
    "F.array('i', 'n')", "F.array_contains('arr', 1)", "F.size('arr')", "F.array_size('arr')",
    "F.sort_array('arr')", "F.sort_array('arr', False)", "F.array_sort('arr')",
    "F.array_distinct('arr')", "F.array_max('arr')", "F.array_min('arr')",
    "F.array_join('arr', ',')", "F.array_join('arr', ',', 'NA')", "F.array_union('arr', 'arr')",
    "F.array_intersect('arr', 'arr')", "F.array_except('arr', 'arr')",
    "F.arrays_overlap('arr', 'arr')", "F.array_position('arr', 2)", "F.array_repeat('i', 2)",
    "F.element_at('arr', 1)", "F.get('arr', 0)", "F.slice('arr', 1, 2)",
    "F.flatten(F.array('arr', 'arr'))", "F.sequence(F.lit(1), F.col('i'))",
    "F.array_remove('arr', 1)", "F.array_compact('arr')", "F.explode('arr')",
    "F.explode_outer('arr')", "F.struct('i', 's')", "F.split('s', '-')",
    # nesting, aliases inside expressions, literal formats
    "F.upper(F.col('i').cast('string'))", "F.col('i').cast('int') + 1",
    "(F.col('i') + 1).cast('string')", "F.col('i').alias('x').cast('string')",
    "F.col('i').alias('x') + 1", "F.upper(F.col('s').alias('x'))",
    "F.struct(F.col('i').alias('a'))", "F.explode('arr').alias('e')",
    "F.lit(10 ** 10)", "F.lit(1e20)", "F.lit(0.0005)", "F.lit([1, 2])",
    "F.lit(datetime.date(2024, 1, 2))", "F.lit(False)", "F.col('i') + 1.5",
    "F.col('i') == None", "F.col('s').isin('a', 'b')", "F.col('i').isin([1, 2])",
    "F.col('i') - (-1)", "2 ** F.col('i')", "7 % F.col('i')",
    "F.coalesce(F.when(F.col('i') > 1, 1), F.lit(0))", "F.nvl(F.col('i') + 1, F.lit(0))",
    "F.current_date()", "F.current_timestamp()", "F.now()", "F.unix_timestamp()",
    "F.date_add(F.current_date(), F.col('i'))",
    # lambdas
    "F.transform('arr', lambda x: x + 1)", "F.filter('arr', lambda x: x > 1)",
    "F.exists('arr', lambda x: x.isNull())", "F.forall('arr', lambda x: x >= 0)",
    # windows
    "F.row_number().over(W.partitionBy('s').orderBy('i'))",
    "F.rank().over(W.partitionBy('s').orderBy('i'))",
    "F.dense_rank().over(W.orderBy(F.col('i').desc()))",
    "F.percent_rank().over(W.orderBy('i'))", "F.ntile(2).over(W.orderBy('i'))",
    "F.cume_dist().over(W.orderBy('i'))", "F.lag('d').over(W.orderBy('i'))",
    "F.lag('d', 2, 0.0).over(W.orderBy('i'))", "F.lead(F.col('d'), 3).over(W.orderBy('i'))",
    "F.nth_value('d', 2).over(W.orderBy('i'))",
    "F.sum('d').over(W.partitionBy('s').orderBy('i'))", "F.sum('d').over(W.partitionBy('s'))",
    "F.count('*').over(W.partitionBy('s').orderBy('i'))",
    "F.sum('d').over(W.orderBy('i').rowsBetween(-2, 0))",
    "F.avg('d').over(W.orderBy('i').rowsBetween(-1, 0))",
    "F.sum('d').over(W.orderBy('i').rowsBetween(W.unboundedPreceding, W.currentRow))",
    "F.sum('d').over(W.orderBy('i').rowsBetween(W.unboundedPreceding, W.unboundedFollowing))",
    "F.max('d').over(W.partitionBy(F.col('i') + 1))",
    "F.max('d').over(W.partitionBy('s', 'i').orderBy('d', F.col('i').asc_nulls_last()))",
    "F.first('d').over(W.partitionBy('s').orderBy('i'))",
]

AGGREGATES = [
    "F.sum('i')", "F.sum_distinct('i')", "F.sumDistinct('i')", "F.avg('i')", "F.mean('i')",
    "F.min('i')", "F.max('i')", "F.count('i')", "F.count('*')", "F.count_distinct('i')",
    "F.count_distinct('i', 's')", "F.countDistinct('i')", "F.approx_count_distinct('i')",
    "F.approxCountDistinct('i')", "F.first('i')", "F.first('i', True)", "F.last('i')",
    "F.last('i', True)", "F.collect_list('i')", "F.array_agg('i')", "F.collect_set('i')",
    "F.stddev('d')", "F.stddev_samp('d')", "F.std('d')", "F.stddev_pop('d')",
    "F.variance('d')", "F.var_samp('d')", "F.var_pop('d')", "F.skewness('d')",
    "F.kurtosis('d')", "F.corr('d', 'i')", "F.covar_samp('d', 'i')", "F.covar_pop('d', 'i')",
    "F.median('d')", "F.percentile_approx('d', 0.5)", "F.product('i')", "F.mode('i')",
    "F.any_value('i')", "F.bool_and('b')", "F.every('b')", "F.bool_or('b')", "F.some('b')",
    "F.count_if('b')", "F.max(F.col('i') + 1)", "F.sum(F.col('i') * F.col('n'))",
    "F.count(F.col('i'))", "F.count(df.i + 1)", "F.count(F.lit(1))", "F.count(F.lit(None))",
    "F.sum(F.lit(1))",
]


def _names(spark, F, W, source, aggregate):
    df = _df(spark, F)
    e = eval(source, {"F": F, "W": W, "df": df, "datetime": datetime})  # noqa: S307
    out = df.agg(e) if aggregate else df.select(e)
    return out.columns


def _compare(ps, real_spark, source, aggregate):
    if real_spark is None:
        pytest.skip("default names are compared against Spark")
    from pyspark.sql import Window as SW
    from pyspark.sql import functions as SF

    from polarspark.sql import Window as PW
    from polarspark.sql import functions as PF

    expected = _names(real_spark, SF, SW, source, aggregate)
    assert _names(ps, PF, PW, source, aggregate) == expected


@pytest.mark.parametrize("source", EXPRESSIONS)
def test_select_default_name(ps, real_spark, source):
    _compare(ps, real_spark, source, aggregate=False)


@pytest.mark.parametrize("source", AGGREGATES)
def test_agg_default_name(ps, real_spark, source):
    _compare(ps, real_spark, source, aggregate=True)


def test_group_by_expression_key_name(spec_names):
    spec_names(lambda df, F: df.groupBy(F.col("i") + 1).agg(F.max("d")))


def test_two_unaliased_aggregates(spec_names):
    spec_names(lambda df, F: df.agg(F.max("i"), F.sum("i"), F.count("*")))


def test_group_by_unaliased_aggregates(spec_names):
    spec_names(lambda df, F: df.groupBy("s").agg(F.max("i"), F.avg("d"), F.count("i")))


def test_with_column_window_keeps_given_name(spec_names):
    from polarspark.sql import Window as PW
    from pyspark.sql import Window as SW

    def build(df, F):
        W = PW if F.__name__.startswith("polarspark") else SW
        return df.withColumn("rn", F.row_number().over(W.orderBy("i")))
    spec_names(build)


def test_udf_names(spec_names):
    def double_it(x):
        return x * 2

    def build(df, F):
        return df.select(F.udf(double_it, "int")("i"), F.udf(lambda x: x, "int")("i"))
    spec_names(build)


@pytest.fixture()
def spec_names(ps, real_spark):
    def _check(build):
        if real_spark is None:
            pytest.skip("default names are compared against Spark")
        from pyspark.sql import functions as SF

        from polarspark.sql import functions as PF

        assert build(_df(ps, PF), PF).columns == build(_df(real_spark, SF), SF).columns

    return _check
