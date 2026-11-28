"""IO round-trips, spark.sql, and the activate() drop-in mechanism."""

import subprocess
import sys
import textwrap

from polarspark.sql import functions as F


def test_parquet_roundtrip(ps, tmp_path):
    df = ps.createDataFrame([(1, "a"), (2, "b")], "id INT, s STRING")
    path = str(tmp_path / "out.parquet")
    df.write.mode("overwrite").parquet(path)
    back = ps.read.parquet(path)
    assert sorted(tuple(r) for r in back.collect()) == [(1, "a"), (2, "b")]
    assert back.dtypes == [("id", "int"), ("s", "string")]


def test_csv_roundtrip(ps, tmp_path):
    df = ps.createDataFrame([(1, "a"), (2, "b")], "id INT, s STRING")
    path = str(tmp_path / "out.csv")
    df.write.mode("overwrite").option("header", "true").csv(path)
    back = ps.read.option("header", "true").option("inferSchema", "true").csv(path)
    assert sorted(tuple(r) for r in back.collect()) == [(1, "a"), (2, "b")]


def test_csv_no_infer_is_string(ps, tmp_path):
    df = ps.createDataFrame([(1, "a")], "id INT, s STRING")
    path = str(tmp_path / "o.csv")
    df.write.mode("overwrite").option("header", "true").csv(path)
    back = ps.read.option("header", "true").csv(path)
    assert back.dtypes == [("id", "string"), ("s", "string")]


def test_json_roundtrip(ps, tmp_path):
    df = ps.createDataFrame([(1, "a"), (2, None)], "id INT, s STRING")
    path = str(tmp_path / "out.json")
    df.write.mode("overwrite").json(path)
    back = ps.read.json(path)
    assert sorted((tuple(r) for r in back.collect()), key=repr) == \
        sorted([(1, "a"), (2, None)], key=repr)


def test_write_mode_error(ps, tmp_path):
    from polarspark.errors import AnalysisException
    df = ps.createDataFrame([(1,)], "id INT")
    path = str(tmp_path / "x.parquet")
    df.write.parquet(path)
    try:
        df.write.parquet(path)
        raise AssertionError("expected AnalysisException")
    except AnalysisException:
        pass


def test_spark_read_polarspark_written(real_spark, ps, tmp_path):
    """Cross-engine: real Spark reads what polarspark wrote."""
    if real_spark is None:
        import pytest
        pytest.skip("no JVM")
    df = ps.createDataFrame([(1, "a"), (2, "b")], "id INT, s STRING")
    path = str(tmp_path / "cross.parquet")
    df.write.parquet(path)
    back = real_spark.read.parquet(path)
    assert sorted(tuple(r) for r in back.collect()) == [(1, "a"), (2, "b")]


def test_polarspark_reads_spark_written(real_spark, ps, tmp_path):
    """Cross-engine: polarspark reads a Spark-written dataset directory."""
    if real_spark is None:
        import pytest
        pytest.skip("no JVM")
    sdf = real_spark.createDataFrame([(1, "a"), (2, "b")], "id INT, s STRING")
    path = str(tmp_path / "sparkdir.parquet")
    sdf.write.parquet(path)  # writes a DIRECTORY of part files
    back = ps.read.parquet(path)
    assert sorted(tuple(r) for r in back.collect()) == [(1, "a"), (2, "b")]


def test_sql_over_temp_view(ps):
    df = ps.createDataFrame([(1, "a"), (2, "b"), (3, "a")], "id INT, k STRING")
    df.createOrReplaceTempView("t")
    out = ps.sql("SELECT k, SUM(id) AS s FROM t GROUP BY k ORDER BY k")
    assert [tuple(r) for r in out.collect()] == [("a", 4), ("b", 2)]


def test_range(ps):
    assert [r[0] for r in ps.range(3).collect()] == [0, 1, 2]
    assert [r[0] for r in ps.range(2, 6, 2).collect()] == [2, 4]


def test_create_dataframe_variants(ps):
    from polarspark.sql.types import Row, StructType, StructField, IntegerType, StringType
    r = ps.createDataFrame([{"a": 1, "b": "x"}]).collect()
    assert r[0].a == 1 and r[0].b == "x"
    r = ps.createDataFrame([Row(a=2, b="y")]).collect()
    assert r[0] == (2, "y")
    schema = StructType([StructField("a", IntegerType()), StructField("b", StringType())])
    df = ps.createDataFrame([(3, "z")], schema)
    assert df.dtypes == [("a", "int"), ("b", "string")]


def test_create_dataframe_from_polars_and_arrow(ps):
    import polars as pl
    import pyarrow as pa

    columns = {"a": [1, 2], "b": ["x", None]}
    for data in (pl.DataFrame(columns), pa.table(columns)):
        df = ps.createDataFrame(data)
        assert df.columns == ["a", "b"]
        assert [tuple(r) for r in df.collect()] == [(1, "x"), (2, None)]


def test_create_dataframe_from_pandas_matches_spark(check):
    # no missing strings: PySpark 3.5 turns pandas 3's missing string into 'NaN'
    import pandas as pd

    check(lambda s, F, W: s.createDataFrame(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})))


def test_activate_shadows_pyspark():
    """Run in a subprocess: activate() must make `import pyspark.sql` resolve
    to polarspark, and refuse after real pyspark is imported."""
    code = textwrap.dedent("""
        import polarspark
        polarspark.activate()
        from pyspark.sql import SparkSession, functions as F
        spark = SparkSession.builder.getOrCreate()
        df = spark.createDataFrame([(1, 'a')], 'id INT, s STRING')
        assert df.select(F.upper('s').alias('u')).collect()[0][0] == 'A'
        import pyspark
        assert pyspark.__polarspark__
        print('OK')
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and "OK" in out.stdout, out.stderr

    code2 = textwrap.dedent("""
        import pyspark
        import polarspark
        try:
            polarspark.activate()
            print('BAD: no error')
        except RuntimeError:
            print('REFUSED')
    """)
    out2 = subprocess.run([sys.executable, "-c", code2], capture_output=True, text=True)
    assert "REFUSED" in out2.stdout, out2.stdout + out2.stderr


def test_unsupported_is_loud(ps):
    from polarspark.errors import PolarsparkNotImplementedError
    df = ps.createDataFrame([(1,)], "id INT")
    for attempt in (
        lambda: df.rdd,
        lambda: df.write.partitionBy("id"),
        lambda: F.md5("id"),
        lambda: F.rand(),
        lambda: df.join(df, on=F.col("id") == F.col("id")),
    ):
        try:
            attempt()
            raise AssertionError(f"expected loud failure: {attempt}")
        except PolarsparkNotImplementedError:
            pass
