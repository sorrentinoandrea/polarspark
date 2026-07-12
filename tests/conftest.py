import shutil

import pytest

from polarspark.sql import SparkSession as PolarsSession


def _java_available() -> bool:
    return shutil.which("java") is not None


@pytest.fixture(scope="session")
def ps():
    """polarspark session."""
    return PolarsSession.builder.appName("tests").getOrCreate()


@pytest.fixture(scope="session")
def real_spark():
    """Real PySpark session, or None when no JVM is available (polars-only run)."""
    if not _java_available():
        return None
    try:
        from pyspark.sql import SparkSession
    except ImportError:
        return None
    return (
        SparkSession.builder.master("local[2]")
        .appName("polarspark-differential")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )


@pytest.fixture()
def check(ps, real_spark):
    """check(build, ordered=False): run on both engines and compare."""
    from polarspark.testing import run_differential

    def _check(build, ordered: bool = False):
        run_differential(build, ps, real_spark, ordered=ordered)

    return _check
