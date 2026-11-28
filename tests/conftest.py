import os
import shutil

import pytest

from polarspark.sql import SparkSession as PolarsSession
from polarspark.sql import dataframe as _dataframe

# Check every DataFrame the suite builds: its column list must match its plan.
_dataframe._CHECK_INVARIANTS = True

# Set in CI, where a missing Spark must fail the run instead of skipping every
# differential test.
REQUIRE_SPARK_ENV = "POLARSPARK_REQUIRE_SPARK"


def _java_available() -> bool:
    return shutil.which("java") is not None


def _no_spark(reason: str) -> None:
    if os.environ.get(REQUIRE_SPARK_ENV) == "1":
        pytest.fail(f"{REQUIRE_SPARK_ENV}=1 but {reason}", pytrace=False)
    return None


@pytest.fixture(scope="session")
def ps():
    """polarspark session."""
    return PolarsSession.builder.appName("tests").getOrCreate()


@pytest.fixture(scope="session")
def real_spark():
    """Real PySpark session, or None when no JVM is available (tests skip)."""
    if not _java_available():
        return _no_spark("no java on PATH")
    try:
        from pyspark.sql import SparkSession
    except ImportError:
        return _no_spark("pyspark is not installed")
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
