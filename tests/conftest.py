import os
import shutil

import pytest

from polarspark.errors import AnalysisException as PolarsparkAnalysisException
from polarspark.sql import SparkSession as PolarsSession
from polarspark.sql import dataframe as _dataframe
from polarspark.testing import assert_same_result, rows_of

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


# --- specs: real Spark gives the expected result (or error) -------------------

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
