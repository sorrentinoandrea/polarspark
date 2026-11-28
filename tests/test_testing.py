"""The differential harness itself: without Spark it must skip, never pass."""

import pytest

from polarspark.testing import run_differential


def test_missing_spark_skips(ps):
    def build(spark, F, W):
        return spark.createDataFrame([(1,)], ["x"])

    with pytest.raises(pytest.skip.Exception, match="not compared"):
        run_differential(build, ps, None)


def test_missing_spark_still_fails_on_polars_error(ps):
    class PolarsSideError(Exception):
        pass

    class FailsOnCollect:
        def collect(self):
            raise PolarsSideError

    def build(spark, F, W):
        return FailsOnCollect()

    with pytest.raises(PolarsSideError):
        run_differential(build, ps, None)
