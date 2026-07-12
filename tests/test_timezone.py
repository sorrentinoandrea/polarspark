"""Session-timezone semantics, differentially tested in America/New_York
(UTC-5 winter, UTC-4 summer, with a DST transition to trip over).

Timestamps are compared through engine-independent representations (epoch
seconds, formatted strings) — raw collect() rendering is the one documented
divergence (session-wall vs driver-OS-wall, see UNSUPPORTED.md)."""

import pytest

NY = "America/New_York"
TZ_KEY = "spark.sql.session.timeZone"


@pytest.fixture()
def ny_sessions(ps, real_spark):
    ps.conf.set(TZ_KEY, NY)
    if real_spark is not None:
        real_spark.conf.set(TZ_KEY, NY)
    yield ps, real_spark
    ps.conf.set(TZ_KEY, "UTC")
    if real_spark is not None:
        real_spark.conf.set(TZ_KEY, "UTC")


@pytest.fixture()
def ny_check(ny_sessions):
    from polarspark.testing import run_differential

    def _check(build, ordered: bool = False):
        p, s = ny_sessions
        run_differential(build, p, s, ordered=ordered)

    return _check


def test_unix_timestamp_uses_session_tz(ny_check):
    # 12:00 NY winter = 17:00 UTC; 12:00 NY summer = 16:00 UTC
    def build(s, F, W):
        df = s.createDataFrame(
            [("2024-01-15 12:00:00",), ("2024-07-15 12:00:00",)], "t STRING")
        return df.select(F.unix_timestamp(F.col("t")).alias("epoch"))
    ny_check(build)


def test_from_unixtime_renders_session_wall(ny_check):
    def build(s, F, W):
        df = s.createDataFrame([(1705338000,), (1721059200,)], "e LONG")
        return df.select(F.from_unixtime(F.col("e")).alias("wall"))
    ny_check(build)


def test_epoch_roundtrip(ny_check):
    def build(s, F, W):
        df = s.createDataFrame([("2024-03-10 01:30:00",)], "t STRING")  # pre-DST-gap
        return df.select(
            F.from_unixtime(F.unix_timestamp(F.col("t"))).alias("rt"))
    ny_check(build)


def test_timestamp_seconds_and_extraction(ny_check):
    def build(s, F, W):
        df = s.createDataFrame([(1705338000,)], "e LONG")
        ts = F.timestamp_seconds(F.col("e"))
        return df.select(
            F.hour(ts).alias("h"),           # 12 in NY, not 17
            F.dayofmonth(ts).alias("d"),
            F.date_format(ts, "yyyy-MM-dd HH:mm:ss").alias("s"),
        )
    ny_check(build)


def test_utc_timestamp_conversions(ny_check):
    def build(s, F, W):
        df = s.createDataFrame([("2024-01-15 17:00:00",)], "t STRING")
        ts = F.to_timestamp(F.col("t"))
        return df.select(
            F.date_format(F.from_utc_timestamp(ts, NY), "HH:mm").alias("f"),
            F.date_format(F.to_utc_timestamp(ts, NY), "HH:mm").alias("b"),
        )
    ny_check(build)


def test_parquet_instants_cross_engine(ny_sessions, tmp_path):
    """polarspark writes in a NY session; real Spark reads the same instant."""
    p, s = ny_sessions
    if s is None:
        pytest.skip("no JVM")
    from polarspark.sql import functions as PF
    from pyspark.sql import functions as SF

    df = p.createDataFrame([("2024-01-15 12:00:00",)], "t STRING")
    df = df.select(PF.to_timestamp(PF.col("t")).alias("ts"))
    path = str(tmp_path / "tz.parquet")
    df.write.parquet(path)

    back = s.read.parquet(path)
    [(epoch,)] = back.select(SF.unix_timestamp("ts")).collect()
    assert epoch == 1705338000  # 12:00 NY == 17:00 UTC

    # and the reverse: Spark writes, polarspark reads the same instant
    spath = str(tmp_path / "tz_spark.parquet")
    back.write.parquet(spath)
    ours = p.read.parquet(spath)
    [(wall,)] = ours.select(
        PF.date_format(PF.col("ts"), "yyyy-MM-dd HH:mm:ss")).collect()
    assert wall == "2024-01-15 12:00:00"


def test_current_timestamp_is_session_wall(ps):
    import datetime as dt
    from zoneinfo import ZoneInfo
    from polarspark.sql import functions as F

    ps.conf.set(TZ_KEY, "Asia/Tokyo")
    try:
        [(got,)] = ps.range(1).select(F.current_timestamp().alias("n")).collect()
        expected = dt.datetime.now(ZoneInfo("Asia/Tokyo")).replace(tzinfo=None)
        assert abs((got - expected).total_seconds()) < 60
    finally:
        ps.conf.set(TZ_KEY, "UTC")
