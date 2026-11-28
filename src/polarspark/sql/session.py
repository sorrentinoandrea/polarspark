"""SparkSession on polars: createDataFrame, read, sql (via polars' SQL engine),
temp-view catalog, and enough config surface to keep existing code running.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any, Iterable

import polars as pl

from polarspark.errors import unsupported
from polarspark.sql import types as T
from polarspark.sql.dataframe import DataFrame
from polarspark.sql.readwriter import DataFrameReader
from polarspark.sql.types import Row

_active: "SparkSession | None" = None


class RuntimeConf:
    def __init__(self):
        self._conf: dict[str, str] = {
            "spark.sql.session.timeZone": "UTC",
            "spark.sql.caseSensitive": "true",
        }

    def get(self, key: str, default: Any = None) -> Any:
        return self._conf.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._conf[key] = value

    def unset(self, key: str) -> None:
        self._conf.pop(key, None)


class Builder:
    def __init__(self):
        self._config: dict[str, str] = {}

    def appName(self, name: str) -> "Builder":
        self._config["spark.app.name"] = name
        return self

    def master(self, master: str) -> "Builder":
        return self

    def config(self, key: str | None = None, value: Any = None, *,
               conf: Any = None, map: dict | None = None) -> "Builder":  # noqa: A002
        if key is not None:
            self._config[key] = value
        if map:
            self._config.update(map)
        return self

    def enableHiveSupport(self) -> "Builder":
        return self  # no metastore; temp views live in the session catalog

    def getOrCreate(self) -> "SparkSession":
        global _active
        if _active is None:
            _active = SparkSession()
            for k, v in self._config.items():
                _active.conf.set(k, v)
        return _active


class _BuilderProperty:
    """pyspark exposes SparkSession.builder as a class attribute."""

    def __get__(self, obj: Any, objtype: Any = None) -> Builder:
        return Builder()


class SparkSession:
    builder = _BuilderProperty()

    def __init__(self):
        self.conf = RuntimeConf()
        self._catalog: dict[str, pl.LazyFrame] = {}

    # --- data in ------------------------------------------------------------

    def createDataFrame(self, data: Any, schema: Any = None,
                        samplingRatio: Any = None, verifySchema: bool = True) -> DataFrame:
        # polars frames also implement __dataframe__, so test for them first
        if isinstance(data, pl.DataFrame):
            return DataFrame(data.lazy(), self)
        if _is_pandas(data):
            return DataFrame(pl.from_pandas(data).lazy(), self)
        if hasattr(data, "__dataframe__"):  # pyarrow and other interchange-protocol frames
            return DataFrame(pl.from_dataframe(data).lazy(), self)

        rows = list(data)
        names: list[str] | None = None
        dtypes: dict[str, pl.DataType] | None = None

        if isinstance(schema, str):
            schema = T.parse_ddl_schema(schema)
        if isinstance(schema, T.StructType):
            names = schema.names
            dtypes = schema.to_polars_schema()
        elif isinstance(schema, (list, tuple)):
            names = list(schema)

        if rows and isinstance(rows[0], dict):
            df = pl.DataFrame(rows)
        elif rows and isinstance(rows[0], Row) and rows[0]._fields:
            df = pl.DataFrame([r.asDict() for r in rows])
        else:
            if names is None:
                names = [f"_{i + 1}" for i in range(len(rows[0]))] if rows else []
            if dtypes is not None:
                df = pl.DataFrame(rows, schema=dtypes, orient="row", strict=False)
            else:
                df = pl.DataFrame(rows, schema=names, orient="row", strict=False)
        if names is not None and list(df.columns) != names and len(df.columns) == len(names):
            df = df.rename(dict(zip(df.columns, names)))
        return DataFrame(df.lazy(), self)

    def range(self, start: int, end: int | None = None, step: int = 1,  # noqa: A003
              numPartitions: int | None = None) -> DataFrame:
        if end is None:
            start, end = 0, start
        return DataFrame(
            pl.LazyFrame({"id": pl.int_range(start, end, step, eager=True, dtype=pl.Int64)}),
            self,
        )

    @property
    def read(self) -> DataFrameReader:
        return DataFrameReader(self)

    @property
    def readStream(self) -> Any:
        unsupported("Structured Streaming (readStream)")
        raise AssertionError("unreachable")

    # --- SQL ---------------------------------------------------------------------

    def sql(self, query: str, **kwargs: Any) -> DataFrame:
        """Runs on polars' SQL engine over registered temp views.

        The dialect is close to but not identical to Spark SQL — see
        UNSUPPORTED.md. Anything the engine can't parse raises loudly.
        """
        ctx = pl.SQLContext(frames=self._catalog, eager=False)
        try:
            return DataFrame(ctx.execute(query), self)
        except Exception as e:  # noqa: BLE001
            unsupported(f"spark.sql: polars' SQL engine rejected the query ({e})",
                        "check UNSUPPORTED.md for Spark SQL dialect coverage")
            raise

    @property
    def catalog(self) -> "Catalog":
        return Catalog(self)

    def table(self, name: str) -> DataFrame:
        return self.read.table(name)

    # --- lifecycle -----------------------------------------------------------------

    def stop(self) -> None:
        global _active
        _active = None

    @classmethod
    def getActiveSession(cls) -> "SparkSession | None":
        return _active

    @property
    def version(self) -> str:
        return "3.5.0-polarspark"

    @property
    def sparkContext(self) -> Any:
        unsupported("sparkContext (the RDD API cannot be mapped to polars)")
        raise AssertionError("unreachable")

    @property
    def udf(self) -> Any:
        unsupported("spark.udf.register", "use F.udf directly")
        raise AssertionError("unreachable")

    def newSession(self) -> "SparkSession":
        return self

    def __enter__(self) -> "SparkSession":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()


class Catalog:
    def __init__(self, session: SparkSession):
        self._session = session

    def listTables(self, dbName: str | None = None) -> list:
        return sorted(self._session._catalog.keys())

    def tableExists(self, name: str, dbName: str | None = None) -> bool:
        return name in self._session._catalog

    def dropTempView(self, name: str) -> bool:
        return self._session._catalog.pop(name, None) is not None

    dropGlobalTempView = dropTempView

    def clearCache(self) -> None:
        pass


def _is_pandas(obj: Any) -> bool:
    mod = type(obj).__module__
    return mod.startswith("pandas.") and type(obj).__name__ == "DataFrame"
