"""DataFrameReader / DataFrameWriter on polars scan_* / sink_*.

Spark writes datasets as directories of part files; polars writes single files.
polarspark writes a single file at the given path and reads either layout
(directories are globbed for part files), so round-trips work on both engines.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import polars as pl

from polarspark.errors import AnalysisException, unsupported
from polarspark.sql import types as T

_TRUE = ("true", "TRUE", "True", True, "1", 1)


class DataFrameReader:
    def __init__(self, session):
        self._session = session
        self._format: str | None = None
        self._options: dict[str, Any] = {}
        self._schema: T.StructType | None = None

    def format(self, source: str) -> "DataFrameReader":  # noqa: A003
        self._format = source
        return self

    def option(self, key: str, value: Any) -> "DataFrameReader":
        self._options[key] = value
        return self

    def options(self, **opts: Any) -> "DataFrameReader":
        self._options.update(opts)
        return self

    def schema(self, schema: T.StructType | str) -> "DataFrameReader":
        self._schema = T.parse_ddl_schema(schema) if isinstance(schema, str) else schema
        return self

    def load(self, path: str | None = None, format: str | None = None,  # noqa: A002
             **opts: Any) -> Any:
        fmt = format or self._format or "parquet"
        self._options.update(opts)
        loader = getattr(self, fmt, None)
        if loader is None or fmt not in ("parquet", "csv", "json"):
            unsupported(f"read format {fmt!r}")
        return loader(path)

    def parquet(self, *paths: str) -> Any:
        from polarspark.sql.dataframe import DataFrame
        sources = [_expand(p, "parquet") for p in paths]
        lf = pl.concat([pl.scan_parquet(s) for s in sources]) if len(sources) > 1 \
            else pl.scan_parquet(sources[0])
        return DataFrame(lf, self._session)

    def csv(self, path: str, header: bool | None = None, sep: str | None = None,
            inferSchema: bool | None = None, schema: Any = None, **_: Any) -> Any:
        from polarspark.sql.dataframe import DataFrame
        o = self._options
        header = header if header is not None else o.get("header") in _TRUE
        sep = sep or o.get("sep") or o.get("delimiter") or ","
        infer = inferSchema if inferSchema is not None else o.get("inferSchema") in _TRUE
        if schema is not None:
            self.schema(schema)
        kwargs: dict[str, Any] = {"has_header": header, "separator": sep}
        if self._schema is not None:
            kwargs["schema"] = self._schema.to_polars_schema()
        elif not infer:
            kwargs["infer_schema"] = False  # Spark: all strings unless inferSchema
        lf = pl.scan_csv(_expand(path, "csv"), **kwargs)
        if not header and self._schema is None:
            # Spark names headerless columns _c0, _c1, ...
            lf = lf.rename({c: f"_c{i}" for i, c in enumerate(lf.collect_schema().names())})
        return DataFrame(lf, self._session)

    def json(self, path: str, **_: Any) -> Any:
        from polarspark.sql.dataframe import DataFrame
        # Spark's json source is NDJSON (one object per line)
        lf = pl.scan_ndjson(_expand(path, "json"))
        if self._schema is not None:
            lf = lf.cast(self._schema.to_polars_schema(), strict=False)
        return DataFrame(lf, self._session)

    def table(self, name: str) -> Any:
        from polarspark.sql.dataframe import DataFrame
        if name in self._session._catalog:
            return DataFrame(self._session._catalog[name], self._session)
        raise AnalysisException(f"Table or view not found: {name}")

    def text(self, path: str) -> Any:
        from polarspark.sql.dataframe import DataFrame
        lf = pl.scan_csv(path, has_header=False, separator="\x00",
                         infer_schema=False, new_columns=["value"])
        return DataFrame(lf, self._session)

    def orc(self, path: str) -> Any:
        unsupported("read.orc", "polars has no ORC reader; convert to parquet")
        raise AssertionError("unreachable")

    def jdbc(self, *a: Any, **k: Any) -> Any:
        unsupported("read.jdbc", "use pl.read_database and wrap with createDataFrame")
        raise AssertionError("unreachable")


def _expand(path: str, ext: str) -> str:
    """A Spark-written dataset is a directory of part files — glob it."""
    p = Path(path)
    if p.is_dir():
        return str(p / f"**/*.{ext}")
    return path


class DataFrameWriter:
    def __init__(self, df):
        self._df = df
        self._mode = "error"
        self._format: str | None = None
        self._options: dict[str, Any] = {}

    def mode(self, saveMode: str) -> "DataFrameWriter":
        self._mode = saveMode.lower()
        return self

    def format(self, source: str) -> "DataFrameWriter":  # noqa: A003
        self._format = source
        return self

    def option(self, key: str, value: Any) -> "DataFrameWriter":
        self._options[key] = value
        return self

    def options(self, **opts: Any) -> "DataFrameWriter":
        self._options.update(opts)
        return self

    def partitionBy(self, *cols: str) -> "DataFrameWriter":
        unsupported("write.partitionBy", "polarspark writes single files; "
                                         "filter + separate writes, or use real Spark")
        raise AssertionError("unreachable")

    def _check_target(self, path: str) -> None:
        if self._mode in ("error", "errorifexists") and os.path.exists(path):
            raise AnalysisException(f"path {path} already exists (mode=error)")
        if self._mode == "append":
            unsupported("write mode 'append'",
                        "polars sinks write whole files; use mode('overwrite')")
        if self._mode == "ignore" and os.path.exists(path):
            return

    def parquet(self, path: str, mode: str | None = None, **_: Any) -> None:
        if mode:
            self.mode(mode)
        self._check_target(path)
        if self._mode == "ignore" and os.path.exists(path):
            return
        _clear(path)
        self._df._lf.sink_parquet(path)

    def csv(self, path: str, mode: str | None = None, header: bool | None = None,
            sep: str | None = None, **_: Any) -> None:
        if mode:
            self.mode(mode)
        self._check_target(path)
        if self._mode == "ignore" and os.path.exists(path):
            return
        _clear(path)
        o = self._options
        self._df._lf.sink_csv(
            path,
            include_header=(header if header is not None else o.get("header") in _TRUE),
            separator=(sep or o.get("sep") or o.get("delimiter") or ","),
        )

    def json(self, path: str, mode: str | None = None, **_: Any) -> None:
        if mode:
            self.mode(mode)
        self._check_target(path)
        if self._mode == "ignore" and os.path.exists(path):
            return
        _clear(path)
        self._df._lf.sink_ndjson(path)

    def save(self, path: str | None = None, format: str | None = None,  # noqa: A002
             mode: str | None = None, **opts: Any) -> None:
        fmt = format or self._format or "parquet"
        if fmt not in ("parquet", "csv", "json"):
            unsupported(f"write format {fmt!r}")
        getattr(self, fmt)(path, mode=mode, **opts)

    def saveAsTable(self, name: str, **_: Any) -> None:
        unsupported("saveAsTable", "no metastore; use parquet paths + temp views")
        raise AssertionError("unreachable")

    def insertInto(self, name: str, overwrite: bool = False) -> None:
        unsupported("insertInto")
        raise AssertionError("unreachable")


def _clear(path: str) -> None:
    """Overwrite semantics for a Spark-style directory target: a stale directory
    would shadow the single file we are about to write."""
    p = Path(path)
    if p.is_dir():
        import shutil
        shutil.rmtree(p)
    elif p.exists():
        p.unlink()
