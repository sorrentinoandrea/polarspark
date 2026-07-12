"""polarspark: run unmodified PySpark DataFrame code on polars.

Usage — one switch at your application entrypoint, before any pyspark import:

    if os.environ.get("PIPELINE_ENGINE") == "polars":
        import polarspark
        polarspark.activate()
    from pyspark.sql import SparkSession, functions as F   # either engine
"""

from __future__ import annotations

import sys

__version__ = "0.1.0"


def activate() -> None:
    """Register polarspark's modules under the pyspark import names.

    Must run before anything imports pyspark; refuses (loudly) otherwise so a
    half-Spark half-polars process can never exist.
    """
    existing = sys.modules.get("pyspark")
    if existing is not None and not getattr(existing, "__polarspark__", False):
        raise RuntimeError(
            "polarspark.activate() must be called before pyspark is imported "
            f"(pyspark already loaded from {getattr(existing, '__file__', '?')})"
        )

    import types as _pytypes

    import polarspark.errors
    import polarspark.sql
    import polarspark.sql.column
    import polarspark.sql.dataframe
    import polarspark.sql.functions
    import polarspark.sql.group
    import polarspark.sql.readwriter
    import polarspark.sql.session
    import polarspark.sql.types
    import polarspark.sql.window

    pyspark = _pytypes.ModuleType("pyspark")
    pyspark.__polarspark__ = True  # type: ignore[attr-defined]
    pyspark.__version__ = "3.5.0-polarspark"  # type: ignore[attr-defined]
    pyspark.sql = polarspark.sql  # type: ignore[attr-defined]
    pyspark.errors = polarspark.errors  # type: ignore[attr-defined]

    sys.modules["pyspark"] = pyspark
    sys.modules["pyspark.errors"] = polarspark.errors
    sys.modules["pyspark.sql"] = polarspark.sql
    sys.modules["pyspark.sql.column"] = polarspark.sql.column
    sys.modules["pyspark.sql.dataframe"] = polarspark.sql.dataframe
    sys.modules["pyspark.sql.functions"] = polarspark.sql.functions
    sys.modules["pyspark.sql.group"] = polarspark.sql.group
    sys.modules["pyspark.sql.readwriter"] = polarspark.sql.readwriter
    sys.modules["pyspark.sql.session"] = polarspark.sql.session
    sys.modules["pyspark.sql.types"] = polarspark.sql.types
    sys.modules["pyspark.sql.window"] = polarspark.sql.window
    # pyspark.sql.utils held the exceptions until 3.5; alias for old except-clauses
    sys.modules["pyspark.sql.utils"] = polarspark.errors
