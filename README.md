# polarspark

Run unmodified PySpark DataFrame code on [Polars](https://pola.rs). Write your
pipeline once against `pyspark.sql`; run it on real Spark for batch, or on
Polars for interactive work (roughly up to 100M rows), 10–100× faster.

```python
import os

if os.environ.get("PIPELINE_ENGINE") == "polars":
    import polarspark
    polarspark.activate()          # must run before any pyspark import

from pyspark.sql import SparkSession, Window, functions as F   # either engine

spark = SparkSession.builder.appName("pipeline").getOrCreate()
orders = spark.read.parquet("orders.parquet")

result = (
    orders
    .withColumn("revenue", F.col("qty") * F.col("price"))
    .join(spark.read.parquet("products.parquet"), on="product", how="left")
    .groupBy("customer", "category")
    .agg(F.sum("revenue").alias("total"), F.count("*").alias("n"))
    .withColumn("rank", F.row_number().over(
        Window.partitionBy("category").orderBy(F.col("total").desc())))
)
result.show()
```

## Principles

- **Correct or loud.** Anything polarspark cannot run with Spark's semantics
  raises `PolarsparkNotImplementedError` at plan-build time. It never silently
  returns different numbers than Spark. The full list of what cannot work and
  why lives in [UNSUPPORTED.md](UNSUPPORTED.md).
- **Differential testing is the referee.** Every operation is tested by running
  the same pipeline on polarspark *and* real PySpark 3.5 and comparing results
  (see `tests/`). CI runs the full comparison on every push.
- **Lazy all the way.** DataFrames wrap `pl.LazyFrame`, columns wrap `pl.Expr`;
  nothing materializes until an action (`collect`, `show`, `count`, `write`, …),
  so polars' optimizer sees your whole plan.

## What works today (validated against real Spark)

- Column expressions with Spark semantics: arithmetic (`/0 → NULL`, `/` always
  double), three-valued booleans, `when/otherwise`, `cast` (invalid → NULL),
  `like/rlike/isin/between`, null predicates, struct access
- ~130 `F.*` functions: aggregates (Spark null semantics for empty groups),
  strings (1-based `substring`/`instr`, Java-regex translation), dates
  (Java format patterns translated to chrono), arrays, structs, conditionals
- DataFrame ops: select/withColumn/filter, joins (inner/left/right/outer/
  semi/anti/cross), groupBy/agg, pivot, union/unionByName, subtract/intersect,
  orderBy (Spark null ordering), distinct, na.fill/drop/replace, explode,
  describe, sample
- Window functions: row_number/rank/dense_rank/percent_rank/ntile/cume_dist,
  lag/lead/nth_value, running and sliding aggregates with correct RANGE-frame
  (peer/tie) semantics
- `SparkSession`: createDataFrame (tuples/dicts/Rows/pandas, DDL string or
  StructType schemas), `spark.sql()` over temp views, `range`
- IO: parquet/csv/json — reads both single files and Spark-written dataset
  directories; files written by polarspark are readable by Spark and vice versa

## Development

```sh
uv sync --dev          # includes real pyspark for differential tests
uv run pytest          # needs Java 17; without it, differential tests skip
```

The dev container ships Java 17, so a local run compares against real Spark. CI sets
`POLARSPARK_REQUIRE_SPARK=1`, which turns a missing Spark into a failure instead of skips.

Status: pre-release. See [DESIGN.md](DESIGN.md) for architecture and
[UNSUPPORTED.md](UNSUPPORTED.md) for the compatibility contract.

## License

[0BSD](LICENSE) (Zero-Clause BSD): use, copy, modify and distribute it for any
purpose, with or without fee. No attribution required.
