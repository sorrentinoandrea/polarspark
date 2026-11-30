"""DataFrame: pyspark.sql.DataFrame on a polars LazyFrame.

Everything stays lazy until an action (collect/show/count/toPandas/write).
Window-marked and explode-marked Columns are resolved here because they need
frame-level rewrites (a sort, or a row-multiplying explode).

Column identity (ADR 0001, ADR 0004): every output column has an id, kept
while the column passes through an operation unchanged and replaced when an
operation computes, aliases or renames it, following Spark's analyzer.
Operations resolve the Columns they are given against the frame they run on
(`Column._resolve(self)`, references through `_reference`).
"""

from __future__ import annotations

import functools
import itertools
from typing import Any, Iterable, NamedTuple

import polars as pl

from polarspark.errors import AnalysisException, unsupported
from polarspark.sql import types as T
from polarspark.sql.column import Column, _Ref, ref_column
from polarspark.sql.group import GroupedData, check_aggregated
from polarspark.sql.types import Row

_JOIN_HOW = {
    "inner": "inner", "left": "left", "leftouter": "left", "left_outer": "left",
    "right": "right", "rightouter": "right", "right_outer": "right",
    "outer": "full", "full": "full", "fullouter": "full", "full_outer": "full",
    "semi": "semi", "leftsemi": "semi", "left_semi": "semi",
    "anti": "anti", "leftanti": "anti", "left_anti": "anti", "cross": "cross",
}

_ids = itertools.count(1)

# Tests turn this on (tests/conftest.py) to check every DataFrame as it is built.
_CHECK_INVARIANTS = False


class _Col(NamedTuple):
    """One output column: its identity and the name Spark shows for it."""

    id: int
    name: str

    @property
    def internal(self) -> str:
        return f"{self.name}#{self.id}"


def _fresh(name: str) -> _Col:
    return _Col(next(_ids), name)


def _output_names(exprs: list[pl.Expr]) -> list[str] | None:
    """Output names known without resolving the plan, or None when they are not."""
    if any(e.meta.has_multiple_outputs() for e in exprs):
        return None
    names = [e.meta.output_name(raise_if_undetermined=False) for e in exprs]
    return None if None in names else names


def _check_invariants(df: "DataFrame") -> None:
    try:
        names = df._plan.collect_schema().names()
    except Exception:  # noqa: BLE001  an invalid plan fails at its action, as in production
        return
    tracked = [c.name for c in df._cols]
    assert names == tracked, f"column list {tracked} does not match the plan's {names}"
    ids = [c.id for c in df._cols]
    assert len(set(ids)) == len(ids), f"duplicate column ids in {df._cols}"


class DataFrame:
    """A polars plan plus the identity of each output column.

    `_plan` holds columns under their display names, which are unique while
    overlapping joins raise (ADR 0004). `_cols` lists the output columns in
    order. Use `DataFrame(lf, session)` for a new source: every column is new.
    """

    def __init__(self, lf: pl.LazyFrame, session=None):
        self._plan = lf
        self._cols = [_fresh(n) for n in lf.collect_schema().names()]
        self._session = session
        if _CHECK_INVARIANTS:
            _check_invariants(self)

    @classmethod
    def _of(cls, plan: pl.LazyFrame, cols: list[_Col], session) -> "DataFrame":
        df = cls.__new__(cls)
        df._plan, df._cols, df._session = plan, cols, session
        if _CHECK_INVARIANTS:
            _check_invariants(df)
        return df

    def _same_columns(self, plan: pl.LazyFrame) -> "DataFrame":
        """For row-level operations: every column passes through."""
        return DataFrame._of(plan, self._cols, self._session)

    def _derive(self, plan: pl.LazyFrame, keep: Iterable[str] = (),
                names: list[str] | None = None) -> "DataFrame":
        """Output columns named in `keep` pass through from self; the rest are new.

        Pass `names` (the plan's output names) when the caller knows them: it
        saves resolving the plan's schema, which costs more the deeper the plan.
        """
        by_name = {c.name: c for c in self._cols}
        keep = set(keep)
        if names is None:
            names = plan.collect_schema().names()
        cols = [by_name[n] if n in keep and n in by_name else _fresh(n) for n in names]
        return DataFrame._of(plan, cols, self._session)

    def _selected_names(self, exprs: Iterable[pl.Expr]) -> set[str]:
        """Names of the columns these expressions select unchanged (no alias, no math)."""
        names: set[str] = set()
        for e in exprs:
            if not e.meta.is_column_selection(allow_aliasing=False):
                continue
            if e.meta.is_column():
                names.add(e.meta.output_name())
            else:  # pl.all(), regex and multi-column selections
                names.update(self._plan.select(e).collect_schema().names())
        return names

    def _internal_plan(self) -> pl.LazyFrame:
        """The plan with every column under its unique internal name (name#id)."""
        return self._plan.rename({c.name: c.internal for c in self._cols})

    # --- column resolution helpers -------------------------------------------

    def _to_column(self, c: Any) -> Column:
        if isinstance(c, Column):
            return c
        if isinstance(c, str):
            if c == "*":
                return Column(pl.all())
            return ref_column(c)
        raise TypeError(f"expected Column or column name, got {type(c).__name__}")

    def _bound(self, name: str) -> Column:
        """df["x"], df.x: a reference to this frame's column `name` by its id,
        or by plain name when there is no such column."""
        for c in self._cols:
            if c.name == name:
                return ref_column(name, c.id)
        return ref_column(name)

    @functools.cached_property
    def _by_id(self) -> dict[int, _Col]:
        return {c.id: c for c in self._cols}

    def _reference(self, ref: _Ref) -> pl.Expr:
        """A column reference as an expression on this frame's plan.

        A bound reference resolves by id to that column's display name (ADR
        0004). A bound reference to a column this frame does not have, and a
        plain name, resolve by name, as before references were resolved.
        Stage 6 of ADR 0001 adds its rules here: qualifiers, case-insensitive
        names, ambiguity errors and internal names.
        """
        if ref.id is not None:
            col = self._by_id.get(ref.id)
            if col is not None:
                return pl.col(col.name)
        return pl.col(ref.name)

    def _apply_special(
        self, cols: list[Column]
    ) -> tuple[pl.LazyFrame, list[pl.Expr], list[pl.Expr]]:
        """Resolve window and explode markers: (rewritten frame, named exprs,
        the other columns' expressions before naming)."""
        from polarspark.sql.window import window_column

        lf = self._plan
        exprs: list[pl.Expr] = []
        plain: list[pl.Expr] = []
        for c in cols:
            if c._window is not None:
                lf, we = window_column(lf, c, self)
                name = we.meta.output_name()
                lf = lf.with_columns(we)
                exprs.append(pl.col(name))
            elif c._explode is not None:
                e = c._named_expr(self)
                name = e.meta.output_name()
                lf = lf.with_columns(e)
                if c._explode == "explode":
                    lf = lf.filter(pl.col(name).list.len() > 0)
                else:  # explode_outer: empty lists become a single NULL row
                    lf = lf.with_columns(
                        pl.when(pl.col(name).list.len() == 0)
                        .then(pl.lit(None))
                        .otherwise(pl.col(name))
                        .alias(name)
                    )
                # empty lists were handled above, so either default works;
                # pass explicitly to stay stable across the polars 2.0 change
                lf = lf.explode(name, empty_as_null=False)
                exprs.append(pl.col(name))
            else:
                e = c._resolve(self)
                plain.append(e)
                exprs.append(c._with_output_name(e))
        return lf, exprs, plain

    # --- transformations --------------------------------------------------------

    def select(self, *cols: Any) -> "DataFrame":
        flat: list[Any] = []
        for c in cols:
            flat.extend(c) if isinstance(c, (list, tuple)) else flat.append(c)
        lf, exprs, plain = self._apply_special([self._to_column(c) for c in flat])
        return self._derive(
            lf.select(exprs), keep=self._selected_names(plain), names=_output_names(exprs)
        )

    def selectExpr(self, *exprs: str) -> "DataFrame":
        from polarspark.sql import functions as F
        return self.select(*[F.expr(e) for e in exprs])

    def withColumn(self, name: str, col: Column) -> "DataFrame":
        if not isinstance(col, Column):
            raise TypeError("withColumn requires a Column")
        others = [c.name for c in self._cols if c.name != name]
        # with_columns replaces a column in place and appends a new one
        names = self.columns if name in self.columns else self.columns + [name]
        if col._window is not None:
            aliased = col.alias(name)
            lf, exprs, _ = self._apply_special([aliased])
            src = exprs[0].meta.output_name()
            if src != name:
                lf = lf.rename({src: name})
            return self._derive(lf, keep=others, names=names)
        if col._explode is not None:
            lf, _, _ = self._apply_special([col.alias(name)])
            return self._derive(lf, keep=others, names=names)
        plan = self._plan.with_columns(col._resolve(self).alias(name))
        return self._derive(plan, keep=others, names=names)

    def withColumns(self, mapping: dict[str, Column]) -> "DataFrame":
        df = self
        for name, col in mapping.items():
            df = df.withColumn(name, col)
        return df

    def toDF(self, *names: str) -> "DataFrame":
        current = self.columns
        if len(names) != len(current):
            raise ValueError(f"toDF: expected {len(current)} names, got {len(names)}")
        return self._derive(self._plan.rename(dict(zip(current, names))), names=list(names))

    def transform(self, func, *args: Any, **kwargs: Any) -> "DataFrame":
        return func(self, *args, **kwargs)

    def unpivot(self, ids: Any, values: Any, variableColumnName: str,
                valueColumnName: str) -> "DataFrame":
        ids = [ids] if isinstance(ids, str) else list(ids)
        values = [values] if isinstance(values, str) else (
            list(values) if values is not None
            else [c for c in self.columns if c not in ids]
        )
        return self._derive(
            self._plan.unpivot(on=values, index=ids,
                               variable_name=variableColumnName,
                               value_name=valueColumnName),
            keep=ids,
        )

    def melt(self, ids: Any, values: Any, variableColumnName: str,
             valueColumnName: str) -> "DataFrame":
        return self.unpivot(ids, values, variableColumnName, valueColumnName)

    @property
    def stat(self) -> "DataFrameStatFunctions":
        return DataFrameStatFunctions(self)

    def corr(self, col1: str, col2: str, method: str = "pearson") -> float:
        return self.stat.corr(col1, col2, method)

    def cov(self, col1: str, col2: str) -> float:
        return self.stat.cov(col1, col2)

    def approxQuantile(self, col: Any, probabilities: list[float],
                       relativeError: float = 0.0) -> list[float]:
        return self.stat.approxQuantile(col, probabilities, relativeError)

    def withColumnRenamed(self, old: str, new: str) -> "DataFrame":
        if old not in self.columns:
            return self  # Spark silently no-ops
        return self.withColumnsRenamed({old: new})

    def withColumnsRenamed(self, mapping: dict[str, str]) -> "DataFrame":
        present = {k: v for k, v in mapping.items() if k in self.columns}
        untouched = [n for n in self.columns if n not in present]
        names = [present.get(n, n) for n in self.columns]
        return self._derive(self._plan.rename(present), keep=untouched, names=names)

    def filter(self, condition: Any) -> "DataFrame":
        if isinstance(condition, str):
            from polarspark.sql import functions as F
            condition = F.expr(condition)
        return self._same_columns(self._plan.filter(condition._resolve(self)))

    where = filter

    def drop(self, *cols: Any) -> "DataFrame":
        names = [c if isinstance(c, str) else c._resolve(self).meta.output_name() for c in cols]
        remaining = [n for n in self.columns if n not in names]
        plan = self._plan.drop(names, strict=False)
        return self._derive(plan, keep=remaining, names=remaining)

    def distinct(self) -> "DataFrame":
        return self._same_columns(self._plan.unique(keep="any"))

    def dropDuplicates(self, subset: list[str] | None = None) -> "DataFrame":
        return self._same_columns(self._plan.unique(subset=subset, keep="any"))

    drop_duplicates = dropDuplicates

    def limit(self, n: int) -> "DataFrame":
        return self._same_columns(self._plan.limit(n))

    def offset(self, n: int) -> "DataFrame":
        return self._same_columns(self._plan.slice(n, None))

    def orderBy(self, *cols: Any, ascending: Any = None) -> "DataFrame":
        by, desc, nl = [], [], []
        flat: list[Any] = []
        for c in cols:
            flat.extend(c) if isinstance(c, (list, tuple)) else flat.append(c)
        for i, c in enumerate(flat):
            col = self._to_column(c)
            if col._sort is not None:
                d, n = col._sort
            else:
                asc = True
                if ascending is not None:
                    asc = ascending[i] if isinstance(ascending, (list, tuple)) else ascending
                # Spark defaults: asc -> nulls first, desc -> nulls last
                d, n = (not asc), (not asc)
            by.append(col._resolve(self))
            desc.append(d)
            nl.append(n)
        return self._same_columns(
            self._plan.sort(by=by, descending=desc, nulls_last=nl, maintain_order=True)
        )

    sort = orderBy

    def join(self, other: "DataFrame", on: Any = None, how: str = "inner") -> "DataFrame":
        requested = how
        how = _JOIN_HOW.get(how.lower())
        if how is None:
            raise ValueError(f"unknown join type {requested!r}")
        if how == "cross":
            return self.crossJoin(other)
        if on is None:
            unsupported("join without 'on'", "natural joins are not supported; pass keys")
        if isinstance(on, Column):
            unsupported(
                "join with a Column condition",
                "polarspark joins need column names: on='key' or on=['k1', 'k2']",
            )
        keys = [on] if isinstance(on, str) else list(on)
        # Spark's output order: keys as listed in `on`, then the left side's
        # other columns, then the right side's (semi/anti: no right side).
        left_rest = [c for c in self._cols if c.name not in keys]
        right_rest = [] if how in ("semi", "anti") else [
            c for c in other._cols if c.name not in keys
        ]
        if right_rest:
            self._check_join_overlap(other, keys, "join")
        out = keys + [c.name for c in left_rest + right_rest]
        plan = self._plan.join(other._plan, on=keys, how=how, coalesce=True).select(out)
        # The merged key keeps the identity of the side whose value it carries:
        # the left for inner/left/semi/anti, the right for right joins, neither
        # for full outer joins (Spark builds a new coalesce(a.k, b.k) column).
        # A key missing from that side fails when the plan runs, as before.
        by_name = {} if how == "full" else {
            c.name: c for c in (other if how == "right" else self)._cols
        }
        key_cols = [by_name.get(k) or _fresh(k) for k in keys]
        return DataFrame._of(plan, key_cols + left_rest + right_rest, self._session)

    def crossJoin(self, other: "DataFrame") -> "DataFrame":
        self._check_join_overlap(other, [], "crossJoin")
        return DataFrame._of(
            self._plan.join(other._plan, how="cross"), self._cols + other._cols, self._session
        )

    def _check_join_overlap(self, other: "DataFrame", keys: list[str], op: str) -> None:
        # Spark keeps both same-named columns; polars would rename the right one
        # with a "_right" suffix, so other["x"] would silently resolve to self's x.
        right = set(other.columns) - set(keys)
        overlap = [c for c in self.columns if c in right]
        if overlap:
            raise AnalysisException(
                f"{op}: column(s) {overlap} exist on both sides and are not join keys. "
                "Spark keeps both copies under the same name; polarspark cannot yet "
                "(UNSUPPORTED.md §3). Rename or drop them on one side before joining, "
                f"e.g. other.withColumnRenamed({overlap[0]!r}, 'other_{overlap[0]}')."
            )

    def union(self, other: "DataFrame") -> "DataFrame":
        # Spark unions by position, keeping the left frame's names
        left_cols = self.columns
        right_cols = other.columns
        if len(left_cols) != len(right_cols):
            raise AnalysisException(
                f"union: column count mismatch ({len(left_cols)} vs {len(right_cols)})"
            )
        renamed = other._plan.rename(dict(zip(right_cols, left_cols)))
        # Spark's union output is the left side's columns
        return self._same_columns(pl.concat([self._plan, renamed], how="vertical_relaxed"))

    unionAll = union

    def unionByName(self, other: "DataFrame", allowMissingColumns: bool = False) -> "DataFrame":
        if allowMissingColumns:
            return self._derive(
                pl.concat([self._plan, other._plan], how="diagonal_relaxed"),
                keep=self.columns,
            )
        missing = set(self.columns) ^ set(other.columns)
        if missing:
            raise AnalysisException(f"unionByName: column mismatch: {sorted(missing)}")
        return self._same_columns(
            pl.concat([self._plan, other._plan.select(self.columns)], how="vertical_relaxed")
        )

    def subtract(self, other: "DataFrame") -> "DataFrame":
        cols = self.columns
        return self._same_columns(
            self._plan.unique(keep="any").join(other._plan, on=cols, how="anti")
        )

    def intersect(self, other: "DataFrame") -> "DataFrame":
        cols = self.columns
        return self._same_columns(
            self._plan.unique(keep="any").join(
                other._plan.unique(keep="any"), on=cols, how="semi"
            )
        )

    def exceptAll(self, other: "DataFrame") -> "DataFrame":
        unsupported("exceptAll (multiset semantics)", "use subtract() for set semantics")
        raise AssertionError("unreachable")

    intersectAll = exceptAll

    def groupBy(self, *cols: Any) -> GroupedData:
        flat: list[Any] = []
        for c in cols:
            flat.extend(c) if isinstance(c, (list, tuple)) else flat.append(c)
        return GroupedData(self, flat)

    groupby = groupBy

    def agg(self, *exprs: Any) -> "DataFrame":
        cols = list(exprs)
        if len(cols) == 1 and isinstance(cols[0], dict):
            return GroupedData(self, [Column(pl.lit(1).alias("_g"))]).agg(cols[0]).drop("_g")
        aggs = [c._named_expr(self) for c in cols]
        for c in cols:
            check_aggregated(c, [], self)  # with no keys, it raises or uses none
        return self._derive(self._plan.select(aggs))

    def sample(self, withReplacement: bool | float | None = None,
               fraction: float | None = None, seed: int | None = None) -> "DataFrame":
        # pyspark allows sample(fraction) or sample(withReplacement, fraction[, seed])
        if fraction is None:
            withReplacement, fraction = False, withReplacement
        # polars sampling is eager-only: materialize (documented in UNSUPPORTED.md)
        out = self._plan.collect().sample(
            fraction=float(fraction), with_replacement=bool(withReplacement), seed=seed
        )
        return self._same_columns(out.lazy())

    def randomSplit(self, weights: list[float], seed: int | None = None) -> list["DataFrame"]:
        df = self._plan.collect().sample(fraction=1.0, shuffle=True, seed=seed)
        total = float(sum(weights))
        n = df.height
        out, start = [], 0
        acc = 0.0
        for w in weights:
            acc += w / total
            end = round(n * acc)
            out.append(self._same_columns(df.slice(start, end - start).lazy()))
            start = end
        return out

    # --- planner hints: performance-only in Spark, no-ops on polars ---------------

    def repartition(self, *args: Any, **kwargs: Any) -> "DataFrame":
        return self

    def coalesce(self, numPartitions: int) -> "DataFrame":
        return self

    def hint(self, name: str, *params: Any) -> "DataFrame":
        return self

    def cache(self) -> "DataFrame":
        return self._same_columns(self._plan.cache())

    def persist(self, *args: Any) -> "DataFrame":
        return self.cache()

    def unpersist(self, *args: Any) -> "DataFrame":
        return self

    def checkpoint(self, eager: bool = True) -> "DataFrame":
        return self._same_columns(self._plan.collect().lazy())

    def alias(self, name: str) -> "DataFrame":
        # Only matters for qualified column refs ("a.x"), which we don't support
        return self

    # --- schema ---------------------------------------------------------------------

    @property
    def columns(self) -> list[str]:
        return [c.name for c in self._cols]

    @property
    def schema(self) -> T.StructType:
        s = self._plan.collect_schema()
        return T.StructType(
            [T.StructField(n, T.from_polars(dt)) for n, dt in s.items()]
        )

    @property
    def dtypes(self) -> list[tuple[str, str]]:
        return [(f.name, f.dataType.simpleString()) for f in self.schema.fields]

    def printSchema(self) -> None:
        print("root")
        for f in self.schema.fields:
            print(f" |-- {f.name}: {f.dataType.simpleString()} (nullable = true)")

    # --- na handling ------------------------------------------------------------------

    @property
    def na(self) -> "DataFrameNaFunctions":
        return DataFrameNaFunctions(self)

    def fillna(self, value: Any, subset: Any = None) -> "DataFrame":
        return self.na.fill(value, subset)

    def dropna(self, how: str = "any", thresh: int | None = None,
               subset: Any = None) -> "DataFrame":
        return self.na.drop(how, thresh, subset)

    def replace(self, to_replace: Any, value: Any = None, subset: Any = None) -> "DataFrame":
        return self.na.replace(to_replace, value, subset)

    # --- actions -----------------------------------------------------------------------

    def _collect_df(self) -> pl.DataFrame:
        return self._plan.collect()

    def collect(self) -> list[Row]:
        df = self._collect_df()
        fields = tuple(df.columns)
        return [Row._make(fields, r) for r in df.rows()]

    def count(self) -> int:
        return self._plan.select(pl.len()).collect().item()

    def first(self) -> Row | None:
        rows = self.limit(1).collect()
        return rows[0] if rows else None

    def head(self, n: int | None = None):
        if n is None:
            return self.first()
        return self.limit(n).collect()

    def take(self, n: int) -> list[Row]:
        return self.limit(n).collect()

    def tail(self, n: int) -> list[Row]:
        return self._same_columns(self._plan.tail(n)).collect()

    def isEmpty(self) -> bool:
        return self.limit(1).count() == 0

    def toPandas(self):
        return self._collect_df().to_pandas()

    def toArrow(self):
        return self._collect_df().to_arrow()

    def toLocalIterator(self) -> Iterable[Row]:
        return iter(self.collect())

    def foreach(self, f) -> None:
        for row in self.collect():
            f(row)

    def show(self, n: int = 20, truncate: bool | int = True, vertical: bool = False) -> None:
        if vertical:
            unsupported("show(vertical=True)")
        df = self._plan.limit(n).collect()
        width = 20 if truncate is True else (int(truncate) if truncate else 0)
        print(_spark_show(df, width))

    def explain(self, extended: bool = False, mode: str | None = None) -> None:
        print(self._plan.explain())

    def describe(self, *cols: str) -> "DataFrame":
        names = list(cols) or [
            n for n, dt in self._plan.collect_schema().items()
            if dt.is_numeric() or dt == pl.String
        ]
        df = self._collect_df()
        stats = ["count", "mean", "stddev", "min", "max"]
        data: dict[str, list] = {"summary": stats}
        for name in names:
            s = df.get_column(name)
            num = s.dtype.is_numeric()
            data[name] = [
                str(s.count()),
                str(s.mean()) if num and s.count() else None,
                str(s.std()) if num and s.count() else None,
                str(s.min()) if s.count() else None,
                str(s.max()) if s.count() else None,
            ]
        return DataFrame(pl.LazyFrame(data), self._session)

    def createOrReplaceTempView(self, name: str) -> None:
        if self._session is None:
            raise RuntimeError("DataFrame has no session")
        self._session._catalog[name] = self._plan

    createTempView = createOrReplaceTempView
    createGlobalTempView = createOrReplaceTempView
    createOrReplaceGlobalTempView = createOrReplaceTempView

    @property
    def write(self):
        from polarspark.sql.readwriter import DataFrameWriter
        return DataFrameWriter(self)

    @property
    def rdd(self):
        unsupported("DataFrame.rdd (the RDD API cannot be mapped to polars)")
        raise AssertionError("unreachable")

    @property
    def sparkSession(self):
        return self._session

    def __getattr__(self, name: str) -> Column:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self.columns:
            return self._bound(name)
        raise AttributeError(f"DataFrame has no attribute or column {name!r}")

    def __getitem__(self, item: Any) -> Column:
        if isinstance(item, str):
            return self._bound(item)
        raise TypeError(f"DataFrame[...] expects a column name, got {type(item).__name__}")

    def __repr__(self) -> str:
        cols = ", ".join(f"{n}: {t}" for n, t in self.dtypes)
        return f"DataFrame[{cols}]"


class DataFrameStatFunctions:
    def __init__(self, df: DataFrame):
        self._df = df

    def corr(self, col1: str, col2: str, method: str = "pearson") -> float:
        if method != "pearson":
            unsupported(f"stat.corr method {method!r}")
        return self._df._plan.select(
            pl.corr(pl.col(col1).cast(pl.Float64), pl.col(col2).cast(pl.Float64))
        ).collect().item()

    def cov(self, col1: str, col2: str) -> float:
        return self._df._plan.select(
            pl.cov(pl.col(col1).cast(pl.Float64), pl.col(col2).cast(pl.Float64), ddof=1)
        ).collect().item()

    def approxQuantile(self, col: Any, probabilities: list[float],
                       relativeError: float = 0.0) -> list:
        if isinstance(col, (list, tuple)):
            return [self.approxQuantile(c, probabilities, relativeError) for c in col]
        out = self._df._plan.select(
            [pl.col(col).cast(pl.Float64).quantile(p, interpolation="lower").alias(str(i))
             for i, p in enumerate(probabilities)]
        ).collect()
        return list(out.row(0))

    def freqItems(self, cols: list[str], support: float | None = None):
        unsupported("stat.freqItems")
        raise AssertionError("unreachable")

    def crosstab(self, col1: str, col2: str):
        unsupported("stat.crosstab")
        raise AssertionError("unreachable")

    def sampleBy(self, col: str, fractions: dict, seed: int | None = None):
        unsupported("stat.sampleBy")
        raise AssertionError("unreachable")


class DataFrameNaFunctions:
    def __init__(self, df: DataFrame):
        self._df = df

    def _subset(self, subset: Any) -> list[str] | None:
        if subset is None:
            return None
        return [subset] if isinstance(subset, str) else list(subset)

    def fill(self, value: Any, subset: Any = None) -> DataFrame:
        df = self._df
        schema = df._plan.collect_schema()
        subset_names = self._subset(subset)
        if isinstance(value, dict):
            exprs = [
                pl.col(k).fill_null(v) for k, v in value.items() if k in schema.names()
            ]
            return _rebuilt(df, exprs)
        # scalar: Spark fills only type-compatible columns
        exprs = []
        for name, dt in schema.items():
            if subset_names is not None and name not in subset_names:
                continue
            compatible = (
                (isinstance(value, bool) and dt == pl.Boolean)
                or (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and dt.is_numeric())
                or (isinstance(value, str) and dt == pl.String)
            )
            if compatible:
                exprs.append(pl.col(name).fill_null(value))
        return _rebuilt(df, exprs) if exprs else df

    def drop(self, how: str = "any", thresh: int | None = None,
             subset: Any = None) -> DataFrame:
        df = self._df
        names = self._subset(subset) or df.columns
        checks = [pl.col(n).is_not_null() for n in names]
        if thresh is not None:
            keep = pl.sum_horizontal(checks) >= thresh
        elif how == "any":
            keep = pl.all_horizontal(checks)
        elif how == "all":
            keep = pl.any_horizontal(checks)
        else:
            raise ValueError(f"how must be 'any' or 'all', got {how!r}")
        return df._same_columns(df._plan.filter(keep))

    def replace(self, to_replace: Any, value: Any = None, subset: Any = None) -> DataFrame:
        df = self._df
        schema = df._plan.collect_schema()
        mapping = to_replace if isinstance(to_replace, dict) else {to_replace: value}
        names = self._subset(subset) or schema.names()
        exprs = []
        for name in names:
            dt = schema[name]
            applicable = {
                k: v for k, v in mapping.items()
                if _replace_compatible(k, dt)
            }
            if applicable:
                exprs.append(pl.col(name).replace(applicable))
        return _rebuilt(df, exprs) if exprs else df


def _rebuilt(df: DataFrame, exprs: list[pl.Expr]) -> DataFrame:
    """with_columns(exprs): the rewritten columns are new, as in Spark's na.fill/replace."""
    rewritten = {e.meta.output_name() for e in exprs}
    return df._derive(
        df._plan.with_columns(exprs),
        keep=[n for n in df.columns if n not in rewritten],
        names=df.columns,
    )


def _replace_compatible(key: Any, dt: pl.DataType) -> bool:
    if isinstance(key, bool):
        return dt == pl.Boolean
    if isinstance(key, (int, float)):
        return dt.is_numeric()
    if isinstance(key, str):
        return dt == pl.String
    return False


def _spark_show(df: pl.DataFrame, truncate: int) -> str:
    """Render like Spark's show(): +---+ borders, 'null', lowercase booleans."""

    def cell(v: Any) -> str:
        if v is None:
            return "NULL"
        if v is True:
            return "true"
        if v is False:
            return "false"
        if isinstance(v, list):
            return "[" + ", ".join(cell(x) for x in v) + "]"
        s = str(v)
        if truncate and len(s) > truncate:
            s = s[: truncate - 3] + "..."
        return s

    headers = df.columns
    rows = [[cell(v) for v in row] for row in df.rows()]
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
        for i, h in enumerate(headers)
    ]
    sep = "+" + "+".join("-" * w for w in widths) + "+"
    out = [sep, "|" + "|".join(h.ljust(w) for h, w in zip(headers, widths)) + "|", sep]
    for r in rows:
        out.append("|" + "|".join(c.rjust(w) for c, w in zip(r, widths)) + "|")
    out.append(sep)
    return "\n".join(out)
