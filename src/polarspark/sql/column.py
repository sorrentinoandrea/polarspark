"""Column: wraps a polars expression, exposes pyspark.sql.Column's surface.

Spark-fidelity notes:
- `/` always returns double and yields NULL on division by zero (non-ANSI Spark).
- `%` yields NULL on zero modulus.
- when/otherwise chains keep the raw pl.When/Then object in `_raw`; `.expr`
  finalizes an un-otherwise'd chain with otherwise(NULL), like Spark does.
- asc()/desc() attach sort metadata consumed by DataFrame.orderBy — Spark
  defaults: asc => nulls first, desc => nulls last.
- Java-regex patterns are checked and rejected if they use constructs the Rust
  regex engine cannot express (backreferences, lookaround).
"""

from __future__ import annotations

import datetime as _dt
import math
import re
from decimal import Decimal
from typing import Any

import polars as pl

from polarspark.errors import unsupported
from polarspark.sql import types as T

__all__ = ["Column"]

_NUMERIC_OP_TYPES = (int, float, bool)


def _finalize(raw: Any) -> pl.Expr:
    """Turn a possibly-unfinished when/then chain into a real expression."""
    if isinstance(raw, pl.Expr):
        return raw
    # pl.When / pl.Then / pl.ChainedThen: Spark's implicit ELSE NULL
    if hasattr(raw, "otherwise"):
        return raw.otherwise(pl.lit(None))
    raise TypeError(f"polarspark: cannot use {type(raw).__name__} as a column expression")


def lit_expr(v: Any) -> pl.Expr:
    """A literal or an existing Column -> pl.Expr. Strings are literals here
    (Spark treats bare strings as literals in operator positions)."""
    if isinstance(v, Column):
        return v.expr
    return pl.lit(v)


def col_or_lit(v: Any) -> pl.Expr:
    """Function-argument position: strings mean column names (Spark rule)."""
    if isinstance(v, Column):
        return v.expr
    if isinstance(v, str):
        return pl.col(v)
    return pl.lit(v)


def check_java_regex(pattern: str) -> str:
    """Reject Java-regex constructs the Rust engine can't run, loudly."""
    if re.search(r"\\[1-9]", pattern):
        unsupported(f"regex backreference in pattern {pattern!r} (Rust regex has none)")
    if re.search(r"\(\?<?[=!]", pattern):
        unsupported(f"regex lookaround in pattern {pattern!r} (Rust regex has none)")
    return pattern


class Column:
    """A polars expression plus Spark's name for it.

    `_sql` is the expression's SQL text as Spark prints it, used when this
    column is nested in another expression (`max((v + 1))`). `_top` overrides
    the output name when the column is selected as is: an alias, a cast of a
    named column (which keeps that column's name) or explode's `col`. When
    both are None the name is unknown and polars' own output name stays.
    """

    def __init__(self, raw: Any, sort: tuple[bool, bool] | None = None,
                 explode: str | None = None, agg: tuple[str, pl.Expr] | None = None,
                 sql: str | None = None, top: str | None = None, named: bool = False):
        self._raw = raw
        self._sort = sort          # (descending, nulls_last) from asc()/desc()
        self._explode = explode    # "explode" | "explode_outer" marker
        self._agg = agg            # ("sum", source_expr) — lets windows rewrite to cum_*
        self._window = None        # (WindowSpec, inner Column), set by .over()
        self._alias_name: str | None = None
        self._sql = sql
        self._top = top
        self._named = named        # a column reference or an alias (Spark NamedExpression)
        self._case: list[tuple[str, str]] | None = None  # WHEN/THEN parts of F.when

    @property
    def expr(self) -> pl.Expr:
        if self._window is not None:
            raise TypeError(
                "polarspark: a windowed column (.over(...)) can only be used "
                "directly in select()/withColumn()"
            )
        return _finalize(self._raw)

    # --- Spark names ---------------------------------------------------------
    def _sql_text(self) -> str:
        if self._sql is not None:
            return self._sql
        try:
            return self.expr.meta.output_name(raise_if_undetermined=False) or "?"
        except TypeError:
            return "?"

    def _output_name(self) -> str | None:
        return self._top if self._top is not None else self._sql

    def _named_expr(self) -> pl.Expr:
        """The expression under Spark's output name, for select/agg/groupBy."""
        e = self.expr
        name = self._output_name()
        if name is None or e.meta.output_name(raise_if_undetermined=False) == name:
            return e
        return e.alias(name)

    def _binary(self, raw: Any, op: str, other: Any, reverse: bool = False) -> "Column":
        a, b = self._sql_text(), sql_of(other)
        if reverse:
            a, b = b, a
        return Column(raw, sql=f"({a} {op} {b})")

    def _call(self, raw: Any, fn: str, *args: Any) -> "Column":
        parts = ", ".join([self._sql_text(), *(sql_of(a) for a in args)])
        return Column(raw, sql=f"{fn}({parts})")

    # --- naming ------------------------------------------------------------
    def alias(self, *names: str, **_: Any) -> "Column":
        if len(names) != 1:
            unsupported("multi-name alias()", "only single-name alias is supported")
        name = names[0]
        if self._window is not None or getattr(self, "_wf_kind", None) is not None:
            import copy as _copy
            c = _copy.copy(self)
            c._alias_name = name
            c._top = name
            return c
        return Column(self.expr.alias(name), explode=self._explode, agg=self._agg,
                      sql=f"{self._sql_text()} AS {name}", top=name, named=True)

    name = alias

    def cast(self, dataType: Any) -> "Column":
        if isinstance(dataType, str):
            dataType = T.parse_type_name(dataType)
        # strict=False: invalid casts yield NULL, matching non-ANSI Spark
        return Column(
            self.expr.cast(dataType.to_polars(), strict=False),
            sql=f"CAST({self._sql_text()} AS {dataType.simpleString().upper()})",
            # Spark names a cast of a named column after that column
            top=self._output_name() if self._named else None,
        )

    astype = cast

    # --- arithmetic (Spark: / is always double, /0 and %0 give NULL) --------
    # Spark prints commutative operators column-first even when reflected.
    def __add__(self, other: Any) -> "Column":
        return self._binary(self.expr + lit_expr(other), "+", other)

    def __radd__(self, other: Any) -> "Column":
        return self._binary(lit_expr(other) + self.expr, "+", other)

    def __sub__(self, other: Any) -> "Column":
        return self._binary(self.expr - lit_expr(other), "-", other)

    def __rsub__(self, other: Any) -> "Column":
        return self._binary(lit_expr(other) - self.expr, "-", other, reverse=True)

    def __mul__(self, other: Any) -> "Column":
        return self._binary(self.expr * lit_expr(other), "*", other)

    def __rmul__(self, other: Any) -> "Column":
        return self._binary(lit_expr(other) * self.expr, "*", other)

    def __truediv__(self, other: Any) -> "Column":
        return self._binary(_spark_div(self.expr, lit_expr(other)), "/", other)

    def __rtruediv__(self, other: Any) -> "Column":
        return self._binary(_spark_div(lit_expr(other), self.expr), "/", other, reverse=True)

    def __mod__(self, other: Any) -> "Column":
        rhs = lit_expr(other)
        raw = pl.when(rhs != 0).then(self.expr % rhs).otherwise(pl.lit(None))
        return self._binary(raw, "%", other)

    def __rmod__(self, other: Any) -> "Column":
        rhs = self.expr
        raw = pl.when(rhs != 0).then(lit_expr(other) % rhs).otherwise(pl.lit(None))
        return self._binary(raw, "%", other, reverse=True)

    def __pow__(self, other: Any) -> "Column":
        raw = self.expr.cast(pl.Float64) ** lit_expr(other).cast(pl.Float64)
        return Column(raw, sql=f"POWER({self._sql_text()}, {sql_of(other)})")

    def __rpow__(self, other: Any) -> "Column":
        raw = lit_expr(other).cast(pl.Float64) ** self.expr.cast(pl.Float64)
        return Column(raw, sql=f"POWER({sql_of(other)}, {self._sql_text()})")

    def __neg__(self) -> "Column":
        return Column(-self.expr, sql=f"(- {self._sql_text()})")

    # --- comparison ----------------------------------------------------------
    def __eq__(self, other: Any) -> "Column":  # type: ignore[override]
        return self._binary(self.expr == lit_expr(other), "=", other)

    def __ne__(self, other: Any) -> "Column":  # type: ignore[override]
        return Column(self.expr != lit_expr(other),
                      sql=f"(NOT ({self._sql_text()} = {sql_of(other)}))")

    def __lt__(self, other: Any) -> "Column":
        return self._binary(self.expr < lit_expr(other), "<", other)

    def __le__(self, other: Any) -> "Column":
        return self._binary(self.expr <= lit_expr(other), "<=", other)

    def __gt__(self, other: Any) -> "Column":
        return self._binary(self.expr > lit_expr(other), ">", other)

    def __ge__(self, other: Any) -> "Column":
        return self._binary(self.expr >= lit_expr(other), ">=", other)

    def eqNullSafe(self, other: Any) -> "Column":
        return self._binary(self.expr.eq_missing(lit_expr(other)), "<=>", other)

    # --- boolean (polars &/| are Kleene, matching Spark's 3VL) ---------------
    def __and__(self, other: Any) -> "Column":
        return self._binary(self.expr & lit_expr(other), "AND", other)

    def __rand__(self, other: Any) -> "Column":
        return self._binary(lit_expr(other) & self.expr, "AND", other)

    def __or__(self, other: Any) -> "Column":
        return self._binary(self.expr | lit_expr(other), "OR", other)

    def __ror__(self, other: Any) -> "Column":
        return self._binary(lit_expr(other) | self.expr, "OR", other)

    def __invert__(self) -> "Column":
        return Column(~self.expr, sql=f"(NOT {self._sql_text()})")

    def __bool__(self) -> bool:
        raise ValueError(
            "Cannot convert Column to bool: use '&' for 'and', '|' for 'or', "
            "'~' for 'not' in Column expressions (same rule as pyspark)."
        )

    # --- null / nan ----------------------------------------------------------
    def isNull(self) -> "Column":
        return Column(self.expr.is_null(), sql=f"({self._sql_text()} IS NULL)")

    def isNotNull(self) -> "Column":
        return Column(self.expr.is_not_null(), sql=f"({self._sql_text()} IS NOT NULL)")

    def isNaN(self) -> "Column":
        return self._call(self.expr.is_nan().fill_null(False), "isnan")

    # --- membership / ranges ---------------------------------------------------
    def isin(self, *values: Any) -> "Column":
        vals = list(values[0]) if len(values) == 1 and isinstance(values[0], (list, set, tuple)) else list(values)
        listed = ", ".join(sql_of(v) for v in vals)
        return Column(self.expr.is_in(vals), sql=f"({self._sql_text()} IN ({listed}))")

    def between(self, lower: Any, upper: Any) -> "Column":
        s = self._sql_text()
        return Column(
            (self.expr >= lit_expr(lower)) & (self.expr <= lit_expr(upper)),
            sql=f"(({s} >= {sql_of(lower)}) AND ({s} <= {sql_of(upper)}))",
        )

    # --- strings ----------------------------------------------------------------
    def like(self, pattern: str) -> "Column":
        return Column(self.expr.str.contains(_sql_like_to_regex(pattern)),
                      sql=f"{self._sql_text()} LIKE {pattern}")

    def ilike(self, pattern: str) -> "Column":
        raw = self.expr.str.contains("(?i)" + _sql_like_to_regex(pattern))
        return self._call(raw, "ilike", pattern)

    def rlike(self, pattern: str) -> "Column":
        # Spark rlike is find-anywhere, same as polars contains
        return self._call(self.expr.str.contains(check_java_regex(pattern)), "RLIKE", pattern)

    def startswith(self, other: Any) -> "Column":
        return self._call(self.expr.str.starts_with(lit_expr(other)), "startswith", other)

    def endswith(self, other: Any) -> "Column":
        return self._call(self.expr.str.ends_with(lit_expr(other)), "endswith", other)

    def contains(self, other: Any) -> "Column":
        raw = self.expr.str.contains(lit_expr(other), literal=True)
        return self._call(raw, "contains", other)

    def substr(self, startPos: int, length: int) -> "Column":
        if not isinstance(startPos, int) or not isinstance(length, int):
            unsupported("substr with Column offsets", "use integer literals")
        raw = _spark_substring(self.expr, startPos, length)
        return self._call(raw, "substring", startPos, length)

    # --- nested access ------------------------------------------------------------
    def getItem(self, key: Any) -> "Column":
        if isinstance(key, int):
            return Column(self.expr.list.get(key, null_on_oob=True),
                          sql=f"{self._sql_text()}[{key}]")
        return self.getField(str(key))

    def getField(self, name: str) -> "Column":
        return Column(self.expr.struct.field(name), sql=f"{self._sql_text()}.{name}")

    def __getitem__(self, key: Any) -> "Column":
        return self.getItem(key)

    def __getattr__(self, name: str) -> "Column":
        if name.startswith("_"):
            raise AttributeError(name)
        return self.getField(name)

    # --- conditionals ----------------------------------------------------------
    def when(self, condition: "Column", value: Any) -> "Column":
        raw = self._raw
        if not hasattr(raw, "when") or self._case is None:
            raise TypeError("when() can only follow F.when(...)")
        return case_column(raw.when(condition.expr).then(lit_expr(value)),
                           self._case + [(condition._sql_text(), sql_of(value))])

    def otherwise(self, value: Any) -> "Column":
        raw = self._raw
        if not hasattr(raw, "otherwise") or self._case is None:
            raise TypeError("otherwise() can only follow F.when(...)")
        return case_column(raw.otherwise(lit_expr(value)), self._case, sql_of(value))

    # --- sort markers (consumed by DataFrame.orderBy / Window.orderBy) -----------
    def _sorted(self, descending: bool, nulls_last: bool) -> "Column":
        order = "DESC" if descending else "ASC"
        nulls = "LAST" if nulls_last else "FIRST"
        return Column(self.expr, sort=(descending, nulls_last),
                      sql=f"{self._sql_text()} {order} NULLS {nulls}")

    def asc(self) -> "Column":
        return self._sorted(False, False)

    def asc_nulls_first(self) -> "Column":
        return self._sorted(False, False)

    def asc_nulls_last(self) -> "Column":
        return self._sorted(False, True)

    def desc(self) -> "Column":
        return self._sorted(True, True)

    def desc_nulls_first(self) -> "Column":
        return self._sorted(True, False)

    def desc_nulls_last(self) -> "Column":
        return self._sorted(True, True)

    # --- windows --------------------------------------------------------------
    def over(self, window: Any) -> "Column":
        from polarspark.sql.window import apply_window
        return apply_window(self, window)

    # --- misc -------------------------------------------------------------------
    def bitwiseAND(self, other: Any) -> "Column":
        return self._binary(self.expr.and_(lit_expr(other)), "&", other)

    def bitwiseOR(self, other: Any) -> "Column":
        return self._binary(self.expr.or_(lit_expr(other)), "|", other)

    def bitwiseXOR(self, other: Any) -> "Column":
        return self._binary(self.expr.xor(lit_expr(other)), "^", other)

    def __repr__(self) -> str:
        if self._sql is not None:
            return f"Column<'{self._sql}'>"
        return f"Column<{self._raw!r}>"

    def __hash__(self):  # noqa: D105 — __eq__ returns Column, so opt out of hashing
        raise TypeError("Column is not hashable (same as pyspark)")


def case_column(raw: Any, parts: list[tuple[str, str]], else_sql: str | None = None) -> Column:
    """A when/otherwise chain, named CASE WHEN ... THEN ... [ELSE ...] END like Spark."""
    body = " ".join(f"WHEN {c} THEN {v}" for c, v in parts)
    tail = f" ELSE {else_sql}" if else_sql is not None else ""
    out = Column(raw, sql=f"CASE {body}{tail} END")
    if else_sql is None:
        out._case = parts
    return out


def _java_double(x: float) -> str:
    """Java's Double.toString, which Spark uses for double literals in names."""
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    if x == 0:
        return "-0.0" if math.copysign(1.0, x) < 0 else "0.0"
    if 1e-3 <= abs(x) < 1e7:
        text = repr(x)
        return text if "." in text else text + ".0"
    sign, digits, exponent = Decimal(repr(x)).as_tuple()
    power = len(digits) + exponent - 1
    shown = "".join(map(str, digits)).rstrip("0") or "0"
    mantissa = shown[0] + "." + (shown[1:] or "0")
    return f"{'-' if sign else ''}{mantissa}E{power}"


def lit_sql(v: Any) -> str:
    """A Python literal as Spark prints it in a generated column name."""
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _java_double(v)
    if isinstance(v, str):
        return v
    if isinstance(v, _dt.datetime):
        return f"TIMESTAMP '{v.isoformat(sep=' ')}'"
    if isinstance(v, _dt.date):
        return f"DATE '{v.isoformat()}'"
    if isinstance(v, (list, tuple)):
        return f"array({', '.join(lit_sql(x) for x in v)})"
    return str(v)


def sql_of(v: Any) -> str:
    """An operand or function argument as Spark prints it (strings print as is,
    whether they name a column or are a literal)."""
    if isinstance(v, Column):
        return v._sql_text()
    return lit_sql(v)


def _spark_div(lhs: pl.Expr, rhs: pl.Expr) -> pl.Expr:
    """Spark '/': result is double; x/0 -> NULL (non-ANSI mode)."""
    lhs, rhs = lhs.cast(pl.Float64), rhs.cast(pl.Float64)
    return pl.when(rhs != 0).then(lhs / rhs).otherwise(pl.lit(None, dtype=pl.Float64))


def _spark_substring(e: pl.Expr, pos: int, length: int) -> pl.Expr:
    """Spark substring: 1-based; pos 0 behaves like 1; negative counts from end."""
    if pos > 0:
        offset = pos - 1
    elif pos == 0:
        offset = 0
    else:
        offset = pos
    return e.str.slice(offset, length)


def _sql_like_to_regex(pattern: str) -> str:
    """SQL LIKE -> anchored regex ('%'->'.*', '_'->'.', backslash escapes)."""
    out, i = [], 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern):
            out.append(re.escape(pattern[i + 1]))
            i += 2
            continue
        if ch == "%":
            out.append(".*")
        elif ch == "_":
            out.append(".")
        else:
            out.append(re.escape(ch))
        i += 1
    return "^" + "".join(out) + "$"
