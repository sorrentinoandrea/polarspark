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

import re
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
    def __init__(self, raw: Any, sort: tuple[bool, bool] | None = None,
                 explode: str | None = None, agg: tuple[str, pl.Expr] | None = None):
        self._raw = raw
        self._sort = sort          # (descending, nulls_last) from asc()/desc()
        self._explode = explode    # "explode" | "explode_outer" marker
        self._agg = agg            # ("sum", source_expr) — lets windows rewrite to cum_*
        self._window = None        # (WindowSpec, inner Column), set by .over()
        self._alias_name: str | None = None

    @property
    def expr(self) -> pl.Expr:
        if self._window is not None:
            raise TypeError(
                "polarspark: a windowed column (.over(...)) can only be used "
                "directly in select()/withColumn()"
            )
        return _finalize(self._raw)

    # --- naming ------------------------------------------------------------
    def alias(self, *names: str, **_: Any) -> "Column":
        if len(names) != 1:
            unsupported("multi-name alias()", "only single-name alias is supported")
        if self._window is not None or getattr(self, "_wf_kind", None) is not None:
            import copy as _copy
            c = _copy.copy(self)
            c._alias_name = names[0]
            return c
        return Column(self.expr.alias(names[0]), explode=self._explode, agg=self._agg)

    name = alias

    def cast(self, dataType: Any) -> "Column":
        if isinstance(dataType, str):
            dataType = T.parse_type_name(dataType)
        # strict=False: invalid casts yield NULL, matching non-ANSI Spark
        return Column(self.expr.cast(dataType.to_polars(), strict=False))

    astype = cast

    # --- arithmetic (Spark: / is always double, /0 and %0 give NULL) --------
    def __add__(self, other: Any) -> "Column":
        return Column(self.expr + lit_expr(other))

    def __radd__(self, other: Any) -> "Column":
        return Column(lit_expr(other) + self.expr)

    def __sub__(self, other: Any) -> "Column":
        return Column(self.expr - lit_expr(other))

    def __rsub__(self, other: Any) -> "Column":
        return Column(lit_expr(other) - self.expr)

    def __mul__(self, other: Any) -> "Column":
        return Column(self.expr * lit_expr(other))

    def __rmul__(self, other: Any) -> "Column":
        return Column(lit_expr(other) * self.expr)

    def __truediv__(self, other: Any) -> "Column":
        return Column(_spark_div(self.expr, lit_expr(other)))

    def __rtruediv__(self, other: Any) -> "Column":
        return Column(_spark_div(lit_expr(other), self.expr))

    def __mod__(self, other: Any) -> "Column":
        rhs = lit_expr(other)
        return Column(pl.when(rhs != 0).then(self.expr % rhs).otherwise(pl.lit(None)))

    def __rmod__(self, other: Any) -> "Column":
        rhs = self.expr
        return Column(pl.when(rhs != 0).then(lit_expr(other) % rhs).otherwise(pl.lit(None)))

    def __pow__(self, other: Any) -> "Column":
        return Column((self.expr.cast(pl.Float64) ** lit_expr(other).cast(pl.Float64)))

    def __rpow__(self, other: Any) -> "Column":
        return Column((lit_expr(other).cast(pl.Float64) ** self.expr.cast(pl.Float64)))

    def __neg__(self) -> "Column":
        return Column(-self.expr)

    # --- comparison ----------------------------------------------------------
    def __eq__(self, other: Any) -> "Column":  # type: ignore[override]
        return Column(self.expr == lit_expr(other))

    def __ne__(self, other: Any) -> "Column":  # type: ignore[override]
        return Column(self.expr != lit_expr(other))

    def __lt__(self, other: Any) -> "Column":
        return Column(self.expr < lit_expr(other))

    def __le__(self, other: Any) -> "Column":
        return Column(self.expr <= lit_expr(other))

    def __gt__(self, other: Any) -> "Column":
        return Column(self.expr > lit_expr(other))

    def __ge__(self, other: Any) -> "Column":
        return Column(self.expr >= lit_expr(other))

    def eqNullSafe(self, other: Any) -> "Column":
        return Column(self.expr.eq_missing(lit_expr(other)))

    # --- boolean (polars &/| are Kleene, matching Spark's 3VL) ---------------
    def __and__(self, other: Any) -> "Column":
        return Column(self.expr & lit_expr(other))

    def __rand__(self, other: Any) -> "Column":
        return Column(lit_expr(other) & self.expr)

    def __or__(self, other: Any) -> "Column":
        return Column(self.expr | lit_expr(other))

    def __ror__(self, other: Any) -> "Column":
        return Column(lit_expr(other) | self.expr)

    def __invert__(self) -> "Column":
        return Column(~self.expr)

    def __bool__(self) -> bool:
        raise ValueError(
            "Cannot convert Column to bool: use '&' for 'and', '|' for 'or', "
            "'~' for 'not' in Column expressions (same rule as pyspark)."
        )

    # --- null / nan ----------------------------------------------------------
    def isNull(self) -> "Column":
        return Column(self.expr.is_null())

    def isNotNull(self) -> "Column":
        return Column(self.expr.is_not_null())

    def isNaN(self) -> "Column":
        return Column(self.expr.is_nan().fill_null(False))

    # --- membership / ranges ---------------------------------------------------
    def isin(self, *values: Any) -> "Column":
        vals = list(values[0]) if len(values) == 1 and isinstance(values[0], (list, set, tuple)) else list(values)
        return Column(self.expr.is_in(vals))

    def between(self, lower: Any, upper: Any) -> "Column":
        return Column((self.expr >= lit_expr(lower)) & (self.expr <= lit_expr(upper)))

    # --- strings ----------------------------------------------------------------
    def like(self, pattern: str) -> "Column":
        return Column(self.expr.str.contains(_sql_like_to_regex(pattern)))

    def ilike(self, pattern: str) -> "Column":
        return Column(self.expr.str.contains("(?i)" + _sql_like_to_regex(pattern)))

    def rlike(self, pattern: str) -> "Column":
        # Spark rlike is find-anywhere, same as polars contains
        return Column(self.expr.str.contains(check_java_regex(pattern)))

    def startswith(self, other: Any) -> "Column":
        return Column(self.expr.str.starts_with(lit_expr(other)))

    def endswith(self, other: Any) -> "Column":
        return Column(self.expr.str.ends_with(lit_expr(other)))

    def contains(self, other: Any) -> "Column":
        return Column(self.expr.str.contains(lit_expr(other), literal=True))

    def substr(self, startPos: int, length: int) -> "Column":
        if not isinstance(startPos, int) or not isinstance(length, int):
            unsupported("substr with Column offsets", "use integer literals")
        return Column(_spark_substring(self.expr, startPos, length))

    # --- nested access ------------------------------------------------------------
    def getItem(self, key: Any) -> "Column":
        if isinstance(key, int):
            return Column(self.expr.list.get(key, null_on_oob=True))
        return Column(self.expr.struct.field(str(key)))

    def getField(self, name: str) -> "Column":
        return Column(self.expr.struct.field(name))

    def __getitem__(self, key: Any) -> "Column":
        return self.getItem(key)

    def __getattr__(self, name: str) -> "Column":
        if name.startswith("_"):
            raise AttributeError(name)
        return self.getField(name)

    # --- conditionals ----------------------------------------------------------
    def when(self, condition: "Column", value: Any) -> "Column":
        raw = self._raw
        if not hasattr(raw, "when"):
            raise TypeError("when() can only follow F.when(...)")
        return Column(raw.when(condition.expr).then(lit_expr(value)))

    def otherwise(self, value: Any) -> "Column":
        raw = self._raw
        if not hasattr(raw, "otherwise"):
            raise TypeError("otherwise() can only follow F.when(...)")
        return Column(raw.otherwise(lit_expr(value)))

    # --- sort markers (consumed by DataFrame.orderBy / Window.orderBy) -----------
    def asc(self) -> "Column":
        return Column(self.expr, sort=(False, False))

    def asc_nulls_first(self) -> "Column":
        return Column(self.expr, sort=(False, False))

    def asc_nulls_last(self) -> "Column":
        return Column(self.expr, sort=(False, True))

    def desc(self) -> "Column":
        return Column(self.expr, sort=(True, True))

    def desc_nulls_first(self) -> "Column":
        return Column(self.expr, sort=(True, False))

    def desc_nulls_last(self) -> "Column":
        return Column(self.expr, sort=(True, True))

    # --- windows --------------------------------------------------------------
    def over(self, window: Any) -> "Column":
        from polarspark.sql.window import apply_window
        return apply_window(self, window)

    # --- misc -------------------------------------------------------------------
    def bitwiseAND(self, other: Any) -> "Column":
        return Column(self.expr.and_(lit_expr(other)))

    def bitwiseOR(self, other: Any) -> "Column":
        return Column(self.expr.or_(lit_expr(other)))

    def bitwiseXOR(self, other: Any) -> "Column":
        return Column(self.expr.xor(lit_expr(other)))

    def __repr__(self) -> str:
        return f"Column<{self._raw!r}>"

    def __hash__(self):  # noqa: D105 — __eq__ returns Column, so opt out of hashing
        raise TypeError("Column is not hashable (same as pyspark)")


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
