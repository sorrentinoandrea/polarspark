"""Column: pyspark.sql.Column on polars expressions, resolved when an operation runs.

Spark-fidelity notes:
- `/` always returns double and yields NULL on division by zero (non-ANSI Spark).
- `%` yields NULL on zero modulus.
- An F.when chain without otherwise() ends in ELSE NULL, as in Spark.
- asc()/desc() attach sort metadata consumed by DataFrame.orderBy — Spark
  defaults: asc => nulls first, desc => nulls last.
- Java-regex patterns are checked and rejected if they use constructs the Rust
  regex engine cannot express (backreferences, lookaround).
"""

from __future__ import annotations

import datetime as _dt
import math
import operator
import re
from decimal import Decimal
from typing import Any, Callable, NamedTuple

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


def null_literal(e: pl.Expr) -> bool:
    """Whether `e` refers to no column and is of polars' Null type, as
    F.lit(None) is. Its type is known without a frame: it reads no column."""
    if e.meta.root_names():
        return False
    try:
        return pl.LazyFrame().select(e).collect_schema().dtypes()[0] == pl.Null
    except Exception:  # noqa: BLE001  an expression that needs a frame is no literal
        return False


def check_java_regex(pattern: str) -> str:
    """Reject Java-regex constructs the Rust engine can't run, loudly."""
    if re.search(r"\\[1-9]", pattern):
        unsupported(f"regex backreference in pattern {pattern!r} (Rust regex has none)")
    if re.search(r"\(\?<?[=!]", pattern):
        unsupported(f"regex lookaround in pattern {pattern!r} (Rust regex has none)")
    return pattern


class _Ref(NamedTuple):
    """A column reference, resolved against a frame when an operation runs.

    With no id it is a plain name (`F.col("x")`, `"x"`). With an id it is
    bound: `df["x"]` means the column of `df` with that id (the ids in
    `DataFrame._cols`), and `name` is the name it had there.
    """

    name: str
    id: int | None = None


class Column:
    """A Spark column expression, turned into a polars expression only when an
    operation runs on a frame (ADR 0001 stage 5).

    Each Column is one of three kinds of node:
    - a reference, `_ref`: by name (`F.col("x")`) or bound to one frame's
      column (`df["x"]`);
    - a computed column: `_build(*inputs)` applied to its `_inputs` once those
      are resolved. Inputs are Columns, or polars expressions that need no
      resolution (literals);
    - a finished polars expression, `_raw`, with plain column names in it:
      literals, results on no column (count("*")), F.expr (polars parses its
      SQL) and `"*"` (every column).

    `_resolve(frame)` resolves every reference against `frame`, through
    `DataFrame._reference`. `.expr` is the fallback: every reference resolves
    by its plain name, which is how every column resolved before stage 5, so
    code that builds polars expressions from `.expr` keeps working unchanged.

    Naming does not depend on the frame, as in Spark. `_sql` is the
    expression's SQL text as Spark prints it, used when this column is nested
    in another expression (`max((v + 1))`). `_top` overrides the output name
    when the column is selected as is: an alias, a cast of a named column
    (which keeps that column's name) or explode's `col`. When both are None the
    name is unknown and polars' own output name stays.
    """

    def __init__(self, raw: Any, sort: tuple[bool, bool] | None = None,
                 explode: str | None = None, agg: tuple[str, Any] | None = None,
                 sql: str | None = None, top: str | None = None, named: bool = False,
                 aggregates: bool = False):
        self._raw = raw            # the finished expression; None for the other two kinds
        self._ref: _Ref | None = None
        self._build: Callable[..., pl.Expr] | None = None
        self._inputs: tuple = ()
        self._sort = sort          # (descending, nulls_last) from asc()/desc()
        self._explode = explode    # "explode" | "explode_outer" marker
        # ("sum", source input): lets windows run it cumulatively and pivot filter it
        self._agg = agg
        # an aggregate function (F.sum, F.collect_list, ...): one value per group
        # from its inputs' rows; agg() requires other references to be keys
        self._aggregates = aggregates
        self._window = None        # (WindowSpec, inner Column), set by .over()
        self._alias_name: str | None = None
        self._sql = sql
        self._top = top
        self._named = named        # a column reference or an alias (Spark NamedExpression)
        self._case: list[tuple[Column, Any]] | None = None  # F.when branches, until otherwise()

    # --- resolution -------------------------------------------------------------
    @property
    def expr(self) -> pl.Expr:
        """The fallback: this column with every reference resolved by plain name."""
        return self._resolve(None)

    def _resolve(self, frame: Any) -> pl.Expr:
        """This column as an expression on `frame`'s plan; None gives the fallback."""
        self._require_expression()
        return _resolve_tree(self, frame)

    def _require_expression(self) -> None:
        """Raise unless this column stands for an expression on its own. A
        windowed column needs the frame rewrite that select/withColumn do."""
        if self._window is not None:
            raise TypeError(
                "polarspark: a windowed column (.over(...)) can only be used "
                "directly in select()/withColumn()"
            )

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

    def _named_expr(self, frame: Any = None) -> pl.Expr:
        """The expression under Spark's output name, for select/agg/groupBy."""
        return self._with_output_name(self._resolve(frame))

    def _with_output_name(self, e: pl.Expr) -> pl.Expr:
        """`e`, this column's resolved expression, under Spark's output name."""
        name = self._output_name()
        if name is None or e.meta.output_name(raise_if_undetermined=False) == name:
            return e
        return e.alias(name)

    def _unary(self, build: Callable[[pl.Expr], pl.Expr], sql: str) -> "Column":
        return computed_column(build, self, sql=sql)

    def _binary(self, build: Callable[[pl.Expr, pl.Expr], pl.Expr], op: str, other: Any,
                reverse: bool = False) -> "Column":
        """build(self, other), printed as an infix operator; reverse prints other first."""
        a, b = self._sql_text(), sql_of(other)
        if reverse:
            a, b = b, a
        return computed_column(build, self, operand(other), sql=f"({a} {op} {b})")

    def _call(self, build: Callable[..., pl.Expr], fn: str, *args: Any,
              inputs: tuple = ()) -> "Column":
        """build(self, *inputs), printed as Spark's call fn(self, *args)."""
        parts = ", ".join([self._sql_text(), *(sql_of(a) for a in args)])
        return computed_column(build, self, *inputs, sql=f"{fn}({parts})")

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
        return computed_column(lambda e: e.alias(name), self, explode=self._explode,
                               agg=self._agg, sql=f"{self._sql_text()} AS {name}",
                               top=name, named=True)

    name = alias

    def cast(self, dataType: Any) -> "Column":
        if isinstance(dataType, str):
            dataType = T.parse_type_name(dataType)
        target = dataType.to_polars()
        # strict=False: invalid casts yield NULL, matching non-ANSI Spark
        return computed_column(
            lambda e: e.cast(target, strict=False), self,
            sql=f"CAST({self._sql_text()} AS {dataType.simpleString().upper()})",
            # Spark names a cast of a named column after that column
            top=self._output_name() if self._named else None,
        )

    astype = cast

    # --- arithmetic (Spark: / is always double, /0 and %0 give NULL) --------
    # Spark prints commutative operators column-first even when reflected.
    def __add__(self, other: Any) -> "Column":
        return self._binary(operator.add, "+", other)

    def __radd__(self, other: Any) -> "Column":
        return self._binary(_flipped(operator.add), "+", other)

    def __sub__(self, other: Any) -> "Column":
        return self._binary(operator.sub, "-", other)

    def __rsub__(self, other: Any) -> "Column":
        return self._binary(_flipped(operator.sub), "-", other, reverse=True)

    def __mul__(self, other: Any) -> "Column":
        return self._binary(operator.mul, "*", other)

    def __rmul__(self, other: Any) -> "Column":
        return self._binary(_flipped(operator.mul), "*", other)

    def __truediv__(self, other: Any) -> "Column":
        return self._binary(_spark_div, "/", other)

    def __rtruediv__(self, other: Any) -> "Column":
        return self._binary(_flipped(_spark_div), "/", other, reverse=True)

    def __mod__(self, other: Any) -> "Column":
        return self._binary(_spark_mod, "%", other)

    def __rmod__(self, other: Any) -> "Column":
        return self._binary(_flipped(_spark_mod), "%", other, reverse=True)

    def __pow__(self, other: Any) -> "Column":
        return computed_column(_spark_pow, self, operand(other),
                               sql=f"POWER({self._sql_text()}, {sql_of(other)})")

    def __rpow__(self, other: Any) -> "Column":
        return computed_column(_flipped(_spark_pow), self, operand(other),
                               sql=f"POWER({sql_of(other)}, {self._sql_text()})")

    def __neg__(self) -> "Column":
        return self._unary(operator.neg, f"(- {self._sql_text()})")

    # --- comparison ----------------------------------------------------------
    def __eq__(self, other: Any) -> "Column":  # type: ignore[override]
        return self._binary(operator.eq, "=", other)

    def __ne__(self, other: Any) -> "Column":  # type: ignore[override]
        return computed_column(operator.ne, self, operand(other),
                               sql=f"(NOT ({self._sql_text()} = {sql_of(other)}))")

    def __lt__(self, other: Any) -> "Column":
        return self._binary(operator.lt, "<", other)

    def __le__(self, other: Any) -> "Column":
        return self._binary(operator.le, "<=", other)

    def __gt__(self, other: Any) -> "Column":
        return self._binary(operator.gt, ">", other)

    def __ge__(self, other: Any) -> "Column":
        return self._binary(operator.ge, ">=", other)

    def eqNullSafe(self, other: Any) -> "Column":
        return self._binary(pl.Expr.eq_missing, "<=>", other)

    # --- boolean (polars &/| are Kleene, matching Spark's 3VL) ---------------
    def __and__(self, other: Any) -> "Column":
        return self._binary(operator.and_, "AND", other)

    def __rand__(self, other: Any) -> "Column":
        return self._binary(_flipped(operator.and_), "AND", other)

    def __or__(self, other: Any) -> "Column":
        return self._binary(operator.or_, "OR", other)

    def __ror__(self, other: Any) -> "Column":
        return self._binary(_flipped(operator.or_), "OR", other)

    def __invert__(self) -> "Column":
        return self._unary(operator.invert, f"(NOT {self._sql_text()})")

    def __bool__(self) -> bool:
        raise ValueError(
            "Cannot convert Column to bool: use '&' for 'and', '|' for 'or', "
            "'~' for 'not' in Column expressions (same rule as pyspark)."
        )

    # --- null / nan ----------------------------------------------------------
    def isNull(self) -> "Column":
        return self._unary(pl.Expr.is_null, f"({self._sql_text()} IS NULL)")

    def isNotNull(self) -> "Column":
        return self._unary(pl.Expr.is_not_null, f"({self._sql_text()} IS NOT NULL)")

    def isNaN(self) -> "Column":
        return self._call(lambda e: e.is_nan().fill_null(False), "isnan")

    # --- membership / ranges ---------------------------------------------------
    def isin(self, *values: Any) -> "Column":
        vals = list(values[0]) if len(values) == 1 and isinstance(values[0], (list, set, tuple)) else list(values)
        listed = ", ".join(sql_of(v) for v in vals)
        return self._unary(lambda e: e.is_in(vals), f"({self._sql_text()} IN ({listed}))")

    def between(self, lower: Any, upper: Any) -> "Column":
        s = self._sql_text()
        return computed_column(
            lambda e, lo, hi: (e >= lo) & (e <= hi), self, operand(lower), operand(upper),
            sql=f"(({s} >= {sql_of(lower)}) AND ({s} <= {sql_of(upper)}))",
        )

    # --- strings ----------------------------------------------------------------
    def like(self, pattern: str) -> "Column":
        regex = _sql_like_to_regex(pattern)
        return self._unary(lambda e: e.str.contains(regex), f"{self._sql_text()} LIKE {pattern}")

    def ilike(self, pattern: str) -> "Column":
        regex = "(?i)" + _sql_like_to_regex(pattern)
        return self._call(lambda e: e.str.contains(regex), "ilike", pattern)

    def rlike(self, pattern: str) -> "Column":
        # Spark rlike is find-anywhere, same as polars contains
        regex = check_java_regex(pattern)
        return self._call(lambda e: e.str.contains(regex), "RLIKE", pattern)

    def startswith(self, other: Any) -> "Column":
        return self._call(lambda e, o: e.str.starts_with(o), "startswith", other,
                          inputs=(operand(other),))

    def endswith(self, other: Any) -> "Column":
        return self._call(lambda e, o: e.str.ends_with(o), "endswith", other,
                          inputs=(operand(other),))

    def contains(self, other: Any) -> "Column":
        return self._call(lambda e, o: e.str.contains(o, literal=True), "contains", other,
                          inputs=(operand(other),))

    def substr(self, startPos: int, length: int) -> "Column":
        if not isinstance(startPos, int) or not isinstance(length, int):
            unsupported("substr with Column offsets", "use integer literals")
        return self._call(lambda e: _spark_substring(e, startPos, length), "substring",
                          startPos, length)

    # --- nested access ------------------------------------------------------------
    def getItem(self, key: Any) -> "Column":
        if isinstance(key, int):
            return self._unary(lambda e: e.list.get(key, null_on_oob=True),
                               f"{self._sql_text()}[{key}]")
        return self.getField(str(key))

    def getField(self, name: str) -> "Column":
        return self._unary(lambda e: e.struct.field(name), f"{self._sql_text()}.{name}")

    def __getitem__(self, key: Any) -> "Column":
        return self.getItem(key)

    def __getattr__(self, name: str) -> "Column":
        if name.startswith("_"):
            raise AttributeError(name)
        return self.getField(name)

    # --- conditionals ----------------------------------------------------------
    def when(self, condition: "Column", value: Any) -> "Column":
        if self._case is None:
            raise TypeError("when() can only follow F.when(...)")
        return case_column([*self._case, (condition, value)])

    def otherwise(self, value: Any) -> "Column":
        if self._case is None:
            raise TypeError("otherwise() can only follow F.when(...)")
        return case_column(self._case, value)

    # --- sort markers (consumed by DataFrame.orderBy / Window.orderBy) -----------
    def _sorted(self, descending: bool, nulls_last: bool) -> "Column":
        order = "DESC" if descending else "ASC"
        nulls = "LAST" if nulls_last else "FIRST"
        return computed_column(_same, self, sort=(descending, nulls_last),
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
        return self._binary(pl.Expr.and_, "&", other)

    def bitwiseOR(self, other: Any) -> "Column":
        return self._binary(pl.Expr.or_, "|", other)

    def bitwiseXOR(self, other: Any) -> "Column":
        return self._binary(pl.Expr.xor, "^", other)

    def __repr__(self) -> str:
        if self._sql is not None:
            return f"Column<'{self._sql}'>"
        return f"Column<{self._raw if self._raw is not None else self.expr!r}>"

    def __hash__(self):  # noqa: D105 — __eq__ returns Column, so opt out of hashing
        raise TypeError("Column is not hashable (same as pyspark)")


# --- building and resolving Columns ---------------------------------------------------

def ref_column(name: str, col_id: int | None = None) -> Column:
    """A reference to column `name`: by name, or bound to the column with `col_id`."""
    out = Column(None, sql=name, named=True)
    out._ref = _Ref(name, col_id)
    return out


def computed_column(build: Callable[..., pl.Expr], *inputs: Any, **fields: Any) -> Column:
    """A column that is build(*inputs) once its inputs are resolved.

    `inputs` are Columns, or polars expressions that need no resolution;
    `fields` are Column's constructor arguments (naming, markers). An input
    that is no expression on its own raises now, as `.expr` did when every
    expression was built at once.
    """
    for i in inputs:
        if isinstance(i, Column):
            i._require_expression()
    out = Column(None, **fields)
    out._build, out._inputs = build, inputs
    return out


def operand(v: Any) -> Any:
    """An operand as an input: a Column stays deferred; anything else is a
    literal, strings included (Spark reads strings in operators as literals)."""
    return v if isinstance(v, Column) else pl.lit(v)


def column_arg(v: Any) -> Any:
    """A function argument as an input: strings are column names (Spark's
    rule for ColumnOrName), Columns stay deferred, anything else is a literal.
    A Column that is no expression on its own raises now, as in computed_column."""
    if isinstance(v, Column):
        v._require_expression()
        return v
    if isinstance(v, str):
        return ref_column(v)
    return pl.lit(v)


def resolve_input(v: Any, frame: Any) -> pl.Expr:
    """An input (see computed_column) as an expression on `frame`'s plan."""
    return v._resolve(frame) if isinstance(v, Column) else v


def _resolve_tree(root: Column, frame: Any) -> pl.Expr:
    """Resolve every node under `root`, each once (subtrees can be shared).

    Uses a stack, not recursion: expressions such as functools.reduce over
    hundreds of columns are deeper than Python's recursion limit allows.
    `frame` resolves references (`frame._reference(ref)`); None resolves them
    by plain name.
    """
    done: dict[int, Any] = {}
    stack = [root]
    while stack:
        node = stack[-1]
        key = id(node)
        if key in done:
            stack.pop()
            continue
        if node._build is None:
            ref = node._ref
            if ref is None:
                done[key] = _finalize(node._raw)
            else:
                done[key] = pl.col(ref.name) if frame is None else frame._reference(ref)
            stack.pop()
            continue
        # first visit: resolve the inputs, then come back to this node
        waiting = [i for i in node._inputs if isinstance(i, Column) and id(i) not in done]
        if waiting:
            stack.extend(waiting)
            continue
        # a build may end in an unfinished when/then chain: ELSE NULL, as Spark
        done[key] = _finalize(node._build(
            *[done[id(i)] if isinstance(i, Column) else i for i in node._inputs]
        ))
        stack.pop()
    return done[id(root)]


_NO_ELSE = object()


def case_column(branches: list[tuple[Column, Any]], otherwise: Any = _NO_ELSE) -> Column:
    """F.when(...).when(...)[.otherwise(...)], named CASE WHEN ... [ELSE ...] END like Spark.

    Without otherwise() the chain ends in ELSE NULL, as in Spark, and can be
    extended with .when() or finished with .otherwise().
    """
    body = " ".join(f"WHEN {cond._sql_text()} THEN {sql_of(value)}" for cond, value in branches)
    inputs = [x for cond, value in branches for x in (cond, operand(value))]
    has_else = otherwise is not _NO_ELSE
    if has_else:
        inputs.append(operand(otherwise))

    def build(*exprs: pl.Expr) -> pl.Expr:
        chain = pl.when(exprs[0]).then(exprs[1])
        for k in range(2, 2 * len(branches), 2):
            chain = chain.when(exprs[k]).then(exprs[k + 1])
        return chain.otherwise(exprs[-1] if has_else else pl.lit(None))

    tail = f" ELSE {sql_of(otherwise)}" if has_else else ""
    out = computed_column(build, *inputs, sql=f"CASE {body}{tail} END")
    if not has_else:
        out._case = list(branches)
    return out


def _same(e: pl.Expr) -> pl.Expr:
    return e


def _flipped(build: Callable[[pl.Expr, pl.Expr], pl.Expr]) -> Callable[[pl.Expr, pl.Expr], pl.Expr]:
    """For reflected operators: build(other, self) from (self, other)."""
    return lambda a, b: build(b, a)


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


def _spark_mod(lhs: pl.Expr, rhs: pl.Expr) -> pl.Expr:
    """Spark '%': x % 0 -> NULL (non-ANSI mode)."""
    return pl.when(rhs != 0).then(lhs % rhs).otherwise(pl.lit(None))


def _spark_pow(lhs: pl.Expr, rhs: pl.Expr) -> pl.Expr:
    """Spark '**' (POWER): always double."""
    return lhs.cast(pl.Float64) ** rhs.cast(pl.Float64)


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
