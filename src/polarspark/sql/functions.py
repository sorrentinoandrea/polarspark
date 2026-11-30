"""pyspark.sql.functions on polars expressions.

Spark-fidelity shims worth knowing about:
- sum/sumDistinct return NULL (not 0) when all inputs are null or the group is empty.
- countDistinct excludes NULLs (polars n_unique counts them).
- concat returns NULL if any argument is NULL; concat_ws skips NULLs.
- substring/instr/locate/position/element_at are 1-based; positions count characters,
  not bytes (polars str.find returns a byte offset).
- Java date-format patterns are translated to chrono; unknown tokens raise.
- round() is HALF_UP like Spark, not banker's rounding.
- Python UDFs run row-wise via map_elements: correct but slow — they emit a warning.

Each function returns a computed Column (column.py): its polars expression is
built when an operation resolves the arguments against its frame. Strings in
argument positions are column names, except where PySpark takes a literal
`str` (instr's and locate's substr, for one). Arguments that are not columns
(formats, patterns, counts) are checked and translated when the function is
called, so errors and the session timezone are as before resolution was deferred.
"""

from __future__ import annotations

import builtins as _b
import copy as _copy
import functools as _functools
import inspect as _inspect
import re
import warnings
from typing import Any, Callable

import polars as pl

from polarspark.errors import unsupported
from polarspark.sql.column import (
    Column, case_column, check_java_regex, column_arg, computed_column, lit_sql, null_literal,
    operand, ref_column, sql_of,
)
from polarspark.sql import types as T


def _fn(build: Callable[..., pl.Expr], *args: Any, **fields: Any) -> Column:
    """The column build(*args) once its arguments are resolved; strings among
    `args` are column names. `fields` are Column's constructor arguments."""
    return computed_column(build, *(column_arg(a) for a in args), **fields)


def _agg_fn(build: Callable[..., pl.Expr], *args: Any) -> Column:
    """The aggregate build(*args): `_fn` with each argument a value per row."""
    return computed_column(build, *(_per_row_arg(a) for a in args), aggregates=True)


def _aggregate(op: str, build: Callable[[pl.Expr], pl.Expr], c: Any,
               coerce: Callable[[pl.Expr], pl.Expr] | None = None) -> Column:
    """The aggregate build(c), marked `agg=(op, source)` so that window.py
    can run it over an ordered window and group.py can pivot it. The source
    is the same input the aggregate resolves, after `coerce` if given."""
    source = _per_row_arg(c)
    if coerce is not None:
        source = computed_column(coerce, source)
    return computed_column(build, source, agg=(op, source), aggregates=True)


def _double_if_null(e: pl.Expr) -> pl.Expr:
    """Spark reads a NULL literal that is summed or averaged as a double."""
    return e.cast(pl.Float64) if null_literal(e) else e


def _per_row_arg(a: Any) -> Column:
    return computed_column(_per_row, column_arg(a))


def _per_row(e: pl.Expr) -> pl.Expr:
    """`e` with a value for every row. polars evaluates an expression on no
    column, such as a literal, once, so count(1) would count one row and
    sum(1) add 1 once; Spark evaluates it per row (count(1) counts rows)."""
    if e.meta.root_names():
        return e
    return pl.when(pl.repeat(True, pl.len())).then(e)


# --- core ---------------------------------------------------------------------

def col(name: str) -> Column:
    if name == "*":
        return Column(pl.len().alias("*"))
    return ref_column(name)


column = col


def lit(v: Any) -> Column:
    if isinstance(v, Column):
        return v
    if isinstance(v, (list, tuple)):
        return Column(pl.lit(pl.Series([list(v)])).first(), sql=lit_sql(v))
    return Column(pl.lit(v), sql=lit_sql(v))


def when(condition: Column, value: Any) -> Column:
    return case_column([(condition, value)])


def expr(sql: str) -> Column:
    # A finished expression: polars parses the SQL, so its column references
    # stay plain names (the fallback) instead of being resolved by polarspark.
    try:
        return Column(pl.sql_expr(sql))
    except Exception as e:  # noqa: BLE001 — always re-raise as loud unsupported
        unsupported(f"F.expr({sql!r}) (polars SQL dialect could not parse it: {e})")
        raise


def coalesce(*cols: Any) -> Column:
    return _fn(lambda *es: pl.coalesce(list(es)), *cols)


def isnull(c: Any) -> Column:
    return _fn(lambda e: e.is_null(), c)


def isnan(c: Any) -> Column:
    return _fn(lambda e: e.is_nan().fill_null(False), c)


def nanvl(c1: Any, c2: Any) -> Column:
    return _fn(lambda a, b: pl.when(a.is_nan().fill_null(False)).then(b).otherwise(a), c1, c2)


def nvl(c1: Any, c2: Any) -> Column:
    return _fn(lambda a, b: pl.coalesce([a, b]), c1, c2)


ifnull = nvl


def nullif(c1: Any, c2: Any) -> Column:
    return _fn(lambda a, b: pl.when(a == b).then(pl.lit(None)).otherwise(a), c1, c2)


def greatest(*cols: Any) -> Column:
    # Spark: NULL only if all inputs NULL; max_horizontal skips nulls — matches
    return _fn(lambda *es: pl.max_horizontal(list(es)), *cols)


def least(*cols: Any) -> Column:
    return _fn(lambda *es: pl.min_horizontal(list(es)), *cols)


def broadcast(df):
    return df  # planner hint: no-op on polars


def monotonically_increasing_id() -> Column:
    return Column(pl.int_range(pl.len(), dtype=pl.Int64))


def spark_partition_id() -> Column:
    return Column(pl.lit(0, dtype=pl.Int32))


def input_file_name() -> Column:
    unsupported("input_file_name()", "polars does not track source file per row")
    raise AssertionError("unreachable")


# --- math -----------------------------------------------------------------------

def abs(c: Any) -> Column:  # noqa: A001 — pyspark shadows the builtin too
    return _fn(lambda e: e.abs(), c)


def sqrt(c: Any) -> Column:
    return _fn(lambda e: e.cast(pl.Float64).sqrt(), c)


def cbrt(c: Any) -> Column:
    return _fn(lambda e: e.cast(pl.Float64).sign() * e.cast(pl.Float64).abs() ** (1.0 / 3.0), c)


def exp(c: Any) -> Column:
    return _fn(lambda e: e.cast(pl.Float64).exp(), c)


def log(arg1: Any, arg2: Any = None) -> Column:
    if arg2 is None:
        return _fn(lambda e: e.cast(pl.Float64).log(), arg1)
    base = float(arg1)
    return _fn(lambda e: e.cast(pl.Float64).log(base), arg2)


ln = lambda c: log(c)  # noqa: E731


def log10(c: Any) -> Column:
    return _fn(lambda e: e.cast(pl.Float64).log10(), c)


def log2(c: Any) -> Column:
    return _fn(lambda e: e.cast(pl.Float64).log(2.0), c)


def log1p(c: Any) -> Column:
    return _fn(lambda e: e.cast(pl.Float64).log1p(), c)


def pow(c1: Any, c2: Any) -> Column:  # noqa: A001
    return _fn(lambda a, b: a.cast(pl.Float64) ** b.cast(pl.Float64), c1, c2)


power = pow


def _half_up_round(e: pl.Expr, scale: int) -> pl.Expr:
    # Spark rounds HALF_UP; polars round() is banker's for .5 — do it manually
    factor = 10.0 ** scale
    scaled = e.cast(pl.Float64) * factor
    return (scaled.sign() * (scaled.abs() + 0.5).floor()) / factor


def round(c: Any, scale: int = 0) -> Column:  # noqa: A001
    return _fn(lambda e: pl.when(e.is_not_null()).then(_half_up_round(e, scale))
               .otherwise(pl.lit(None)), c)


bround = None  # assigned below to keep banker's rounding explicit


def _bround(c: Any, scale: int = 0) -> Column:
    return _fn(lambda e: e.cast(pl.Float64).round(scale), c)


bround = _bround


def ceil(c: Any) -> Column:
    return _fn(lambda e: e.cast(pl.Float64).ceil().cast(pl.Int64), c)


ceiling = ceil


def floor(c: Any) -> Column:
    return _fn(lambda e: e.cast(pl.Float64).floor().cast(pl.Int64), c)


def signum(c: Any) -> Column:
    return _fn(lambda e: e.sign().cast(pl.Float64), c)


sign = signum


def _float_fn(method: str) -> Callable[[pl.Expr], pl.Expr]:
    return lambda e: getattr(e.cast(pl.Float64), method)()


def sin(c): return _fn(_float_fn("sin"), c)        # noqa: E704
def cos(c): return _fn(_float_fn("cos"), c)        # noqa: E704
def tan(c): return _fn(_float_fn("tan"), c)        # noqa: E704
def asin(c): return _fn(_float_fn("arcsin"), c)    # noqa: E704
def acos(c): return _fn(_float_fn("arccos"), c)    # noqa: E704
def atan(c): return _fn(_float_fn("arctan"), c)    # noqa: E704
def sinh(c): return _fn(_float_fn("sinh"), c)      # noqa: E704
def cosh(c): return _fn(_float_fn("cosh"), c)      # noqa: E704
def tanh(c): return _fn(_float_fn("tanh"), c)      # noqa: E704


def atan2(y: Any, x: Any) -> Column:
    return _fn(lambda a, b: pl.arctan2(a.cast(pl.Float64), b.cast(pl.Float64)), y, x)


def degrees(c: Any) -> Column:
    return _fn(_float_fn("degrees"), c)


def radians(c: Any) -> Column:
    return _fn(_float_fn("radians"), c)


def hypot(a: Any, b: Any) -> Column:
    return _fn(lambda x, y: (x.cast(pl.Float64) ** 2 + y.cast(pl.Float64) ** 2).sqrt(), a, b)


def rand(seed: int | None = None) -> Column:
    unsupported("rand()", "nondeterministic parity with Spark is impossible; "
                          "generate the column with polars directly if you need randomness")
    raise AssertionError("unreachable")


randn = rand


def factorial(c: Any) -> Column:
    def build(x: pl.Expr) -> pl.Expr:
        e = x.cast(pl.Int64)
        result = pl.lit(1, dtype=pl.Int64)
        for i in range(2, 21):
            result = pl.when(e >= i).then(result * i).otherwise(result)
        return pl.when(e.is_between(0, 20)).then(result).otherwise(pl.lit(None))
    return _fn(build, c)


# --- aggregates ------------------------------------------------------------------

def _null_if_empty(agg: pl.Expr, source: pl.Expr) -> pl.Expr:
    """Spark returns NULL for sum/avg-style aggs over zero non-null rows."""
    return pl.when(source.count() > 0).then(agg).otherwise(pl.lit(None))


def sum(c: Any) -> Column:  # noqa: A001
    return _aggregate("sum", lambda e: _null_if_empty(e.sum(), e), c, coerce=_double_if_null)


def sum_distinct(c: Any) -> Column:
    def build(x: pl.Expr) -> pl.Expr:
        e = x.drop_nulls().unique()
        return _null_if_empty(e.sum(), e)
    return _agg_fn(build, c)


sumDistinct = sum_distinct


def avg(c: Any) -> Column:
    return _aggregate("avg", lambda e: e.mean(), c, coerce=_double_if_null)


mean = avg


def min(c: Any) -> Column:  # noqa: A001
    return _aggregate("min", lambda e: e.min(), c)


def max(c: Any) -> Column:  # noqa: A001
    return _aggregate("max", lambda e: e.max(), c)


def _is_star(c: Any) -> bool:
    # not `c == "*"` alone: on a Column, == builds a Column, which is no bool
    return isinstance(c, str) and c == "*"


def count(c: Any) -> Column:
    if _is_star(c):
        return Column(pl.len().cast(pl.Int64), agg=("count", _per_row(pl.lit(1))), aggregates=True)
    return _aggregate("count", lambda e: e.count().cast(pl.Int64), c)


def count_distinct(c: Any, *cols: Any) -> Column:
    if cols:
        def build(*es: pl.Expr) -> pl.Expr:
            keep = pl.all_horizontal([e.is_not_null() for e in es])
            return pl.struct(list(es)).filter(keep).n_unique().cast(pl.Int64)
        return _agg_fn(build, c, *cols)
    return _agg_fn(lambda e: e.drop_nulls().n_unique().cast(pl.Int64), c)


countDistinct = count_distinct


def approx_count_distinct(c: Any, rsd: float | None = None) -> Column:
    return _agg_fn(lambda e: e.drop_nulls().approx_n_unique().cast(pl.Int64), c)


approxCountDistinct = approx_count_distinct


def first(c: Any, ignorenulls: bool = False) -> Column:
    if ignorenulls:
        return _agg_fn(lambda e: e.drop_nulls().first(), c)
    return _aggregate("first", lambda e: e.first(), c)


def last(c: Any, ignorenulls: bool = False) -> Column:
    if ignorenulls:
        return _agg_fn(lambda e: e.drop_nulls().last(), c)
    return _aggregate("last", lambda e: e.last(), c)


def collect_list(c: Any) -> Column:
    return _agg_fn(lambda e: e.drop_nulls().implode(), c)


array_agg = collect_list


def collect_set(c: Any) -> Column:
    return _agg_fn(lambda e: e.drop_nulls().unique().implode(), c)


def stddev(c: Any) -> Column:
    return _agg_fn(lambda e: e.cast(pl.Float64).std(ddof=1), c)


stddev_samp = std = stddev


def stddev_pop(c: Any) -> Column:
    return _agg_fn(lambda e: e.cast(pl.Float64).std(ddof=0), c)


def variance(c: Any) -> Column:
    return _agg_fn(lambda e: e.cast(pl.Float64).var(ddof=1), c)


var_samp = variance


def var_pop(c: Any) -> Column:
    return _agg_fn(lambda e: e.cast(pl.Float64).var(ddof=0), c)


def _null_if_divided_by_zero(result: pl.Expr, *inputs: pl.Expr) -> pl.Expr:
    """Spark's x / 0 is NULL, so a statistic that divides by a zero variance
    (a constant input, a single row) is NULL; polars gives NaN. Only a NaN
    from finite inputs is such a division: a NaN or infinite input still
    gives NaN, as in Spark. (A variance == 0 test would miss constants such
    as 0.1, whose polars variance is about 1e-34 but whose skew is NaN.)"""
    finite = pl.all_horizontal([x.is_finite().all() for x in inputs])
    return pl.when(result.is_nan() & finite).then(None).otherwise(result)


def skewness(c: Any) -> Column:
    # Spark uses the population (biased) formula
    def build(e: pl.Expr) -> pl.Expr:
        x = e.cast(pl.Float64)
        return _null_if_divided_by_zero(x.skew(bias=True), x)
    return _agg_fn(build, c)


def kurtosis(c: Any) -> Column:
    def build(e: pl.Expr) -> pl.Expr:
        x = e.cast(pl.Float64)
        return _null_if_divided_by_zero(x.kurtosis(fisher=True, bias=True), x)
    return _agg_fn(build, c)


def corr(c1: Any, c2: Any) -> Column:
    def build(a: pl.Expr, b: pl.Expr) -> pl.Expr:
        x, y = a.cast(pl.Float64), b.cast(pl.Float64)
        return _null_if_divided_by_zero(pl.corr(x, y), x, y)
    return _agg_fn(build, c1, c2)


def covar_samp(c1: Any, c2: Any) -> Column:
    def build(a: pl.Expr, b: pl.Expr) -> pl.Expr:
        # NULL below two pairs, as Spark (polars gives 0.0 for one in group_by)
        pairs = (a.is_not_null() & b.is_not_null()).sum()
        return pl.when(pairs > 1).then(pl.cov(a.cast(pl.Float64), b.cast(pl.Float64), ddof=1))
    return _agg_fn(build, c1, c2)


def covar_pop(c1: Any, c2: Any) -> Column:
    return _agg_fn(lambda a, b: pl.cov(a.cast(pl.Float64), b.cast(pl.Float64), ddof=0), c1, c2)


def median(c: Any) -> Column:
    return _agg_fn(lambda e: e.cast(pl.Float64).median(), c)


def percentile_approx(c: Any, percentage: float, accuracy: int = 10000) -> Column:
    # Approximate on both engines; values can differ within tolerance
    return _agg_fn(lambda e: e.cast(pl.Float64).quantile(percentage, interpolation="lower"), c)


def product(c: Any) -> Column:
    return _agg_fn(lambda e: e.product(), c)


def mode(c: Any) -> Column:
    return _agg_fn(lambda e: e.drop_nulls().mode().first(), c)


def any_value(c: Any, ignoreNulls: bool = False) -> Column:
    return _agg_fn(lambda e: e.drop_nulls().first() if ignoreNulls else e.first(), c)


def bool_and(c: Any) -> Column:
    return _agg_fn(lambda e: e.drop_nulls().all(), c)


every = bool_and


def bool_or(c: Any) -> Column:
    return _agg_fn(lambda e: e.drop_nulls().any(), c)


some = bool_or


def count_if(c: Any) -> Column:
    return _agg_fn(lambda e: e.filter(e).count().cast(pl.Int64), c)


# --- strings -----------------------------------------------------------------------

def upper(c: Any) -> Column:
    return _fn(lambda e: e.str.to_uppercase(), c)


def lower(c: Any) -> Column:
    return _fn(lambda e: e.str.to_lowercase(), c)


def initcap(c: Any) -> Column:
    return _fn(lambda e: e.str.to_titlecase(), c)


def length(c: Any) -> Column:
    return _fn(lambda e: e.str.len_chars().cast(pl.Int32), c)


char_length = character_length = length


def trim(c: Any) -> Column:
    return _fn(lambda e: e.str.strip_chars(" "), c)


def ltrim(c: Any) -> Column:
    return _fn(lambda e: e.str.strip_chars_start(" "), c)


def rtrim(c: Any) -> Column:
    return _fn(lambda e: e.str.strip_chars_end(" "), c)


def lpad(c: Any, len: int, pad: str) -> Column:  # noqa: A002
    if pad == "":
        return _fn(lambda e: e.str.slice(0, len), c)
    if _b.len(pad) > 1:
        unsupported("lpad with multi-character pad string")
    return _fn(lambda e: e.str.pad_start(len, pad).str.slice(0, len), c)


def rpad(c: Any, len: int, pad: str) -> Column:  # noqa: A002
    if pad == "":
        return _fn(lambda e: e.str.slice(0, len), c)
    if _b.len(pad) > 1:
        unsupported("rpad with multi-character pad string")
    return _fn(lambda e: e.str.pad_end(len, pad).str.slice(0, len), c)


def concat(*cols: Any) -> Column:
    # Spark concat: NULL if any argument is NULL. Also works on arrays — string case here.
    return _fn(lambda *es: pl.concat_str(list(es), ignore_nulls=False), *cols)


def concat_ws(sep: str, *cols: Any) -> Column:
    return _fn(lambda *es: pl.concat_str(list(es), separator=sep, ignore_nulls=True), *cols)


def format_string(fmt: str, *cols: Any) -> Column:
    # printf-style; map %s/%d/%f family through pl.format is not enough — use struct+map
    if re.search(r"%[^sdf%]", fmt):
        unsupported(f"format_string format {fmt!r}", "only %s %d %f are supported")
    pieces = [p for p in re.split(r"(%[sdf])", fmt) if p]
    used = [p for p in pieces if p in ("%s", "%d", "%f")]
    if _b.len(used) > _b.len(cols):
        raise IndexError(f"format_string: {fmt!r} needs {_b.len(used)} arguments, "
                         f"got {_b.len(cols)}")

    def build(*es: pl.Expr) -> pl.Expr:
        args, exprs = iter(es), []
        for piece in pieces:
            if piece in ("%s", "%d", "%f"):
                e = next(args)
                if piece == "%d":
                    e = e.cast(pl.Int64)
                elif piece == "%f":
                    e = e.cast(pl.Float64).round(6).cast(pl.String)
                exprs.append(e)
            else:
                exprs.append(pl.lit(piece.replace("%%", "%")))
        return pl.concat_str(exprs, ignore_nulls=False)

    return _fn(build, *cols[: _b.len(used)])


def split(c: Any, pattern: str, limit: int = -1) -> Column:
    if limit != -1:
        unsupported("split with limit", "only limit=-1 is supported")
    if not set(pattern) & set(".[](){}*+?^$|\\"):
        return _fn(lambda e: e.str.split(pattern), c)
    check_java_regex(pattern)
    unsupported(f"split by regex {pattern!r}", "polars str.split is literal-only; "
                                              "use a literal separator")
    raise AssertionError("unreachable")


def regexp_replace(c: Any, pattern: str, replacement: str) -> Column:
    # Java $1 group refs -> Rust ${1}
    rust_repl = re.sub(r"\$(\d+)", r"${\1}", replacement)
    regex = check_java_regex(pattern)
    return _fn(lambda e: e.str.replace_all(regex, rust_repl), c)


def regexp_extract(c: Any, pattern: str, idx: int) -> Column:
    # Spark returns "" when there is no match (not NULL)
    regex = check_java_regex(pattern)
    return _fn(lambda e: e.str.extract(regex, idx).fill_null(""), c)


def substring(c: Any, pos: int, len: int) -> Column:  # noqa: A002
    from polarspark.sql.column import _spark_substring
    return _fn(lambda e: _spark_substring(e, pos, len), c)


def _string_locate(substr: pl.Expr, s: pl.Expr, start: pl.Expr) -> pl.Expr:
    """Spark's StringLocate: the 1-based character position of `substr` in `s`,
    searching from character `start`; 0 when absent or `start` < 1, and 0 when
    `start` is NULL even if `s` is. An empty `substr` is found at 1 (not at
    `start`), as in Spark."""
    rest = s.str.slice((start - 1).clip(lower_bound=0))
    # str.find gives a byte offset; count the characters before it instead
    found = rest.str.find(substr, literal=True)
    skipped = rest.cast(pl.Binary).bin.head(found).cast(pl.String).str.len_chars()
    return (
        pl.when(start.is_null()).then(pl.lit(0))
        .when(substr.is_null() | s.is_null()).then(pl.lit(None))
        .when(start < 1).then(pl.lit(0))
        .when(substr.str.len_bytes() == 0).then(pl.lit(1))
        .otherwise((start + skipped).fill_null(0))
        .cast(pl.Int32)
    )


def instr(c: Any, substr: str) -> Column:
    return computed_column(lambda s, sub: _string_locate(sub, s, pl.lit(1)),
                           column_arg(c), operand(substr))


def locate(substr: str, c: Any, pos: int = 1) -> Column:
    return computed_column(_string_locate, operand(substr), column_arg(c), operand(pos))


def position(substr: Any, c: Any, start: Any = None) -> Column:
    # unlike instr and locate, every argument is a column or a column name
    return _fn(_string_locate, substr, c, 1 if start is None else start)


def translate(c: Any, matching: str, replace: str) -> Column:
    def build(e: pl.Expr) -> pl.Expr:
        for i, ch in enumerate(matching):
            target = replace[i] if i < _b.len(replace) else ""
            e = e.str.replace_all(ch, target, literal=True)
        return e
    return _fn(build, c)


def repeat(c: Any, n: int) -> Column:
    if n <= 0:
        return Column(pl.lit(""))
    return _fn(lambda e: pl.concat_str([e] * n), c)


def reverse(c: Any) -> Column:
    return _fn(lambda e: e.str.reverse(), c)


def ascii(c: Any) -> Column:  # noqa: A001
    return _fn(lambda e: e.str.slice(0, 1).cast(pl.Binary).bin.encode("hex")
               .str.to_integer(base=16, strict=False).cast(pl.Int32), c)


def ltrim_ws(c):  # helper parity, not part of pyspark
    return ltrim(c)


# Both arguments are columns or column names, unlike the Column methods of the
# same name, which take a literal.

def startswith(c: Any, prefix: Any) -> Column:
    return _fn(lambda e, p: e.str.starts_with(p), c, prefix)


def endswith(c: Any, suffix: Any) -> Column:
    return _fn(lambda e, s: e.str.ends_with(s), c, suffix)


def contains(c: Any, inner: Any) -> Column:
    return _fn(lambda e, i: e.str.contains(i, literal=True), c, inner)


# left and right: n is a column, a column name or an int; '' when n <= 0

def left(c: Any, n: Any) -> Column:
    return _fn(lambda e, k: pl.when(k.is_not_null()).then(e.str.slice(0, k.clip(lower_bound=0))),
               c, n)


def right(c: Any, n: Any) -> Column:
    return _fn(lambda e, k: e.str.tail(k.clip(lower_bound=0)), c, n)


def octet_length(c: Any) -> Column:
    return _fn(lambda e: e.str.len_bytes().cast(pl.Int32), c)


def bit_length(c: Any) -> Column:
    return _fn(lambda e: (e.str.len_bytes() * 8).cast(pl.Int32), c)


def base64(c: Any) -> Column:
    return _fn(lambda e: e.cast(pl.Binary).bin.encode("base64"), c)


def unbase64(c: Any) -> Column:
    return _fn(lambda e: e.cast(pl.Binary).bin.decode("base64"), c)


def hex(c: Any) -> Column:  # noqa: A001
    return _fn(lambda e: e.cast(pl.Binary).bin.encode("hex").str.to_uppercase(), c)


def md5(c: Any) -> Column:
    unsupported("md5()", "polars has no md5; if needed we can add a rust plugin")
    raise AssertionError("unreachable")


sha1 = sha2 = crc32 = hash = xxhash64 = md5  # all loud-unsupported for now  # noqa: A001


def soundex(c: Any) -> Column:
    unsupported("soundex()")
    raise AssertionError("unreachable")


def levenshtein(a: Any, b: Any) -> Column:
    unsupported("levenshtein()", "consider polars-distance plugin")
    raise AssertionError("unreachable")


# --- dates & timestamps ---------------------------------------------------------

_JAVA_TO_CHRONO = [
    ("yyyy", "%Y"), ("yyy", "%Y"), ("yy", "%y"),
    ("MMMM", "%B"), ("MMM", "%b"), ("MM", "%m"), ("M", "%-m"),
    ("dd", "%d"), ("d", "%-d"),
    ("HH", "%H"), ("H", "%-H"), ("hh", "%I"), ("h", "%-I"),
    ("mm", "%M"), ("m", "%-M"),
    ("ss", "%S"), ("s", "%-S"),
    ("SSSSSS", "%6f"), ("SSS", "%3f"),
    ("EEEE", "%A"), ("EEE", "%a"), ("E", "%a"),
    ("DDD", "%j"), ("D", "%-j"),
    ("a", "%p"),
    ("XXX", "%:z"), ("XX", "%z"), ("X", "%z"), ("ZZ", "%z"), ("Z", "%z"),
    ("zzz", "%Z"), ("z", "%Z"),
    ("G", None), ("w", None), ("W", None), ("F", None), ("u", None),
    ("k", None), ("K", None), ("S", None), ("Q", None), ("q", None), ("V", None),
    ("O", None), ("x", None), ("Y", None), ("L", None), ("e", None), ("c", None),
]


def java_datetime_format_to_chrono(fmt: str) -> str:
    """Translate a Java SimpleDateFormat/DateTimeFormatter pattern to chrono strftime."""
    out, i = [], 0
    while i < len(fmt):
        ch = fmt[i]
        if ch == "'":
            j = fmt.find("'", i + 1)
            if j == -1:
                raise ValueError(f"unterminated quote in date format {fmt!r}")
            literal = fmt[i + 1 : j] or "'"
            out.append(literal.replace("%", "%%"))
            i = j + 1
            continue
        if ch.isalpha():
            for token, repl in _JAVA_TO_CHRONO:
                if fmt.startswith(token, i):
                    if repl is None:
                        unsupported(f"date format token {token!r} in {fmt!r}")
                    out.append(repl)
                    i += _b.len(token)
                    break
            else:
                unsupported(f"date format token {ch!r} in {fmt!r}")
        else:
            out.append("%%" if ch == "%" else ch)
            i += 1
    return "".join(out)


def _session_tz() -> str:
    """Session timezone at expression-build time (like Spark's analyzer)."""
    from polarspark.sql.session import SparkSession
    s = SparkSession.getActiveSession()
    return s.conf.get("spark.sql.session.timeZone", "UTC") if s else "UTC"


def current_date() -> Column:
    import datetime as _dt
    from zoneinfo import ZoneInfo
    return Column(pl.lit(_dt.datetime.now(ZoneInfo(_session_tz())).date()))


def current_timestamp() -> Column:
    import datetime as _dt
    from zoneinfo import ZoneInfo
    now_wall = _dt.datetime.now(ZoneInfo(_session_tz())).replace(tzinfo=None)
    return Column(pl.lit(now_wall, dtype=pl.Datetime("us")))


now = current_timestamp


def to_date(c: Any, format: str | None = None) -> Column:  # noqa: A002
    fmt = "%Y-%m-%d" if format is None else java_datetime_format_to_chrono(format)
    return _fn(lambda e: e.str.to_date(fmt, strict=False), c)


def to_timestamp(c: Any, format: str | None = None) -> Column:  # noqa: A002
    fmt = "%Y-%m-%d %H:%M:%S" if format is None else java_datetime_format_to_chrono(format)
    return _fn(lambda e: e.str.to_datetime(fmt, strict=False, time_unit="us"), c)


def date_format(c: Any, format: str) -> Column:  # noqa: A002
    fmt = java_datetime_format_to_chrono(format)
    return _fn(lambda e: e.dt.to_string(fmt), c)


def _int_field(method: str) -> Callable[[pl.Expr], pl.Expr]:
    return lambda e: getattr(e.dt, method)().cast(pl.Int32)


def year(c): return _fn(_int_field("year"), c)                 # noqa: E704
def quarter(c): return _fn(_int_field("quarter"), c)           # noqa: E704
def month(c): return _fn(_int_field("month"), c)               # noqa: E704
def dayofmonth(c): return _fn(_int_field("day"), c)            # noqa: E704
def dayofyear(c): return _fn(_int_field("ordinal_day"), c)     # noqa: E704
def hour(c): return _fn(_int_field("hour"), c)                 # noqa: E704
def minute(c): return _fn(_int_field("minute"), c)             # noqa: E704
def second(c): return _fn(_int_field("second"), c)             # noqa: E704


day = dayofmonth


def dayofweek(c: Any) -> Column:
    # Spark: Sunday=1..Saturday=7; polars weekday(): Monday=1..Sunday=7
    return _fn(lambda e: (e.dt.weekday() % 7 + 1).cast(pl.Int32), c)


def weekday(c: Any) -> Column:
    # Spark weekday(): Monday=0..Sunday=6
    return _fn(lambda e: (e.dt.weekday() - 1).cast(pl.Int32), c)


def weekofyear(c: Any) -> Column:
    return _fn(lambda e: e.dt.week().cast(pl.Int32), c)


def date_add(c: Any, days: int | Any) -> Column:
    return _fn(lambda e, d: (e.cast(pl.Date) + pl.duration(days=d)).cast(pl.Date), c, days)


dateadd = date_add


def date_sub(c: Any, days: int | Any) -> Column:
    return _fn(lambda e, d: (e.cast(pl.Date) - pl.duration(days=d)).cast(pl.Date), c, days)


def datediff(end: Any, start: Any) -> Column:
    return _fn(lambda e, s: (e.cast(pl.Date) - s.cast(pl.Date)).dt.total_days().cast(pl.Int32),
               end, start)


date_diff = datediff


def add_months(c: Any, n: int) -> Column:
    return _fn(lambda e: e.cast(pl.Date).dt.offset_by(f"{n}mo"), c)


def months_between(end: Any, start: Any, roundOff: bool = True) -> Column:
    def build(e: pl.Expr, s: pl.Expr) -> pl.Expr:
        months = ((e.dt.year() - s.dt.year()) * 12
                  + (e.dt.month().cast(pl.Int32) - s.dt.month().cast(pl.Int32)))
        day_frac = (e.dt.day().cast(pl.Float64) - s.dt.day().cast(pl.Float64)) / 31.0
        result = months.cast(pl.Float64) + day_frac
        return _half_up_round(result, 8) if roundOff else result
    return _fn(build, end, start)


def last_day(c: Any) -> Column:
    return _fn(lambda e: e.cast(pl.Date).dt.month_end(), c)


def trunc(c: Any, format: str) -> Column:  # noqa: A002
    units = {"year": "1y", "yyyy": "1y", "yy": "1y", "month": "1mo", "mon": "1mo",
             "mm": "1mo", "week": "1w", "quarter": "1q"}
    unit = units.get(format.lower())
    if unit is None:
        unsupported(f"trunc format {format!r}")
    return _fn(lambda e: e.cast(pl.Date).dt.truncate(unit), c)


def date_trunc(format: str, c: Any) -> Column:  # noqa: A002
    f = format.lower()
    units = {"year": "1y", "yyyy": "1y", "yy": "1y", "quarter": "1q", "month": "1mo",
             "mon": "1mo", "mm": "1mo", "week": "1w", "day": "1d", "dd": "1d",
             "hour": "1h", "minute": "1m", "second": "1s"}
    if f not in units:
        unsupported(f"date_trunc format {format!r}")
    return _fn(lambda e: e.dt.truncate(units[f]), c)


def next_day(c: Any, dayOfWeek: str) -> Column:
    days = {"mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6, "sun": 7}
    target = days.get(dayOfWeek.lower()[:3])
    if target is None:
        unsupported(f"next_day day name {dayOfWeek!r}")

    def build(x: pl.Expr) -> pl.Expr:
        e = x.cast(pl.Date)
        cur = e.dt.weekday()  # Mon=1..Sun=7
        delta = (target - cur - 1) % 7 + 1
        return e + pl.duration(days=delta)
    return _fn(build, c)


def unix_timestamp(c: Any = None, format: str = "yyyy-MM-dd HH:mm:ss") -> Column:  # noqa: A002
    if c is None:
        import time
        return Column(pl.lit(int(time.time()), dtype=pl.Int64))
    fmt, tz = java_datetime_format_to_chrono(format), _session_tz()
    # The parsed value is wall-clock time in the session timezone; anchor it
    # there before taking the epoch (DST overlaps resolve to the earlier
    # offset, like java.time)
    return _fn(lambda e: e.str.to_datetime(fmt, strict=False, time_unit="us")
               .dt.replace_time_zone(tz, ambiguous="earliest")
               .dt.epoch("s").cast(pl.Int64), c)


def from_unixtime(c: Any, format: str = "yyyy-MM-dd HH:mm:ss") -> Column:  # noqa: A002
    tz, fmt = _session_tz(), java_datetime_format_to_chrono(format)
    return _fn(lambda e: (e.cast(pl.Int64) * 1_000_000).cast(pl.Datetime("us"))
               .dt.replace_time_zone("UTC")
               .dt.convert_time_zone(tz)
               .dt.replace_time_zone(None)
               .dt.to_string(fmt), c)


def timestamp_seconds(c: Any) -> Column:
    tz = _session_tz()
    return _fn(lambda e: (e.cast(pl.Float64) * 1_000_000).cast(pl.Int64).cast(pl.Datetime("us"))
               .dt.replace_time_zone("UTC")
               .dt.convert_time_zone(tz)
               .dt.replace_time_zone(None), c)


def to_utc_timestamp(c: Any, tz: str) -> Column:
    # input is a wall time in `tz`; result is the corresponding UTC wall time
    return _fn(lambda e: e.dt.replace_time_zone(tz, ambiguous="earliest")
               .dt.convert_time_zone("UTC").dt.replace_time_zone(None), c)


def from_utc_timestamp(c: Any, tz: str) -> Column:
    return _fn(lambda e: e.dt.replace_time_zone("UTC")
               .dt.convert_time_zone(tz).dt.replace_time_zone(None), c)


def convert_timezone(sourceTz: Any, targetTz: Any, sourceTs: Any = None) -> Column:
    src = _session_tz() if sourceTz is None else sourceTz
    if isinstance(src, Column) or isinstance(targetTz, Column):
        unsupported("convert_timezone with Column timezone arguments",
                    "pass plain timezone-name strings")
    return _fn(lambda e: e.dt.replace_time_zone(src, ambiguous="earliest")
               .dt.convert_time_zone(targetTz).dt.replace_time_zone(None), sourceTs)


def make_date(y: Any, m: Any, d: Any) -> Column:
    return _fn(lambda a, b, c: pl.date(a, b, c), y, m, d)


# --- arrays -----------------------------------------------------------------------

def array(*cols: Any) -> Column:
    return _fn(lambda *es: pl.concat_list(list(es)), *cols)


def array_contains(c: Any, value: Any) -> Column:
    # SQL three-valued logic: true if present; NULL if absent but the array
    # contains a NULL (it *might* match); false otherwise
    def build(e: pl.Expr, v: pl.Expr) -> pl.Expr:
        has_null = e.list.eval(pl.element().is_null().any()).list.first()
        return (
            pl.when(e.is_null()).then(pl.lit(None, dtype=pl.Boolean))
            .when(e.list.contains(v)).then(pl.lit(True))
            .when(has_null).then(pl.lit(None, dtype=pl.Boolean))
            .otherwise(pl.lit(False))
        )
    return computed_column(build, column_arg(c), operand(value))


def size(c: Any) -> Column:
    # Spark returns -1 for NULL input (legacy behavior, default config)
    return _fn(lambda e: pl.when(e.is_null()).then(pl.lit(-1)).otherwise(e.list.len())
               .cast(pl.Int32), c)


array_size = size


def sort_array(c: Any, asc: bool = True) -> Column:
    return _fn(lambda e: e.list.sort(descending=not asc, nulls_last=not asc), c)


def array_sort(c: Any) -> Column:
    return _fn(lambda e: e.list.sort(nulls_last=True), c)


def array_distinct(c: Any) -> Column:
    return _fn(lambda e: e.list.unique(maintain_order=True), c)


def array_max(c: Any) -> Column:
    return _fn(lambda e: e.list.max(), c)


def array_min(c: Any) -> Column:
    return _fn(lambda e: e.list.min(), c)


def array_join(c: Any, delimiter: str, null_replacement: str | None = None) -> Column:
    if null_replacement is not None:
        elements = pl.element().fill_null(null_replacement)
    else:
        elements = pl.element().drop_nulls()
    return _fn(lambda e: e.list.eval(elements).list.join(delimiter), c)


def array_union(a: Any, b: Any) -> Column:
    return _fn(lambda x, y: pl.concat_list([x, y]).list.unique(maintain_order=True), a, b)


def array_intersect(a: Any, b: Any) -> Column:
    return _fn(lambda x, y: x.list.set_intersection(y), a, b)


def array_except(a: Any, b: Any) -> Column:
    return _fn(lambda x, y: x.list.set_difference(y), a, b)


def arrays_overlap(a: Any, b: Any) -> Column:
    return _fn(lambda x, y: x.list.set_intersection(y).list.len() > 0, a, b)


def array_position(c: Any, value: Any) -> Column:
    # 1-based, 0 if absent (Spark)
    matches = pl.arg_where(pl.element() == value)
    return _fn(lambda e: (e.list.eval(matches).list.first() + 1).fill_null(0).cast(pl.Int64), c)


def array_repeat(c: Any, n: int) -> Column:
    return _fn(lambda e: pl.concat_list([e] * n), c)


def element_at(c: Any, index: int) -> Column:
    # Spark arrays are 1-based; negative indexes from the end
    if index == 0:
        raise ValueError("element_at: SQL array indices start at 1")
    pos = index - 1 if index > 0 else index
    return _fn(lambda e: e.list.get(pos, null_on_oob=True), c)


def get(c: Any, index: int) -> Column:
    return _fn(lambda e: e.list.get(index, null_on_oob=True), c)


def slice(c: Any, start: int, length: int) -> Column:  # noqa: A001
    pos = start - 1 if start > 0 else start
    return _fn(lambda e: e.list.slice(pos, length), c)


def flatten(c: Any) -> Column:
    return _fn(lambda e: e.list.eval(pl.element().explode()), c)


def explode(c: Any) -> Column:
    return _fn(lambda e: e, c, explode="explode")


def explode_outer(c: Any) -> Column:
    return _fn(lambda e: e, c, explode="explode_outer")


def posexplode(c: Any) -> Column:
    unsupported("posexplode", "combine explode() with a row index")
    raise AssertionError("unreachable")


def sequence(start: Any, stop: Any, step: Any = None) -> Column:
    if step is None:
        return _fn(lambda a, b: pl.int_ranges(a, b + 1, 1, dtype=pl.Int64), start, stop)
    return _fn(lambda a, b, s: pl.int_ranges(a, b + 1, s, dtype=pl.Int64), start, stop, step)


def array_remove(c: Any, element: Any) -> Column:
    # Spark: removes elements equal to `element`; NULL elements are kept
    kept = pl.element().filter(~pl.element().eq_missing(element))
    return _fn(lambda e: e.list.eval(kept), c)


def array_compact(c: Any) -> Column:
    return _fn(lambda e: e.list.drop_nulls(), c)


# --- higher-order functions (lambdas over array elements) ------------------------
# Spark prints a lambda as lambdafunction(<body>, namedlambdavariable()).

_LAMBDA_VAR = "namedlambdavariable()"


def _lambda_body(f: Callable) -> Column:
    return f(Column(pl.element(), sql=_LAMBDA_VAR))


def _hof(name: str, c: Any, f: Callable,
         build: Callable[[pl.Expr, pl.Expr], pl.Expr]) -> Column:
    """A higher-order function: build(array, body), the lambda's body resolved
    like any other input."""
    body = _lambda_body(f)
    return _fn(build, c, body,
               sql=f"{name}({sql_of(c)}, lambdafunction({body._sql_text()}, {_LAMBDA_VAR}))")


def transform(c: Any, f: Callable) -> Column:
    """F.transform(col, lambda x: ...) -> polars list.eval."""
    return _hof("transform", c, f, lambda e, body: e.list.eval(body))


def filter(c: Any, f: Callable) -> Column:  # noqa: A001
    return _hof("filter", c, f, lambda e, body: e.list.eval(pl.element().filter(body)))


def exists(c: Any, f: Callable) -> Column:
    # ignore_nulls=False = Kleene logic, matching Spark's three-valued EXISTS
    return _hof("exists", c, f,
                lambda e, body: e.list.eval(body.any(ignore_nulls=False)).list.first())


def forall(c: Any, f: Callable) -> Column:
    return _hof("forall", c, f,
                lambda e, body: e.list.eval(body.all(ignore_nulls=False)).list.first())


# --- structs ----------------------------------------------------------------------

def struct(*cols: Any) -> Column:
    return _fn(lambda *es: pl.struct(list(es)), *cols)


def create_map(*cols: Any) -> Column:
    from polarspark.errors import cannot_work
    cannot_work("create_map / MapType", "polars has no map dtype")
    raise AssertionError("unreachable")


map_keys = map_values = map_entries = create_map


# --- window ranking (markers resolved by Window.apply, see window.py) ---------------

class _WindowFunction(Column):
    """A ranking/offset function that only makes sense with .over(window).
    The column argument in `_wf_args` (lag, lead, nth_value) is an input,
    resolved against the frame the window runs on."""

    def __init__(self, kind: str, args: tuple = ()):
        super().__init__(pl.lit(None))
        self._wf_kind = kind
        self._wf_args = args

    def _require_expression(self) -> None:
        if self._window is not None:  # used with .over(), but not in select/withColumn
            super()._require_expression()
        raise TypeError(f"{self._wf_kind}() must be used with .over(Window...)")


def row_number() -> Column:
    return _WindowFunction("row_number")


def rank() -> Column:
    return _WindowFunction("rank")


def dense_rank() -> Column:
    return _WindowFunction("dense_rank")


def percent_rank() -> Column:
    return _WindowFunction("percent_rank")


def ntile(n: int) -> Column:
    return _WindowFunction("ntile", (n,))


def cume_dist() -> Column:
    return _WindowFunction("cume_dist")


def lag(c: Any, offset: int = 1, default: Any = None) -> Column:
    return _WindowFunction("lag", (column_arg(c), offset, default))


def lead(c: Any, offset: int = 1, default: Any = None) -> Column:
    return _WindowFunction("lead", (column_arg(c), offset, default))


def nth_value(c: Any, offset: int) -> Column:
    return _WindowFunction("nth_value", (column_arg(c), offset))


# --- UDFs -------------------------------------------------------------------------

def udf(f: Callable | None = None, returnType: Any = None):
    """Row-wise Python UDF via map_elements: correct, slow, and it warns."""
    if returnType is None:
        returnType = T.StringType()

    def wrap(fn: Callable):
        rt = T.parse_type_name(returnType) if isinstance(returnType, str) else returnType

        def call(*cols: Any) -> Column:
            warnings.warn(
                f"polarspark: python UDF {fn.__name__!r} runs row-wise via "
                "map_elements — 10-100x slower than native expressions",
                stacklevel=2,
            )
            sql = _udf_sql(fn, cols)
            if _b.len(cols) == 1:
                return _fn(lambda e: e.map_elements(fn, return_dtype=rt.to_polars()),
                           cols[0], sql=sql)
            return _fn(lambda *es: pl.struct(list(es)).map_elements(
                lambda row: fn(*row.values()), return_dtype=rt.to_polars()
            ), *cols, sql=sql)

        return call

    return wrap(f) if callable(f) else wrap


def pandas_udf(f: Callable | None = None, returnType: Any = None, functionType: Any = None):
    """Series-to-series pandas UDF -> polars map_batches (stays vectorized)."""
    if isinstance(returnType, str):
        returnType = T.parse_type_name(returnType)

    def wrap(fn: Callable):
        rt = returnType or T.StringType()

        def call(*cols: Any) -> Column:
            def run(s: pl.Series) -> pl.Series:
                if _b.len(cols) == 1:
                    out = fn(s.to_pandas())
                else:
                    frame = s.struct.unnest().to_pandas()
                    out = fn(*(frame[c] for c in frame.columns))
                return pl.from_pandas(out)

            def build(*es: pl.Expr) -> pl.Expr:
                src = es[0] if _b.len(es) == 1 else pl.struct(list(es))
                return src.map_batches(run, return_dtype=rt.to_polars())

            return _fn(build, *cols, sql=_udf_sql(fn, cols))

        return call

    return wrap(f) if callable(f) else wrap


def _udf_sql(fn: Callable, cols: tuple) -> str:
    return f"{fn.__name__}({', '.join(sql_of(c) for c in cols)})"


# --- Spark's generated names ------------------------------------------------------
# Spark names an unaliased expression after its SQL text, so every public
# function names its result: by default `<name>(<arguments>)`, with defaults
# included and None arguments left out. The tables hold Spark's exceptions;
# tests/test_default_names.py checks them against Spark.

_UPPERCASE = {
    "sqrt", "cbrt", "exp", "log10", "log2", "log1p", "ceil", "floor", "signum",
    "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "atan2",
    "degrees", "radians", "hypot", "spark_partition_id", "rank", "dense_rank",
    "percent_rank",
}
_RENAMED = {
    "mean": "avg", "array_agg": "collect_list", "approxCountDistinct": "approx_count_distinct",
    "variance": "var_samp", "dateadd": "date_add", "now": "current_timestamp",
    "pow": "POWER", "power": "POWER",
}
_HIDDEN = {"first": {"ignorenulls"}, "last": {"ignorenulls"}, "any_value": {"ignoreNulls"}}
_TOP = {"explode": "col", "explode_outer": "col"}  # Spark's generator output name

_ARRAY_SORT_LAMBDA = (
    "lambdafunction((IF(((namedlambdavariable() IS NULL) AND (namedlambdavariable() IS NULL)), 0, "
    "(IF((namedlambdavariable() IS NULL), 1, (IF((namedlambdavariable() IS NULL), -1, "
    "(IF((namedlambdavariable() < namedlambdavariable()), -1, "
    "(IF((namedlambdavariable() > namedlambdavariable()), 1, 0)))))))))), "
    "namedlambdavariable(), namedlambdavariable())"
)


def _args(*values: Any) -> str:
    return ", ".join(sql_of(v) for v in values)


def _distinct(fn: str) -> Callable[[dict], str]:
    return lambda a: f"{fn}(DISTINCT {_args(*a.values())})"


def _offset_fn(fn: str) -> Callable[[dict], str]:
    return lambda a: f"{fn}({_args(a['c'], a['offset'], a['default'])})"


_CUSTOM: dict[str, Callable[[dict], str]] = {
    "count": lambda a: "count(1)" if _is_star(a["c"]) else f"count({_args(a['c'])})",
    "count_distinct": lambda a: f"count(DISTINCT {_args(a['c'], *a['cols'])})",
    "countDistinct": lambda a: f"count(DISTINCT {_args(a['c'], *a['cols'])})",
    "sum_distinct": _distinct("sum"),
    "sumDistinct": _distinct("sum"),
    "isnull": lambda a: f"({_args(a['c'])} IS NULL)",
    "log": lambda a: (f"ln({_args(a['arg1'])})" if a["arg2"] is None
                      else f"LOG({_args(a['arg1'], a['arg2'])})"),
    "regexp_replace": lambda a: f"regexp_replace({_args(*a.values())}, 1)",
    "position": lambda a: f"position({_args(a['substr'], a['c'], 1 if a['start'] is None else a['start'])})",
    "array_sort": lambda a: f"array_sort({_args(a['c'])}, {_ARRAY_SORT_LAMBDA})",
    "unix_timestamp": lambda a: (
        f"unix_timestamp({_args(a['c'] if a['c'] is not None else current_timestamp(), a['format'])})"
    ),
    "lag": _offset_fn("lag"),
    "lead": _offset_fn("lead"),
}

# Named where they are built (or not Column-valued at all)
_NOT_NAMED = {
    "col", "column", "lit", "when", "expr", "broadcast", "udf", "pandas_udf",
    "transform", "filter", "exists", "forall", "java_datetime_format_to_chrono",
}


def _spark_named(fn: Callable, exported: str) -> Callable:
    sig = _inspect.signature(fn)
    custom = _CUSTOM.get(exported)
    hidden = _HIDDEN.get(exported, set())
    sql_name = _RENAMED.get(exported, exported.upper() if exported in _UPPERCASE else exported)

    @_functools.wraps(fn)
    def named(*args: Any, **kwargs: Any) -> Any:
        out = fn(*args, **kwargs)
        if not isinstance(out, Column):
            return out
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        if custom is not None:
            sql = custom(bound.arguments)
        else:
            shown: list[Any] = []
            for pname, value in bound.arguments.items():
                if pname in hidden:
                    continue
                kind = sig.parameters[pname].kind
                if kind is _inspect.Parameter.VAR_KEYWORD:
                    continue
                values = value if kind is _inspect.Parameter.VAR_POSITIONAL else (value,)
                shown.extend(v for v in values if v is not None)
            sql = f"{sql_name}({_args(*shown)})"
        out = _copy.copy(out)
        out._sql, out._top, out._named = sql, _TOP.get(exported), False
        return out

    return named


def _name_public_functions() -> None:
    namespace = globals()
    for exported, fn in list(namespace.items()):
        if (exported.startswith("_") or exported in _NOT_NAMED
                or not _inspect.isfunction(fn) or fn.__module__ != __name__):
            continue
        namespace[exported] = _spark_named(fn, exported)


_name_public_functions()
