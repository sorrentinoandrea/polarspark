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
    Column, case_column, check_java_regex, col_or_lit, lit_expr, lit_sql, sql_of,
)
from polarspark.sql import types as T


def _c(v: Any) -> pl.Expr:
    """Spark rule for F.* arguments: strings are column names."""
    return col_or_lit(v)


# --- core ---------------------------------------------------------------------

def col(name: str) -> Column:
    if name == "*":
        return Column(pl.len().alias("*"))
    return Column(pl.col(name), sql=name, named=True)


column = col


def lit(v: Any) -> Column:
    if isinstance(v, Column):
        return v
    if isinstance(v, (list, tuple)):
        return Column(pl.lit(pl.Series([list(v)])).first(), sql=lit_sql(v))
    return Column(pl.lit(v), sql=lit_sql(v))


def when(condition: Column, value: Any) -> Column:
    return case_column(pl.when(condition.expr).then(lit_expr(value)),
                       [(condition._sql_text(), sql_of(value))])


def expr(sql: str) -> Column:
    try:
        return Column(pl.sql_expr(sql))
    except Exception as e:  # noqa: BLE001 — always re-raise as loud unsupported
        unsupported(f"F.expr({sql!r}) (polars SQL dialect could not parse it: {e})")
        raise


def coalesce(*cols: Any) -> Column:
    return Column(pl.coalesce([_c(c) for c in cols]))


def isnull(c: Any) -> Column:
    return Column(_c(c).is_null())


def isnan(c: Any) -> Column:
    return Column(_c(c).is_nan().fill_null(False))


def nanvl(c1: Any, c2: Any) -> Column:
    e1 = _c(c1)
    return Column(pl.when(e1.is_nan().fill_null(False)).then(_c(c2)).otherwise(e1))


def nvl(c1: Any, c2: Any) -> Column:
    return Column(pl.coalesce([_c(c1), _c(c2)]))


ifnull = nvl


def nullif(c1: Any, c2: Any) -> Column:
    e1 = _c(c1)
    return Column(pl.when(e1 == _c(c2)).then(pl.lit(None)).otherwise(e1))


def greatest(*cols: Any) -> Column:
    # Spark: NULL only if all inputs NULL; max_horizontal skips nulls — matches
    return Column(pl.max_horizontal([_c(c) for c in cols]))


def least(*cols: Any) -> Column:
    return Column(pl.min_horizontal([_c(c) for c in cols]))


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
    return Column(_c(c).abs())


def sqrt(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).sqrt())


def cbrt(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).sign() * _c(c).cast(pl.Float64).abs() ** (1.0 / 3.0))


def exp(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).exp())


def log(arg1: Any, arg2: Any = None) -> Column:
    if arg2 is None:
        return Column(_c(arg1).cast(pl.Float64).log())
    return Column(_c(arg2).cast(pl.Float64).log(float(arg1)))


ln = lambda c: log(c)  # noqa: E731


def log10(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).log10())


def log2(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).log(2.0))


def log1p(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).log1p())


def pow(c1: Any, c2: Any) -> Column:  # noqa: A001
    return Column(_c(c1).cast(pl.Float64) ** _c(c2).cast(pl.Float64))


power = pow


def _half_up_round(e: pl.Expr, scale: int) -> pl.Expr:
    # Spark rounds HALF_UP; polars round() is banker's for .5 — do it manually
    factor = 10.0 ** scale
    scaled = e.cast(pl.Float64) * factor
    return (scaled.sign() * (scaled.abs() + 0.5).floor()) / factor


def round(c: Any, scale: int = 0) -> Column:  # noqa: A001
    e = _c(c)
    return Column(
        pl.when(e.is_not_null()).then(_half_up_round(e, scale)).otherwise(pl.lit(None))
    )


bround = None  # assigned below to keep banker's rounding explicit


def _bround(c: Any, scale: int = 0) -> Column:
    return Column(_c(c).cast(pl.Float64).round(scale))


bround = _bround


def ceil(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).ceil().cast(pl.Int64))


ceiling = ceil


def floor(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).floor().cast(pl.Int64))


def signum(c: Any) -> Column:
    return Column(_c(c).sign().cast(pl.Float64))


sign = signum


def sin(c): return Column(_c(c).cast(pl.Float64).sin())         # noqa: E704
def cos(c): return Column(_c(c).cast(pl.Float64).cos())         # noqa: E704
def tan(c): return Column(_c(c).cast(pl.Float64).tan())         # noqa: E704
def asin(c): return Column(_c(c).cast(pl.Float64).arcsin())     # noqa: E704
def acos(c): return Column(_c(c).cast(pl.Float64).arccos())     # noqa: E704
def atan(c): return Column(_c(c).cast(pl.Float64).arctan())     # noqa: E704
def sinh(c): return Column(_c(c).cast(pl.Float64).sinh())       # noqa: E704
def cosh(c): return Column(_c(c).cast(pl.Float64).cosh())       # noqa: E704
def tanh(c): return Column(_c(c).cast(pl.Float64).tanh())       # noqa: E704


def atan2(y: Any, x: Any) -> Column:
    return Column(pl.arctan2(_c(y).cast(pl.Float64), _c(x).cast(pl.Float64)))


def degrees(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).degrees())


def radians(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).radians())


def hypot(a: Any, b: Any) -> Column:
    return Column((_c(a).cast(pl.Float64) ** 2 + _c(b).cast(pl.Float64) ** 2).sqrt())


def rand(seed: int | None = None) -> Column:
    unsupported("rand()", "nondeterministic parity with Spark is impossible; "
                          "generate the column with polars directly if you need randomness")
    raise AssertionError("unreachable")


randn = rand


def factorial(c: Any) -> Column:
    e = _c(c).cast(pl.Int64)
    result = pl.lit(1, dtype=pl.Int64)
    for i in range(2, 21):
        result = pl.when(e >= i).then(result * i).otherwise(result)
    return Column(pl.when(e.is_between(0, 20)).then(result).otherwise(pl.lit(None)))


# --- aggregates ------------------------------------------------------------------

def _null_if_empty(agg: pl.Expr, source: pl.Expr) -> pl.Expr:
    """Spark returns NULL for sum/avg-style aggs over zero non-null rows."""
    return pl.when(source.count() > 0).then(agg).otherwise(pl.lit(None))


def sum(c: Any) -> Column:  # noqa: A001
    e = _c(c)
    return Column(_null_if_empty(e.sum(), e), agg=("sum", e))


def sum_distinct(c: Any) -> Column:
    e = _c(c).drop_nulls().unique()
    return Column(_null_if_empty(e.sum(), e))


sumDistinct = sum_distinct


def avg(c: Any) -> Column:
    e = _c(c)
    return Column(e.mean(), agg=("avg", e))


mean = avg


def min(c: Any) -> Column:  # noqa: A001
    e = _c(c)
    return Column(e.min(), agg=("min", e))


def max(c: Any) -> Column:  # noqa: A001
    e = _c(c)
    return Column(e.max(), agg=("max", e))


def count(c: Any) -> Column:
    if isinstance(c, str) and c == "*":
        return Column(pl.len().cast(pl.Int64), agg=("count", pl.lit(1)))
    e = _c(c)
    return Column(e.count().cast(pl.Int64), agg=("count", e))


def count_distinct(c: Any, *cols: Any) -> Column:
    if cols:
        e = pl.struct([_c(c)] + [_c(x) for x in cols])
        keep = pl.all_horizontal([_c(x).is_not_null() for x in (c, *cols)])
        return Column(e.filter(keep).n_unique().cast(pl.Int64))
    return Column(_c(c).drop_nulls().n_unique().cast(pl.Int64))


countDistinct = count_distinct


def approx_count_distinct(c: Any, rsd: float | None = None) -> Column:
    return Column(_c(c).drop_nulls().approx_n_unique().cast(pl.Int64))


approxCountDistinct = approx_count_distinct


def first(c: Any, ignorenulls: bool = False) -> Column:
    e = _c(c)
    if ignorenulls:
        return Column(e.drop_nulls().first())
    return Column(e.first(), agg=("first", e))


def last(c: Any, ignorenulls: bool = False) -> Column:
    e = _c(c)
    if ignorenulls:
        return Column(e.drop_nulls().last())
    return Column(e.last(), agg=("last", e))


def collect_list(c: Any) -> Column:
    return Column(_c(c).drop_nulls().implode())


array_agg = collect_list


def collect_set(c: Any) -> Column:
    return Column(_c(c).drop_nulls().unique().implode())


def stddev(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).std(ddof=1))


stddev_samp = std = stddev


def stddev_pop(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).std(ddof=0))


def variance(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).var(ddof=1))


var_samp = variance


def var_pop(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).var(ddof=0))


def skewness(c: Any) -> Column:
    # Spark uses the population (biased) formula
    return Column(_c(c).cast(pl.Float64).skew(bias=True))


def kurtosis(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).kurtosis(fisher=True, bias=True))


def corr(c1: Any, c2: Any) -> Column:
    return Column(pl.corr(_c(c1).cast(pl.Float64), _c(c2).cast(pl.Float64)))


def covar_samp(c1: Any, c2: Any) -> Column:
    return Column(pl.cov(_c(c1).cast(pl.Float64), _c(c2).cast(pl.Float64), ddof=1))


def covar_pop(c1: Any, c2: Any) -> Column:
    return Column(pl.cov(_c(c1).cast(pl.Float64), _c(c2).cast(pl.Float64), ddof=0))


def median(c: Any) -> Column:
    return Column(_c(c).cast(pl.Float64).median())


def percentile_approx(c: Any, percentage: float, accuracy: int = 10000) -> Column:
    # Approximate on both engines; values can differ within tolerance
    return Column(_c(c).cast(pl.Float64).quantile(percentage, interpolation="lower"))


def product(c: Any) -> Column:
    return Column(_c(c).product())


def mode(c: Any) -> Column:
    return Column(_c(c).drop_nulls().mode().first())


def any_value(c: Any, ignoreNulls: bool = False) -> Column:
    e = _c(c)
    return Column(e.drop_nulls().first() if ignoreNulls else e.first())


def bool_and(c: Any) -> Column:
    return Column(_c(c).drop_nulls().all())


every = bool_and


def bool_or(c: Any) -> Column:
    return Column(_c(c).drop_nulls().any())


some = bool_or


def count_if(c: Any) -> Column:
    e = _c(c)
    return Column(e.filter(e).count().cast(pl.Int64))


# --- strings -----------------------------------------------------------------------

def upper(c: Any) -> Column:
    return Column(_c(c).str.to_uppercase())


def lower(c: Any) -> Column:
    return Column(_c(c).str.to_lowercase())


def initcap(c: Any) -> Column:
    return Column(_c(c).str.to_titlecase())


def length(c: Any) -> Column:
    return Column(_c(c).str.len_chars().cast(pl.Int32))


char_length = character_length = length


def trim(c: Any) -> Column:
    return Column(_c(c).str.strip_chars(" "))


def ltrim(c: Any) -> Column:
    return Column(_c(c).str.strip_chars_start(" "))


def rtrim(c: Any) -> Column:
    return Column(_c(c).str.strip_chars_end(" "))


def lpad(c: Any, len: int, pad: str) -> Column:  # noqa: A002
    e = _c(c)
    if pad == "":
        return Column(e.str.slice(0, len))
    if _b.len(pad) > 1:
        unsupported("lpad with multi-character pad string")
    return Column(e.str.pad_start(len, pad).str.slice(0, len))


def rpad(c: Any, len: int, pad: str) -> Column:  # noqa: A002
    e = _c(c)
    if pad == "":
        return Column(e.str.slice(0, len))
    if _b.len(pad) > 1:
        unsupported("rpad with multi-character pad string")
    return Column(e.str.pad_end(len, pad).str.slice(0, len))


def concat(*cols: Any) -> Column:
    # Spark concat: NULL if any argument is NULL. Also works on arrays — string case here.
    return Column(pl.concat_str([_c(c) for c in cols], ignore_nulls=False))


def concat_ws(sep: str, *cols: Any) -> Column:
    return Column(pl.concat_str([_c(c) for c in cols], separator=sep, ignore_nulls=True))


def format_string(fmt: str, *cols: Any) -> Column:
    # printf-style; map %s/%d/%f family through pl.format is not enough — use struct+map
    if re.search(r"%[^sdf%]", fmt):
        unsupported(f"format_string format {fmt!r}", "only %s %d %f are supported")
    parts, args = [], list(cols)
    pieces = re.split(r"(%[sdf])", fmt)
    exprs: list[pl.Expr | str] = []
    for piece in pieces:
        if piece in ("%s", "%d", "%f"):
            e = _c(args.pop(0))
            if piece == "%d":
                e = e.cast(pl.Int64)
            elif piece == "%f":
                e = e.cast(pl.Float64).round(6).cast(pl.String)
            exprs.append(e)
        elif piece:
            exprs.append(pl.lit(piece.replace("%%", "%")))
    return Column(pl.concat_str(exprs, ignore_nulls=False))


def split(c: Any, pattern: str, limit: int = -1) -> Column:
    if limit != -1:
        unsupported("split with limit", "only limit=-1 is supported")
    if not set(pattern) & set(".[](){}*+?^$|\\"):
        return Column(_c(c).str.split(pattern))
    check_java_regex(pattern)
    unsupported(f"split by regex {pattern!r}", "polars str.split is literal-only; "
                                              "use a literal separator")
    raise AssertionError("unreachable")


def regexp_replace(c: Any, pattern: str, replacement: str) -> Column:
    # Java $1 group refs -> Rust ${1}
    rust_repl = re.sub(r"\$(\d+)", r"${\1}", replacement)
    return Column(_c(c).str.replace_all(check_java_regex(pattern), rust_repl))


def regexp_extract(c: Any, pattern: str, idx: int) -> Column:
    # Spark returns "" when there is no match (not NULL)
    return Column(_c(c).str.extract(check_java_regex(pattern), idx).fill_null(""))


def substring(c: Any, pos: int, len: int) -> Column:  # noqa: A002
    from polarspark.sql.column import _spark_substring
    return Column(_spark_substring(_c(c), pos, len))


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
    return Column(_string_locate(lit_expr(substr), _c(c), pl.lit(1)))


def locate(substr: str, c: Any, pos: int = 1) -> Column:
    return Column(_string_locate(lit_expr(substr), _c(c), lit_expr(pos)))


def position(substr: Any, c: Any, start: Any = None) -> Column:
    # unlike instr and locate, every argument is a column or a column name
    return Column(_string_locate(_c(substr), _c(c), pl.lit(1) if start is None else _c(start)))


def translate(c: Any, matching: str, replace: str) -> Column:
    e = _c(c)
    for i, ch in enumerate(matching):
        target = replace[i] if i < _b.len(replace) else ""
        e = e.str.replace_all(ch, target, literal=True)
    return Column(e)


def repeat(c: Any, n: int) -> Column:
    return Column(pl.concat_str([_c(c)] * n) if n > 0 else pl.lit(""))


def reverse(c: Any) -> Column:
    return Column(_c(c).str.reverse())


def ascii(c: Any) -> Column:  # noqa: A001
    return Column(_c(c).str.slice(0, 1).cast(pl.Binary).bin.encode("hex")
                  .str.to_integer(base=16, strict=False).cast(pl.Int32))


def ltrim_ws(c):  # helper parity, not part of pyspark
    return ltrim(c)


def startswith(c: Any, prefix: Any) -> Column:
    return Column(_c(c).str.starts_with(_c(prefix) if isinstance(prefix, Column) else pl.lit(prefix)))


def endswith(c: Any, suffix: Any) -> Column:
    return Column(_c(c).str.ends_with(_c(suffix) if isinstance(suffix, Column) else pl.lit(suffix)))


def contains(c: Any, inner: Any) -> Column:
    return Column(_c(c).str.contains(_c(inner) if isinstance(inner, Column) else pl.lit(inner), literal=True))


# left and right: n is a column, a column name or an int; '' when n <= 0

def left(c: Any, n: Any) -> Column:
    count = _c(n)
    return Column(pl.when(count.is_not_null())
                  .then(_c(c).str.slice(0, count.clip(lower_bound=0))))


def right(c: Any, n: Any) -> Column:
    return Column(_c(c).str.tail(_c(n).clip(lower_bound=0)))


def octet_length(c: Any) -> Column:
    return Column(_c(c).str.len_bytes().cast(pl.Int32))


def bit_length(c: Any) -> Column:
    return Column((_c(c).str.len_bytes() * 8).cast(pl.Int32))


def base64(c: Any) -> Column:
    return Column(_c(c).cast(pl.Binary).bin.encode("base64"))


def unbase64(c: Any) -> Column:
    return Column(_c(c).cast(pl.Binary).bin.decode("base64"))


def hex(c: Any) -> Column:  # noqa: A001
    return Column(_c(c).cast(pl.Binary).bin.encode("hex").str.to_uppercase())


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
    e = _c(c)
    if format is None:
        return Column(e.str.to_date("%Y-%m-%d", strict=False))
    return Column(e.str.to_date(java_datetime_format_to_chrono(format), strict=False))


def to_timestamp(c: Any, format: str | None = None) -> Column:  # noqa: A002
    e = _c(c)
    if format is None:
        return Column(e.str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False, time_unit="us"))
    return Column(e.str.to_datetime(java_datetime_format_to_chrono(format), strict=False,
                                    time_unit="us"))


def date_format(c: Any, format: str) -> Column:  # noqa: A002
    return Column(_c(c).dt.to_string(java_datetime_format_to_chrono(format)))


def year(c): return Column(_c(c).dt.year().cast(pl.Int32))              # noqa: E704
def quarter(c): return Column(_c(c).dt.quarter().cast(pl.Int32))        # noqa: E704
def month(c): return Column(_c(c).dt.month().cast(pl.Int32))            # noqa: E704
def dayofmonth(c): return Column(_c(c).dt.day().cast(pl.Int32))         # noqa: E704
def dayofyear(c): return Column(_c(c).dt.ordinal_day().cast(pl.Int32))  # noqa: E704
def hour(c): return Column(_c(c).dt.hour().cast(pl.Int32))              # noqa: E704
def minute(c): return Column(_c(c).dt.minute().cast(pl.Int32))          # noqa: E704
def second(c): return Column(_c(c).dt.second().cast(pl.Int32))          # noqa: E704


day = dayofmonth


def dayofweek(c: Any) -> Column:
    # Spark: Sunday=1..Saturday=7; polars weekday(): Monday=1..Sunday=7
    return Column((_c(c).dt.weekday() % 7 + 1).cast(pl.Int32))


def weekday(c: Any) -> Column:
    # Spark weekday(): Monday=0..Sunday=6
    return Column((_c(c).dt.weekday() - 1).cast(pl.Int32))


def weekofyear(c: Any) -> Column:
    return Column(_c(c).dt.week().cast(pl.Int32))


def date_add(c: Any, days: int | Any) -> Column:
    d = lit_expr(days) if not isinstance(days, str) else pl.col(days)
    return Column((_c(c).cast(pl.Date) + pl.duration(days=d)).cast(pl.Date))


dateadd = date_add


def date_sub(c: Any, days: int | Any) -> Column:
    d = lit_expr(days) if not isinstance(days, str) else pl.col(days)
    return Column((_c(c).cast(pl.Date) - pl.duration(days=d)).cast(pl.Date))


def datediff(end: Any, start: Any) -> Column:
    return Column((_c(end).cast(pl.Date) - _c(start).cast(pl.Date)).dt.total_days()
                  .cast(pl.Int32))


date_diff = datediff


def add_months(c: Any, n: int) -> Column:
    return Column(_c(c).cast(pl.Date).dt.offset_by(f"{n}mo"))


def months_between(end: Any, start: Any, roundOff: bool = True) -> Column:
    e, s = _c(end), _c(start)
    months = (e.dt.year() - s.dt.year()) * 12 + (e.dt.month().cast(pl.Int32) - s.dt.month().cast(pl.Int32))
    day_frac = (e.dt.day().cast(pl.Float64) - s.dt.day().cast(pl.Float64)) / 31.0
    result = months.cast(pl.Float64) + day_frac
    return Column(_half_up_round(result, 8) if roundOff else result)


def last_day(c: Any) -> Column:
    return Column(_c(c).cast(pl.Date).dt.month_end())


def trunc(c: Any, format: str) -> Column:  # noqa: A002
    f = format.lower()
    e = _c(c).cast(pl.Date)
    if f in ("year", "yyyy", "yy"):
        return Column(e.dt.truncate("1y"))
    if f in ("month", "mon", "mm"):
        return Column(e.dt.truncate("1mo"))
    if f in ("week",):
        return Column(e.dt.truncate("1w"))
    if f in ("quarter",):
        return Column(e.dt.truncate("1q"))
    unsupported(f"trunc format {format!r}")
    raise AssertionError("unreachable")


def date_trunc(format: str, c: Any) -> Column:  # noqa: A002
    f = format.lower()
    units = {"year": "1y", "yyyy": "1y", "yy": "1y", "quarter": "1q", "month": "1mo",
             "mon": "1mo", "mm": "1mo", "week": "1w", "day": "1d", "dd": "1d",
             "hour": "1h", "minute": "1m", "second": "1s"}
    if f not in units:
        unsupported(f"date_trunc format {format!r}")
    return Column(_c(c).dt.truncate(units[f]))


def next_day(c: Any, dayOfWeek: str) -> Column:
    days = {"mon": 1, "tue": 2, "wed": 3, "thu": 4, "fri": 5, "sat": 6, "sun": 7}
    target = days.get(dayOfWeek.lower()[:3])
    if target is None:
        unsupported(f"next_day day name {dayOfWeek!r}")
    e = _c(c).cast(pl.Date)
    cur = e.dt.weekday()  # Mon=1..Sun=7
    delta = (target - cur - 1) % 7 + 1
    return Column(e + pl.duration(days=delta))


def unix_timestamp(c: Any = None, format: str = "yyyy-MM-dd HH:mm:ss") -> Column:  # noqa: A002
    if c is None:
        import time
        return Column(pl.lit(int(time.time()), dtype=pl.Int64))
    e = _c(c)
    # The parsed value is wall-clock time in the session timezone; anchor it
    # there before taking the epoch (DST overlaps resolve to the earlier
    # offset, like java.time)
    parsed = e.str.to_datetime(java_datetime_format_to_chrono(format), strict=False,
                               time_unit="us")
    return Column(
        parsed.dt.replace_time_zone(_session_tz(), ambiguous="earliest")
        .dt.epoch("s").cast(pl.Int64)
    )


def from_unixtime(c: Any, format: str = "yyyy-MM-dd HH:mm:ss") -> Column:  # noqa: A002
    wall = (
        (_c(c).cast(pl.Int64) * 1_000_000).cast(pl.Datetime("us"))
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(_session_tz())
        .dt.replace_time_zone(None)
    )
    return Column(wall.dt.to_string(java_datetime_format_to_chrono(format)))


def timestamp_seconds(c: Any) -> Column:
    return Column(
        (_c(c).cast(pl.Float64) * 1_000_000).cast(pl.Int64).cast(pl.Datetime("us"))
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(_session_tz())
        .dt.replace_time_zone(None)
    )


def to_utc_timestamp(c: Any, tz: str) -> Column:
    # input is a wall time in `tz`; result is the corresponding UTC wall time
    return Column(
        _c(c).dt.replace_time_zone(tz, ambiguous="earliest")
        .dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    )


def from_utc_timestamp(c: Any, tz: str) -> Column:
    return Column(
        _c(c).dt.replace_time_zone("UTC")
        .dt.convert_time_zone(tz).dt.replace_time_zone(None)
    )


def convert_timezone(sourceTz: Any, targetTz: Any, sourceTs: Any = None) -> Column:
    src = _session_tz() if sourceTz is None else sourceTz
    if isinstance(src, Column) or isinstance(targetTz, Column):
        unsupported("convert_timezone with Column timezone arguments",
                    "pass plain timezone-name strings")
    return Column(
        _c(sourceTs).dt.replace_time_zone(src, ambiguous="earliest")
        .dt.convert_time_zone(targetTz).dt.replace_time_zone(None)
    )


def make_date(y: Any, m: Any, d: Any) -> Column:
    return Column(pl.date(_c(y), _c(m), _c(d)))


# --- arrays -----------------------------------------------------------------------

def array(*cols: Any) -> Column:
    return Column(pl.concat_list([_c(c).implode().list.first() if False else _c(c) for c in cols]))


def array_contains(c: Any, value: Any) -> Column:
    # SQL three-valued logic: true if present; NULL if absent but the array
    # contains a NULL (it *might* match); false otherwise
    e = _c(c)
    has_null = e.list.eval(pl.element().is_null().any()).list.first()
    return Column(
        pl.when(e.is_null()).then(pl.lit(None, dtype=pl.Boolean))
        .when(e.list.contains(lit_expr(value))).then(pl.lit(True))
        .when(has_null).then(pl.lit(None, dtype=pl.Boolean))
        .otherwise(pl.lit(False))
    )


def size(c: Any) -> Column:
    # Spark returns -1 for NULL input (legacy behavior, default config)
    e = _c(c)
    return Column(pl.when(e.is_null()).then(pl.lit(-1)).otherwise(e.list.len()).cast(pl.Int32))


array_size = size


def sort_array(c: Any, asc: bool = True) -> Column:
    return Column(_c(c).list.sort(descending=not asc, nulls_last=not asc))


def array_sort(c: Any) -> Column:
    return Column(_c(c).list.sort(nulls_last=True))


def array_distinct(c: Any) -> Column:
    return Column(_c(c).list.unique(maintain_order=True))


def array_max(c: Any) -> Column:
    return Column(_c(c).list.max())


def array_min(c: Any) -> Column:
    return Column(_c(c).list.min())


def array_join(c: Any, delimiter: str, null_replacement: str | None = None) -> Column:
    e = _c(c)
    if null_replacement is not None:
        e = e.list.eval(pl.element().fill_null(null_replacement))
    else:
        e = e.list.eval(pl.element().drop_nulls())
    return Column(e.list.join(delimiter))


def array_union(a: Any, b: Any) -> Column:
    return Column(pl.concat_list([_c(a), _c(b)]).list.unique(maintain_order=True))


def array_intersect(a: Any, b: Any) -> Column:
    return Column(_c(a).list.set_intersection(_c(b)))


def array_except(a: Any, b: Any) -> Column:
    return Column(_c(a).list.set_difference(_c(b)))


def arrays_overlap(a: Any, b: Any) -> Column:
    return Column(_c(a).list.set_intersection(_c(b)).list.len() > 0)


def array_position(c: Any, value: Any) -> Column:
    # 1-based, 0 if absent (Spark)
    e = _c(c)
    idx = e.list.eval(pl.arg_where(pl.element() == value)).list.first()
    return Column((idx + 1).fill_null(0).cast(pl.Int64))


def array_repeat(c: Any, n: int) -> Column:
    return Column(pl.concat_list([_c(c)] * n))


def element_at(c: Any, index: int) -> Column:
    # Spark arrays are 1-based; negative indexes from the end
    if index == 0:
        raise ValueError("element_at: SQL array indices start at 1")
    pos = index - 1 if index > 0 else index
    return Column(_c(c).list.get(pos, null_on_oob=True))


def get(c: Any, index: int) -> Column:
    return Column(_c(c).list.get(index, null_on_oob=True))


def slice(c: Any, start: int, length: int) -> Column:  # noqa: A001
    pos = start - 1 if start > 0 else start
    return Column(_c(c).list.slice(pos, length))


def flatten(c: Any) -> Column:
    return Column(_c(c).list.eval(pl.element().explode()))


def explode(c: Any) -> Column:
    return Column(_c(c), explode="explode")


def explode_outer(c: Any) -> Column:
    return Column(_c(c), explode="explode_outer")


def posexplode(c: Any) -> Column:
    unsupported("posexplode", "combine explode() with a row index")
    raise AssertionError("unreachable")


def sequence(start: Any, stop: Any, step: Any = None) -> Column:
    return Column(pl.int_ranges(_c(start), _c(stop) + 1,
                                _c(step) if step is not None else 1, dtype=pl.Int64))


def array_remove(c: Any, element: Any) -> Column:
    # Spark: removes elements equal to `element`; NULL elements are kept
    return Column(_c(c).list.eval(
        pl.element().filter(~pl.element().eq_missing(element))
    ))


def array_compact(c: Any) -> Column:
    return Column(_c(c).list.drop_nulls())


# --- higher-order functions (lambdas over array elements) ------------------------
# Spark prints a lambda as lambdafunction(<body>, namedlambdavariable()).

_LAMBDA_VAR = "namedlambdavariable()"


def _lambda_body(f: Callable) -> Column:
    return f(Column(pl.element(), sql=_LAMBDA_VAR))


def _hof(name: str, c: Any, body: Column, raw: pl.Expr) -> Column:
    return Column(raw, sql=f"{name}({sql_of(c)}, lambdafunction({body._sql_text()}, {_LAMBDA_VAR}))")


def transform(c: Any, f: Callable) -> Column:
    """F.transform(col, lambda x: ...) -> polars list.eval."""
    body = _lambda_body(f)
    return _hof("transform", c, body, _c(c).list.eval(body.expr))


def filter(c: Any, f: Callable) -> Column:  # noqa: A001
    body = _lambda_body(f)
    return _hof("filter", c, body, _c(c).list.eval(pl.element().filter(body.expr)))


def exists(c: Any, f: Callable) -> Column:
    body = _lambda_body(f)
    # ignore_nulls=False = Kleene logic, matching Spark's three-valued EXISTS
    return _hof("exists", c, body,
                _c(c).list.eval(body.expr.any(ignore_nulls=False)).list.first())


def forall(c: Any, f: Callable) -> Column:
    body = _lambda_body(f)
    return _hof("forall", c, body,
                _c(c).list.eval(body.expr.all(ignore_nulls=False)).list.first())


# --- structs ----------------------------------------------------------------------

def struct(*cols: Any) -> Column:
    return Column(pl.struct([_c(c) for c in cols]))


def create_map(*cols: Any) -> Column:
    from polarspark.errors import cannot_work
    cannot_work("create_map / MapType", "polars has no map dtype")
    raise AssertionError("unreachable")


map_keys = map_values = map_entries = create_map


# --- window ranking (markers resolved by Window.apply, see window.py) ---------------

class _WindowFunction(Column):
    """A ranking/offset function that only makes sense with .over(window)."""

    def __init__(self, kind: str, args: tuple = ()):
        super().__init__(pl.lit(None))
        self._wf_kind = kind
        self._wf_args = args

    @property
    def expr(self) -> pl.Expr:  # type: ignore[override]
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
    return _WindowFunction("lag", (_c(c), offset, default))


def lead(c: Any, offset: int = 1, default: Any = None) -> Column:
    return _WindowFunction("lead", (_c(c), offset, default))


def nth_value(c: Any, offset: int) -> Column:
    return _WindowFunction("nth_value", (_c(c), offset))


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
            exprs = [_c(c) for c in cols]
            sql = _udf_sql(fn, cols)
            if _b.len(exprs) == 1:
                return Column(exprs[0].map_elements(fn, return_dtype=rt.to_polars()), sql=sql)
            return Column(
                pl.struct(exprs).map_elements(
                    lambda row: fn(*row.values()), return_dtype=rt.to_polars()
                ),
                sql=sql,
            )

        return call

    return wrap(f) if callable(f) else wrap


def pandas_udf(f: Callable | None = None, returnType: Any = None, functionType: Any = None):
    """Series-to-series pandas UDF -> polars map_batches (stays vectorized)."""
    if isinstance(returnType, str):
        returnType = T.parse_type_name(returnType)

    def wrap(fn: Callable):
        rt = returnType or T.StringType()

        def call(*cols: Any) -> Column:
            exprs = [_c(c) for c in cols]

            def run(s: pl.Series) -> pl.Series:
                if _b.len(exprs) == 1:
                    out = fn(s.to_pandas())
                else:
                    frame = s.struct.unnest().to_pandas()
                    out = fn(*(frame[c] for c in frame.columns))
                return pl.from_pandas(out)

            src = exprs[0] if _b.len(exprs) == 1 else pl.struct(exprs)
            return Column(src.map_batches(run, return_dtype=rt.to_polars()),
                          sql=_udf_sql(fn, cols))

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
    "count": lambda a: "count(1)" if a["c"] == "*" else f"count({_args(a['c'])})",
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
