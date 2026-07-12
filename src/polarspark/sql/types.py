"""Spark SQL type system mapped to polars dtypes.

MapType is representable in Spark but has no polars equivalent — it raises
PolarsparkCannotWorkError at conversion time (see UNSUPPORTED.md).
"""

from __future__ import annotations

import re
from typing import Any, Iterator

import polars as pl

from polarspark.errors import cannot_work, unsupported

__all__ = [
    "DataType", "NullType", "StringType", "BinaryType", "BooleanType",
    "DateType", "TimestampType", "TimestampNTZType", "DecimalType", "DoubleType",
    "FloatType", "ByteType", "ShortType", "IntegerType", "LongType",
    "ArrayType", "MapType", "StructField", "StructType", "Row",
]


class DataType:
    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    def __eq__(self, other: Any) -> bool:
        return type(self) is type(other)

    def __hash__(self) -> int:
        return hash(type(self).__name__)

    def simpleString(self) -> str:
        return _SIMPLE_NAMES[type(self)]

    def to_polars(self) -> pl.DataType:
        return _TO_POLARS[type(self)]


class NullType(DataType): ...
class StringType(DataType): ...
class BinaryType(DataType): ...
class BooleanType(DataType): ...
class DateType(DataType): ...


class TimestampType(DataType):
    """Session-timezone-relative timestamp (Spark's TIMESTAMP)."""


class TimestampNTZType(DataType): ...
class DoubleType(DataType): ...
class FloatType(DataType): ...
class ByteType(DataType): ...
class ShortType(DataType): ...
class IntegerType(DataType): ...
class LongType(DataType): ...


class DecimalType(DataType):
    def __init__(self, precision: int = 10, scale: int = 0):
        self.precision, self.scale = precision, scale

    def __repr__(self) -> str:
        return f"DecimalType({self.precision},{self.scale})"

    def __eq__(self, other: Any) -> bool:
        return (
            isinstance(other, DecimalType)
            and (self.precision, self.scale) == (other.precision, other.scale)
        )

    def __hash__(self) -> int:
        return hash(("decimal", self.precision, self.scale))

    def simpleString(self) -> str:
        return f"decimal({self.precision},{self.scale})"

    def to_polars(self) -> pl.DataType:
        return pl.Decimal(self.precision, self.scale)


class ArrayType(DataType):
    def __init__(self, elementType: DataType, containsNull: bool = True):
        self.elementType, self.containsNull = elementType, containsNull

    def __repr__(self) -> str:
        return f"ArrayType({self.elementType!r})"

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, ArrayType) and self.elementType == other.elementType

    def __hash__(self) -> int:
        return hash(("array", self.elementType))

    def simpleString(self) -> str:
        return f"array<{self.elementType.simpleString()}>"

    def to_polars(self) -> pl.DataType:
        return pl.List(self.elementType.to_polars())


class MapType(DataType):
    def __init__(self, keyType: DataType, valueType: DataType, valueContainsNull: bool = True):
        self.keyType, self.valueType = keyType, valueType

    def to_polars(self) -> pl.DataType:
        cannot_work(
            "MapType",
            "polars has no map dtype; restructure as ArrayType(StructType([key, value])) "
            "or as a struct with fixed fields",
        )
        raise AssertionError("unreachable")

    def simpleString(self) -> str:
        return f"map<{self.keyType.simpleString()},{self.valueType.simpleString()}>"


class StructField:
    def __init__(self, name: str, dataType: DataType, nullable: bool = True, metadata=None):
        self.name, self.dataType, self.nullable = name, dataType, nullable
        self.metadata = metadata or {}

    def __repr__(self) -> str:
        return f"StructField('{self.name}', {self.dataType!r}, {self.nullable})"

    def __eq__(self, other: Any) -> bool:
        return (
            isinstance(other, StructField)
            and (self.name, self.dataType) == (other.name, other.dataType)
        )


class StructType(DataType):
    def __init__(self, fields: list[StructField] | None = None):
        self.fields = fields or []

    def add(self, field: str | StructField, data_type: DataType | None = None,
            nullable: bool = True) -> "StructType":
        if isinstance(field, StructField):
            self.fields.append(field)
        else:
            assert data_type is not None
            self.fields.append(StructField(field, data_type, nullable))
        return self

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.fields]

    fieldNames = lambda self: self.names  # noqa: E731

    def __iter__(self) -> Iterator[StructField]:
        return iter(self.fields)

    def __len__(self) -> int:
        return len(self.fields)

    def __getitem__(self, key: str | int) -> StructField:
        if isinstance(key, int):
            return self.fields[key]
        for f in self.fields:
            if f.name == key:
                return f
        raise KeyError(key)

    def __repr__(self) -> str:
        return f"StructType([{', '.join(repr(f) for f in self.fields)}])"

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, StructType) and self.fields == other.fields

    def simpleString(self) -> str:
        inner = ",".join(f"{f.name}:{f.dataType.simpleString()}" for f in self.fields)
        return f"struct<{inner}>"

    def to_polars(self) -> pl.DataType:
        # As a nested dtype (struct column)
        return pl.Struct({f.name: f.dataType.to_polars() for f in self.fields})

    def to_polars_schema(self) -> dict[str, pl.DataType]:
        return {f.name: f.dataType.to_polars() for f in self.fields}


_TO_POLARS: dict[type, pl.DataType] = {
    NullType: pl.Null(),
    StringType: pl.String(),
    BinaryType: pl.Binary(),
    BooleanType: pl.Boolean(),
    DateType: pl.Date(),
    TimestampType: pl.Datetime("us"),      # tz attached by the session at runtime
    TimestampNTZType: pl.Datetime("us"),
    DoubleType: pl.Float64(),
    FloatType: pl.Float32(),
    ByteType: pl.Int8(),
    ShortType: pl.Int16(),
    IntegerType: pl.Int32(),
    LongType: pl.Int64(),
}

_SIMPLE_NAMES: dict[type, str] = {
    NullType: "void", StringType: "string", BinaryType: "binary",
    BooleanType: "boolean", DateType: "date", TimestampType: "timestamp",
    TimestampNTZType: "timestamp_ntz", DoubleType: "double", FloatType: "float",
    ByteType: "tinyint", ShortType: "smallint", IntegerType: "int", LongType: "bigint",
}


def from_polars(dtype: pl.DataType) -> DataType:
    """polars dtype -> Spark DataType (for df.schema / df.dtypes)."""
    base = dtype.base_type()
    simple = {
        pl.Null: NullType, pl.String: StringType, pl.Binary: BinaryType,
        pl.Boolean: BooleanType, pl.Date: DateType,
        pl.Float64: DoubleType, pl.Float32: FloatType,
        pl.Int8: ByteType, pl.Int16: ShortType, pl.Int32: IntegerType, pl.Int64: LongType,
        # polars prefers unsigned in some ops (e.g. count) — surface as next-wider Spark int
        pl.UInt8: ShortType, pl.UInt16: IntegerType, pl.UInt32: LongType, pl.UInt64: LongType,
    }
    if base in simple:
        return simple[base]()
    if base == pl.Datetime:
        # polarspark's model: TimestampType is a NAIVE datetime holding
        # session-timezone wall-clock time (see UNSUPPORTED.md), so naive maps
        # to TimestampType. The NTZ distinction is not preserved.
        return TimestampType()
    if base == pl.Decimal:
        return DecimalType(dtype.precision or 38, dtype.scale or 0)  # type: ignore[attr-defined]
    if base in (pl.List, pl.Array):
        return ArrayType(from_polars(dtype.inner))  # type: ignore[attr-defined]
    if base == pl.Struct:
        return StructType([StructField(f.name, from_polars(f.dtype)) for f in dtype.fields])  # type: ignore[attr-defined]
    unsupported(f"polars dtype {dtype} has no Spark mapping")
    raise AssertionError("unreachable")


# --- DDL schema strings ("a INT, b STRING") and cast-target names -------------

_DDL_NAMES: dict[str, DataType] = {
    "string": StringType(), "str": StringType(),
    "boolean": BooleanType(), "bool": BooleanType(),
    "tinyint": ByteType(), "byte": ByteType(),
    "smallint": ShortType(), "short": ShortType(),
    "int": IntegerType(), "integer": IntegerType(),
    "bigint": LongType(), "long": LongType(),
    "float": FloatType(), "real": FloatType(),
    "double": DoubleType(),
    "date": DateType(),
    "timestamp": TimestampType(),
    "timestamp_ntz": TimestampNTZType(),
    "binary": BinaryType(),
    "void": NullType(),
    "decimal": DecimalType(10, 0), "dec": DecimalType(10, 0), "numeric": DecimalType(10, 0),
}


def parse_type_name(name: str) -> DataType:
    """Parse a single type name as accepted by cast() and DDL strings."""
    s = name.strip().lower()
    if s in _DDL_NAMES:
        return _DDL_NAMES[s]
    m = re.fullmatch(r"decimal\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", s)
    if m:
        return DecimalType(int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"array\s*<(.+)>", s)
    if m:
        return ArrayType(parse_type_name(m.group(1)))
    if s.startswith(("map<", "map ")):
        cannot_work("MapType (in DDL string)", "polars has no map dtype")
    if s.startswith("struct<"):
        unsupported("struct<...> in DDL strings", "pass a StructType instead")
    raise ValueError(f"polarspark: cannot parse type name {name!r}")


def parse_ddl_schema(ddl: str) -> StructType:
    """Parse 'a INT, b STRING' / 'a: int, b: string' DDL into a StructType.

    Nested angle-bracket types are handled by splitting on top-level commas only.
    """
    fields: list[StructField] = []
    for part in _split_top_level(ddl):
        part = part.strip()
        if not part:
            continue
        if ":" in part and "<" not in part.split(":")[0]:
            name, _, tname = part.partition(":")
        else:
            bits = part.split(None, 1)
            if len(bits) != 2:
                raise ValueError(f"polarspark: cannot parse DDL field {part!r}")
            name, tname = bits
        fields.append(StructField(name.strip(), parse_type_name(tname)))
    return StructType(fields)


def _split_top_level(s: str) -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


# --- Row ----------------------------------------------------------------------


class Row(tuple):
    """pyspark.sql.Row: a tuple with named-field access."""

    _fields: tuple[str, ...]

    def __new__(cls, *args: Any, **kwargs: Any):
        if args and kwargs:
            raise ValueError("Row: use either positional or keyword arguments, not both")
        if kwargs:
            row = super().__new__(cls, kwargs.values())
            row._fields = tuple(kwargs.keys())
            return row
        row = super().__new__(cls, args)
        row._fields = ()
        return row

    @classmethod
    def _make(cls, fields: tuple[str, ...], values: tuple) -> "Row":
        row = tuple.__new__(cls, values)
        row._fields = fields
        return row

    def __getattr__(self, name: str) -> Any:
        try:
            return self[self._fields.index(name)]
        except (ValueError, IndexError):
            raise AttributeError(name) from None

    def __getitem__(self, key):  # type: ignore[override]
        if isinstance(key, str):
            return tuple.__getitem__(self, self._fields.index(key))
        return tuple.__getitem__(self, key)

    def asDict(self, recursive: bool = False) -> dict[str, Any]:
        return dict(zip(self._fields, self))

    def __repr__(self) -> str:
        if self._fields:
            body = ", ".join(f"{k}={v!r}" for k, v in zip(self._fields, self))
            return f"Row({body})"
        return f"Row({', '.join(repr(v) for v in self)})"

    # tuple equality is inherited: Row(a=1) == Row(b=1) matches pyspark's value semantics
