"""Strict JSON helpers shared by Myli's trust boundaries."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any, NoReturn


def strict_json_loads(value: str) -> Any:
    """Parse JSON while rejecting JavaScript-style non-finite constants."""

    parsed = json.loads(value, parse_constant=_reject_non_finite_constant)
    validate_json_value(parsed)
    return parsed


def validate_json_value(value: Any, *, path: str = "$") -> None:
    """Require values that can be represented by interoperable JSON."""

    _validate_json_value(value, base_path=path, segments=[], ancestors=set())


def canonical_json_value(value: Any) -> Any:
    """Return an isolated JSON value with every object ordered by key."""

    validate_json_value(value)
    return _canonical_json_value(value)


def canonical_json_dumps(value: Any) -> str:
    """Serialize strict JSON with stable object ordering and no whitespace."""

    has_custom_mapping = _validate_json_value(value, base_path="$", segments=[], ancestors=set())
    target = _canonical_json_value(value) if has_custom_mapping else value
    return json.dumps(
        target,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )


def first_json_difference(
    left: Any,
    right: Any,
    *,
    pointer: str = "",
    allow_int_to_float: bool = False,
) -> str | None:
    """Return the first RFC 6901 pointer where two JSON values differ."""

    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left).union(right)):
            child_pointer = f"{pointer}/{_pointer_token(key)}"
            if key not in left or key not in right:
                return child_pointer
            difference = first_json_difference(
                left[key],
                right[key],
                pointer=child_pointer,
                allow_int_to_float=allow_int_to_float,
            )
            if difference is not None:
                return difference
        return None

    if isinstance(left, list) and isinstance(right, list):
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            child_pointer = f"{pointer}/{index}"
            difference = first_json_difference(
                left_item,
                right_item,
                pointer=child_pointer,
                allow_int_to_float=allow_int_to_float,
            )
            if difference is not None:
                return difference
        if len(left) != len(right):
            return f"{pointer}/{min(len(left), len(right))}"
        return None

    if isinstance(left, (Mapping, list)) or isinstance(right, (Mapping, list)):
        return pointer

    if _same_json_scalar(left, right, allow_int_to_float=allow_int_to_float):
        return None
    return pointer


def _same_json_scalar(left: Any, right: Any, *, allow_int_to_float: bool = False) -> bool:
    if (
        allow_int_to_float
        and type(left) is int
        and type(right) is float
        and math.isfinite(right)
        and right.is_integer()
        and int(right) == left
        and (left != 0 or math.copysign(1.0, right) > 0)
    ):
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, float):
        if not math.isfinite(left) or not math.isfinite(right):
            raise ValueError("Non-finite number is not valid JSON.")
        return left == right and math.copysign(1.0, left) == math.copysign(1.0, right)
    if left is None or isinstance(left, (str, bool, int)):
        return left == right
    return json.dumps(
        left,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ) == json.dumps(
        right,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _format_path(base_path: str, segments: list[str | int]) -> str:
    if not segments:
        return base_path
    parts = [base_path]
    for segment in segments:
        parts.append(str(segment) if isinstance(segment, int) else _pointer_token(segment))
    return "/".join(parts)


def _validate_json_value(
    value: Any,
    *,
    base_path: str,
    segments: list[str | int],
    ancestors: set[int],
) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return False
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{_format_path(base_path, segments)} contains a non-finite number.")
        return False

    if isinstance(value, Mapping):
        identity = id(value)
        if identity in ancestors:
            raise ValueError(f"{_format_path(base_path, segments)} contains a circular reference.")
        has_custom_mapping = type(value) is not dict
        ancestors.add(identity)
        try:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"{_format_path(base_path, segments)} contains a non-string object key.")
                segments.append(key)
                try:
                    if _validate_json_value(
                        item,
                        base_path=base_path,
                        segments=segments,
                        ancestors=ancestors,
                    ):
                        has_custom_mapping = True
                finally:
                    segments.pop()
        finally:
            ancestors.remove(identity)
        return has_custom_mapping

    if isinstance(value, list):
        identity = id(value)
        if identity in ancestors:
            raise ValueError(f"{_format_path(base_path, segments)} contains a circular reference.")
        has_custom_mapping = False
        ancestors.add(identity)
        try:
            for index, item in enumerate(value):
                segments.append(index)
                try:
                    if _validate_json_value(
                        item,
                        base_path=base_path,
                        segments=segments,
                        ancestors=ancestors,
                    ):
                        has_custom_mapping = True
                finally:
                    segments.pop()
        finally:
            ancestors.remove(identity)
        return has_custom_mapping

    raise TypeError(f"{_format_path(base_path, segments)} contains unsupported JSON value {type(value).__name__}.")


def _reject_non_finite_constant(value: str) -> NoReturn:
    raise ValueError(f"Non-finite number {value} is not valid JSON.")


def _canonical_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _canonical_json_value(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_canonical_json_value(item) for item in value]
    return value


def _pointer_token(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")
