"""Tests for Myli's dependency-free RFC 6902 implementation."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from myli import JsonPatchError, apply_json_patch
from myli._json import canonical_json_dumps, first_json_difference, validate_json_value


def test_add_remove_replace_and_escaped_pointers() -> None:
    original = {
        "title": "Old",
        "elements": [{"id": "one"}],
        "a/b": {"~key": False},
    }

    result = apply_json_patch(
        original,
        [
            {"op": "replace", "path": "/title", "value": "New"},
            {"op": "add", "path": "/elements/-", "value": {"id": "two"}},
            {"op": "remove", "path": "/elements/0"},
            {"op": "replace", "path": "/a~1b/~0key", "value": True},
        ],
    )

    assert result == {
        "title": "New",
        "elements": [{"id": "two"}],
        "a/b": {"~key": True},
    }
    assert original == {
        "title": "Old",
        "elements": [{"id": "one"}],
        "a/b": {"~key": False},
    }


def test_move_copy_and_test_follow_rfc_operation_order() -> None:
    result = apply_json_patch(
        {"items": ["a", "b", "c"], "meta": {}},
        [
            {"op": "test", "path": "/items/1", "value": "b"},
            {"op": "move", "from": "/items/0", "path": "/items/2"},
            {"op": "copy", "from": "/items/0", "path": "/meta/first"},
        ],
    )

    assert result == {"items": ["b", "c", "a"], "meta": {"first": "b"}}


def test_root_replacement_is_supported() -> None:
    assert apply_json_patch(
        {"old": True},
        [{"op": "replace", "path": "", "value": {"new": True}}],
    ) == {"new": True}


def test_unrecognized_operation_members_are_ignored_per_rfc_6902() -> None:
    assert apply_json_patch(
        {"title": "Old"},
        [
            {
                "op": "replace",
                "path": "/title",
                "value": "New",
                "comment": "ignored extension member",
            }
        ],
    ) == {"title": "New"}


def test_failed_test_and_invalid_array_indexes_are_rejected() -> None:
    with pytest.raises(JsonPatchError, match="test did not match"):
        apply_json_patch(
            {"enabled": True},
            [{"op": "test", "path": "/enabled", "value": 1}],
        )

    with pytest.raises(JsonPatchError, match="array index '01'"):
        apply_json_patch(
            {"items": ["a"]},
            [{"op": "remove", "path": "/items/01"}],
        )


def test_move_cannot_target_its_own_child() -> None:
    with pytest.raises(JsonPatchError, match="cannot be a child"):
        apply_json_patch(
            {"node": {"child": {}}},
            [{"op": "move", "from": "/node", "path": "/node/child/moved"}],
        )


def test_patch_operation_count_is_unlimited_by_default() -> None:
    patch = [{"op": "replace", "path": "/value", "value": index} for index in range(1_001)]

    assert apply_json_patch({"value": 0}, patch) == {"value": 1_000}


def test_copy_expansion_is_rejected_at_the_exact_intermediate_operation() -> None:
    patch = [
        {"op": "copy", "from": "/a", "path": "/b"},
        {"op": "copy", "from": "", "path": "/c"},
        {"op": "remove", "path": "/c"},
    ]

    with pytest.raises(JsonPatchError, match=r"Patch operation 1 is invalid: resulting document exceeds"):
        apply_json_patch({"a": "x" * 60}, patch, max_document_bytes=160)


def test_replace_and_move_enforce_exact_document_byte_limit() -> None:
    result = apply_json_patch(
        {"a": "x" * 40, "b": "y" * 40},
        [
            {"op": "replace", "path": "/a", "value": "z" * 40},
            {"op": "replace", "path": "/b", "value": "w" * 40},
        ],
        max_document_bytes=120,
    )
    assert result == {"a": "z" * 40, "b": "w" * 40}

    with pytest.raises(JsonPatchError, match="resulting document exceeds"):
        apply_json_patch(
            {"a": "1"},
            [{"op": "move", "from": "/a", "path": "/" + "k" * 50}],
            max_document_bytes=40,
        )


def test_json_helpers_preserve_exact_scalar_and_custom_mapping_semantics() -> None:
    assert first_json_difference({"n": 1}, {"n": 1.0}) == "/n"
    assert first_json_difference({"n": True}, {"n": 1}) == "/n"
    assert first_json_difference({"n": 0.0}, {"n": -0.0}) == "/n"
    assert first_json_difference({"n": 1.5, "s": "ok"}, {"n": 1.5, "s": "ok"}) is None
    assert canonical_json_dumps(MappingProxyType({"b": 1, "a": MappingProxyType({"d": 4, "c": 3})})) == (
        '{"a":{"c":3,"d":4},"b":1}'
    )
    with pytest.raises(ValueError, match=r"\$/a~1b/0 contains a non-finite number"):
        validate_json_value({"a/b": [float("nan")]})
