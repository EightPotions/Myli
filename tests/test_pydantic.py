"""Tests for PydanticDesignSpec round-trip and validation behavior."""

from __future__ import annotations

import asyncio
import json

import pytest

from myli import (
    DesignSpec,
    FunctionRenderer,
    ModelRequest,
    ModelResponse,
    Myli,
    RenderedArtifact,
    ToolCall,
)
from myli.integrations.pydantic import PydanticDesignSpec


pydantic = pytest.importorskip("pydantic")


class LayoutBox(pydantic.BaseModel):
    x: float
    y: float
    opacity: float
    z_index: int


def test_pydantic_design_spec_accepts_exact_json_integers_for_float_fields() -> None:
    spec = PydanticDesignSpec(name="box", model_type=LayoutBox)

    validated = spec.validate_candidate({"x": 10, "y": 0, "opacity": 1, "z_index": 2})
    assert validated == LayoutBox(x=10.0, y=0.0, opacity=1.0, z_index=2)

    negative = spec.validate_candidate({"x": -25, "y": 12.5, "opacity": 0.5, "z_index": 0})
    assert negative == LayoutBox(x=-25.0, y=12.5, opacity=0.5, z_index=0)


def test_pydantic_design_spec_rejects_precision_loss_type_mismatches_and_extra_fields() -> None:
    spec = PydanticDesignSpec(name="box", model_type=LayoutBox)

    # Precision-losing integer (> 2**53) must still fail round-trip check.
    with pytest.raises(ValueError, match=r"round-trip without normalization.*'/x'"):
        spec.validate_candidate({"x": 2**53 + 1, "y": 0, "opacity": 1, "z_index": 1})

    # Float passed to an integer field must fail strict validation.
    with pytest.raises(Exception):
        spec.validate_candidate({"x": 10, "y": 0, "opacity": 1, "z_index": 1.0})

    # Booleans must never be coerced into int or float.
    with pytest.raises(Exception):
        spec.validate_candidate({"x": True, "y": 0, "opacity": 1, "z_index": 1})

    # Unknown extra fields dropped by Pydantic default extra="ignore" are caught by round-trip check.
    with pytest.raises(ValueError, match=r"round-trip without normalization.*'/extra'"):
        spec.validate_candidate({"x": 10, "y": 0, "opacity": 1, "z_index": 1, "extra": "nope"})

    # Core DesignSpec keeps exact int vs float checking by default.
    strict_spec = DesignSpec[dict](
        name="raw",
        schema={"type": "object", "properties": {"x": {"type": "number"}}, "required": ["x"]},
        validator=lambda value: {"x": float(value["x"])},
        serializer=lambda value: value,
    )
    with pytest.raises(ValueError, match=r"round-trip without normalization.*'/x'"):
        strict_spec.validate_candidate({"x": 10})


def test_pydantic_design_spec_runs_end_to_end_with_integer_patch_values_and_policy() -> None:
    spec = PydanticDesignSpec(name="box", model_type=LayoutBox)
    responses = iter(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="r1",
                        name="render_design",
                        arguments={
                            "patch": [
                                {"op": "replace", "path": "/x", "value": 100},
                                {"op": "replace", "path": "/opacity", "value": 1},
                            ]
                        },
                    ),
                )
            ),
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "Moved box to x=100.",
                        "patch": [
                            {"op": "replace", "path": "/x", "value": 100},
                            {"op": "replace", "path": "/opacity", "value": 1},
                        ],
                        "selected_render_ref": "render:1",
                    }
                )
            ),
        ]
    )

    class StubMain:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            del request
            return next(responses)

    async def render(design: LayoutBox) -> RenderedArtifact:
        assert design.x == 100.0
        return RenderedArtifact(b"png-bytes", "image/png")

    def require_opaque_range(candidate: LayoutBox, current: LayoutBox, context) -> None:
        del current, context
        if not 0.0 <= candidate.opacity <= 1.0:
            raise ValueError("opacity out of range")

    harness = Myli(
        design_spec=spec,
        main_model=StubMain(),
        renderer=FunctionRenderer(render),
        candidate_policies=[require_opaque_range],
    )
    result = asyncio.run(
        harness.run(
            request="Move box to x=100 and full opacity.",
            design=LayoutBox(x=10.5, y=20.0, opacity=0.5, z_index=1),
            can_edit=True,
        )
    )

    assert result.changed is True
    assert result.design == LayoutBox(x=100.0, y=20.0, opacity=1.0, z_index=1)
    assert result.selected_render_ref == "render:1"
