"""Model-facing prompts and JSON schemas."""

from __future__ import annotations

from typing import Any

from ..contracts import (
    TDesign,
    ToolDefinition,
)
from ._types import (
    COMMIT_RENDER_TOOL_NAME,
    INSPECT_ASSET_TOOL_NAME,
    RENDER_TOOL_NAME,
    RETRIEVE_EVIDENCE_TOOL_NAME,
    REVIEW_RENDER_TOOL_NAME,
    VIEW_ARTIFACT_TOOL_NAME,
    _RunState,
)


class SchemaMixin:
    def _build_tool_definitions(self) -> tuple[ToolDefinition, ...]:
        definitions: list[ToolDefinition] = []
        if self.renderer is not None:
            inline_review = self.vision_model is not None and self.auto_review_renders
            render_properties: dict[str, Any] = {
                "base_render_ref": {"type": "string", "minLength": 1},
                "patch": self._json_patch_schema(),
                "page_numbers": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 1},
                    "minItems": 1,
                    "maxItems": 4,
                    "uniqueItems": True,
                },
            }
            if inline_review:
                render_properties["review"] = {
                    "type": "boolean",
                    "description": (
                        "Whether to run independent visual review immediately (default true). "
                        "Set false to preview a render without invoking the vision model."
                    ),
                }
                render_properties["questions"] = self._vision_questions_schema()
                render_properties["intent"] = self._review_intent_schema()
                render_properties["compare_with_render_ref"] = {"type": "string", "minLength": 1}
                render_properties["reference_artifact_id"] = {"type": "string", "minLength": 1}
                if self.render_review_reasoning_level == "auto":
                    render_properties["reasoning_level"] = self._reasoning_level_schema()
                render_description = (
                    "Render a validated current or proposed design and optionally receive "
                    "visual feedback. Patch is relative to the current design unless "
                    "base_render_ref selects a previously rendered candidate. Set review=false "
                    "to preview a render without paying for a vision request. "
                    "Optionally provide intent, questions, compare_with_render_ref, or "
                    "reference_artifact_id for targeted visual review. "
                    "When supported by the renderer, page_numbers selects one or more "
                    "1-based pages to render. A successful call returns a render_ref that "
                    "you can select directly via selected_render_ref in the final response "
                    "(with patch null) or via commit_render without rendering again."
                )
            else:
                render_description = (
                    "Render a validated current or proposed design"
                    + (
                        " and return the rendered image(s) directly in the tool result."
                        if self.include_rendered_artifacts_in_main_context
                        else " without running visual review."
                    )
                    + " Patch is relative to the current design unless base_render_ref "
                    "selects a previously rendered candidate. When supported by the renderer, "
                    "page_numbers selects one or more 1-based pages to render. A successful "
                    "call returns a render_ref that you can"
                    + (" inspect further with view_artifact," if self.enable_view_artifact is not False else "")
                    + (" review with review_render," if self.vision_model is not None else "")
                    + " or select directly via selected_render_ref in the final response "
                    "(with patch null) or via commit_render without rendering again."
                )
            definitions.append(
                ToolDefinition(
                    name=RENDER_TOOL_NAME,
                    description=render_description,
                    input_schema={
                        "type": "object",
                        "properties": render_properties,
                        "required": ["patch"],
                        "additionalProperties": False,
                    },
                )
            )
            if self.vision_model is not None:
                review_properties: dict[str, Any] = {
                    "render_ref": {"type": "string", "minLength": 1},
                    "questions": self._vision_questions_schema(),
                    "intent": self._review_intent_schema(),
                    "compare_with_render_ref": {"type": "string", "minLength": 1},
                    "reference_artifact_id": {"type": "string", "minLength": 1},
                }
                if self.render_review_reasoning_level == "auto":
                    review_properties["reasoning_level"] = self._reasoning_level_schema()
                definitions.append(
                    ToolDefinition(
                        name=REVIEW_RENDER_TOOL_NAME,
                        description=(
                            "Run an independent visual review on an already-rendered candidate "
                            "identified by render_ref without rendering again. Optionally pass "
                            "intent, open questions, compare_with_render_ref (before/after), "
                            "or reference_artifact_id (reference comparison)."
                        ),
                        input_schema={
                            "type": "object",
                            "properties": review_properties,
                            "required": ["render_ref"],
                            "additionalProperties": False,
                        },
                    )
                )
            definitions.append(
                ToolDefinition(
                    name=COMMIT_RENDER_TOOL_NAME,
                    description=(
                        "Select a previously successful render as the final proposal without "
                        "running the renderer or visual review again. This does not persist the "
                        "document. After committing, prefer a null final patch."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "render_ref": {"type": "string", "minLength": 1},
                        },
                        "required": ["render_ref"],
                        "additionalProperties": False,
                    },
                )
            )
        for tool_name in sorted(self._search_providers):
            provider = self._search_providers[tool_name]
            definitions.append(
                ToolDefinition(
                    name=tool_name,
                    description=provider.description,
                    input_schema={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "minLength": 1},
                            "limit": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": self.limits.max_search_results,
                            },
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                )
            )
        if self._search_providers and self.vision_model is not None:
            inspect_properties: dict[str, Any] = {
                "asset_ref": {"type": "string", "minLength": 1},
                "questions": self._vision_questions_schema(),
            }
            if self.asset_inspection_reasoning_level == "auto":
                inspect_properties["reasoning_level"] = self._reasoning_level_schema()
            definitions.append(
                ToolDefinition(
                    name=INSPECT_ASSET_TOOL_NAME,
                    description=(
                        "Lazily resolve and visually inspect a discovered asset preview. "
                        "Optionally ask one or more open questions about the preview."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": inspect_properties,
                        "required": ["asset_ref"],
                        "additionalProperties": False,
                    },
                )
            )
        if self.enable_view_artifact is not False:
            view_properties: dict[str, Any] = {
                "render_ref": {"type": "string", "minLength": 1},
                "page_number": {"type": "integer", "minimum": 1},
                "input_artifact_id": {"type": "string", "minLength": 1},
                "asset_ref": {"type": "string", "minLength": 1},
                "detail": {
                    "type": "string",
                    "enum": ["auto", "low", "high", "original"],
                    "description": "Requested visual detail level (default high).",
                },
            }
            if self.image_cropper is not None:
                view_properties["crop"] = {
                    "type": "object",
                    "description": "Normalized [0, 1] bounding box to zoom into.",
                    "properties": {
                        "x": {"type": "number", "minimum": 0, "maximum": 1},
                        "y": {"type": "number", "minimum": 0, "maximum": 1},
                        "width": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                        "height": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                    },
                    "required": ["x", "y", "width", "height"],
                    "additionalProperties": False,
                }
            definitions.append(
                ToolDefinition(
                    name=VIEW_ARTIFACT_TOOL_NAME,
                    description=(
                        "Inspect a run-scoped visual artifact directly in your own context. "
                        "Provide exactly one of render_ref (with optional page_number), "
                        "input_artifact_id, or asset_ref, plus optional detail"
                        + (" and normalized crop region." if self.image_cropper is not None else ".")
                    ),
                    input_schema={
                        "type": "object",
                        "properties": view_properties,
                        "additionalProperties": False,
                    },
                )
            )
        if self._compact_visual_context or any(config.model_view is not None for config in self._tools.values()):
            definitions.append(
                ToolDefinition(
                    name=RETRIEVE_EVIDENCE_TOOL_NAME,
                    description=(
                        "Retrieve omitted data from compacted or projected tool evidence. Use only "
                        "an exact evidence_ref returned in this run. Omit json_pointer to "
                        "retrieve the complete result, or provide an RFC 6901 JSON Pointer "
                        "to retrieve one bounded subtree."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "evidence_ref": {"type": "string", "minLength": 1},
                            "json_pointer": {
                                "type": "string",
                                "maxLength": self.limits.max_evidence_pointer_chars,
                            },
                        },
                        "required": ["evidence_ref"],
                        "additionalProperties": False,
                    },
                )
            )
        for tool_name in sorted(self._tools):
            config = self._tools[tool_name]
            definitions.append(
                ToolDefinition(
                    name=config.tool.name,
                    description=config.tool.description,
                    input_schema=config.input_schema,
                )
            )
        return tuple(definitions)

    def _tool_definitions_for(
        self,
        state: _RunState[TDesign],
    ) -> tuple[ToolDefinition, ...]:
        result: list[ToolDefinition] = []
        for definition in self._tool_definitions:
            if (
                definition.name == REVIEW_RENDER_TOOL_NAME
                and self.auto_review_renders
                and not self.stable_tool_definitions
                and not state.has_unreviewed_render
            ):
                continue
            if definition.name == VIEW_ARTIFACT_TOOL_NAME and not self._view_artifact_available(state):
                continue
            if not (
                definition.name != RETRIEVE_EVIDENCE_TOOL_NAME
                or self.stable_tool_definitions
                or state.compacted_render_context
                or any(
                    outcome.evidence_ref is not None
                    and outcome.tool_name not in {RENDER_TOOL_NAME, REVIEW_RENDER_TOOL_NAME, VIEW_ARTIFACT_TOOL_NAME}
                    for outcome in state.outcomes
                )
            ):
                continue
            if not (
                definition.name not in self._tools
                or self._tools[definition.name].required_capabilities.issubset(state.capabilities)
            ):
                continue
            input_schema = definition.input_schema
            if (
                definition.name == RENDER_TOOL_NAME
                and self.vision_model is not None
                and self.auto_review_renders
                and state.render_review_reasoning_level != self.render_review_reasoning_level
            ) or (
                definition.name == REVIEW_RENDER_TOOL_NAME
                and state.render_review_reasoning_level != self.render_review_reasoning_level
            ):
                input_schema = self._schema_with_reasoning_level(
                    input_schema,
                    enabled=state.render_review_reasoning_level == "auto",
                )
            elif definition.name == INSPECT_ASSET_TOOL_NAME and (
                state.asset_inspection_reasoning_level != self.asset_inspection_reasoning_level
            ):
                input_schema = self._schema_with_reasoning_level(
                    input_schema,
                    enabled=state.asset_inspection_reasoning_level == "auto",
                )
            result.append(
                ToolDefinition(
                    name=definition.name,
                    description=definition.description,
                    input_schema=input_schema,
                )
            )
        return tuple(result)

    def _schema_with_reasoning_level(
        self,
        schema: Any,
        *,
        enabled: bool,
    ) -> dict[str, Any]:
        updated = dict(schema)
        properties = dict(updated.get("properties", {}))
        if enabled:
            properties["reasoning_level"] = self._reasoning_level_schema()
        else:
            properties.pop("reasoning_level", None)
        updated["properties"] = properties
        return updated

    @staticmethod
    def _reasoning_level_schema() -> dict[str, Any]:
        return {
            "type": "string",
            "enum": ["off", "fast", "deep"],
            "description": (
                "Optional provider-neutral reasoning effort for this visual review: "
                "off for minimal overhead, fast for routine checks, or deep for complex visual analysis."
            ),
        }

    def _build_output_schema(self) -> dict[str, Any]:
        properties: dict[str, Any] = {
            "message": {"type": "string", "minLength": 1},
            "patch": {
                "anyOf": [self._json_patch_schema(), {"type": "null"}],
            },
        }
        if self.renderer is not None:
            properties["selected_render_ref"] = {
                "anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}],
            }
        return {
            "type": "object",
            "properties": properties,
            "required": ["message", "patch"],
            "additionalProperties": False,
        }

    def _json_patch_schema(self) -> dict[str, Any]:
        def operation(
            name: str,
            *,
            value: bool = False,
            source: bool = False,
        ) -> dict[str, Any]:
            properties: dict[str, Any] = {
                "op": {"type": "string", "const": name},
                "path": {"type": "string"},
            }
            required = ["op", "path"]
            if value:
                properties["value"] = {}
                required.append("value")
            if source:
                properties["from"] = {"type": "string"}
                required.append("from")
            return {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            }

        schema: dict[str, Any] = {
            "type": "array",
            "items": {
                "anyOf": [
                    operation("add", value=True),
                    operation("remove"),
                    operation("replace", value=True),
                    operation("move", source=True),
                    operation("copy", source=True),
                    operation("test", value=True),
                ]
            },
        }
        if self.limits.max_patch_operations is not None:
            schema["maxItems"] = self.limits.max_patch_operations
        return schema

    def _view_artifact_available(self, state: _RunState[TDesign]) -> bool:
        if self.enable_view_artifact is True:
            return True
        if self.enable_view_artifact is False:
            return False
        return self.renderer is not None or bool(self._search_providers) or bool(state.input_artifacts)

    def _review_intent_schema(self) -> dict[str, Any]:
        return {
            "type": "string",
            "minLength": 1,
            "maxLength": self.limits.max_vision_question_chars,
            "description": "Optional brief description of what this revision intended to change or fix.",
        }

    def _vision_questions_schema(self) -> dict[str, Any]:
        return {
            "type": "array",
            "minItems": 1,
            "maxItems": self.limits.max_vision_questions,
            "items": {
                "type": "string",
                "minLength": 1,
                "maxLength": self.limits.max_vision_question_chars,
            },
        }
