"""Adapters for the OpenAI Responses API using an injected async client."""

from __future__ import annotations

import copy
import json
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

from .._json import canonical_json_dumps, canonical_json_value, strict_json_loads, validate_json_value
from .._models import (
    _MODEL_METADATA_CAPTURE,
    _provider_error,
    _request_run_fingerprint,
    _tool_order,
    _validated_reasoning_effort_map,
)
from ..contracts import (
    ImageMessagePart,
    MessageContent,
    ModelRequest,
    ModelResponse,
    ReasoningLevel,
    TextMessagePart,
    ToolCall,
    VisualReviewRequest,
)
from ..errors import ConfigurationError, ModelProtocolError, MyliError


def _value(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _usage_mapping(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value))
    return {"value": str(value)}


def _response_metadata(response: Any, *, default_model: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "provider": "openai",
        "model": _value(response, "model", default_model) or default_model,
    }
    response_id = _value(response, "id")
    if response_id is not None:
        metadata["provider_response_id"] = response_id
    usage = _usage_mapping(_value(response, "usage"))
    if usage is not None:
        metadata["usage"] = usage
    return metadata


def _record_captured_metadata(metadata: Mapping[str, Any]) -> None:
    capture = _MODEL_METADATA_CAPTURE.get()
    if capture is not None:
        capture.update(metadata)


def _tool_call(call_id: Any, name: Any, raw_arguments: Any) -> ToolCall:
    if not isinstance(call_id, str) or not call_id:
        raise ModelProtocolError("The model returned a tool call without an ID.")
    if not isinstance(name, str) or not name:
        raise ModelProtocolError("The model returned a tool call without a name.")
    if isinstance(raw_arguments, str):
        try:
            arguments = strict_json_loads(raw_arguments)
        except json.JSONDecodeError as exc:
            raise ModelProtocolError(
                f"Tool {name} returned invalid JSON arguments at line {exc.lineno}, column {exc.colno}."
            ) from exc
        except (TypeError, ValueError, RecursionError) as exc:
            raise ModelProtocolError(f"Tool {name} returned invalid JSON arguments: {exc}") from exc
    elif isinstance(raw_arguments, Mapping):
        arguments = dict(raw_arguments)
    else:
        raise ModelProtocolError(f"Tool {name} arguments must be a JSON object.")
    if not isinstance(arguments, dict):
        raise ModelProtocolError(f"Tool {name} arguments must be a JSON object.")
    try:
        validate_json_value(arguments)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ModelProtocolError(f"Tool {name} arguments must contain valid JSON values.") from exc
    return ToolCall(id=call_id, name=name, arguments=arguments)


def _content(content: MessageContent) -> Any:
    if not isinstance(content, tuple):
        return content
    parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, TextMessagePart):
            parts.append({"type": "input_text", "text": part.text})
        elif isinstance(part, ImageMessagePart):
            artifact = part.artifact
            width = artifact.metadata.get("width")
            height = artifact.metadata.get("height")
            dimensions = (
                f" Original dimensions: {width} by {height} pixels."
                if isinstance(width, int)
                and not isinstance(width, bool)
                and isinstance(height, int)
                and not isinstance(height, bool)
                else " Original dimensions are unavailable."
            )
            parts.extend(
                (
                    {"type": "input_text", "text": f"{part.label}.{dimensions}"},
                    {
                        "type": "input_image",
                        "image_url": artifact.data_url(),
                        "detail": part.detail,
                    },
                )
            )
        else:
            raise TypeError("Message content contains an unsupported multimodal part.")
    return parts


class OpenAIResponsesMainModel:
    """Use stateless Responses for Myli reasoning and function calls."""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        max_tokens: int,
        reasoning_effort: str | None = None,
        reasoning_effort_map: Mapping[ReasoningLevel | str, str | None] | None = None,
        max_cached_reasoning_calls: int = 1_024,
    ) -> None:
        if (
            isinstance(max_cached_reasoning_calls, bool)
            or not isinstance(max_cached_reasoning_calls, int)
            or max_cached_reasoning_calls < 1
        ):
            raise ConfigurationError("max_cached_reasoning_calls must be a positive integer.")
        self.client = client
        self.model = model
        self.provider = "openai"
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.reasoning_effort_map = _validated_reasoning_effort_map(reasoning_effort_map)
        self.max_cached_reasoning_calls = max_cached_reasoning_calls
        self._reasoning_by_call_id: OrderedDict[tuple[str, str], list[dict[str, Any]]] = OrderedDict()

    def _get_reasoning(self, run_fingerprint: str, call_id: str) -> list[dict[str, Any]] | None:
        key = (run_fingerprint, call_id)
        reasoning = self._reasoning_by_call_id.get(key)
        if reasoning is not None:
            self._reasoning_by_call_id.move_to_end(key)
        return reasoning

    def _remember_reasoning(
        self,
        run_fingerprint: str,
        call_id: str,
        reasoning: list[dict[str, Any]],
    ) -> None:
        key = (run_fingerprint, call_id)
        self._reasoning_by_call_id[key] = reasoning
        self._reasoning_by_call_id.move_to_end(key)
        while len(self._reasoning_by_call_id) > self.max_cached_reasoning_calls:
            self._reasoning_by_call_id.popitem(last=False)

    async def complete(self, request: ModelRequest) -> ModelResponse:
        run_fingerprint = _request_run_fingerprint(request.messages)
        inputs: list[dict[str, Any]] = []
        for message in request.messages:
            if message.role == "tool":
                output: Any = (
                    _content(message.content) if isinstance(message.content, tuple) else (message.content or "")
                )
                inputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.tool_call_id,
                        "output": output,
                    }
                )
                continue
            if message.tool_calls:
                reasoning = self._get_reasoning(run_fingerprint, message.tool_calls[0].id)
                if reasoning:
                    inputs.extend(copy.deepcopy(reasoning))
            if message.content is not None:
                inputs.append({"role": message.role, "content": _content(message.content)})
            for call in message.tool_calls:
                inputs.append(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": canonical_json_dumps(call.arguments),
                    }
                )

        options: dict[str, Any] = {
            "model": self.model,
            "input": inputs,
            "max_output_tokens": self.max_tokens,
            "text": {"format": {"type": "json_object"}},
            "store": False,
        }
        resolved_effort = (
            self.reasoning_effort_map[request.reasoning_level]
            if request.reasoning_level is not None
            else self.reasoning_effort
        )
        if resolved_effort is not None:
            options["reasoning"] = {"effort": resolved_effort}
            if resolved_effort != "none":
                options["include"] = ["reasoning.encrypted_content"]
        if request.tools:
            options["tools"] = [
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": canonical_json_value(tool.input_schema),
                    "strict": False,
                }
                for tool in sorted(request.tools, key=_tool_order)
            ]

        try:
            response = await self.client.responses.create(**options)
        except MyliError:
            raise
        except Exception as exc:
            raise _provider_error(exc) from exc

        metadata = _response_metadata(response, default_model=self.model)
        _record_captured_metadata(metadata)
        calls: list[ToolCall] = []
        reasoning: list[dict[str, Any]] = []
        for item in _value(response, "output", ()) or ():
            kind = _value(item, "type")
            if kind == "reasoning":
                raw = item.model_dump(mode="json", exclude_none=True) if hasattr(item, "model_dump") else dict(item)
                reasoning.append(
                    {
                        key: copy.deepcopy(raw[key])
                        for key in ("type", "id", "summary", "encrypted_content")
                        if key in raw
                    }
                )
            elif kind == "function_call":
                calls.append(
                    _tool_call(
                        _value(item, "call_id"),
                        _value(item, "name"),
                        _value(item, "arguments"),
                    )
                )
        for call in calls:
            self._remember_reasoning(run_fingerprint, call.id, reasoning)
        return ModelResponse(
            content=_value(response, "output_text") or None,
            tool_calls=tuple(calls),
            metadata=metadata,
        )


class OpenAIResponsesVisionModel:
    """Send all labeled review images in one structured Responses request."""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        max_tokens: int,
        reasoning_effort: str | None = "none",
        reasoning_effort_map: Mapping[ReasoningLevel | str, str | None] | None = None,
        system_prompt: str | None = None,
        strict_schema: bool = False,
    ) -> None:
        self.client = client
        self.model = model
        self.provider = "openai"
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.reasoning_effort_map = _validated_reasoning_effort_map(reasoning_effort_map)
        self.system_prompt = system_prompt
        self.strict_schema = strict_schema

    async def review(self, request: VisualReviewRequest) -> str:
        content: list[dict[str, Any]] = []
        for image in request.images:
            artifact = image.artifact
            width = artifact.metadata.get("width")
            height = artifact.metadata.get("height")
            dimensions = (
                f" Original dimensions: {width} by {height} pixels."
                if isinstance(width, int)
                and not isinstance(width, bool)
                and isinstance(height, int)
                and not isinstance(height, bool)
                else " Original dimensions are unavailable."
            )
            content.extend(
                (
                    {"type": "input_text", "text": f"{image.label}.{dimensions}"},
                    {
                        "type": "input_image",
                        "image_url": artifact.data_url(),
                        "detail": image.detail,
                    },
                )
            )
        content.append({"type": "input_text", "text": request.prompt})
        inputs: list[dict[str, Any]] = []
        system_prompt = request.system_prompt or self.system_prompt
        if system_prompt is not None:
            inputs.append({"role": "system", "content": system_prompt})
        inputs.append({"role": "user", "content": content})
        options: dict[str, Any] = {
            "model": self.model,
            "input": inputs,
            "max_output_tokens": self.max_tokens,
        }
        resolved_effort = (
            self.reasoning_effort_map[request.reasoning_level]
            if request.reasoning_level is not None
            else self.reasoning_effort
        )
        if resolved_effort is not None:
            options["reasoning"] = {"effort": resolved_effort}
        if request.response_schema is not None:
            options["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": request.response_schema_name,
                    "schema": canonical_json_value(request.response_schema),
                    "strict": self.strict_schema,
                }
            }
        try:
            response = await self.client.responses.create(**options)
        except MyliError:
            raise
        except Exception as exc:
            raise _provider_error(exc) from exc

        _record_captured_metadata(_response_metadata(response, default_model=self.model))
        output_text = _value(response, "output_text")
        if not isinstance(output_text, str) or not output_text.strip():
            raise ModelProtocolError("Vision model response was empty.")
        return output_text
