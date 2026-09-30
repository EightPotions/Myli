"""Adapters for the OpenAI Responses API using an injected async client."""

from __future__ import annotations

import base64
import copy
import json
from collections.abc import Mapping
from typing import Any

from ..contracts import (
    ImageMessagePart,
    MessageContent,
    ModelRequest,
    ModelResponse,
    TextMessagePart,
    ToolCall,
    VisualReviewRequest,
)
from ..errors import ModelProtocolError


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


def _tool_call(call_id: Any, name: Any, raw_arguments: Any) -> ToolCall:
    if not isinstance(call_id, str) or not call_id:
        raise ModelProtocolError("The model returned a tool call without an ID.")
    if not isinstance(name, str) or not name:
        raise ModelProtocolError("The model returned a tool call without a name.")
    if isinstance(raw_arguments, str):
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            raise ModelProtocolError(
                f"Tool {name} returned invalid JSON arguments at line {exc.lineno}, column {exc.colno}."
            ) from exc
    elif isinstance(raw_arguments, Mapping):
        arguments = dict(raw_arguments)
    else:
        raise ModelProtocolError(f"Tool {name} arguments must be a JSON object.")
    if not isinstance(arguments, dict):
        raise ModelProtocolError(f"Tool {name} arguments must be a JSON object.")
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
            encoded = base64.b64encode(artifact.data).decode("ascii")
            parts.extend(
                (
                    {"type": "input_text", "text": f"{part.label}.{dimensions}"},
                    {
                        "type": "input_image",
                        "image_url": f"data:{artifact.media_type};base64,{encoded}",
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
        reasoning_effort: str | None,
    ) -> None:
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self._reasoning_by_call_id: dict[str, list[dict[str, Any]]] = {}

    async def complete(self, request: ModelRequest) -> ModelResponse:
        inputs: list[dict[str, Any]] = []
        for message in request.messages:
            if message.role == "tool":
                inputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.tool_call_id,
                        "output": message.content or "",
                    }
                )
                continue
            if message.tool_calls:
                reasoning = self._reasoning_by_call_id.get(message.tool_calls[0].id)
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
                        "arguments": json.dumps(dict(call.arguments), ensure_ascii=False),
                    }
                )

        options: dict[str, Any] = {
            "model": self.model,
            "input": inputs,
            "max_output_tokens": self.max_tokens,
            "text": {"format": {"type": "json_object"}},
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if self.reasoning_effort is not None:
            options["reasoning"] = {"effort": self.reasoning_effort}
        if request.tools:
            options["tools"] = [
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": copy.deepcopy(dict(tool.input_schema)),
                    "strict": False,
                }
                for tool in request.tools
            ]

        response = await self.client.responses.create(**options)
        calls: list[ToolCall] = []
        reasoning: list[dict[str, Any]] = []
        for item in response.output:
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
            self._reasoning_by_call_id[call.id] = reasoning
        return ModelResponse(
            content=response.output_text or None,
            tool_calls=tuple(calls),
            metadata={
                "provider_response_id": _value(response, "id"),
                "model": _value(response, "model", self.model),
                "usage": _usage_mapping(_value(response, "usage")),
            },
        )


class OpenAIResponsesVisionModel:
    """Send all labeled review images in one structured Responses request."""

    def __init__(
        self,
        *,
        client: Any,
        model: str,
        max_tokens: int,
        reasoning_effort: str = "none",
        system_prompt: str | None = None,
        strict_schema: bool = False,
    ) -> None:
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.system_prompt = system_prompt
        self.strict_schema = strict_schema

    async def review(self, request: VisualReviewRequest) -> str:
        content: list[dict[str, Any]] = []
        for image in request.images:
            artifact = image.artifact
            encoded = base64.b64encode(artifact.data).decode("ascii")
            content.extend(
                (
                    {"type": "input_text", "text": image.label},
                    {
                        "type": "input_image",
                        "image_url": f"data:{artifact.media_type};base64,{encoded}",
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
            "reasoning": {"effort": self.reasoning_effort},
        }
        if request.response_schema is not None:
            options["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": request.response_schema_name,
                    "schema": request.response_schema,
                    "strict": self.strict_schema,
                }
            }
        response = await self.client.responses.create(**options)
        return response.output_text
