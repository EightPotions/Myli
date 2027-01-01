"""Offline tests for Myli-owned model clients."""

from __future__ import annotations

import asyncio
import base64
import json

import pytest

from myli import (
    ConfigurationError,
    DesignSpec,
    FunctionRenderer,
    ImageMessagePart,
    LiteLLMMainModel,
    LiteLLMVisionModel,
    Message,
    ModelProtocolError,
    ModelRequest,
    Myli,
    ProviderConnectionError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ReasoningLevel,
    RenderedArtifact,
    TextMessagePart,
    ToolCall,
    ToolDefinition,
    VisualReviewImage,
    VisualReviewRequest,
)


def model_request() -> ModelRequest:
    prior_call = ToolCall(
        id="prior-1",
        name="render_design",
        arguments={"patch": []},
    )
    return ModelRequest(
        messages=(
            Message(role="system", content="System instructions"),
            Message(role="user", content="Improve the poster"),
            Message(role="assistant", tool_calls=(prior_call,)),
            Message(
                role="tool",
                content='{"visual_review":"balanced"}',
                tool_call_id="prior-1",
            ),
        ),
        tools=(
            ToolDefinition(
                name="render_design",
                description="Render a design",
                input_schema={
                    "type": "object",
                    "properties": {"patch": {"type": "array"}},
                    "required": ["patch"],
                },
            ),
        ),
        output_schema={
            "type": "object",
            "properties": {
                "message": {"type": "string"},
                "patch": {"type": ["array", "null"]},
            },
            "required": ["message", "patch"],
        },
    )


def test_main_client_maps_messages_tools_schema_and_tool_response() -> None:
    calls = []

    async def completion(**kwargs):
        calls.append(kwargs)
        return {
            "id": "response-1",
            "model": "anthropic/claude-test",
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "reasoning_content": "I should search before editing.",
                        "tool_calls": [
                            {
                                "id": "search-1",
                                "type": "function",
                                "function": {
                                    "name": "search_assets_stock",
                                    "arguments": '{"query":"calm landscape","limit":2}',
                                },
                            }
                        ],
                    },
                }
            ],
        }

    client = LiteLLMMainModel(
        model="anthropic/claude-test",
        base_url="https://models.example.test/v1",
        api_key="main-secret",
        options={"temperature": 0.2, "timeout": 30},
        completion=completion,
    )
    response = asyncio.run(client.complete(model_request()))

    call = calls[0]
    assert call["model"] == "anthropic/claude-test"
    assert call["api_base"] == "https://models.example.test/v1"
    assert call["api_key"] == "main-secret"
    assert call["temperature"] == 0.2
    assert call["stream"] is False
    assert call["messages"][2]["tool_calls"][0]["function"]["arguments"] == ('{"patch":[]}')
    assert call["messages"][3] == {
        "role": "tool",
        "content": '{"visual_review":"balanced"}',
        "tool_call_id": "prior-1",
    }
    assert call["tools"][0]["function"]["name"] == "render_design"
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["strict"] is False
    assert call["response_format"]["json_schema"]["schema"] == (model_request().output_schema)
    assert response.tool_calls == (
        ToolCall(
            id="search-1",
            name="search_assets_stock",
            arguments={"query": "calm landscape", "limit": 2},
        ),
    )
    assert response.metadata["provider_response_id"] == "response-1"
    assert response.metadata["usage"]["prompt_tokens"] == 10
    assert response.reasoning_content == "I should search before editing."


def test_main_client_maps_provider_neutral_multimodal_user_content() -> None:
    calls = []

    async def completion(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": '{"message":"Seen.","patch":null}'}}]}

    request = ModelRequest(
        messages=(
            Message(role="system", content="System instructions"),
            Message(
                role="user",
                content=(
                    TextMessagePart("Inspect the supplied reference."),
                    ImageMessagePart(
                        artifact=RenderedArtifact(
                            b"image-bytes",
                            "image/png",
                            metadata={"width": 640, "height": 480},
                        ),
                        label="Input artifact: reference-1",
                        detail="high",
                    ),
                ),
            ),
        ),
        tools=(),
        output_schema={"type": "object"},
    )
    client = LiteLLMMainModel(model="openai/test", completion=completion)

    response = asyncio.run(client.complete(request))

    content = calls[0]["messages"][1]["content"]
    assert content[0] == {"type": "text", "text": "Inspect the supplied reference."}
    assert content[1] == {
        "type": "text",
        "text": "Input artifact: reference-1. Original dimensions: 640 by 480 pixels.",
    }
    assert content[2]["type"] == "image_url"
    assert content[2]["image_url"]["detail"] == "high"
    assert content[2]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(b"image-bytes").decode("ascii")
    )
    assert response.content == '{"message":"Seen.","patch":null}'


def test_main_client_constructs_semantically_equal_requests_identically() -> None:
    calls = []

    async def completion(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": '{"message":"Done.","patch":null}'}}]}

    def request(*, reverse: bool) -> ModelRequest:
        schema_items = [
            ("type", "object"),
            ("properties", {"z": {"type": "number"}, "a": {"type": "string"}}),
            ("required", ["a"]),
        ]
        if reverse:
            schema_items.reverse()
        tools = [
            ToolDefinition("z_tool", "Z tool", dict(schema_items)),
            ToolDefinition("a_tool", "A tool", dict(reversed(schema_items))),
        ]
        if reverse:
            tools.reverse()
        return ModelRequest(
            messages=(
                Message(role="system", content="Stable system instructions."),
                Message(
                    role="assistant",
                    tool_calls=(ToolCall("call-1", "a_tool", {"z": 1, "a": 2}),),
                ),
                Message(role="tool", content='{"z":1,"a":{"d":4,"c":3}}', tool_call_id="call-1"),
            ),
            tools=tuple(tools),
            output_schema=dict(schema_items),
        )

    client = LiteLLMMainModel(model="provider/test", completion=completion)
    asyncio.run(client.complete(request(reverse=False)))
    asyncio.run(client.complete(request(reverse=True)))

    assert calls[0] == calls[1]
    assert [tool["function"]["name"] for tool in calls[0]["tools"]] == ["a_tool", "z_tool"]
    assert calls[0]["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"a":2,"z":1}'
    assert calls[0]["messages"][2]["content"] == '{"a":{"c":3,"d":4},"z":1}'
    assert list(calls[0]["response_format"]["json_schema"]["schema"]) == ["properties", "required", "type"]


def test_litellm_cache_controls_and_provider_reported_usage_are_exposed() -> None:
    calls = []
    responses = iter(
        [
            {
                "_hidden_params": {"cache_hit": True},
                "usage": {
                    "prompt_tokens": 20,
                    "prompt_tokens_details": {
                        "cached_tokens": 8,
                        "cache_write_tokens": 5,
                    },
                },
                "choices": [{"message": {"content": '{"message":"Cached.","patch":null}'}}],
            },
            {
                "usage": {
                    "prompt_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 7},
                },
                "choices": [{"message": {"content": '{"message":"Unknown.","patch":null}'}}],
            },
        ]
    )

    async def completion(**kwargs):
        calls.append(kwargs)
        return next(responses)

    client = LiteLLMMainModel(
        model="anthropic/test",
        cache_control_injection_points=(
            {"role": "system", "location": "message"},
            {"location": "tool_config"},
        ),
        completion=completion,
    )
    reported = asyncio.run(client.complete(model_request()))
    unreported = asyncio.run(client.complete(model_request()))

    expected_controls = [
        {"location": "message", "role": "system"},
        {"location": "tool_config"},
    ]
    assert calls[0]["cache_control_injection_points"] == expected_controls
    assert calls[1]["cache_control_injection_points"] == expected_controls
    assert reported.metadata["cache_hit"] is True
    assert reported.metadata["cache_usage"] == {
        "read_input_tokens": 8,
        "write_input_tokens": 5,
        "cache_hit": True,
    }
    assert "cache_hit" not in unreported.metadata
    assert unreported.metadata["cache_usage"] == {"read_input_tokens": 7}


def test_main_client_supports_json_and_text_modes() -> None:
    calls = []

    async def completion(**kwargs):
        calls.append(kwargs)
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"message": "Looks balanced.", "patch": None})},
                }
            ]
        }

    json_client = LiteLLMMainModel(
        model="openai/test",
        output_mode="json",
        completion=completion,
    )
    text_client = LiteLLMMainModel(
        model="ollama/test",
        output_mode="text",
        completion=completion,
    )

    json_response = asyncio.run(json_client.complete(model_request()))
    asyncio.run(text_client.complete(model_request()))

    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in calls[1]
    assert json.loads(json_response.content)["patch"] is None


def test_main_client_rejects_invalid_tool_argument_json() -> None:
    async def completion(**kwargs):
        del kwargs
        return {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "bad-1",
                                "function": {
                                    "name": "render_design",
                                    "arguments": "not-json",
                                },
                            }
                        ]
                    }
                }
            ]
        }

    client = LiteLLMMainModel(model="openai/test", completion=completion)

    with pytest.raises(ModelProtocolError, match="invalid JSON arguments"):
        asyncio.run(client.complete(model_request()))


def test_main_client_normalizes_unexpected_response_parsing_failures() -> None:
    source_error = LookupError("broken provider response object")

    class BrokenResponse:
        @property
        def choices(self):
            raise source_error

    async def completion(**kwargs):
        del kwargs
        return BrokenResponse()

    client = LiteLLMMainModel(model="provider/test", completion=completion)

    with pytest.raises(ModelProtocolError, match="could not be normalized") as raised:
        asyncio.run(client.complete(model_request()))
    assert raised.value.__cause__ is source_error


def test_model_client_translates_provider_failures_to_stable_errors() -> None:
    class RateLimitFailure(Exception):
        status_code = 429

    cases = (
        (ConnectionError("connection refused"), ProviderConnectionError),
        (TimeoutError("request expired"), ProviderTimeoutError),
        (RateLimitFailure("retry later"), ProviderRateLimitError),
        (ValueError("provider rejected request"), ProviderError),
    )
    for source_error, expected_type in cases:

        async def completion(_error=source_error, **kwargs):
            del kwargs
            raise _error

        client = LiteLLMMainModel(model="provider/test", completion=completion)
        with pytest.raises(expected_type) as raised:
            asyncio.run(client.complete(model_request()))
        assert raised.value.__cause__ is source_error


def test_model_client_does_not_rewrap_stable_myli_errors() -> None:
    source_error = ProviderRateLimitError("already normalized")

    async def completion(**kwargs):
        del kwargs
        raise source_error

    client = LiteLLMMainModel(model="provider/test", completion=completion)

    with pytest.raises(ProviderRateLimitError) as raised:
        asyncio.run(client.complete(model_request()))
    assert raised.value is source_error


def test_vision_client_sends_an_in_memory_data_url() -> None:
    calls = []

    async def completion(**kwargs):
        calls.append(kwargs)
        return {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "Strong hierarchy. "},
                            {"type": "text", "text": "Increase contrast."},
                        ]
                    }
                }
            ]
        }

    vision = LiteLLMVisionModel(
        model="openai/vision-test",
        base_url="https://vision.example.test/v1",
        api_key="vision-secret",
        options={"max_tokens": 500},
        completion=completion,
    )
    request = VisualReviewRequest(
        images=(
            VisualReviewImage(
                RenderedArtifact(b"test-png", "image/png"),
                label="Rendered poster",
            ),
        ),
        prompt="Review this poster.",
    )
    review = asyncio.run(vision.review(request))

    call = calls[0]
    content = call["messages"][1]["content"]
    assert content[0] == {
        "type": "text",
        "text": "Rendered poster. Original dimensions are unavailable.",
    }
    assert content[1]["image_url"]["url"] == ("data:image/png;base64," + base64.b64encode(b"test-png").decode("ascii"))
    assert content[2] == {"type": "text", "text": "Review this poster."}
    assert call["max_tokens"] == 500
    assert call["api_base"] == "https://vision.example.test/v1"
    assert call["api_key"] == "vision-secret"
    assert call["stream"] is False
    assert review == "Strong hierarchy. Increase contrast."
    assert request.purpose == "comparison"


def test_vision_client_sends_multiple_labeled_images_and_validates_schema() -> None:
    calls = []

    async def completion(**kwargs):
        calls.append(kwargs)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "summary": "The title is too low.",
                                "ready_to_commit": False,
                            }
                        )
                    }
                }
            ]
        }

    schema = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "ready_to_commit": {"type": "boolean"},
        },
        "required": ["summary", "ready_to_commit"],
        "additionalProperties": False,
    }
    vision = LiteLLMVisionModel(
        model="openai/vision-test",
        completion=completion,
    )

    review = asyncio.run(
        vision.review(
            VisualReviewRequest(
                images=(
                    VisualReviewImage(
                        RenderedArtifact(
                            b"reference",
                            "image/png",
                            {"width": 320, "height": 180},
                        ),
                        label="Image 1: reference",
                        detail="original",
                    ),
                    VisualReviewImage(
                        RenderedArtifact(
                            b"render",
                            "image/png",
                            {"width": 720, "height": 720},
                        ),
                        label="Image 2: reconstruction",
                        detail="original",
                    ),
                ),
                prompt="Compare them directly.",
                system_prompt="Return evidence only.",
                response_schema=schema,
                response_schema_name="design_comparison",
            )
        )
    )

    call = calls[0]
    assert call["messages"][0]["content"] == "Return evidence only."
    content = call["messages"][1]["content"]
    assert len([item for item in content if item["type"] == "image_url"]) == 2
    assert "320 by 180 pixels" in content[0]["text"]
    assert content[1]["image_url"]["detail"] == "original"
    assert "720 by 720 pixels" in content[2]["text"]
    assert call["response_format"]["json_schema"] == {
        "name": "design_comparison",
        "schema": schema,
        "strict": False,
    }
    assert review == {
        "summary": "The title is too low.",
        "ready_to_commit": False,
    }


def test_vision_client_rejects_structured_output_that_misses_required_evidence() -> None:
    async def completion(**kwargs):
        del kwargs
        return {"choices": [{"message": {"content": json.dumps({"summary": "Incomplete output."})}}]}

    vision = LiteLLMVisionModel(
        model="openai/vision-test",
        completion=completion,
    )
    request = VisualReviewRequest(
        images=(VisualReviewImage(RenderedArtifact(b"image", "image/png")),),
        prompt="Compare the evidence.",
        response_schema={
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "ready_to_commit": {"type": "boolean"},
            },
            "required": ["summary", "ready_to_commit"],
            "additionalProperties": False,
        },
    )

    with pytest.raises(
        ModelProtocolError,
        match="requested JSON schema",
    ):
        asyncio.run(vision.review(request))


def test_myli_constructor_builds_model_clients_from_generic_settings() -> None:
    async def render(design: dict) -> RenderedArtifact:
        del design
        return RenderedArtifact(b"png", "image/png")

    spec = DesignSpec[dict](
        name="poster",
        schema={"type": "object"},
        validator=lambda value: value,
        serializer=lambda value: value,
    )
    harness = Myli(
        model="openai/main-test",
        vision_model="openai/vision-test",
        base_url="https://main.example.test/v1",
        api_key="main-secret",
        vision_base_url="https://vision.example.test/v1",
        vision_api_key="vision-secret",
        model_options={
            "temperature": 0.1,
            "cache_control_injection_points": [
                {"role": "system", "location": "message"},
            ],
        },
        vision_options={"max_tokens": 300},
        main_prompt="Custom main prompt.",
        vision_prompt="Custom vision prompt.",
        design_spec=spec,
        renderer=FunctionRenderer(render),
    )

    assert isinstance(harness.main_model, LiteLLMMainModel)
    assert isinstance(harness.vision_model, LiteLLMVisionModel)
    assert not hasattr(harness, "main_agent")
    assert not hasattr(harness, "vision_agent")
    assert harness.main_model.model == "openai/main-test"
    assert harness.main_model.base_url == "https://main.example.test/v1"
    assert harness.main_model.options == {
        "temperature": 0.1,
        "cache_control_injection_points": [
            {"location": "message", "role": "system"},
        ],
    }
    assert harness.main_model.cache_control_injection_points == ({"location": "message", "role": "system"},)
    assert harness.vision_model.model == "openai/vision-test"
    assert harness.vision_model.base_url == "https://vision.example.test/v1"
    assert harness.vision_model.options == {"max_tokens": 300}
    assert harness.main_prompt == "Custom main prompt."
    assert harness.vision_model.system_prompt == "Custom vision prompt."


def test_myli_does_not_auto_create_vision_model_and_reuses_endpoint_when_opted_in() -> None:
    async def render(design: dict) -> RenderedArtifact:
        del design
        return RenderedArtifact(b"png", "image/png")

    spec = DesignSpec[dict](
        name="poster",
        schema={"type": "object"},
        validator=lambda value: value,
        serializer=lambda value: value,
    )
    default_harness = Myli(
        model="ollama/llava",
        base_url="http://localhost:11434",
        design_spec=spec,
        renderer=FunctionRenderer(render),
    )

    assert default_harness.vision_model is None
    assert default_harness.include_rendered_artifacts_in_main_context is True
    assert default_harness.auto_review_renders is False

    with_vision = Myli(
        model="ollama/llava",
        vision_model="ollama/llava-critic",
        base_url="http://localhost:11434",
        design_spec=spec,
        renderer=FunctionRenderer(render),
    )
    assert isinstance(with_vision.vision_model, LiteLLMVisionModel)
    assert with_vision.vision_model.model == "ollama/llava-critic"
    assert with_vision.vision_model.base_url == "http://localhost:11434"


def test_litellm_main_translates_multimodal_tool_messages_for_chat_and_native_modes() -> None:
    calls = []

    async def completion(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": '{"message":"Seen.","patch":null}'}}]}

    artifact = RenderedArtifact(b"rendered-png", "image/png", metadata={"width": 400, "height": 300})
    request = ModelRequest(
        messages=(
            Message(role="system", content="System instructions"),
            Message(role="user", content="Render it."),
            Message(
                role="assistant",
                tool_calls=(ToolCall(id="r1", name="render_design", arguments={"patch": []}),),
            ),
            Message(
                role="tool",
                tool_call_id="r1",
                content=(
                    TextMessagePart('{"changed":false,"render_ref":"render:1","reviewed":false}'),
                    ImageMessagePart(artifact=artifact, label="Rendered candidate: render:1", detail="high"),
                ),
            ),
        ),
        tools=(),
        output_schema={"type": "object"},
    )

    fallback_client = LiteLLMMainModel(model="openai/test", completion=completion)
    asyncio.run(fallback_client.complete(request))
    fallback_messages = calls[0]["messages"]
    assert fallback_messages[3] == {
        "role": "tool",
        "tool_call_id": "r1",
        "content": '{"changed":false,"render_ref":"render:1","reviewed":false}',
    }
    assert fallback_messages[4]["role"] == "user"
    assert fallback_messages[4]["content"][1] == {
        "type": "text",
        "text": "Rendered candidate: render:1. Original dimensions: 400 by 300 pixels.",
    }
    assert fallback_messages[4]["content"][2]["type"] == "image_url"
    assert fallback_messages[4]["content"][2]["image_url"]["detail"] == "high"

    native_client = LiteLLMMainModel(
        model="openai/test",
        native_multimodal_tool_results=True,
        completion=completion,
    )
    asyncio.run(native_client.complete(request))
    native_messages = calls[1]["messages"]
    assert len(native_messages) == 4
    assert native_messages[3]["role"] == "tool"
    assert native_messages[3]["tool_call_id"] == "r1"
    assert native_messages[3]["content"][0] == {
        "type": "text",
        "text": '{"changed":false,"render_ref":"render:1","reviewed":false}',
    }
    assert native_messages[3]["content"][2]["type"] == "image_url"


def test_litellm_main_omits_empty_tools_and_supports_strict_schema_flag() -> None:
    calls = []

    async def completion(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": '{"message":"Done.","patch":null}'}}]}

    default_client = LiteLLMMainModel(
        model="openai/test",
        completion=completion,
    )
    strict_client = LiteLLMMainModel(
        model="openai/test",
        strict_schema=True,
        completion=completion,
    )
    request = ModelRequest(
        messages=(Message(role="user", content="Review."),),
        tools=(),
        output_schema={"type": "object", "properties": {"value": {}}},
    )
    asyncio.run(default_client.complete(request))
    asyncio.run(strict_client.complete(request))

    assert "tools" not in calls[0]
    assert calls[0]["response_format"]["json_schema"]["strict"] is False
    assert calls[1]["response_format"]["json_schema"]["strict"] is True


def test_litellm_vision_supports_strict_schema_flag() -> None:
    calls = []

    async def completion(**kwargs):
        calls.append(kwargs)
        return {"choices": [{"message": {"content": '{"summary":"Looks good."}'}}]}

    default_vision = LiteLLMVisionModel(
        model="openai/vision-test",
        completion=completion,
    )
    strict_vision = LiteLLMVisionModel(
        model="openai/vision-test",
        strict_schema=True,
        completion=completion,
    )
    request = VisualReviewRequest(
        images=(VisualReviewImage(RenderedArtifact(b"png", "image/png")),),
        prompt="Review.",
        response_schema={"type": "object", "properties": {"summary": {"type": "string"}}},
    )
    review_default = asyncio.run(default_vision.review(request))
    review_strict = asyncio.run(strict_vision.review(request))

    assert calls[0]["response_format"]["json_schema"]["strict"] is False
    assert calls[1]["response_format"]["json_schema"]["strict"] is True
    assert review_default == {"summary": "Looks good."}
    assert review_strict == {"summary": "Looks good."}


def test_myli_defaults_strict_schema_false_and_forwards_opt_in() -> None:
    spec = DesignSpec[dict](
        name="poster",
        schema={"type": "object"},
        validator=lambda value: value,
        serializer=lambda value: value,
    )
    default_harness = Myli(
        model="openai/main",
        vision_model="openai/vision",
        design_spec=spec,
    )
    assert isinstance(default_harness.main_model, LiteLLMMainModel)
    assert isinstance(default_harness.vision_model, LiteLLMVisionModel)
    assert default_harness.main_model.strict_schema is False
    assert default_harness.vision_model.strict_schema is False

    strict_harness = Myli(
        model="openai/main",
        vision_model="openai/vision",
        strict_schema=True,
        design_spec=spec,
    )
    assert isinstance(strict_harness.main_model, LiteLLMMainModel)
    assert isinstance(strict_harness.vision_model, LiteLLMVisionModel)
    assert strict_harness.main_model.strict_schema is True
    assert strict_harness.vision_model.strict_schema is True

    with pytest.raises(ConfigurationError, match="strict_schema must be boolean"):
        Myli(
            model="openai/main",
            design_spec=spec,
            strict_schema="yes",  # type: ignore[arg-type]
        )


def test_rendered_artifact_caches_base64_encoding_across_model_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from myli import InputArtifact

    encode_calls = 0
    original_b64encode = base64.b64encode

    def counting_b64encode(data: bytes) -> bytes:
        nonlocal encode_calls
        encode_calls += 1
        return original_b64encode(data)

    monkeypatch.setattr(base64, "b64encode", counting_b64encode)

    responses = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "r1",
                                    "type": "function",
                                    "function": {"name": "render_design", "arguments": '{"patch":[]}'},
                                }
                            ],
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": '{"message":"Done.","patch":null}'}}]},
        ]
    )

    async def main_completion(**kwargs):
        del kwargs
        return next(responses)

    async def vision_completion(**kwargs):
        del kwargs
        return {"choices": [{"message": {"content": "Looks good."}}]}

    async def render(design: dict) -> RenderedArtifact:
        del design
        return RenderedArtifact(b"rendered-png", "image/png")

    spec = DesignSpec[dict](
        name="poster",
        schema={"type": "object"},
        validator=lambda value: value,
        serializer=lambda value: value,
    )
    input_image = InputArtifact(
        id="ref-1",
        artifact=RenderedArtifact(b"input-image-bytes", "image/png", metadata={"width": 100, "height": 100}),
        include_in_main_context=True,
    )
    harness = Myli(
        design_spec=spec,
        main_model=LiteLLMMainModel(model="openai/main", completion=main_completion),
        vision_model=LiteLLMVisionModel(model="openai/vision", completion=vision_completion),
        renderer=FunctionRenderer(render),
        auto_review_renders=True,
        include_rendered_artifacts_in_main_context=False,
    )

    result = asyncio.run(harness.run(request="Inspect.", design={}, input_artifacts=[input_image]))

    assert result.message == "Done."
    # One encode for the input image (reused on step 0 and step 1) + one encode for the rendered design.
    assert encode_calls == 2

    replaced = replace(input_image.artifact, data=b"different-bytes")  # type: ignore[arg-type]
    assert replaced.data_url() != input_image.artifact.data_url()  # type: ignore[union-attr]


def test_litellm_adapters_map_per_request_reasoning_level() -> None:
    main_calls = []
    vision_calls = []

    async def main_completion(**kwargs):
        main_calls.append(kwargs)
        return {"choices": [{"message": {"content": '{"message":"Ok.","patch":null}'}}]}

    async def vision_completion(**kwargs):
        vision_calls.append(kwargs)
        return {"choices": [{"message": {"content": "Balanced."}}]}

    main = LiteLLMMainModel(
        model="openai/test",
        options={"reasoning_effort": "medium"},
        reasoning_effort_map={ReasoningLevel.OFF: None, ReasoningLevel.FAST: "low", ReasoningLevel.DEEP: "high"},
        completion=main_completion,
    )
    vision = LiteLLMVisionModel(
        model="openai/vision",
        completion=vision_completion,
    )

    for level in (None, ReasoningLevel.OFF, ReasoningLevel.FAST, ReasoningLevel.DEEP):
        asyncio.run(
            main.complete(
                ModelRequest(
                    messages=(Message(role="user", content="Hi"),),
                    tools=(),
                    output_schema={"type": "object"},
                    reasoning_level=level,
                )
            )
        )

    assert main_calls[0]["reasoning_effort"] == "medium"
    assert "reasoning_effort" not in main_calls[1]
    assert main_calls[2]["reasoning_effort"] == "low"
    assert main_calls[3]["reasoning_effort"] == "high"

    for level in (ReasoningLevel.OFF, ReasoningLevel.FAST, ReasoningLevel.DEEP):
        asyncio.run(
            vision.review(
                VisualReviewRequest(
                    images=(VisualReviewImage(RenderedArtifact(b"png")),),
                    prompt="Review.",
                    reasoning_level=level,
                )
            )
        )

    assert [call["reasoning_effort"] for call in vision_calls] == ["none", "low", "high"]


def test_myli_omits_reasoning_effort_by_default_and_forwards_effort_maps() -> None:
    main_calls: list[dict] = []
    vision_calls: list[dict] = []

    async def main_completion(**kwargs):
        main_calls.append(kwargs)
        if len(main_calls) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "r1",
                                    "type": "function",
                                    "function": {"name": "render_design", "arguments": '{"patch":[]}'},
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": '{"message":"Done.","patch":null}'}}]}

    async def vision_completion(**kwargs):
        vision_calls.append(kwargs)
        return {"choices": [{"message": {"content": "Looks fine."}}]}

    async def render(design: dict) -> RenderedArtifact:
        del design
        return RenderedArtifact(b"png", "image/png")

    spec = DesignSpec[dict](
        name="poster",
        schema={"type": "object"},
        validator=lambda value: value,
        serializer=lambda value: value,
    )
    harness = Myli(
        design_spec=spec,
        main_model=LiteLLMMainModel(
            model="openai/gpt-4o",
            options={"reasoning_effort": "medium"},
            completion=main_completion,
        ),
        vision_model=LiteLLMVisionModel(
            model="openai/gpt-4o",
            completion=vision_completion,
        ),
        renderer=FunctionRenderer(render),
        auto_review_renders=True,
    )
    result = asyncio.run(harness.run(request="Inspect.", design={}))

    assert result.message == "Done."
    # Explicit model_options reasoning_effort is preserved, and vision call omits reasoning_effort.
    assert main_calls[0]["reasoning_effort"] == "medium"
    assert main_calls[1]["reasoning_effort"] == "medium"
    assert "reasoning_effort" not in vision_calls[0]

    mapped_harness = Myli(
        model="openai/main",
        vision_model="openai/vision",
        reasoning_effort_map={ReasoningLevel.OFF: None, ReasoningLevel.FAST: "minimal"},
        vision_reasoning_effort_map={ReasoningLevel.FAST: "low"},
        design_spec=spec,
    )
    assert isinstance(mapped_harness.main_model, LiteLLMMainModel)
    assert isinstance(mapped_harness.vision_model, LiteLLMVisionModel)
    assert mapped_harness.main_model.reasoning_effort_map[ReasoningLevel.OFF] is None
    assert mapped_harness.main_model.reasoning_effort_map[ReasoningLevel.FAST] == "minimal"
    assert mapped_harness.vision_model.reasoning_effort_map[ReasoningLevel.FAST] == "low"

    with pytest.raises(ConfigurationError, match="cannot be combined with an injected main_model"):
        Myli(
            main_model=LiteLLMMainModel(model="openai/main", completion=main_completion),
            reasoning_effort_map={ReasoningLevel.FAST: "low"},
            design_spec=spec,
        )
    with pytest.raises(ConfigurationError, match="require vision_model"):
        Myli(
            model="openai/main",
            vision_reasoning_effort_map={ReasoningLevel.FAST: "low"},
            design_spec=spec,
        )


def test_litellm_main_replays_thinking_blocks_thought_signatures_and_isolates_runs() -> None:
    calls: list[dict] = []
    step = 0

    async def completion(**kwargs):
        nonlocal step
        calls.append(kwargs)
        step += 1
        if step == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "thinking_blocks": [
                                {"type": "thinking", "thinking": "Plan contrast fix.", "signature": "sig-1"}
                            ],
                            "provider_specific_fields": {"thought_signature": "msg-sig-1"},
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "provider_specific_fields": {"thought_signature": "call-sig-1"},
                                    "function": {
                                        "name": "render_design",
                                        "arguments": '{"patch":[]}',
                                        "provider_specific_fields": {"thought_signature": "fn-sig-1"},
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"content": '{"message":"Done.","patch":null}'}}]}

    client = LiteLLMMainModel(model="anthropic/claude-sonnet", completion=completion)
    tool = ToolDefinition("render_design", "Render.", {"type": "object"})
    run_a_user = Message(role="user", content="Run A prompt")
    first = asyncio.run(client.complete(ModelRequest((run_a_user,), (tool,), {"type": "object"})))

    assert first.reasoning_content == "Plan contrast fix."
    assert first.tool_calls[0].id == "call_1"

    # Follow-up in Run A replays thinking_blocks and provider_specific_fields.
    asyncio.run(
        client.complete(
            ModelRequest(
                (
                    run_a_user,
                    Message(role="assistant", tool_calls=first.tool_calls),
                    Message(role="tool", tool_call_id="call_1", content='{"ok":true}'),
                ),
                (tool,),
                {"type": "object"},
            )
        )
    )
    replayed_assistant = calls[1]["messages"][1]
    assert replayed_assistant["thinking_blocks"] == [
        {"type": "thinking", "thinking": "Plan contrast fix.", "signature": "sig-1"}
    ]
    assert replayed_assistant["provider_specific_fields"] == {"thought_signature": "msg-sig-1"}
    assert replayed_assistant["tool_calls"][0]["provider_specific_fields"] == {"thought_signature": "call-sig-1"}
    assert replayed_assistant["tool_calls"][0]["function"]["provider_specific_fields"] == {
        "thought_signature": "fn-sig-1"
    }

    # Different run using the same call_id must NOT receive Run A's provider reasoning state.
    run_b_user = Message(role="user", content="Run B prompt")
    asyncio.run(
        client.complete(
            ModelRequest(
                (
                    run_b_user,
                    Message(role="assistant", tool_calls=first.tool_calls),
                    Message(role="tool", tool_call_id="call_1", content='{"ok":true}'),
                ),
                (tool,),
                {"type": "object"},
            )
        )
    )
    isolated_assistant = calls[2]["messages"][1]
    assert "thinking_blocks" not in isolated_assistant
    assert "provider_specific_fields" not in isolated_assistant
    assert "provider_specific_fields" not in isolated_assistant["tool_calls"][0]


def test_litellm_main_replays_reasoning_content_and_bounds_provider_state_cache() -> None:
    calls: list[dict] = []
    counter = 0

    async def completion(**kwargs):
        nonlocal counter
        calls.append(kwargs)
        counter += 1
        return {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "reasoning_content": f"reason-{counter}",
                        "tool_calls": [
                            {
                                "id": f"c_{counter}",
                                "type": "function",
                                "function": {"name": "ping", "arguments": "{}"},
                            }
                        ],
                    }
                }
            ]
        }

    client = LiteLLMMainModel(
        model="deepseek/deepseek-reasoner",
        max_cached_provider_state=2,
        completion=completion,
    )
    user = Message(role="user", content="Check.")
    tool = ToolDefinition("ping", "Ping.", {"type": "object"})
    responses = [asyncio.run(client.complete(ModelRequest((user,), (tool,), {"type": "object"}))) for _ in range(3)]
    assert [call_id for _fp, call_id in client._assistant_provider_state] == ["c_2", "c_3"]

    asyncio.run(
        client.complete(
            ModelRequest(
                (
                    user,
                    Message(role="assistant", tool_calls=responses[1].tool_calls),
                    Message(role="tool", tool_call_id="c_2", content='{"ok":true}'),
                ),
                (tool,),
                {"type": "object"},
            )
        )
    )
    assert calls[-1]["messages"][1]["reasoning_content"] == "reason-2"

    with pytest.raises(ConfigurationError, match="max_cached_provider_state"):
        LiteLLMMainModel(model="openai/test", max_cached_provider_state=0, completion=completion)


def test_litellm_adapters_isolate_nested_options_avoid_global_tool_cache_and_guard_deep_json() -> None:
    from myli._models import _stable_tool_content

    assert not hasattr(_stable_tool_content, "cache_info")

    seen_main: list[dict] = []
    seen_vision: list[dict] = []

    async def mutating_main(**kwargs):
        seen_main.append(
            {
                "points": list(kwargs["cache_control_injection_points"]),
                "extra": dict(kwargs["extra_body"]),
            }
        )
        kwargs["cache_control_injection_points"].append({"location": "mutated"})
        kwargs["extra_body"]["mutated"] = True
        return {"choices": [{"message": {"content": '{"message":"Ok.","patch":null}'}}]}

    async def mutating_vision(**kwargs):
        seen_vision.append(
            {
                "points": list(kwargs["cache_control_injection_points"]),
                "extra": dict(kwargs["extra_body"]),
            }
        )
        kwargs["cache_control_injection_points"].append({"location": "mutated"})
        kwargs["extra_body"]["mutated"] = True
        return {"choices": [{"message": {"content": "Fine."}}]}

    main = LiteLLMMainModel(
        model="openai/test",
        options={"extra_body": {"flag": True}},
        cache_control_injection_points=[{"location": "message", "role": "system"}],
        completion=mutating_main,
    )
    vision = LiteLLMVisionModel(
        model="openai/vision",
        options={"extra_body": {"flag": True}},
        cache_control_injection_points=[{"location": "message", "role": "system"}],
        completion=mutating_vision,
    )
    req = ModelRequest((Message(role="user", content="Hi"),), (), {"type": "object"})
    vreq = VisualReviewRequest(images=(VisualReviewImage(RenderedArtifact(b"png")),), prompt="Check.")

    asyncio.run(main.complete(req))
    asyncio.run(main.complete(req))
    asyncio.run(vision.review(vreq))
    asyncio.run(vision.review(vreq))

    assert seen_main[0] == seen_main[1]
    assert seen_vision[0] == seen_vision[1]
    assert "mutated" not in main.options["extra_body"]
    assert "mutated" not in vision.options["extra_body"]

    deep_json = '{"a":' * 1200 + "1" + "}" * 1200

    async def deep_vision(**kwargs):
        del kwargs
        return {"choices": [{"message": {"content": deep_json}}]}

    deep_vision_client = LiteLLMVisionModel(model="openai/vision", completion=deep_vision)
    with pytest.raises(ModelProtocolError, match="did not match the requested JSON schema"):
        asyncio.run(
            deep_vision_client.review(
                VisualReviewRequest(
                    images=(VisualReviewImage(RenderedArtifact(b"png")),),
                    prompt="Check.",
                    response_schema={"type": "object"},
                )
            )
        )
