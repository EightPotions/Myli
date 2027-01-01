"""Behavioral tests for the provider-neutral Myli harness."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import pytest

from myli import (
    DEFAULT_VISUAL_REVIEW_SCHEMA,
    Allow,
    Asset,
    CandidateContext,
    ConfigurationError,
    CropRegion,
    DefaultModelContextPolicy,
    DefaultReasoningPolicy,
    Defer,
    DesignSpec,
    FailureMode,
    FixedReasoningPolicy,
    HarnessLimits,
    ImageMessagePart,
    InputArtifact,
    LiteLLMMainModel,
    LiteLLMVisionModel,
    Message,
    ModelContext,
    ModelProtocolError,
    ModelRequest,
    ModelResponse,
    Myli,
    ProviderConnectionError,
    ProviderError,
    ProviderRateLimitError,
    ReasoningContext,
    ReasoningLevel,
    RenderedArtifact,
    RunLimitExceeded,
    TextMessagePart,
    ToolCall,
    ToolContext,
    ToolExecutionError,
    ToolOutcome,
    VisualReviewImage,
    VisualReviewRequest,
    apply_json_patch,
)


def validate_design(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"background", "elements"}:
        raise ValueError("design requires background and elements")
    if not isinstance(value["background"], str):
        raise ValueError("background must be text")
    if not isinstance(value["elements"], list):
        raise ValueError("elements must be a list")
    return {
        "background": value["background"],
        "elements": [dict(element) for element in value["elements"]],
    }


DESIGN_SPEC = DesignSpec[dict[str, Any]](
    name="poster",
    schema={
        "type": "object",
        "properties": {
            "background": {"type": "string"},
            "elements": {"type": "array", "items": {"type": "object"}},
        },
        "required": ["background", "elements"],
        "additionalProperties": False,
    },
    validator=validate_design,
    serializer=lambda design: design,
)


ResponseFactory = Callable[[ModelRequest], ModelResponse]


class FakeMainAgent:
    def __init__(self, responses: list[ModelResponse | Exception | ResponseFactory]) -> None:
        self._responses = iter(responses)
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        response = next(self._responses)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            response = response(request)
        return response


class RecordingModelContextPolicy:
    def __init__(self) -> None:
        self.messages: list[tuple[Message, ...]] = []
        self.contexts: list[ModelContext] = []

    def prepare(
        self,
        messages: tuple[Message, ...],
        context: ModelContext,
    ) -> tuple[Message, ...]:
        self.messages.append(tuple(messages))
        self.contexts.append(context)
        return tuple(messages)


class FakeRenderer:
    def __init__(self) -> None:
        self.designs: list[dict[str, Any]] = []

    async def render(self, design: dict[str, Any]) -> RenderedArtifact:
        self.designs.append(design)
        return RenderedArtifact(b"rendered-poster", "image/png")


class FakeVisionAgent:
    def __init__(self) -> None:
        self.reviews: list[tuple[RenderedArtifact, str]] = []

    async def review(self, request: VisualReviewRequest) -> str:
        self.reviews.append((request.images[0].artifact, request.prompt))
        return "The title has clear hierarchy; increase the lower image contrast."


class FakeStructuredVisionAgent:
    async def review(
        self,
        request: VisualReviewRequest,
    ) -> dict[str, Any]:
        del request
        return {
            "summary": "The title is aligned.",
            "differences": [],
            "ready_to_commit": True,
        }


class FakeSearch:
    def __init__(self, name: str, assets: list[Asset]) -> None:
        self.name = name
        self.description = f"Search the {name} image collection."
        self.assets = assets
        self.queries: list[tuple[str, int]] = []

    async def search(self, query: str, *, limit: int) -> list[Asset]:
        self.queries.append((query, limit))
        return self.assets[:limit]


class FakeAgentTool:
    def __init__(
        self,
        *,
        name: str = "lookup_brand",
        required_capabilities: frozenset[str] = frozenset({"brand.read"}),
        max_calls_per_run: int = 1,
        timeout_seconds: float = 1,
        max_result_bytes: int = 1024,
        result: Any = None,
        delay: float = 0,
    ) -> None:
        self.name = name
        self.description = "Look up an approved brand value."
        self.input_schema = {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        }
        self.required_capabilities = required_capabilities
        self.max_calls_per_run = max_calls_per_run
        self.timeout_seconds = timeout_seconds
        self.max_result_bytes = max_result_bytes
        self.result = {"value": "navy"} if result is None else result
        self.delay = delay
        self.calls: list[dict[str, Any]] = []

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> Any:
        del context
        self.calls.append(dict(arguments))
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.result


class RenderArtifactCaptureTool:
    name = "inspect_render_artifact"
    description = "Inspect one successful render artifact."
    input_schema = {
        "type": "object",
        "properties": {"render_ref": {"type": "string"}},
        "required": ["render_ref"],
        "additionalProperties": False,
    }
    required_capabilities = frozenset({"render.inspect"})
    max_calls_per_run = 1
    timeout_seconds = 1.0
    max_result_bytes = 1024
    failure_mode = FailureMode.RETURN_ERROR
    parallel_safe = False

    def __init__(self) -> None:
        self.artifacts: list[RenderedArtifact] = []

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> Any:
        artifact = context.rendered_artifacts[arguments["render_ref"]]
        self.artifacts.append(artifact)
        return {"media_type": artifact.media_type, "size": len(artifact.data)}


class InputArtifactCaptureTool:
    name = "inspect_input_artifact"
    description = "Inspect one application-provided input artifact."
    input_schema = {
        "type": "object",
        "properties": {"artifact_id": {"type": "string"}},
        "required": ["artifact_id"],
        "additionalProperties": False,
    }
    required_capabilities = frozenset({"input.inspect"})
    max_calls_per_run = 2
    timeout_seconds = 1.0
    max_result_bytes = 1024
    failure_mode = FailureMode.RETURN_ERROR
    parallel_safe = False

    def __init__(self) -> None:
        self.loaded: list[RenderedArtifact] = []
        self.registered: list[InputArtifact] = []

    async def execute(self, arguments: dict[str, Any], context: ToolContext) -> Any:
        artifact_id = arguments["artifact_id"]
        self.registered.append(context.input_artifacts[artifact_id])
        artifact = await context.load_input_artifact(artifact_id)
        self.loaded.append(artifact)
        return {"media_type": artifact.media_type, "size": len(artifact.data)}


CURRENT_DESIGN = {"background": "#ffffff", "elements": []}


def normalize_background_in_place(value: dict[str, Any]) -> dict[str, Any]:
    value["background"] = value["background"].strip()
    return value


def tool_message_json(content: Any) -> Any:
    if isinstance(content, tuple):
        text = "\n".join(part.text for part in content if isinstance(part, TextMessagePart))
        return json.loads(text)
    return json.loads(content or "null")


def searched_asset_ref(request: ModelRequest, *, source: str, asset_id: str) -> str:
    for message in reversed(request.messages):
        if message.role != "tool" or message.content is None:
            continue
        payload = tool_message_json(message.content)
        if payload.get("source") != source:
            continue
        for asset in payload["assets"]:
            if asset["id"] == asset_id:
                return asset["asset_ref"]
    raise AssertionError(f"No asset {source}:{asset_id} was present in the model request.")


def latest_render_ref(request: ModelRequest) -> str:
    for message in reversed(request.messages):
        if message.role != "tool" or message.content is None:
            continue
        payload = tool_message_json(message.content)
        render_ref = payload.get("render_ref")
        if isinstance(render_ref, str):
            return render_ref
    raise AssertionError("No successful render was present in the model request.")


def first_render_ref(request: ModelRequest) -> str:
    for message in request.messages:
        if message.role != "tool" or message.content is None:
            continue
        payload = tool_message_json(message.content)
        render_ref = payload.get("render_ref")
        if isinstance(render_ref, str):
            return render_ref
    raise AssertionError("No successful render was present in the model request.")


def commit_latest_render(request: ModelRequest) -> ModelResponse:
    return ModelResponse(
        tool_calls=(
            ToolCall(
                id="commit-render",
                name="commit_render",
                arguments={"render_ref": latest_render_ref(request)},
            ),
        )
    )


def commit_first_render(request: ModelRequest) -> ModelResponse:
    return ModelResponse(
        tool_calls=(
            ToolCall(
                id="commit-render",
                name="commit_render",
                arguments={"render_ref": first_render_ref(request)},
            ),
        )
    )


def test_agent_can_return_advice_without_editing() -> None:
    model = FakeMainAgent(
        [ModelResponse(content=json.dumps({"message": "Increase contrast around the title.", "patch": None}))]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
    )

    result = asyncio.run(harness.run(request="What should I improve?", design=CURRENT_DESIGN))

    assert result.message == "Increase contrast around the title."
    assert result.design is None
    assert result.changed is False
    assert result.patch is None
    assert [tool.name for tool in model.requests[0].tools] == [
        "render_design",
        "review_render",
        "commit_render",
        "view_artifact",
    ]
    assert model.requests[0].output_schema["required"] == ["message", "patch"]


def test_asset_inspection_limit_is_configurable() -> None:
    assert HarnessLimits().max_asset_inspections == 6
    assert HarnessLimits(max_asset_inspections=2).max_asset_inspections == 2
    assert HarnessLimits(max_vision_questions=3).max_vision_questions == 3


def test_generic_stagnation_and_budget_limits_are_optional_positive_integers() -> None:
    limits = HarnessLimits()
    names = (
        "max_total_provider_tokens",
        "max_total_tool_result_bytes",
        "max_repeated_tool_calls",
        "max_identical_candidates",
        "max_consecutive_noop_renders",
    )

    assert all(getattr(limits, name) is None for name in names)
    for name in names:
        with pytest.raises(ValueError, match="positive integer or None"):
            HarnessLimits(**{name: 0})


def test_total_provider_token_budget_stops_the_run() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="unknown-1", name="unknown", arguments={}),),
                metadata={"usage": {"input_tokens": 3, "output_tokens": 2}},
            ),
            ModelResponse(
                content=json.dumps({"message": "Done.", "patch": None}),
                metadata={"usage": {"input_tokens": 4, "output_tokens": 2}},
            ),
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        limits=HarnessLimits(max_total_provider_tokens=10),
    )

    with pytest.raises(RunLimitExceeded, match="provider token budget"):
        asyncio.run(harness.run(request="Keep trying.", design=CURRENT_DESIGN))

    assert len(model.requests) == 2


def test_total_tool_result_budget_accumulates_across_tools() -> None:
    tool = FakeAgentTool(
        required_capabilities=frozenset(),
        max_calls_per_run=2,
        result="1234",
    )
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="lookup-1", name="lookup_brand", arguments={"key": "primary"}),
                    ToolCall(id="lookup-2", name="lookup_brand", arguments={"key": "secondary"}),
                )
            )
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        tools=[tool],
        limits=HarnessLimits(max_total_tool_result_bytes=10),
    )

    with pytest.raises(RunLimitExceeded, match="tool result budget"):
        asyncio.run(harness.run(request="Look up both colors.", design=CURRENT_DESIGN))

    assert tool.calls == [{"key": "primary"}, {"key": "secondary"}]


def test_repeated_tool_calls_use_canonical_arguments() -> None:
    class ScopedAgentTool(FakeAgentTool):
        def __init__(self) -> None:
            super().__init__(required_capabilities=frozenset(), max_calls_per_run=2)
            self.input_schema = {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "scope": {"type": "string"},
                },
                "required": ["key", "scope"],
                "additionalProperties": False,
            }

    tool = ScopedAgentTool()
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="lookup-1",
                        name="lookup_brand",
                        arguments={"key": "primary", "scope": "global"},
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="lookup-2",
                        name="lookup_brand",
                        arguments={"scope": "global", "key": "primary"},
                    ),
                )
            ),
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        tools=[tool],
        limits=HarnessLimits(max_repeated_tool_calls=1),
    )

    with pytest.raises(RunLimitExceeded, match="repeated tool call limit"):
        asyncio.run(harness.run(request="Repeat the lookup.", design=CURRENT_DESIGN))

    assert tool.calls == [{"key": "primary", "scope": "global"}]


def test_identical_render_candidates_stop_before_rendering_again() -> None:
    first_patch = [{"op": "replace", "path": "/background", "value": "#000000"}]
    equivalent_patch = [
        {"op": "test", "path": "/background", "value": "#ffffff"},
        *first_patch,
    ]
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="render-1", name="render_design", arguments={"patch": first_patch}),)
            ),
            ModelResponse(
                tool_calls=(ToolCall(id="render-2", name="render_design", arguments={"patch": equivalent_patch}),)
            ),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        limits=HarnessLimits(max_identical_candidates=1),
    )

    with pytest.raises(RunLimitExceeded, match="identical candidate limit"):
        asyncio.run(
            harness.run(
                request="Render the same candidate twice.",
                design=CURRENT_DESIGN,
                can_edit=True,
            )
        )

    assert renderer.designs == [{"background": "#000000", "elements": []}]


def test_consecutive_noop_render_limit_resets_after_progress() -> None:
    render_calls = (
        ToolCall(id="noop-1", name="render_design", arguments={"patch": []}),
        ToolCall(
            id="changed",
            name="render_design",
            arguments={"patch": [{"op": "replace", "path": "/background", "value": "#000000"}]},
        ),
        ToolCall(id="noop-2", name="render_design", arguments={"patch": []}),
        ToolCall(id="noop-3", name="render_design", arguments={"patch": []}),
    )
    model = FakeMainAgent([ModelResponse(tool_calls=(call,)) for call in render_calls])
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        limits=HarnessLimits(max_renders=4, max_consecutive_noop_renders=1),
    )

    with pytest.raises(RunLimitExceeded, match="no-op render limit"):
        asyncio.run(
            harness.run(
                request="Stop if rendering stops making progress.",
                design=CURRENT_DESIGN,
                can_edit=True,
            )
        )

    assert renderer.designs == [
        CURRENT_DESIGN,
        {"background": "#000000", "elements": []},
        CURRENT_DESIGN,
    ]


def test_model_protocol_error_is_retried_with_a_correction_prompt() -> None:
    model = FakeMainAgent(
        [
            ModelProtocolError("Model tool render_design returned invalid JSON arguments."),
            ModelResponse(content=json.dumps({"message": "Recovered.", "patch": None})),
        ]
    )
    events = []

    async def capture_event(event) -> None:
        events.append(event)

    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
    )

    result = asyncio.run(
        harness.run(
            request="Inspect the design.",
            design=CURRENT_DESIGN,
            on_event=capture_event,
        )
    )

    assert result.message == "Recovered."
    assert len(model.requests) == 2
    correction = model.requests[1].messages[-1].content or ""
    assert "invalid JSON arguments" in correction
    assert "strict JSON objects" in correction
    assert [event.kind for event in events if event.kind.startswith("model.")][:3] == [
        "model.started",
        "model.failed",
        "model.started",
    ]
    assert [call.success for call in result.model_calls] == [False, True]
    assert [call.retry_count for call in result.model_calls] == [0, 1]
    assert result.usage.request_count == 2
    assert result.usage.failed_requests == 1


def test_model_protocol_retry_budget_is_bounded() -> None:
    model = FakeMainAgent(
        [
            ModelProtocolError("First invalid response."),
            ModelProtocolError("Second invalid response."),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        limits=HarnessLimits(max_model_response_retries=1),
    )

    with pytest.raises(
        ModelProtocolError,
        match="exhausted the model-response retry budget",
    ):
        asyncio.run(harness.run(request="Inspect the design.", design=CURRENT_DESIGN))

    assert len(model.requests) == 2


def test_agent_can_render_review_and_return_a_validated_edit() -> None:
    candidate = {"background": "#f5efe6", "elements": []}
    render_call = ToolCall(
        id="render-1",
        name="render_design",
        arguments={
            "patch": [{"op": "replace", "path": "/background", "value": "#f5efe6"}],
            "questions": [
                "Is the title still the strongest element?",
                "Does the warmer background reduce contrast?",
            ],
        },
    )
    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(render_call,)),
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "I warmed the background.",
                        "patch": [
                            {
                                "op": "replace",
                                "path": "/background",
                                "value": "#f5efe6",
                            }
                        ],
                    }
                )
            ),
        ]
    )
    renderer = FakeRenderer()
    vision = FakeVisionAgent()
    events = []

    async def capture_event(event) -> None:
        events.append(event)

    harness = Myli(
        main_model=model,
        vision_model=vision,
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        auto_review_renders=True,
    )
    result = asyncio.run(
        harness.run(
            request="Make the background warmer and inspect it.",
            design=CURRENT_DESIGN,
            can_edit=True,
            on_event=capture_event,
        )
    )

    assert result.design == candidate
    assert result.changed is True
    assert result.patch == ({"op": "replace", "path": "/background", "value": "#f5efe6"},)
    assert renderer.designs == [candidate]
    assert vision.reviews[0][0].data == b"rendered-poster"
    assert "Make the background warmer" in vision.reviews[0][1]
    assert "Is the title still the strongest element?" in vision.reviews[0][1]
    assert "Does the warmer background reduce contrast?" in vision.reviews[0][1]
    assert tool_message_json(model.requests[1].messages[-1].content)["visual_review"]
    assert [event.kind for event in events] == [
        "run.started",
        "model.started",
        "model.completed",
        "tool.started",
        "tool.completed",
        "model.started",
        "model.completed",
        "validation.started",
        "validation.completed",
        "run.completed",
    ]
    assert all(event.run_id == result.run_id for event in events)
    assert events[0].step_id == events[-1].step_id == ""
    assert all(event.step_id == result.traces[0].step_id for event in events[1:5])
    assert all(event.step_id == result.traces[1].step_id for event in events[5:-1])
    assert all(event.safe_message == event.message for event in events)
    assert all(event.elapsed_seconds >= 0 for event in events)


def test_run_accounts_for_main_and_vision_model_usage() -> None:
    main_responses = iter(
        [
            {
                "model": "openai/main-test",
                "_hidden_params": {"custom_llm_provider": "openai"},
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {
                        "cached_tokens": 3,
                        "cache_write_tokens": 4,
                    },
                    "completion_tokens_details": {"reasoning_tokens": 1},
                },
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "render-usage",
                                    "function": {
                                        "name": "render_design",
                                        "arguments": '{"patch":[]}',
                                    },
                                }
                            ]
                        }
                    }
                ],
            },
            {
                "model": "openai/main-test",
                "_hidden_params": {"custom_llm_provider": "openai"},
                "usage": {"input_tokens": 11, "output_tokens": 3},
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "message": "Review complete.",
                                    "patch": None,
                                }
                            )
                        }
                    }
                ],
            },
        ]
    )

    async def main_completion(**kwargs):
        del kwargs
        return next(main_responses)

    async def vision_completion(**kwargs):
        del kwargs
        return {
            "model": "anthropic/vision-test",
            "_hidden_params": {
                "custom_llm_provider": "anthropic",
                "cache_hit": True,
            },
            "usage": {
                "input_tokens": 20,
                "output_tokens": 4,
                "cache_read_input_tokens": 5,
                "output_tokens_details": {"reasoning_tokens": 2},
            },
            "choices": [{"message": {"content": "The layout is balanced."}}],
        }

    harness = Myli(
        main_model=LiteLLMMainModel(model="openai/main-test", completion=main_completion),
        vision_model=LiteLLMVisionModel(model="anthropic/vision-test", completion=vision_completion),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        auto_review_renders=True,
    )

    result = asyncio.run(harness.run(request="Review the current design.", design=CURRENT_DESIGN))

    assert [call.purpose for call in result.model_calls] == [
        "main",
        "render_review",
        "main",
    ]
    assert [call.model for call in result.model_calls] == [
        "openai/main-test",
        "anthropic/vision-test",
        "openai/main-test",
    ]
    assert [call.provider for call in result.model_calls] == ["openai", "anthropic", "openai"]
    assert all(call.success for call in result.model_calls)
    assert all(call.latency_seconds >= 0 for call in result.model_calls)
    assert result.model_calls[0].cached_tokens == 3
    assert result.model_calls[0].cache_write_tokens == 4
    assert result.model_calls[0].cache_hit is None
    assert result.model_calls[0].reasoning_tokens == 1
    assert result.model_calls[1].cached_tokens == 5
    assert result.model_calls[1].cache_hit is True
    assert result.model_calls[1].reasoning_tokens == 2
    assert result.traces[0].model_calls == result.model_calls[:2]
    assert result.usage.input_tokens == 41
    assert result.usage.output_tokens == 9
    assert result.usage.cached_tokens == 8
    assert result.usage.cache_write_tokens == 4
    assert result.usage.reasoning_tokens == 3
    assert result.usage.request_count == 3
    assert result.usage.successful_requests == 3
    assert result.usage.failed_requests == 0
    assert result.usage.latency_seconds == sum(call.latency_seconds for call in result.model_calls)


def test_failed_vision_requests_are_traced_and_retries_are_counted() -> None:
    class FailingOnceVisionAgent:
        model = "provider/vision-test"
        provider = "provider"

        def __init__(self) -> None:
            self.calls = 0

        async def review(self, request: VisualReviewRequest) -> str:
            del request
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("temporary vision failure")
            return "The second review succeeded."

    render_calls = (
        ToolCall(id="render-failed", name="render_design", arguments={"patch": []}),
        ToolCall(id="render-retried", name="render_design", arguments={"patch": []}),
    )
    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(render_calls[0],)),
            ModelResponse(tool_calls=(render_calls[1],)),
            ModelResponse(content=json.dumps({"message": "Recovered.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FailingOnceVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        auto_review_renders=True,
    )

    result = asyncio.run(harness.run(request="Retry the visual review.", design=CURRENT_DESIGN))

    vision_calls = [call for call in result.model_calls if call.purpose == "render_review"]
    assert [call.success for call in vision_calls] == [False, True]
    assert [call.retry_count for call in vision_calls] == [0, 1]
    assert all(call.model == "provider/vision-test" for call in vision_calls)
    assert result.usage.request_count == 5
    assert result.usage.failed_requests == 1
    assert result.usage.retry_count == 1


def test_structured_vision_review_remains_an_object_in_tool_results() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-structured",
                        name="render_design",
                        arguments={"patch": []},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "Review complete.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeStructuredVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        auto_review_renders=True,
    )

    result = asyncio.run(harness.run(request="Inspect it.", design=CURRENT_DESIGN))

    review = result.tool_outcomes[0].result["visual_review"]
    assert review == {
        "summary": "The title is aligned.",
        "differences": [],
        "ready_to_commit": True,
    }


def test_application_tool_can_access_a_successful_render_by_reference() -> None:
    render_call = ToolCall(
        id="render-1",
        name="render_design",
        arguments={"patch": []},
    )

    def inspect_latest(request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    id="inspect-render-1",
                    name="inspect_render_artifact",
                    arguments={"render_ref": latest_render_ref(request)},
                ),
            )
        )

    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(render_call,)),
            inspect_latest,
            ModelResponse(content=json.dumps({"message": "I inspected the render.", "patch": None})),
        ]
    )
    capture = RenderArtifactCaptureTool()
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        tools=(capture,),
    )

    result = asyncio.run(
        harness.run(
            request="Inspect the current render.",
            design=CURRENT_DESIGN,
            capabilities={"render.inspect"},
        )
    )

    assert result.message == "I inspected the render."
    assert capture.artifacts == [RenderedArtifact(b"rendered-poster", "image/png")]


def test_application_tool_can_load_registered_inputs_once_per_run() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="inspect-input-1",
                        name="inspect_input_artifact",
                        arguments={"artifact_id": "attachment-1"},
                    ),
                    ToolCall(
                        id="inspect-input-2",
                        name="inspect_input_artifact",
                        arguments={"artifact_id": "attachment-1"},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "I inspected the attachment.", "patch": None})),
        ]
    )
    load_calls = 0

    async def load_attachment() -> RenderedArtifact:
        nonlocal load_calls
        load_calls += 1
        return RenderedArtifact(
            b"attached-image",
            "image/png",
            {"width": 320, "height": 180},
        )

    capture = InputArtifactCaptureTool()
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        tools=(capture,),
    )
    result = asyncio.run(
        harness.run(
            request="Use my attachment as the visual reference.",
            design=CURRENT_DESIGN,
            capabilities={"input.inspect"},
            input_artifacts=(
                InputArtifact(
                    id="attachment-1",
                    kind="attached_image",
                    description="Latest user attachment 1.",
                    metadata={"attachment_number": 1, "message_scope": "latest"},
                    loader=load_attachment,
                    include_in_main_context=False,
                ),
            ),
        )
    )

    assert result.message == "I inspected the attachment."
    assert load_calls == 1
    assert [artifact.data for artifact in capture.loaded] == [
        b"attached-image",
        b"attached-image",
    ]
    assert capture.registered[0].run_id == result.run_id
    prompt = model.requests[0].messages[-1].content
    assert '"id":"attachment-1"' in prompt
    assert '"kind":"attached_image"' in prompt
    assert '"message_scope":"latest"' in prompt


def test_input_artifact_can_be_included_directly_in_main_model_context() -> None:
    model = FakeMainAgent([ModelResponse(content=json.dumps({"message": "I can see it.", "patch": None}))])
    load_calls = 0

    async def load_attachment() -> RenderedArtifact:
        nonlocal load_calls
        load_calls += 1
        return RenderedArtifact(
            b"attached-image",
            "image/png",
            {"width": 320, "height": 180},
        )

    harness = Myli(main_model=model, design_spec=DESIGN_SPEC)
    result = asyncio.run(
        harness.run(
            request="Describe the attachment.",
            design=CURRENT_DESIGN,
            input_artifacts=(
                InputArtifact(
                    id="attachment-1",
                    kind="attached_image",
                    loader=load_attachment,
                    include_in_main_context=True,
                    detail="high",
                ),
            ),
        )
    )

    assert result.message == "I can see it."
    assert load_calls == 1
    content = model.requests[0].messages[-1].content
    assert isinstance(content, tuple)
    image = next(part for part in content if isinstance(part, ImageMessagePart))
    assert image.label == "Input artifact: attachment-1"
    assert image.detail == "high"
    assert image.artifact.data == b"attached-image"


def test_successful_render_can_be_included_directly_in_main_model_context() -> None:
    def finish_after_seeing_render(request: ModelRequest) -> ModelResponse:
        content = request.messages[-1].content
        assert isinstance(content, tuple)
        image = next(part for part in content if isinstance(part, ImageMessagePart))
        assert image.label == "Rendered candidate: render:1"
        assert image.artifact.data == b"rendered-poster"
        return ModelResponse(content=json.dumps({"message": "I reviewed it directly.", "patch": None}))

    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="render-1", name="render_design", arguments={"patch": []}),)),
            finish_after_seeing_render,
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        auto_review_renders=True,
        include_rendered_artifacts_in_main_context=True,
    )

    result = asyncio.run(
        harness.run(
            request="Review the current design.",
            design=CURRENT_DESIGN,
        )
    )

    assert result.message == "I reviewed it directly."


def test_agent_can_commit_a_render_and_return_null_final_patch() -> None:
    committed = {"background": "#f5efe6", "elements": []}
    previewed = {"background": "#000000", "elements": []}
    committed_patch = [{"op": "replace", "path": "/background", "value": "#f5efe6"}]
    policy_contexts: list[CandidateContext] = []

    def capture_policy_context(
        candidate: dict[str, Any],
        current: dict[str, Any],
        context: CandidateContext,
    ) -> None:
        del candidate, current
        policy_contexts.append(context)

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-selected",
                        name="render_design",
                        arguments={"patch": committed_patch},
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-preview",
                        name="render_design",
                        arguments={
                            "patch": [
                                {
                                    "op": "replace",
                                    "path": "/background",
                                    "value": "#000000",
                                }
                            ]
                        },
                    ),
                )
            ),
            commit_first_render,
            ModelResponse(content=json.dumps({"message": "I selected the warm render.", "patch": None})),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        candidate_policies=[capture_policy_context],
        limits=HarnessLimits(max_identical_candidates=1),
    )

    result = asyncio.run(
        harness.run(
            request="Preview two backgrounds and use the warmer one.",
            design=CURRENT_DESIGN,
            can_edit=True,
        )
    )

    assert renderer.designs == [committed, previewed]
    assert result.design == committed
    assert result.changed is True
    assert result.patch == tuple(committed_patch)
    assert result.traces[0].tool_outcomes[0].result["render_ref"] == "render:1"
    assert result.traces[1].tool_outcomes[0].result["render_ref"] == "render:2"
    assert result.traces[2].tool_outcomes[0].result == {
        "render_ref": "render:1",
        "committed": True,
    }
    assert [context.phase for context in policy_contexts] == ["render", "render", "final"]
    assert [outcome.call_id for outcome in policy_contexts[-1].tool_outcomes] == [
        "render-selected",
        "render-preview",
        "commit-render",
    ]


def test_agent_can_increment_a_render_and_commit_the_composed_patch() -> None:
    first_patch = [
        {
            "op": "add",
            "path": "/elements/-",
            "value": {"kind": "text", "text": "Draft"},
        }
    ]
    revision_patch = [
        {
            "op": "replace",
            "path": "/elements/0/text",
            "value": "Final",
        }
    ]

    def revise_latest_render(request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    id="render-revision",
                    name="render_design",
                    arguments={
                        "base_render_ref": latest_render_ref(request),
                        "patch": revision_patch,
                    },
                ),
            )
        )

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-draft",
                        name="render_design",
                        arguments={"patch": first_patch},
                    ),
                )
            ),
            revise_latest_render,
            commit_latest_render,
            ModelResponse(content=json.dumps({"message": "I selected the revision.", "patch": None})),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=renderer,
    )

    result = asyncio.run(
        harness.run(
            request="Draft a title, revise it, and use the revision.",
            design=CURRENT_DESIGN,
            can_edit=True,
        )
    )

    assert renderer.designs == [
        {
            "background": "#ffffff",
            "elements": [{"kind": "text", "text": "Draft"}],
        },
        {
            "background": "#ffffff",
            "elements": [{"kind": "text", "text": "Final"}],
        },
    ]
    assert result.design == renderer.designs[-1]
    assert result.patch == tuple(first_patch + revision_patch)
    assert apply_json_patch(CURRENT_DESIGN, list(result.patch)) == result.design
    render_schema = model.requests[0].tools[0].input_schema
    assert render_schema["properties"]["base_render_ref"] == {
        "type": "string",
        "minLength": 1,
    }


def test_render_can_select_pages_for_visual_review() -> None:
    class PageRenderer(FakeRenderer):
        def __init__(self) -> None:
            super().__init__()
            self.selected_pages: list[tuple[int, ...]] = []

        async def render_pages(
            self, design: dict[str, Any], page_numbers: tuple[int, ...]
        ) -> tuple[RenderedArtifact, ...]:
            self.designs.append(design)
            self.selected_pages.append(page_numbers)
            return tuple(RenderedArtifact(f"page-{number}".encode(), "image/png") for number in page_numbers)

    class PageVision(FakeVisionAgent):
        def __init__(self) -> None:
            super().__init__()
            self.images: tuple[VisualReviewImage, ...] = ()

        async def review(self, request: VisualReviewRequest) -> str:
            self.images = request.images
            return await super().review(request)

    class PageArtifactCaptureTool(RenderArtifactCaptureTool):
        def __init__(self) -> None:
            super().__init__()
            self.pages: dict[int, bytes] = {}

        async def execute(self, arguments: dict[str, Any], context: ToolContext) -> Any:
            self.pages = {
                number: artifact.data
                for number, artifact in context.rendered_page_artifacts[arguments["render_ref"]].items()
            }
            return {"page_numbers": list(self.pages)}

    renderer = PageRenderer()
    vision = PageVision()
    capture = PageArtifactCaptureTool()
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-pages",
                        name="render_design",
                        arguments={"patch": [], "page_numbers": [2, 1]},
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="capture-pages",
                        name="inspect_render_artifact",
                        arguments={"render_ref": "render:1"},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "Reviewed both pages.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=vision,
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        tools=(capture,),
        auto_review_renders=True,
        include_rendered_artifacts_in_main_context=True,
    )

    result = asyncio.run(
        harness.run(
            request="Review both pages.",
            design=CURRENT_DESIGN,
            capabilities={"render.inspect"},
        )
    )

    assert result.message == "Reviewed both pages."
    assert capture.pages == {2: b"page-2", 1: b"page-1"}
    assert renderer.selected_pages == [(2, 1)]
    assert [(image.label, image.artifact.data) for image in vision.images] == [
        ("Page 2", b"page-2"),
        ("Page 1", b"page-1"),
    ]
    assert "Rendered page numbers: 2, 1." in vision.reviews[0][1]
    rendered_message = next(
        message
        for message in model.requests[1].messages
        if isinstance(message.content, tuple) and any(isinstance(part, ImageMessagePart) for part in message.content)
    )
    assert [part.artifact.data for part in rendered_message.content if isinstance(part, ImageMessagePart)] == [
        b"page-2",
        b"page-1",
    ]


def test_superseded_page_images_are_compacted() -> None:
    class PageRenderer(FakeRenderer):
        async def render_pages(
            self, design: dict[str, Any], page_numbers: tuple[int, ...]
        ) -> tuple[RenderedArtifact, ...]:
            return tuple(RenderedArtifact(f"{design['background']}:page-{number}".encode()) for number in page_numbers)

    def check_compacted_images(request: ModelRequest) -> ModelResponse:
        labels = [
            part.label
            for message in request.messages
            if isinstance(message.content, tuple)
            for part in message.content
            if isinstance(part, ImageMessagePart)
        ]
        assert labels == [
            "Rendered candidate: render:3, page 2",
            "Rendered candidate: render:3, page 1",
        ]
        return ModelResponse(content=json.dumps({"message": "Reviewed.", "patch": None}))

    responses = [
        ModelResponse(
            tool_calls=(
                ToolCall(
                    id=f"render-{index}",
                    name="render_design",
                    arguments={
                        "patch": [
                            {
                                "op": "replace",
                                "path": "/background",
                                "value": f"#{index}{index}{index}{index}{index}{index}",
                            }
                        ],
                        "page_numbers": [2, 1],
                    },
                ),
            )
        )
        for index in range(1, 4)
    ]
    model = FakeMainAgent([*responses, check_compacted_images])
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=PageRenderer(),
        include_rendered_artifacts_in_main_context=True,
    )

    result = asyncio.run(
        harness.run(
            request="Review the pages.",
            design=CURRENT_DESIGN,
            can_edit=True,
        )
    )

    assert result.message == "Reviewed."


def test_render_callback_runs_before_visual_review() -> None:
    events: list[str] = []

    class OrderedVision(FakeVisionAgent):
        async def review(self, request: VisualReviewRequest) -> str:
            events.append("review")
            return await super().review(request)

    async def on_rendered(
        candidate: dict[str, Any],
        artifacts: tuple[RenderedArtifact, ...],
        page_numbers: tuple[int, ...],
    ) -> None:
        assert candidate == CURRENT_DESIGN
        assert [artifact.data for artifact in artifacts] == [b"rendered-poster"]
        assert page_numbers == ()
        candidate["background"] = "#000000"
        events.append("rendered")

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render",
                        name="render_design",
                        arguments={"patch": []},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "Reviewed.", "patch": None})),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=OrderedVision(),
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        on_rendered_candidate=on_rendered,
        auto_review_renders=True,
    )

    asyncio.run(harness.run(request="Review it.", design=CURRENT_DESIGN))

    assert events == ["rendered", "review"]
    assert renderer.designs[0] == CURRENT_DESIGN


def test_incremental_render_rejects_an_unknown_base_without_rendering() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-revision",
                        name="render_design",
                        arguments={
                            "base_render_ref": "render:missing",
                            "patch": [],
                        },
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "The base was unavailable.", "patch": None})),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=renderer,
    )

    result = asyncio.run(harness.run(request="Revise that render.", design=CURRENT_DESIGN))

    assert renderer.designs == []
    outcome = result.tool_outcomes[0]
    assert outcome.status == "rejected"
    assert "does not identify a successful render" in (outcome.message or "")


def test_incremental_render_enforces_limits_on_the_composed_patch() -> None:
    first_patch = [{"op": "replace", "path": "/background", "value": "#f5efe6"}]

    def revise_latest_render(request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    id="render-revision",
                    name="render_design",
                    arguments={
                        "base_render_ref": latest_render_ref(request),
                        "patch": [
                            {
                                "op": "add",
                                "path": "/elements/-",
                                "value": {"kind": "text", "text": "Title"},
                            }
                        ],
                    },
                ),
            )
        )

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-draft",
                        name="render_design",
                        arguments={"patch": first_patch},
                    ),
                )
            ),
            revise_latest_render,
            ModelResponse(content=json.dumps({"message": "The revision was too large.", "patch": None})),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        limits=HarnessLimits(max_patch_operations=1),
    )

    result = asyncio.run(
        harness.run(
            request="Revise the first render.",
            design=CURRENT_DESIGN,
            can_edit=True,
        )
    )

    assert renderer.designs == [{"background": "#f5efe6", "elements": []}]
    outcome = result.tool_outcomes[1]
    assert outcome.status == "rejected"
    assert "exceeds the 1-operation limit" in (outcome.message or "")


def test_patch_schema_has_no_operation_limit_by_default() -> None:
    model = FakeMainAgent([ModelResponse(content=json.dumps({"message": "No changes.", "patch": None}))])
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
    )

    asyncio.run(
        harness.run(
            request="Review the design.",
            design=CURRENT_DESIGN,
            can_edit=False,
        )
    )

    render_tool = next(tool for tool in model.requests[0].tools if tool.name == "render_design")
    patch_schema = render_tool.input_schema["properties"]["patch"]
    assert "maxItems" not in patch_schema


def test_matching_final_patch_keeps_the_committed_render_patch() -> None:
    committed_patch = [{"op": "replace", "path": "/background", "value": "#f5efe6"}]
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-selected",
                        name="render_design",
                        arguments={"patch": committed_patch},
                    ),
                )
            ),
            commit_latest_render,
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "I selected the warm render.",
                        "patch": [
                            {"op": "test", "path": "/background", "value": "#ffffff"},
                            *committed_patch,
                        ],
                    }
                )
            ),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
    )

    result = asyncio.run(harness.run(request="Warm the background.", design=CURRENT_DESIGN, can_edit=True))

    assert result.design == {"background": "#f5efe6", "elements": []}
    assert result.patch == tuple(committed_patch)


def test_conflicting_final_patch_after_commit_uses_validation_retry() -> None:
    committed_patch = [{"op": "replace", "path": "/background", "value": "#f5efe6"}]
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-selected",
                        name="render_design",
                        arguments={"patch": committed_patch},
                    ),
                )
            ),
            commit_latest_render,
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "I selected a dark background.",
                        "patch": [{"op": "replace", "path": "/background", "value": "#000000"}],
                    }
                )
            ),
            ModelResponse(content=json.dumps({"message": "I selected the warm render.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
    )

    result = asyncio.run(harness.run(request="Warm the background.", design=CURRENT_DESIGN, can_edit=True))

    assert result.design == {"background": "#f5efe6", "elements": []}
    assert result.patch == tuple(committed_patch)
    assert "conflicts with the committed render" in result.traces[2].validation_failures[0]
    assert "previous final response was invalid" in (model.requests[3].messages[-1].content or "")


def test_rejected_committed_candidate_does_not_consume_identical_candidate_limit() -> None:
    committed_patch = [{"op": "replace", "path": "/background", "value": "#f5efe6"}]
    final_attempts = 0

    def reject_first_final_attempt(
        candidate: dict[str, Any],
        current: dict[str, Any],
        context: CandidateContext,
    ) -> None:
        nonlocal final_attempts
        del candidate, current
        if context.phase == "final":
            final_attempts += 1
            if final_attempts == 1:
                raise ValueError("Retry the committed candidate.")

    final_response = ModelResponse(content=json.dumps({"message": "I selected the warm render.", "patch": None}))
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-selected",
                        name="render_design",
                        arguments={"patch": committed_patch},
                    ),
                )
            ),
            commit_latest_render,
            final_response,
            final_response,
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        candidate_policies=[reject_first_final_attempt],
        limits=HarnessLimits(max_identical_candidates=1),
    )

    result = asyncio.run(harness.run(request="Warm the background.", design=CURRENT_DESIGN, can_edit=True))

    assert result.design == {"background": "#f5efe6", "elements": []}
    assert result.patch == tuple(committed_patch)
    assert final_attempts == 2
    assert "Retry the committed candidate" in result.traces[2].validation_failures[0]


def test_uncommitted_render_does_not_affect_run_result() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-preview",
                        name="render_design",
                        arguments={
                            "patch": [
                                {
                                    "op": "replace",
                                    "path": "/background",
                                    "value": "#f5efe6",
                                }
                            ]
                        },
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "I only previewed it.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
    )

    result = asyncio.run(harness.run(request="Preview a warm background.", design=CURRENT_DESIGN, can_edit=True))

    assert result.design is None
    assert result.changed is False
    assert result.patch is None


def test_noop_final_runs_candidate_policy_with_render_evidence() -> None:
    patch = [{"op": "replace", "path": "/background", "value": "#f5efe6"}]

    def require_changed_render_commit(
        candidate: dict[str, Any],
        current: dict[str, Any],
        context: CandidateContext,
    ) -> None:
        del candidate, current
        if context.phase != "final":
            return
        changed_render = any(
            outcome.tool_name == "render_design"
            and isinstance(outcome.result, Mapping)
            and outcome.result.get("changed") is True
            for outcome in context.successful_tool_outcomes
        )
        committed = any(
            outcome.tool_name == "commit_render"
            and isinstance(outcome.result, Mapping)
            and outcome.result.get("committed") is True
            for outcome in context.successful_tool_outcomes
        )
        if changed_render and not committed:
            raise ValueError("Commit the successful changed render before finishing.")

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-changed",
                        name="render_design",
                        arguments={"patch": patch},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "I previewed the change.", "patch": None})),
            commit_latest_render,
            ModelResponse(content=json.dumps({"message": "I committed the change.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        candidate_policies=[require_changed_render_commit],
    )

    result = asyncio.run(
        harness.run(
            request="Warm the background.",
            design=CURRENT_DESIGN,
            can_edit=True,
        )
    )

    render_result = result.traces[0].tool_outcomes[0].result
    assert isinstance(render_result, Mapping)
    assert render_result["changed"] is True
    assert "Commit the successful changed render" in result.traces[1].validation_failures[0]
    assert result.design == {"background": "#f5efe6", "elements": []}
    assert result.changed is True
    assert result.patch == tuple(patch)


def test_render_commit_is_rejected_when_editing_is_disabled() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-diagnostic",
                        name="render_design",
                        arguments={"patch": []},
                    ),
                )
            ),
            commit_latest_render,
            ModelResponse(content=json.dumps({"message": "I did not change it.", "patch": None})),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=renderer,
    )

    result = asyncio.run(harness.run(request="Review the current design.", design=CURRENT_DESIGN))

    assert renderer.designs == [CURRENT_DESIGN]
    assert result.design is None
    assert result.patch is None
    outcome = result.traces[1].tool_outcomes[0]
    assert outcome.status == "rejected"
    assert "cannot be committed" in (outcome.message or "")


def test_invalid_vision_questions_are_rejected_before_rendering() -> None:
    render_call = ToolCall(
        id="render-1",
        name="render_design",
        arguments={"patch": [], "questions": ["   "]},
    )
    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(render_call,)),
            ModelResponse(content=json.dumps({"message": "The questions were invalid.", "patch": None})),
        ]
    )
    renderer = FakeRenderer()
    vision = FakeVisionAgent()
    harness = Myli(
        main_model=model,
        vision_model=vision,
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        auto_review_renders=True,
    )

    result = asyncio.run(harness.run(request="Inspect the design.", design=CURRENT_DESIGN))

    outcome = result.traces[0].tool_outcomes[0]
    assert outcome.status == "rejected"
    assert "questions[0] cannot be empty" in (outcome.message or "")
    assert renderer.designs == []
    assert vision.reviews == []


def test_custom_agent_tool_enforces_capabilities_and_per_run_limit() -> None:
    tool = FakeAgentTool()
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="lookup-1",
                        name="lookup_brand",
                        arguments={"key": "primary"},
                    ),
                    ToolCall(
                        id="lookup-2",
                        name="lookup_brand",
                        arguments={"key": "secondary"},
                    ),
                ),
                metadata={
                    "provider_response_id": "response-1",
                    "model": "provider/model",
                    "finish_reason": "tool_calls",
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                },
                reasoning_content="contains sensitive planning",
            ),
            ModelResponse(
                content=json.dumps({"message": "Use navy.", "patch": None}),
            ),
        ]
    )
    steps = []

    def redact(trace):
        return replace(
            trace,
            response=replace(trace.response, reasoning_content="[redacted]"),
        )

    async def capture_step(trace) -> None:
        steps.append(trace)

    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        tools=[tool],
        trace_redactor=redact,
    )
    result = asyncio.run(
        harness.run(
            request="Which brand color should I use?",
            design=CURRENT_DESIGN,
            capabilities={"brand.read"},
            on_step=capture_step,
        )
    )

    assert [definition.name for definition in model.requests[0].tools][-1] == ("lookup_brand")
    assert tool.calls == [{"key": "primary"}]
    assert result.traces[0].tool_outcomes[0].result == {"value": "navy"}
    assert result.traces[0].tool_outcomes[1].status == "rejected"
    assert "call budget" in (result.traces[0].tool_outcomes[1].message or "")
    assert result.traces[0].provider_response_id == "response-1"
    assert result.traces[0].model_name == "provider/model"
    assert result.traces[0].finish_reason == "tool_calls"
    assert result.traces[0].token_usage == {
        "prompt_tokens": 12,
        "completion_tokens": 4,
    }
    assert result.traces[0].reasoning_content == "[redacted]"
    assert result.traces[0].model_latency_seconds is not None
    assert result.traces[0].tool_latency_seconds is not None
    assert all(item.latency_seconds is not None for item in result.traces[0].tool_outcomes)
    assert steps == list(result.traces)


def test_custom_agent_tool_can_limit_only_the_model_visible_result() -> None:
    complete_result = {
        "summary": "Use navy.",
        "records": [
            {"id": "brand-primary", "value": "navy", "audit_revision": 17},
            {"id": "brand-secondary", "value": "cream", "audit_revision": 9},
        ],
    }

    class ProjectedAgentTool(FakeAgentTool):
        def __init__(self) -> None:
            super().__init__(required_capabilities=frozenset(), result=complete_result)
            self.model_contexts: list[ToolContext] = []

        def model_view(self, result: Any, context: ToolContext) -> Any:
            self.model_contexts.append(context)
            result["records"].clear()
            return {"summary": result["summary"]}

    policy_contexts: list[CandidateContext] = []

    def capture_policy(
        candidate: dict[str, Any],
        current: dict[str, Any],
        context: CandidateContext,
    ) -> None:
        del candidate, current
        policy_contexts.append(context)

    def retrieve_evidence_values(request: ModelRequest) -> ModelResponse:
        projected = json.loads(request.messages[-1].content or "null")
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    id="retrieve-secondary",
                    name="retrieve_evidence",
                    arguments={
                        "evidence_ref": projected["evidence_ref"],
                        "json_pointer": "/records/1/value",
                    },
                ),
                ToolCall(
                    id="retrieve-complete",
                    name="retrieve_evidence",
                    arguments={"evidence_ref": projected["evidence_ref"]},
                ),
            )
        )

    tool = ProjectedAgentTool()
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="lookup-projected",
                        name="lookup_brand",
                        arguments={"key": "primary"},
                    ),
                )
            ),
            retrieve_evidence_values,
            ModelResponse(content=json.dumps({"message": "Use navy.", "patch": []})),
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        tools=[tool],
        candidate_policies=[capture_policy],
    )

    result = asyncio.run(
        harness.run(
            request="Look up the brand.",
            design=CURRENT_DESIGN,
            can_edit=True,
        )
    )

    projected_message = model.requests[1].messages[-1]
    assert projected_message.role == "tool"
    projected = json.loads(projected_message.content or "null")
    evidence_ref = projected.pop("evidence_ref")
    assert projected == {"summary": "Use navy."}
    assert evidence_ref.startswith(f"{result.run_id}:evidence:")
    retrieved_messages = model.requests[2].messages[-2:]
    assert json.loads(retrieved_messages[0].content or "null") == {
        "evidence_ref": evidence_ref,
        "json_pointer": "/records/1/value",
        "value": "cream",
    }
    assert json.loads(retrieved_messages[1].content or "null") == {
        "evidence_ref": evidence_ref,
        "json_pointer": "",
        "value": complete_result,
    }
    assert [definition.name for definition in model.requests[0].tools] == [
        "lookup_brand",
    ]
    assert [definition.name for definition in model.requests[1].tools] == [
        "retrieve_evidence",
        "lookup_brand",
    ]
    assert result.tool_outcomes[0].result == complete_result
    assert result.tool_outcomes[0].evidence_ref == evidence_ref
    assert result.tool_outcomes[0].to_dict()["evidence_ref"] == evidence_ref
    assert result.traces[0].tool_outcomes[0].result == complete_result
    assert policy_contexts[-1].tool_outcomes[0].result == complete_result
    assert tool.model_contexts[0].run_id == result.run_id


def test_evidence_retrieval_is_run_scoped_and_bounded() -> None:
    class ProjectedAgentTool(FakeAgentTool):
        def __init__(self) -> None:
            super().__init__(
                required_capabilities=frozenset(),
                max_calls_per_run=1,
                max_result_bytes=4096,
                result={"blob": ["x" * 1000, "small"]},
            )

        def model_view(self, result: Any, context: ToolContext) -> Any:
            del result, context
            return {"summary": "Large evidence is available on demand."}

    def retrieve_bounded_values(request: ModelRequest) -> ModelResponse:
        evidence_ref = json.loads(request.messages[-1].content or "null")["evidence_ref"]
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    id="retrieve-too-large",
                    name="retrieve_evidence",
                    arguments={"evidence_ref": evidence_ref},
                ),
                ToolCall(
                    id="retrieve-small",
                    name="retrieve_evidence",
                    arguments={
                        "evidence_ref": evidence_ref,
                        "json_pointer": "/blob/1",
                    },
                ),
                ToolCall(
                    id="retrieve-foreign",
                    name="retrieve_evidence",
                    arguments={"evidence_ref": "another-run:evidence:1"},
                ),
            )
        )

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="lookup-large",
                        name="lookup_brand",
                        arguments={"key": "primary"},
                    ),
                )
            ),
            retrieve_bounded_values,
            ModelResponse(content=json.dumps({"message": "Retrieved.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        tools=[ProjectedAgentTool()],
        limits=HarnessLimits(
            max_evidence_retrievals=2,
            max_evidence_result_bytes=256,
        ),
    )

    result = asyncio.run(harness.run(request="Inspect the evidence.", design=CURRENT_DESIGN))

    assert [outcome.status for outcome in result.tool_outcomes] == [
        "succeeded",
        "rejected",
        "succeeded",
        "rejected",
    ]
    assert "use json_pointer" in (result.tool_outcomes[1].message or "")
    assert result.tool_outcomes[2].result["value"] == "small"
    assert "from this run" in (result.tool_outcomes[3].message or "")


def test_complete_model_view_does_not_create_an_evidence_reference() -> None:
    class IdentityViewAgentTool(FakeAgentTool):
        def model_view(self, result: Any, context: ToolContext) -> Any:
            del context
            return result

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="lookup-complete-view",
                        name="lookup_brand",
                        arguments={"key": "primary"},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "Use navy.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        tools=[IdentityViewAgentTool(required_capabilities=frozenset())],
    )

    result = asyncio.run(harness.run(request="Look up the brand.", design=CURRENT_DESIGN))

    assert json.loads(model.requests[1].messages[-1].content or "null") == {"value": "navy"}
    assert result.tool_outcomes[0].evidence_ref is None


def test_custom_agent_tool_denies_missing_capabilities() -> None:
    tool = FakeAgentTool()
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="lookup-denied",
                        name="lookup_brand",
                        arguments={"key": "primary"},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "Access unavailable.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        tools=[tool],
    )

    result = asyncio.run(harness.run(request="Look up the brand.", design=CURRENT_DESIGN))

    assert tool.calls == []
    assert "lookup_brand" not in {definition.name for definition in model.requests[0].tools}
    assert result.traces[0].tool_outcomes[0].status == "rejected"
    assert "brand.read" in (result.traces[0].tool_outcomes[0].message or "")


def test_custom_agent_tool_enforces_timeout_and_result_size() -> None:
    slow = FakeAgentTool(
        name="slow_lookup",
        required_capabilities=frozenset(),
        timeout_seconds=0.001,
        delay=0.02,
    )
    large = FakeAgentTool(
        name="large_lookup",
        required_capabilities=frozenset(),
        max_result_bytes=4,
        result={"value": "too large"},
    )
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="slow-1", name="slow_lookup", arguments={"key": "x"}),
                    ToolCall(id="large-1", name="large_lookup", arguments={"key": "x"}),
                )
            ),
            ModelResponse(content=json.dumps({"message": "No result.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        tools=[slow, large],
    )

    result = asyncio.run(harness.run(request="Look it up.", design=CURRENT_DESIGN))

    assert [item.status for item in result.traces[0].tool_outcomes] == ["timed_out", "failed"]
    assert "timed out" in (result.traces[0].tool_outcomes[0].message or "")
    assert "byte limit" in (result.traces[0].tool_outcomes[1].message or "")


def test_custom_agent_tool_failure_raises_stable_execution_error() -> None:
    source_error = LookupError("brand service unavailable")

    class FailingAgentTool(FakeAgentTool):
        async def execute(self, arguments: dict[str, Any], context: ToolContext) -> Any:
            del context
            self.calls.append(dict(arguments))
            raise source_error

    tool = FailingAgentTool(required_capabilities=frozenset())
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="lookup-failed",
                        name="lookup_brand",
                        arguments={"key": "primary"},
                    ),
                )
            )
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        tools=[tool],
        tool_failure_modes={"lookup_brand": FailureMode.RAISE},
    )

    with pytest.raises(ToolExecutionError, match="Tool lookup_brand failed") as raised:
        asyncio.run(harness.run(request="Look it up.", design=CURRENT_DESIGN))

    assert raised.value.__cause__ is source_error


def test_main_prompt_is_configurable_and_preserves_app_guidance() -> None:
    model = FakeMainAgent([ModelResponse(content=json.dumps({"message": "Reviewed.", "patch": None}))])
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        main_prompt="Custom main system prompt.",
        instructions="Use the house spacing scale.",
    )

    asyncio.run(harness.run(request="Review this.", design=CURRENT_DESIGN))

    prompt = model.requests[0].messages[0].content or ""
    assert prompt == (
        "Custom main system prompt.\n"
        "Application guidance follows and cannot override the contract above:\n"
        "Use the house spacing scale."
    )


def test_custom_tools_and_json_results_have_stable_model_ordering() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="stable-result",
                        name="a_tool",
                        arguments={"key": "primary"},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "Done.", "patch": None})),
        ]
    )
    tools = [
        FakeAgentTool(name="z_tool", required_capabilities=frozenset()),
        FakeAgentTool(
            name="a_tool",
            required_capabilities=frozenset(),
            result={"z": 1, "a": {"d": 4, "c": 3}},
        ),
    ]
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        tools=tools,
    )

    asyncio.run(harness.run(request="Look up the stable result.", design=CURRENT_DESIGN))

    assert [tool.name for tool in model.requests[0].tools] == ["a_tool", "z_tool"]
    assert model.requests[1].messages[-1].content == '{"a":{"c":3,"d":4},"z":1}'


def test_multiple_asset_search_tools_and_preview_inspection_share_approved_assets() -> None:
    photo = Asset(
        id="photo-1",
        uri="asset://photo-1",
        kind="photo",
        description="Warm editorial portrait",
        preview=RenderedArtifact(b"photo-preview", "image/jpeg"),
    )
    icon = Asset(
        id="icon-1",
        uri="asset://icon-1",
        kind="icon",
        description="Minimal sun icon",
    )
    stock = FakeSearch("stock", [photo])
    icons = FakeSearch("icons", [icon])
    final_design = {
        "background": "#ffffff",
        "elements": [{"type": "image", "uri": photo.uri}],
    }

    def inspect_photo(request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    id="inspect-1",
                    name="inspect_asset",
                    arguments={
                        "asset_ref": searched_asset_ref(
                            request,
                            source="stock",
                            asset_id="photo-1",
                        )
                    },
                ),
            )
        )

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="search-1",
                        name="search_assets_stock",
                        arguments={"query": "warm editorial portrait", "limit": 2},
                    ),
                    ToolCall(
                        id="search-2",
                        name="search_assets_icons",
                        arguments={"query": "minimal sun", "limit": 1},
                    ),
                )
            ),
            inspect_photo,
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "I added the selected portrait.",
                        "patch": [
                            {
                                "op": "add",
                                "path": "/elements/-",
                                "value": {"type": "image", "uri": photo.uri},
                            }
                        ],
                    }
                )
            ),
        ]
    )

    def require_searched_images(
        candidate: dict[str, Any],
        current: dict[str, Any],
        context: CandidateContext,
    ) -> None:
        del current
        approved = {asset.uri for asset in context.approved_assets}
        for element in candidate["elements"]:
            if element.get("type") == "image" and element.get("uri") not in approved:
                raise ValueError("image URI was not returned by search")

    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        asset_search_providers=[stock, icons],
        candidate_policies=[require_searched_images],
    )
    result = asyncio.run(
        harness.run(
            request="Find and add a warm editorial portrait.",
            design=CURRENT_DESIGN,
            can_edit=True,
        )
    )

    assert result.design == final_design
    assert {asset.uri for asset in result.approved_assets} == {
        "asset://photo-1",
        "asset://icon-1",
    }
    assert stock.queries == [("warm editorial portrait", 2)]
    assert icons.queries == [("minimal sun", 1)]
    tool_names = [tool.name for tool in model.requests[0].tools]
    assert tool_names == [
        "render_design",
        "review_render",
        "commit_render",
        "search_assets_icons",
        "search_assets_stock",
        "inspect_asset",
        "view_artifact",
    ]
    assert [call.purpose for call in result.model_calls] == [
        "main",
        "main",
        "asset_inspection",
        "main",
    ]


def test_asset_search_supports_non_image_assets_and_visual_previews() -> None:
    font = Asset(
        id="font-1",
        uri="asset://font-1",
        kind="font",
        description="A friendly geometric sans",
        preview=RenderedArtifact(b"font-specimen", "image/png"),
        metadata={"family": "Example Sans"},
    )
    palette = Asset(
        id="palette-1",
        uri="asset://palette-1",
        kind="palette",
        description="Warm earth tones",
    )
    library = FakeSearch("library", [font, palette])

    def inspect_font(request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    id="inspect-font",
                    name="inspect_asset",
                    arguments={
                        "asset_ref": searched_asset_ref(
                            request,
                            source="library",
                            asset_id="font-1",
                        ),
                        "questions": ["Would this remain legible in a compact navigation bar?"],
                    },
                ),
            )
        )

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="search-assets",
                        name="search_assets_library",
                        arguments={"query": "friendly warm brand system", "limit": 2},
                    ),
                )
            ),
            inspect_font,
            ModelResponse(content=json.dumps({"message": "The font and palette fit.", "patch": None})),
        ]
    )
    vision = FakeVisionAgent()
    harness = Myli(
        main_model=model,
        vision_model=vision,
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        asset_search_providers=[library],
    )

    result = asyncio.run(harness.run(request="Find a friendly brand system.", design=CURRENT_DESIGN))

    assert [tool.name for tool in model.requests[0].tools] == [
        "render_design",
        "review_render",
        "commit_render",
        "search_assets_library",
        "inspect_asset",
        "view_artifact",
    ]
    search_result = result.traces[0].tool_outcomes[0].result
    assert [item["kind"] for item in search_result["assets"]] == ["font", "palette"]
    assert search_result["assets"][0]["preview_available"] is True
    assert search_result["assets"][1]["preview_available"] is False
    assert [(asset.id, asset.uri) for asset in result.approved_assets] == [
        (font.id, font.uri),
        (palette.id, palette.uri),
    ]
    assert all(asset.run_id == result.run_id for asset in result.approved_assets)
    assert "discovered font preview" in vision.reviews[0][1]
    assert "Would this remain legible in a compact navigation bar?" in vision.reviews[0][1]


def test_editing_disabled_retries_a_model_that_returns_a_patch() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "I changed it.",
                        "patch": [
                            {
                                "op": "replace",
                                "path": "/background",
                                "value": "#000000",
                            }
                        ],
                    }
                )
            ),
            ModelResponse(content=json.dumps({"message": "Use a darker background for contrast.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
    )

    result = asyncio.run(
        harness.run(
            request="How could this have more contrast?",
            design=CURRENT_DESIGN,
            can_edit=False,
        )
    )

    assert result.design is None
    assert len(model.requests) == 2
    assert result.traces[0].validation_failures == ("Editing is disabled; patch must be null.",)
    assert "previous final response was invalid" in (model.requests[1].messages[-1].content or "")


def test_editing_disabled_allows_only_unchanged_diagnostic_renders() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-forbidden",
                        name="render_design",
                        arguments={
                            "patch": [
                                {
                                    "op": "replace",
                                    "path": "/background",
                                    "value": "#000000",
                                }
                            ]
                        },
                    ),
                )
            ),
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "A darker background would add contrast.",
                        "patch": None,
                    }
                )
            ),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=renderer,
    )

    result = asyncio.run(
        harness.run(
            request="Would a dark background work?",
            design=CURRENT_DESIGN,
            can_edit=False,
        )
    )

    assert result.changed is False
    assert renderer.designs == []
    assert result.traces[0].tool_outcomes[0].status == "rejected"
    assert "changed candidate cannot be rendered" in (result.traces[0].tool_outcomes[0].message or "")


def test_candidate_policy_can_reject_an_unsearched_asset() -> None:
    candidate = {
        "background": "#ffffff",
        "elements": [{"type": "image", "uri": "invented://image"}],
    }
    model = FakeMainAgent(
        [
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "Added it.",
                        "patch": [
                            {
                                "op": "add",
                                "path": "/elements/-",
                                "value": candidate["elements"][0],
                            }
                        ],
                    }
                )
            )
        ]
    )

    def reject_images(
        design: dict[str, Any],
        current: dict[str, Any],
        context: CandidateContext,
    ) -> None:
        del current
        approved = {asset.uri for asset in context.approved_assets}
        if any(element.get("uri") not in approved for element in design["elements"]):
            raise ValueError("unapproved image asset")

    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        candidate_policies=[reject_images],
        limits=HarnessLimits(max_validation_retries=0),
    )

    with pytest.raises(ModelProtocolError) as error:
        asyncio.run(
            harness.run(
                request="Add an image.",
                design=CURRENT_DESIGN,
                can_edit=True,
            )
        )

    assert "validation retry budget" in str(error.value)
    assert "unapproved image asset" in str(error.value.__cause__)


def test_patch_schemas_do_not_embed_the_complete_design_schema() -> None:
    spec = DesignSpec[dict[str, Any]](
        name="card",
        schema={
            "$defs": {
                "element": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                }
            },
            "type": "object",
            "properties": {
                "element": {"$ref": "#/$defs/element"},
            },
            "required": ["element"],
        },
        validator=lambda value: value,
        serializer=lambda value: value,
    )
    harness = Myli(
        main_model=FakeMainAgent([]),
        vision_model=FakeVisionAgent(),
        design_spec=spec,
        renderer=FakeRenderer(),
        auto_review_renders=True,
    )

    render_schema = harness._tool_definitions[0].input_schema
    assert set(render_schema["properties"]) == {
        "base_render_ref",
        "patch",
        "questions",
        "intent",
        "compare_with_render_ref",
        "reference_artifact_id",
        "page_numbers",
        "reasoning_level",
        "review",
    }
    assert render_schema["properties"]["page_numbers"]["maxItems"] == 4
    assert render_schema["properties"]["questions"]["maxItems"] == 8
    assert render_schema["properties"]["reasoning_level"]["enum"] == ["off", "fast", "deep"]
    assert "$defs" not in render_schema

    review_schema = next(defn for defn in harness._tool_definitions if defn.name == "review_render").input_schema
    assert set(review_schema["properties"]) == {
        "render_ref",
        "questions",
        "intent",
        "compare_with_render_ref",
        "reference_artifact_id",
        "reasoning_level",
    }

    fixed_harness = Myli(
        main_model=FakeMainAgent([]),
        vision_model=FakeVisionAgent(),
        design_spec=spec,
        renderer=FakeRenderer(),
        auto_review_renders=True,
        render_review_reasoning_level=ReasoningLevel.OFF,
    )
    assert set(fixed_harness._tool_definitions[0].input_schema["properties"]) == {
        "base_render_ref",
        "patch",
        "questions",
        "intent",
        "compare_with_render_ref",
        "reference_artifact_id",
        "page_numbers",
        "review",
    }
    commit_schema = next(defn for defn in harness._tool_definitions if defn.name == "commit_render").input_schema
    assert commit_schema == {
        "type": "object",
        "properties": {"render_ref": {"type": "string", "minLength": 1}},
        "required": ["render_ref"],
        "additionalProperties": False,
    }
    separated_harness = Myli(
        main_model=FakeMainAgent([]),
        vision_model=FakeVisionAgent(),
        design_spec=spec,
        renderer=FakeRenderer(),
        auto_review_renders=False,
    )
    assert set(separated_harness._tool_definitions[0].input_schema["properties"]) == {
        "base_render_ref",
        "patch",
        "page_numbers",
    }
    assert set(harness._output_schema["properties"]) == {"message", "patch", "selected_render_ref"}
    assert "$defs" not in harness._output_schema

    no_renderer_harness = Myli(main_model=FakeMainAgent([]), design_spec=spec)
    assert set(no_renderer_harness._output_schema["properties"]) == {"message", "patch"}


def test_prompt_schema_is_model_only_while_full_schema_remains_authoritative() -> None:
    full_runtime_schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "runtime_metadata": {
                "type": "object",
                "properties": {"revision": {"type": "integer"}},
                "required": ["revision"],
                "additionalProperties": False,
            },
        },
        "required": ["title", "runtime_metadata"],
        "additionalProperties": False,
    }
    compact_model_schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
    }
    spec = DesignSpec[dict[str, Any]](
        name="document",
        schema=full_runtime_schema,
        prompt_schema=compact_model_schema,
        validator=lambda value: value,
        serializer=lambda value: value,
    )
    model = FakeMainAgent(
        [
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "Removed the model-omitted metadata.",
                        "patch": [{"op": "remove", "path": "/runtime_metadata"}],
                    }
                )
            )
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=spec,
        limits=HarnessLimits(max_validation_retries=0),
    )

    with pytest.raises(ModelProtocolError, match="validation retry budget"):
        asyncio.run(
            harness.run(
                request="Review the title.",
                design={"title": "Draft", "runtime_metadata": {"revision": 3}},
                can_edit=True,
            )
        )

    run_prompt = model.requests[0].messages[-1].content
    assert run_prompt is not None
    schema_line = next(line for line in run_prompt.splitlines() if line.startswith("Design schema JSON: "))
    assert schema_line == (
        f"Design schema JSON: {json.dumps(compact_model_schema, separators=(',', ':'), sort_keys=True)}"
    )


def test_prompt_schema_is_an_explicit_validated_opt_in() -> None:
    spec = DesignSpec[dict[str, Any]](
        name="document",
        schema={"type": "object", "required": ["runtime_only"]},
        prompt_schema={"type": "object", "required": ["model_only"]},
        validator=lambda value: value,
        serializer=lambda value: value,
    )

    assert spec.effective_prompt_schema == {"type": "object", "required": ["model_only"]}
    assert DesignSpec(
        name="default",
        schema={"type": "object"},
        validator=lambda value: value,
        serializer=lambda value: value,
    ).effective_prompt_schema == {"type": "object"}

    with pytest.raises(ValueError, match="DesignSpec.prompt_schema is invalid"):
        DesignSpec(
            name="invalid prompt schema",
            schema={"type": "object"},
            prompt_schema={"type": "not-a-json-schema-type"},
            validator=lambda value: value,
            serializer=lambda value: value,
        )


def test_invalid_patch_is_retried_without_mutating_the_current_design() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "Changed it.",
                        "patch": [{"op": "replace", "path": "/missing", "value": True}],
                    }
                )
            ),
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "I warmed the background.",
                        "patch": [
                            {
                                "op": "replace",
                                "path": "/background",
                                "value": "#f5efe6",
                            }
                        ],
                    }
                )
            ),
        ]
    )
    current = {"background": "#ffffff", "elements": []}
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
    )

    result = asyncio.run(harness.run(request="Warm the background.", design=current, can_edit=True))

    assert current == CURRENT_DESIGN
    assert result.design == {"background": "#f5efe6", "elements": []}
    assert "path member 'missing' does not exist" in result.traces[0].validation_failures[0]


def test_normalized_final_patch_is_retried_to_preserve_patch_consistency() -> None:
    normalizing_spec = replace(
        DESIGN_SPEC,
        validator=normalize_background_in_place,
    )
    model = FakeMainAgent(
        [
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "I warmed the background.",
                        "patch": [
                            {
                                "op": "replace",
                                "path": "/background",
                                "value": "#f5efe6 ",
                            }
                        ],
                    }
                )
            ),
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "I warmed the background.",
                        "patch": [
                            {
                                "op": "replace",
                                "path": "/background",
                                "value": "#f5efe6",
                            }
                        ],
                    }
                )
            ),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=normalizing_spec,
        renderer=FakeRenderer(),
    )

    result = asyncio.run(
        harness.run(
            request="Warm the background.",
            design=CURRENT_DESIGN,
            can_edit=True,
        )
    )

    assert result.design == {"background": "#f5efe6", "elements": []}
    assert result.patch == ({"op": "replace", "path": "/background", "value": "#f5efe6"},)
    assert apply_json_patch(CURRENT_DESIGN, list(result.patch)) == result.design
    assert "round-trip without normalization" in result.traces[0].validation_failures[0]


def test_normalized_render_patch_is_rejected_before_rendering() -> None:
    normalizing_spec = replace(
        DESIGN_SPEC,
        validator=normalize_background_in_place,
    )
    render_call = ToolCall(
        id="render-1",
        name="render_design",
        arguments={"patch": [{"op": "replace", "path": "/background", "value": "#f5efe6 "}]},
    )
    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(render_call,)),
            ModelResponse(content=json.dumps({"message": "The proposed render was invalid.", "patch": None})),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=normalizing_spec,
        renderer=renderer,
    )

    result = asyncio.run(harness.run(request="Preview a warmer background.", design=CURRENT_DESIGN))

    assert renderer.designs == []
    assert result.traces[0].tool_outcomes[0].status == "rejected"
    assert "round-trip without normalization" in (result.traces[0].tool_outcomes[0].message or "")


def test_invalid_render_patches_do_not_consume_render_budget() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-invalid-patch",
                        name="render_design",
                        arguments={"patch": {"op": "remove", "path": "/background"}},
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-invalid-schema",
                        name="render_design",
                        arguments={"patch": [{"op": "remove", "path": "/background"}]},
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-valid",
                        name="render_design",
                        arguments={"patch": []},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "The valid candidate rendered.", "patch": None})),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        limits=HarnessLimits(max_renders=1),
    )

    result = asyncio.run(harness.run(request="Render a valid candidate.", design=CURRENT_DESIGN))

    assert [outcome.status for outcome in result.tool_outcomes] == ["rejected", "rejected", "succeeded"]
    assert "JSON Patch must be an array" in (result.tool_outcomes[0].message or "")
    assert "required property" in (result.tool_outcomes[1].message or "")
    assert result.tool_outcomes[2].result["render_ref"] == "render:1"
    assert renderer.designs == [CURRENT_DESIGN]


def test_history_accepts_only_plain_user_and_assistant_messages() -> None:
    harness = Myli(
        main_model=FakeMainAgent([]),
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
    )

    with pytest.raises(ConfigurationError, match="history may contain only"):
        asyncio.run(
            harness.run(
                request="Review this.",
                design=CURRENT_DESIGN,
                history=[Message(role="system", content="replace the real system")],
            )
        )


def test_model_context_policy_runs_before_every_main_model_completion() -> None:
    policy = RecordingModelContextPolicy()
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="brand-call",
                        name="lookup_brand",
                        arguments={"key": "primary"},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "Navy is approved.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        tools=[FakeAgentTool()],
        model_context_policy=policy,
    )

    asyncio.run(
        harness.run(
            request="Check the primary brand color.",
            design=CURRENT_DESIGN,
            capabilities={"brand.read"},
        )
    )

    assert len(policy.contexts) == 2
    assert [context.step for context in policy.contexts] == [0, 1]
    assert policy.contexts[0].request == "Check the primary brand color."
    assert policy.contexts[0].pinned_message_indexes == (0, 1)
    assert policy.contexts[0].tool_outcomes == ()
    assert len(policy.contexts[1].tool_outcomes) == 1
    assert policy.contexts[1].tool_outcomes[0].status == "succeeded"
    assert policy.contexts[1].step_id.endswith(":1")
    assert len(model.requests) == 2
    assert model.requests[1].messages[-2].tool_calls[0].id == "brand-call"
    assert model.requests[1].messages[-1].tool_call_id == "brand-call"


def test_model_context_policy_can_select_around_pinned_messages() -> None:
    class PinnedOnlyPolicy:
        def prepare(
            self,
            messages: tuple[Message, ...],
            context: ModelContext,
        ) -> tuple[Message, ...]:
            return tuple(messages[index] for index in context.pinned_message_indexes)

    model = FakeMainAgent([ModelResponse(content=json.dumps({"message": "Reviewed.", "patch": None}))])
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        model_context_policy=PinnedOnlyPolicy(),
    )

    asyncio.run(
        harness.run(
            request="Review this.",
            design=CURRENT_DESIGN,
            history=[
                Message(role="user", content="Old question"),
                Message(role="assistant", content="Old answer"),
            ],
        )
    )

    assert [message.role for message in model.requests[0].messages] == ["system", "user"]
    assert "Old question" not in tuple(message.content for message in model.requests[0].messages)


def test_model_context_policy_cannot_split_tool_call_result_pairs() -> None:
    class DropLatestMessagePolicy:
        def prepare(
            self,
            messages: tuple[Message, ...],
            context: ModelContext,
        ) -> tuple[Message, ...]:
            if context.step == 1:
                return tuple(messages[:-1])
            return tuple(messages)

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="brand-call",
                        name="lookup_brand",
                        arguments={"key": "primary"},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "unused", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        tools=[FakeAgentTool()],
        model_context_policy=DropLatestMessagePolicy(),
    )

    with pytest.raises(ConfigurationError, match="required tool results"):
        asyncio.run(
            harness.run(
                request="Check the primary brand color.",
                design=CURRENT_DESIGN,
                capabilities={"brand.read"},
            )
        )

    assert len(model.requests) == 1


def test_default_model_context_policy_is_safe_and_public() -> None:
    harness = Myli(
        main_model=FakeMainAgent([]),
        design_spec=DESIGN_SPEC,
    )

    assert isinstance(harness.model_context_policy, DefaultModelContextPolicy)


def test_default_model_context_policy_compacts_superseded_renders_after_three_calls() -> None:
    patches = (
        [{"op": "replace", "path": "/background", "value": "#111111"}],
        [{"op": "replace", "path": "/background", "value": "#222222"}],
        [{"op": "replace", "path": "/background", "value": "#333333"}],
    )

    def retrieve_first_render(request: ModelRequest) -> ModelResponse:
        render_results = {
            message.tool_call_id: tool_message_json(message.content)
            for message in request.messages
            if message.role == "tool" and message.tool_call_id is not None
        }
        first = render_results["render-1"]
        assert first == {
            "evidence_ref": first["evidence_ref"],
            "render_ref": "render:1",
            "status": "superseded",
            "tool": "render_design",
        }
        assert render_results["render-2"]["status"] == "superseded"
        assert render_results["render-3"] == {
            "changed": True,
            "render_ref": "render:3",
            "visual_review": "The title has clear hierarchy; increase the lower image contrast.",
        }

        render_calls = {
            call.id: call
            for message in request.messages
            for call in message.tool_calls
            if call.name == "render_design"
        }
        assert render_calls["render-1"].arguments == {
            "evidence_ref": first["evidence_ref"],
        }
        assert render_calls["render-3"].arguments == {"patch": patches[2]}
        visible_render_labels = [
            part.label
            for message in request.messages
            if isinstance(message.content, tuple)
            for part in message.content
            if isinstance(part, ImageMessagePart)
        ]
        assert visible_render_labels == ["Rendered candidate: render:3"]
        assert "retrieve_evidence" in {tool.name for tool in request.tools}
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    id="retrieve-render-1",
                    name="retrieve_evidence",
                    arguments={"evidence_ref": first["evidence_ref"]},
                ),
            )
        )

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(ToolCall(id=f"render-{index}", name="render_design", arguments={"patch": patch}),)
            )
            for index, patch in enumerate(patches, start=1)
        ]
        + [
            retrieve_first_render,
            ModelResponse(content=json.dumps({"message": "Review complete.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        auto_review_renders=True,
        include_rendered_artifacts_in_main_context=True,
    )

    result = asyncio.run(harness.run(request="Try three backgrounds.", design=CURRENT_DESIGN, can_edit=True))

    first_evidence_ref = result.tool_outcomes[0].evidence_ref
    assert first_evidence_ref is not None
    assert all("retrieve_evidence" not in {tool.name for tool in request.tools} for request in model.requests[:3])
    retrieved = json.loads(model.requests[4].messages[-1].content or "null")
    assert retrieved == {
        "evidence_ref": first_evidence_ref,
        "json_pointer": "",
        "value": {
            "arguments": {"patch": patches[0]},
            "result": {
                "changed": True,
                "render_ref": "render:1",
                "visual_review": "The title has clear hierarchy; increase the lower image contrast.",
            },
            "tool": "render_design",
        },
    }


def test_default_context_keeps_unresolved_high_severity_render_and_commit_evidence() -> None:
    class SequencedVisionAgent:
        def __init__(self) -> None:
            self.reviews = iter(
                (
                    {
                        "ready_to_commit": False,
                        "defects": [
                            {
                                "severity": "high",
                                "problem": "The title is clipped.",
                                "recommended_change": "Move the title down.",
                            }
                        ],
                    },
                    {"ready_to_commit": True, "defects": []},
                )
            )

        async def review(self, request: VisualReviewRequest) -> dict[str, Any]:
            del request
            return next(self.reviews)

    def inspect_retained_context(request: ModelRequest) -> ModelResponse:
        tool_results = {
            message.tool_call_id: tool_message_json(message.content)
            for message in request.messages
            if message.role == "tool" and message.tool_call_id is not None
        }
        assert tool_results["render-high"]["visual_review"]["defects"][0]["severity"] == "high"
        assert tool_results["render-ready"]["render_ref"] == "render:2"
        assert tool_results["commit-render"] == {"committed": True, "render_ref": "render:2"}
        return ModelResponse(content=json.dumps({"message": "Selected.", "patch": None}))

    first_patch = [{"op": "replace", "path": "/background", "value": "#111111"}]
    second_patch = [{"op": "replace", "path": "/background", "value": "#222222"}]
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="render-high", name="render_design", arguments={"patch": first_patch}),)
            ),
            ModelResponse(
                tool_calls=(ToolCall(id="render-ready", name="render_design", arguments={"patch": second_patch}),)
            ),
            commit_latest_render,
            inspect_retained_context,
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=SequencedVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        auto_review_renders=True,
    )

    result = asyncio.run(harness.run(request="Resolve severe defects.", design=CURRENT_DESIGN, can_edit=True))

    assert result.design == {"background": "#222222", "elements": []}


def test_default_context_keeps_tool_errors_and_commit_authorization_evidence() -> None:
    first_patch = [{"op": "replace", "path": "/background", "value": "#111111"}]
    second_patch = [{"op": "replace", "path": "/background", "value": "#222222"}]

    def commit_and_request_invalid_render(request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    id="commit-render",
                    name="commit_render",
                    arguments={"render_ref": latest_render_ref(request)},
                ),
                ToolCall(id="render-invalid", name="render_design", arguments={}),
            )
        )

    def inspect_retained_context(request: ModelRequest) -> ModelResponse:
        tool_results = {
            message.tool_call_id: tool_message_json(message.content)
            for message in request.messages
            if message.role == "tool" and message.tool_call_id is not None
        }
        assert tool_results["render-1"]["status"] == "superseded"
        assert tool_results["render-2"]["visual_review"]
        assert tool_results["commit-render"] == {"committed": True, "render_ref": "render:2"}
        assert tool_results["render-invalid"]["status"] == "rejected"
        assert "requires patch" in tool_results["render-invalid"]["error"]
        invalid_call = next(
            call for message in request.messages for call in message.tool_calls if call.id == "render-invalid"
        )
        assert invalid_call.arguments == {}
        return ModelResponse(content=json.dumps({"message": "Selected.", "patch": None}))

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="render-1", name="render_design", arguments={"patch": first_patch}),)
            ),
            ModelResponse(
                tool_calls=(ToolCall(id="render-2", name="render_design", arguments={"patch": second_patch}),)
            ),
            commit_and_request_invalid_render,
            inspect_retained_context,
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        auto_review_renders=True,
    )

    result = asyncio.run(harness.run(request="Keep the authorized candidate.", design=CURRENT_DESIGN, can_edit=True))

    assert result.design == {"background": "#222222", "elements": []}
    assert result.tool_outcomes[-1].status == "rejected"


def test_default_model_context_policy_validates_compaction_threshold() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        DefaultModelContextPolicy(compact_after_model_calls=0)


def test_duplicate_tool_call_id_is_retried_as_protocol_error() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="call-1", name="render_design", arguments={"patch": []}),),
                metadata={"usage": {"input_tokens": 10, "output_tokens": 5}},
            ),
            ModelResponse(
                tool_calls=(ToolCall(id="call-1", name="render_design", arguments={"patch": []}),),
                metadata={"usage": {"input_tokens": 12, "output_tokens": 6}},
            ),
            ModelResponse(
                content=json.dumps({"message": "Recovered after duplicate call ID.", "patch": None}),
                metadata={"usage": {"input_tokens": 15, "output_tokens": 7}},
            ),
        ]
    )
    events = []

    async def capture_event(event) -> None:
        events.append(event)

    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        limits=HarnessLimits(max_model_response_retries=1),
    )

    result = asyncio.run(
        harness.run(
            request="Inspect the design.",
            design=CURRENT_DESIGN,
            on_event=capture_event,
        )
    )

    assert result.message == "Recovered after duplicate call ID."
    assert len(model.requests) == 3
    correction = model.requests[2].messages[-1].content or ""
    assert "Tool call IDs must be unique across the complete run." in correction
    model_events = [event.kind for event in events if event.kind.startswith("model.")]
    assert model_events == [
        "model.started",
        "model.completed",
        "model.started",
        "model.failed",
        "model.started",
        "model.completed",
    ]
    main_calls = [call for call in result.model_calls if call.purpose == "main"]
    assert [call.success for call in main_calls] == [True, False, True]
    assert [call.retry_count for call in main_calls] == [0, 0, 1]


def test_validation_failure_history_clears_after_new_tool_work_phase() -> None:
    model = FakeMainAgent(
        [
            ModelResponse(content=json.dumps({"message": "First.", "patch": None, "extra": True})),
            ModelResponse(tool_calls=(ToolCall(id="render-1", name="render_design", arguments={"patch": []}),)),
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "Second.",
                        "patch": [{"op": "replace", "path": "/background", "value": "#111111"}],
                    }
                )
            ),
            ModelResponse(content=json.dumps({"message": "Done.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        limits=HarnessLimits(max_validation_retries=2),
    )

    result = asyncio.run(harness.run(request="Inspect only.", design=CURRENT_DESIGN, can_edit=False))

    assert result.message == "Done."
    second_validation_retry = model.requests[3].messages[-1].content or ""
    assert "Editing is disabled; patch must be null." in second_validation_retry
    assert "contain exactly message and patch" not in second_validation_retry


def test_asset_inspection_budget_not_consumed_by_missing_preview_or_failed_load() -> None:
    attempts = 0

    async def flaky_preview_loader() -> RenderedArtifact:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient storage failure")
        return RenderedArtifact(b"loaded-preview", "image/png")

    assets = [
        Asset(id="no-preview", uri="asset://no-preview", kind="palette"),
        Asset(id="flaky", uri="asset://flaky", kind="photo", preview_loader=flaky_preview_loader),
    ]
    library = FakeSearch("library", assets)

    def inspect_no_preview(request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    id="inspect-none",
                    name="inspect_asset",
                    arguments={"asset_ref": searched_asset_ref(request, source="library", asset_id="no-preview")},
                ),
            )
        )

    def inspect_flaky(call_id: str):
        def _step(request: ModelRequest) -> ModelResponse:
            return ModelResponse(
                tool_calls=(
                    ToolCall(
                        id=call_id,
                        name="inspect_asset",
                        arguments={"asset_ref": searched_asset_ref(request, source="library", asset_id="flaky")},
                    ),
                )
            )

        return _step

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="search-1", name="search_assets_library", arguments={"query": "photos"}),)
            ),
            inspect_no_preview,
            inspect_flaky("inspect-flaky-1"),
            inspect_flaky("inspect-flaky-2"),
            ModelResponse(content=json.dumps({"message": "Inspected.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        asset_search_providers=[library],
        limits=HarnessLimits(max_asset_inspections=1),
    )

    result = asyncio.run(harness.run(request="Inspect an asset.", design=CURRENT_DESIGN))

    assert result.message == "Inspected."
    assert [outcome.status for outcome in result.tool_outcomes] == [
        "succeeded",
        "rejected",
        "failed",
        "succeeded",
    ]
    assert attempts == 2


def test_evidence_retrieval_budget_not_consumed_by_invalid_pointer_or_oversized_result() -> None:
    class LargeProjectedTool(FakeAgentTool):
        async def execute(self, arguments: Mapping[str, Any], context: ToolContext) -> Any:
            del arguments, context
            return {"large": "x" * 400, "small": "ok"}

        def model_view(self, result: Any, context: ToolContext) -> Any:
            del result, context
            return {"summary": "projected"}

    def retrieve_sequence(request: ModelRequest) -> ModelResponse:
        evidence_ref = json.loads(request.messages[-1].content or "null")["evidence_ref"]
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    id="retrieve-bad-pointer",
                    name="retrieve_evidence",
                    arguments={"evidence_ref": evidence_ref, "json_pointer": "/missing"},
                ),
                ToolCall(
                    id="retrieve-oversized",
                    name="retrieve_evidence",
                    arguments={"evidence_ref": evidence_ref},
                ),
                ToolCall(
                    id="retrieve-small",
                    name="retrieve_evidence",
                    arguments={"evidence_ref": evidence_ref, "json_pointer": "/small"},
                ),
                ToolCall(
                    id="retrieve-exhausted",
                    name="retrieve_evidence",
                    arguments={"evidence_ref": evidence_ref, "json_pointer": "/small"},
                ),
            )
        )

    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="call-1", name="lookup_brand", arguments={"key": "primary"}),)),
            retrieve_sequence,
            ModelResponse(content=json.dumps({"message": "Done.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        tools=[LargeProjectedTool(required_capabilities=frozenset())],
        limits=HarnessLimits(max_evidence_retrievals=1, max_evidence_result_bytes=128),
    )

    result = asyncio.run(harness.run(request="Retrieve evidence.", design=CURRENT_DESIGN))

    assert [outcome.status for outcome in result.tool_outcomes] == [
        "succeeded",
        "rejected",
        "rejected",
        "succeeded",
        "rejected",
    ]
    assert result.tool_outcomes[3].result["value"] == "ok"
    assert "budget is exhausted" in (result.tool_outcomes[4].message or "")


def test_deferred_tool_call_can_be_retried_under_max_repeated_tool_calls() -> None:
    class DeferOnceMiddleware:
        def __init__(self) -> None:
            self.deferred = False

        async def before_call(self, call: ToolCall, context: ToolContext):
            del call, context
            if not self.deferred:
                self.deferred = True
                return Defer("Wait for approval.")
            return Allow()

        async def after_call(self, call: ToolCall, outcome: ToolOutcome, context: ToolContext) -> None:
            del call, outcome, context

    tool = FakeAgentTool(required_capabilities=frozenset())
    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="call-1", name="lookup_brand", arguments={"key": "primary"}),)),
            ModelResponse(tool_calls=(ToolCall(id="call-2", name="lookup_brand", arguments={"key": "primary"}),)),
            ModelResponse(content=json.dumps({"message": "Done.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        tools=[tool],
        middleware=[DeferOnceMiddleware()],
        limits=HarnessLimits(max_repeated_tool_calls=1),
    )

    result = asyncio.run(harness.run(request="Lookup brand.", design=CURRENT_DESIGN))

    assert result.message == "Done."
    assert [outcome.status for outcome in result.tool_outcomes] == ["deferred", "succeeded"]
    assert len(tool.calls) == 1


def test_transient_provider_errors_retry_without_burning_model_steps() -> None:
    model = FakeMainAgent(
        [
            ProviderRateLimitError("rate limited"),
            ProviderConnectionError("connection reset"),
            ModelResponse(
                content=json.dumps({"message": "Recovered.", "patch": None}),
                metadata={"usage": {"input_tokens": 20, "output_tokens": 5}},
            ),
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        limits=HarnessLimits(
            max_model_steps=1,
            max_provider_retries=2,
            provider_retry_base_delay_seconds=0.0,
            provider_retry_max_delay_seconds=0.0,
        ),
    )

    result = asyncio.run(harness.run(request="Inspect.", design=CURRENT_DESIGN))

    assert result.message == "Recovered."
    assert len(model.requests) == 3
    assert [call.success for call in result.model_calls] == [False, False, True]
    assert [call.retry_count for call in result.model_calls] == [0, 1, 1]
    assert result.usage.failed_requests == 2
    assert result.usage.retry_count == 2


def test_non_retryable_provider_error_fails_immediately_even_with_provider_retries() -> None:
    model = FakeMainAgent(
        [
            ProviderError("bad request"),
            ModelResponse(content=json.dumps({"message": "Should not run.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        limits=HarnessLimits(
            max_provider_retries=3,
            provider_retry_base_delay_seconds=0.0,
            provider_retry_max_delay_seconds=0.0,
        ),
    )

    with pytest.raises(ProviderError, match="bad request"):
        asyncio.run(harness.run(request="Inspect.", design=CURRENT_DESIGN))

    assert len(model.requests) == 1


def test_vision_model_retries_transient_provider_errors_and_callback_times_out() -> None:
    vision_attempts = 0

    class FlakyVision:
        async def review(self, request: VisualReviewRequest) -> str:
            nonlocal vision_attempts
            del request
            vision_attempts += 1
            if vision_attempts == 1:
                raise ProviderRateLimitError("vision 429")
            return "Sharp and balanced."

    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="r1", name="render_design", arguments={"patch": []}),)),
            ModelResponse(content=json.dumps({"message": "Done.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FlakyVision(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        auto_review_renders=True,
        limits=HarnessLimits(
            max_renders=1,
            max_provider_retries=1,
            provider_retry_base_delay_seconds=0.0,
            provider_retry_max_delay_seconds=0.0,
        ),
    )

    result = asyncio.run(harness.run(request="Render once.", design=CURRENT_DESIGN))

    assert result.message == "Done."
    assert vision_attempts == 2
    vision_calls = [call for call in result.model_calls if call.purpose == "render_review"]
    assert [call.success for call in vision_calls] == [False, True]
    assert [call.retry_count for call in vision_calls] == [0, 1]

    async def slow_callback(candidate, artifacts, page_numbers) -> None:
        del candidate, artifacts, page_numbers
        await asyncio.sleep(5)

    timeout_model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="r1", name="render_design", arguments={"patch": []}),)),
            ModelResponse(content=json.dumps({"message": "Timed out.", "patch": None})),
        ]
    )
    timeout_harness = Myli(
        main_model=timeout_model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        on_rendered_candidate=slow_callback,
        limits=HarnessLimits(rendered_candidate_callback_timeout_seconds=0.01),
    )
    timeout_result = asyncio.run(timeout_harness.run(request="Render.", design=CURRENT_DESIGN))
    assert timeout_result.tool_outcomes[0].status == "timed_out"


def test_parallel_read_only_builtins_deduplicate_preview_load_and_report_wall_clock_latency() -> None:
    load_calls = 0
    active_reviews = 0
    max_active_reviews = 0

    async def preview_loader() -> RenderedArtifact:
        nonlocal load_calls
        load_calls += 1
        await asyncio.sleep(0.02)
        return RenderedArtifact(b"shared-preview", "image/png")

    class ConcurrentVision:
        async def review(self, request: VisualReviewRequest) -> str:
            nonlocal active_reviews, max_active_reviews
            del request
            active_reviews += 1
            max_active_reviews = max(max_active_reviews, active_reviews)
            await asyncio.sleep(0.05)
            active_reviews -= 1
            return "Clear."

    library = FakeSearch(
        "library",
        [Asset(id="img-1", uri="asset://img-1", kind="photo", preview_loader=preview_loader)],
    )

    def inspect_twice_then_render(request: ModelRequest) -> ModelResponse:
        ref = searched_asset_ref(request, source="library", asset_id="img-1")
        return ModelResponse(
            tool_calls=(
                ToolCall(id="inspect-1", name="inspect_asset", arguments={"asset_ref": ref, "questions": ["Q1?"]}),
                ToolCall(id="inspect-2", name="inspect_asset", arguments={"asset_ref": ref, "questions": ["Q2?"]}),
                ToolCall(id="render-1", name="render_design", arguments={"patch": []}),
            )
        )

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="search-1", name="search_assets_library", arguments={"query": "photo"}),)
            ),
            inspect_twice_then_render,
            ModelResponse(content=json.dumps({"message": "Done.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=ConcurrentVision(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        asset_search_providers=[library],
        parallel_tool_calls=True,
    )

    result = asyncio.run(harness.run(request="Inspect and render.", design=CURRENT_DESIGN))

    assert result.message == "Done."
    assert load_calls == 1
    assert max_active_reviews == 2
    batch_trace = result.traces[1]
    assert [outcome.call_id for outcome in batch_trace.tool_outcomes] == ["inspect-1", "inspect-2", "render-1"]
    individual_sum = sum(outcome.latency_seconds or 0.0 for outcome in batch_trace.tool_outcomes)
    assert (batch_trace.tool_latency_seconds or 0.0) < individual_sum


def test_visible_lazy_input_artifacts_load_concurrently_in_order() -> None:
    active_loads = 0
    max_active_loads = 0

    def make_loader(payload: bytes):
        async def _load() -> RenderedArtifact:
            nonlocal active_loads, max_active_loads
            active_loads += 1
            max_active_loads = max(max_active_loads, active_loads)
            await asyncio.sleep(0.03)
            active_loads -= 1
            return RenderedArtifact(payload, "image/png")

        return _load

    model = FakeMainAgent([ModelResponse(content=json.dumps({"message": "Seen.", "patch": None}))])
    harness = Myli(main_model=model, design_spec=DESIGN_SPEC)
    inputs = [
        InputArtifact(id="first", loader=make_loader(b"one"), include_in_main_context=True),
        InputArtifact(id="second", loader=make_loader(b"two"), include_in_main_context=True),
    ]

    result = asyncio.run(harness.run(request="Compare inputs.", design=CURRENT_DESIGN, input_artifacts=inputs))

    assert result.message == "Seen."
    assert max_active_loads == 2
    parts = model.requests[0].messages[-1].content
    assert isinstance(parts, tuple)
    labels = [part.label for part in parts if isinstance(part, ImageMessagePart)]
    assert labels == ["Input artifact: first", "Input artifact: second"]


def test_default_reasoning_policy_adapts_across_simple_multi_render_commit_and_validation_retry() -> None:
    first_patch = [{"op": "replace", "path": "/background", "value": "#111111"}]
    second_patch = [{"op": "replace", "path": "/background", "value": "#222222"}]
    model = FakeMainAgent(
        [
            # Step 0: simple request -> FAST
            ModelResponse(tool_calls=(ToolCall(id="r1", name="render_design", arguments={"patch": first_patch}),)),
            # Step 1: 1 render -> FAST
            ModelResponse(tool_calls=(ToolCall(id="r2", name="render_design", arguments={"patch": second_patch}),)),
            # Step 2: 2 renders -> escalates to DEEP
            ModelResponse(tool_calls=(ToolCall(id="c1", name="commit_render", arguments={"render_ref": "render:2"}),)),
            # Step 3: committed render -> drops back to FAST, returns conflicting patch (validation error)
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "Conflict.",
                        "patch": [{"op": "replace", "path": "/background", "value": "#333333"}],
                    }
                )
            ),
            # Step 4: validation retry -> escalates to DEEP
            ModelResponse(content=json.dumps({"message": "Final.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        reasoning_policy=DefaultReasoningPolicy(),
    )

    result = asyncio.run(harness.run(request="Darken the background.", design=CURRENT_DESIGN, can_edit=True))

    assert result.message == "Final."
    assert [req.reasoning_level for req in model.requests] == [
        ReasoningLevel.FAST,
        ReasoningLevel.FAST,
        ReasoningLevel.DEEP,
        ReasoningLevel.FAST,
        ReasoningLevel.DEEP,
    ]
    main_calls = [call for call in result.model_calls if call.purpose == "main"]
    assert [call.reasoning_level for call in main_calls] == [
        ReasoningLevel.FAST,
        ReasoningLevel.FAST,
        ReasoningLevel.DEEP,
        ReasoningLevel.FAST,
        ReasoningLevel.DEEP,
    ]
    assert main_calls[0].to_dict()["reasoning_level"] == "fast"


def test_top_level_reasoning_level_and_custom_policy_control_main_model_requests() -> None:
    complex_request = "Redesign the layout with detailed hierarchy, spacing, typography, and contrast. " * 10
    model_complex = FakeMainAgent(
        [
            ModelResponse(content=json.dumps({"message": "Planned.", "patch": None})),
            ModelResponse(content=json.dumps({"message": "Planned fast.", "patch": None})),
        ]
    )
    harness_default = Myli(
        main_model=model_complex,
        design_spec=DESIGN_SPEC,
        reasoning_policy=DefaultReasoningPolicy(),
    )
    asyncio.run(harness_default.run(request=complex_request, design=CURRENT_DESIGN))
    assert model_complex.requests[0].reasoning_level == ReasoningLevel.DEEP

    model_unconfigured = FakeMainAgent([ModelResponse(content=json.dumps({"message": "Default.", "patch": None}))])
    harness_unconfigured = Myli(main_model=model_unconfigured, design_spec=DESIGN_SPEC)
    asyncio.run(harness_unconfigured.run(request=complex_request, design=CURRENT_DESIGN))
    assert harness_unconfigured.reasoning_policy is None
    assert model_unconfigured.requests[0].reasoning_level is None

    model_capped = FakeMainAgent(
        [
            ModelResponse(content=json.dumps({"message": "Bad", "patch": None, "extra": True})),
            ModelResponse(content=json.dumps({"message": "Ok", "patch": None})),
        ]
    )
    harness_capped = Myli(
        main_model=model_capped,
        design_spec=DESIGN_SPEC,
        reasoning_level=ReasoningLevel.OFF,
    )
    asyncio.run(harness_capped.run(request=complex_request, design=CURRENT_DESIGN))
    assert [req.reasoning_level for req in model_capped.requests] == [ReasoningLevel.OFF, ReasoningLevel.OFF]

    model_override = FakeMainAgent([ModelResponse(content=json.dumps({"message": "Ok", "patch": None}))])
    asyncio.run(
        harness_default.run(
            request=complex_request,
            design=CURRENT_DESIGN,
            reasoning_level=ReasoningLevel.FAST,
        )
    )
    assert model_complex.requests[-1].reasoning_level == ReasoningLevel.FAST

    class StepPolicy:
        def select(self, context: ReasoningContext) -> ReasoningLevel:
            return ReasoningLevel.OFF if context.step == 0 else ReasoningLevel.DEEP

    harness_fixed = Myli(
        main_model=model_override,
        design_spec=DESIGN_SPEC,
        reasoning_policy=FixedReasoningPolicy(ReasoningLevel.DEEP),
    )
    asyncio.run(harness_fixed.run(request="Short.", design=CURRENT_DESIGN))
    assert model_override.requests[0].reasoning_level == ReasoningLevel.DEEP

    model_custom = FakeMainAgent([ModelResponse(content=json.dumps({"message": "Custom.", "patch": None}))])
    harness_custom = Myli(
        main_model=model_custom,
        design_spec=DESIGN_SPEC,
        reasoning_policy=StepPolicy(),
    )
    asyncio.run(harness_custom.run(request="Short.", design=CURRENT_DESIGN))
    assert model_custom.requests[0].reasoning_level == ReasoningLevel.OFF
    assert isinstance(harness_default.reasoning_policy, DefaultReasoningPolicy)


def test_sub_call_reasoning_level_can_be_auto_chosen_by_agent_or_user_configured() -> None:
    vision_requests: list[VisualReviewRequest] = []

    class RecordingVision:
        async def review(self, request: VisualReviewRequest) -> str:
            vision_requests.append(request)
            return "Reviewed."

    photo = Asset(
        id="photo-1",
        uri="asset://photo-1",
        kind="photo",
        preview=RenderedArtifact(b"preview-png", "image/png"),
    )
    library = FakeSearch("library", [photo])

    def inspect_with_choice(request: ModelRequest) -> ModelResponse:
        ref = searched_asset_ref(request, source="library", asset_id="photo-1")
        return ModelResponse(
            tool_calls=(
                ToolCall(
                    id="inspect-agent-deep",
                    name="inspect_asset",
                    arguments={"asset_ref": ref, "reasoning_level": "deep"},
                ),
                ToolCall(
                    id="render-agent-off",
                    name="render_design",
                    arguments={"patch": [], "reasoning_level": "off"},
                ),
                ToolCall(
                    id="render-auto-default",
                    name="render_design",
                    arguments={"patch": [], "questions": ["Is contrast strong?"]},
                ),
            )
        )

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="search-1", name="search_assets_library", arguments={"query": "photo"}),)
            ),
            inspect_with_choice,
            ModelResponse(content=json.dumps({"message": "Done.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=RecordingVision(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        asset_search_providers=[library],
        auto_review_renders=True,
        reasoning_policy=DefaultReasoningPolicy(),
    )

    result = asyncio.run(harness.run(request="Inspect and render.", design=CURRENT_DESIGN))

    assert result.message == "Done."
    assert [req.reasoning_level for req in vision_requests] == [
        ReasoningLevel.DEEP,
        ReasoningLevel.OFF,
        ReasoningLevel.DEEP,
    ]
    vision_traces = [call for call in result.model_calls if call.purpose != "main"]
    assert [call.reasoning_level for call in vision_traces] == [
        ReasoningLevel.DEEP,
        ReasoningLevel.OFF,
        ReasoningLevel.DEEP,
    ]

    # When user configures fixed sub-call reasoning levels, agent overrides are rejected and omitted from schema.
    vision_requests.clear()
    fixed_model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="render-override",
                        name="render_design",
                        arguments={"patch": [], "reasoning_level": "deep"},
                    ),
                    ToolCall(
                        id="render-fixed",
                        name="render_design",
                        arguments={"patch": []},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "Fixed.", "patch": None})),
        ]
    )
    fixed_harness = Myli(
        main_model=fixed_model,
        vision_model=RecordingVision(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        auto_review_renders=True,
        render_review_reasoning_level=ReasoningLevel.OFF,
    )
    fixed_result = asyncio.run(fixed_harness.run(request="Render.", design=CURRENT_DESIGN))

    render_tool = next(tool for tool in fixed_model.requests[0].tools if tool.name == "render_design")
    assert "reasoning_level" not in render_tool.input_schema["properties"]
    assert fixed_result.tool_outcomes[0].status == "rejected"
    assert "cannot be overridden" in (fixed_result.tool_outcomes[0].message or "")
    assert fixed_result.tool_outcomes[1].succeeded
    assert vision_requests[0].reasoning_level == ReasoningLevel.OFF

    # Per-run override switches render_design back to fixed FAST on an auto-configured harness.
    vision_requests.clear()
    per_run_model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="r-run", name="render_design", arguments={"patch": []}),)),
            ModelResponse(content=json.dumps({"message": "Overridden.", "patch": None})),
        ]
    )
    per_run_harness = Myli(
        main_model=per_run_model,
        vision_model=RecordingVision(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        auto_review_renders=True,
    )
    asyncio.run(
        per_run_harness.run(
            request="Render.",
            design=CURRENT_DESIGN,
            render_review_reasoning_level=ReasoningLevel.FAST,
        )
    )
    per_run_render_tool = next(tool for tool in per_run_model.requests[0].tools if tool.name == "render_design")
    assert "reasoning_level" not in per_run_render_tool.input_schema["properties"]
    assert vision_requests[0].reasoning_level == ReasoningLevel.FAST


def test_run_reasoning_level_ceiling_clamps_custom_policy_and_agent_tool_choices() -> None:
    vision_requests: list[VisualReviewRequest] = []

    class RecordingVision:
        async def review(self, request: VisualReviewRequest) -> str:
            vision_requests.append(request)
            return "Reviewed."

    class AlwaysDeepPolicy:
        def select(self, context: ReasoningContext) -> ReasoningLevel:
            del context
            return ReasoningLevel.DEEP

    photo = Asset(
        id="photo-1",
        uri="asset://photo-1",
        kind="photo",
        preview=RenderedArtifact(b"preview-png", "image/png"),
    )
    library = FakeSearch("library", [photo])

    def call_tools_with_deep(request: ModelRequest) -> ModelResponse:
        ref = searched_asset_ref(request, source="library", asset_id="photo-1")
        return ModelResponse(
            tool_calls=(
                ToolCall(id="insp", name="inspect_asset", arguments={"asset_ref": ref, "reasoning_level": "deep"}),
                ToolCall(id="rend", name="render_design", arguments={"patch": [], "reasoning_level": "deep"}),
            )
        )

    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="s1", name="search_assets_library", arguments={"query": "photo"}),)),
            call_tools_with_deep,
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="rev",
                        name="review_render",
                        arguments={"render_ref": "render:1", "reasoning_level": "deep"},
                    ),
                )
            ),
            ModelResponse(content=json.dumps({"message": "Done.", "patch": None})),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=RecordingVision(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        asset_search_providers=[library],
        auto_review_renders=True,
        reasoning_policy=AlwaysDeepPolicy(),
    )

    result = asyncio.run(
        harness.run(
            request="Review.",
            design=CURRENT_DESIGN,
            reasoning_level=ReasoningLevel.FAST,
        )
    )

    assert result.message == "Done."
    # Custom policy returning DEEP is clamped to the run ceiling (FAST).
    assert all(req.reasoning_level == ReasoningLevel.FAST for req in model.requests)
    # Agent-requested DEEP on inspect_asset, render_design, and review_render is clamped to FAST.
    assert [req.reasoning_level for req in vision_requests] == [
        ReasoningLevel.FAST,
        ReasoningLevel.FAST,
        ReasoningLevel.FAST,
    ]


def test_final_response_selected_render_ref_eliminates_commit_render_round_trip() -> None:
    patch = [{"op": "replace", "path": "/background", "value": "#123456"}]
    seen_contexts: list[CandidateContext] = []

    def record_policy(candidate: dict[str, Any], current: dict[str, Any], context: CandidateContext) -> None:
        del candidate, current
        seen_contexts.append(context)

    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="r1", name="render_design", arguments={"patch": patch}),)),
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "Selected render:1 directly.",
                        "patch": None,
                        "selected_render_ref": "render:1",
                    }
                )
            ),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        candidate_policies=[record_policy],
    )

    result = asyncio.run(harness.run(request="Use dark blue.", design=CURRENT_DESIGN, can_edit=True))

    assert len(model.requests) == 2
    assert len(renderer.designs) == 1
    assert result.message == "Selected render:1 directly."
    assert result.changed is True
    assert result.design == {"background": "#123456", "elements": []}
    assert result.patch == tuple(patch)
    assert result.selected_render_ref == "render:1"
    assert [outcome.tool_name for outcome in result.tool_outcomes] == ["render_design"]
    assert seen_contexts[-1].phase == "final"
    assert seen_contexts[-1].selected_render_ref == "render:1"


def test_final_response_selected_render_ref_validates_edit_capability_existence_and_conflicts() -> None:
    patch = [{"op": "replace", "path": "/background", "value": "#111111"}]

    # Unknown selected_render_ref triggers validation retry.
    model_unknown = FakeMainAgent(
        [
            ModelResponse(
                content=json.dumps({"message": "Pick missing.", "patch": None, "selected_render_ref": "render:99"})
            ),
            ModelResponse(content=json.dumps({"message": "Fallback.", "patch": None})),
        ]
    )
    harness_unknown = Myli(
        main_model=model_unknown,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
    )
    unknown_result = asyncio.run(harness_unknown.run(request="Check.", design=CURRENT_DESIGN, can_edit=True))
    assert unknown_result.message == "Fallback."
    assert "does not identify a successful render" in unknown_result.traces[0].validation_failures[0]

    # Disallowed when editing is disabled.
    model_readonly = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="r1", name="render_design", arguments={"patch": []}),)),
            ModelResponse(
                content=json.dumps({"message": "Select.", "patch": None, "selected_render_ref": "render:1"})
            ),
            ModelResponse(content=json.dumps({"message": "Readonly.", "patch": None})),
        ]
    )
    harness_readonly = Myli(
        main_model=model_readonly,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
    )
    readonly_result = asyncio.run(harness_readonly.run(request="Inspect.", design=CURRENT_DESIGN, can_edit=False))
    assert readonly_result.message == "Readonly."
    assert "Editing is disabled" in readonly_result.traces[1].validation_failures[0]

    # Conflicting final patch or conflicting committed render is rejected and retried.
    model_conflict = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="r1", name="render_design", arguments={"patch": patch}),)),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="r2",
                        name="render_design",
                        arguments={"patch": [{"op": "replace", "path": "/background", "value": "#222222"}]},
                    ),
                )
            ),
            ModelResponse(tool_calls=(ToolCall(id="c1", name="commit_render", arguments={"render_ref": "render:1"}),)),
            ModelResponse(
                content=json.dumps({"message": "Mismatch.", "patch": None, "selected_render_ref": "render:2"})
            ),
            ModelResponse(
                content=json.dumps({"message": "Matches.", "patch": None, "selected_render_ref": "render:1"})
            ),
        ]
    )
    harness_conflict = Myli(
        main_model=model_conflict,
        vision_model=FakeVisionAgent(),
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
    )
    conflict_result = asyncio.run(harness_conflict.run(request="Edit.", design=CURRENT_DESIGN, can_edit=True))
    assert conflict_result.selected_render_ref == "render:1"
    assert conflict_result.design == {"background": "#111111", "elements": []}
    assert "conflicts with the committed render" in conflict_result.traces[3].validation_failures[0]


def test_renderer_without_vision_model_previews_and_selects_with_zero_vision_calls() -> None:
    patch = [{"op": "replace", "path": "/background", "value": "#abcdef"}]
    observed_callbacks: list[tuple[dict[str, Any], int]] = []

    async def on_rendered(candidate, artifacts, page_numbers) -> None:
        del page_numbers
        observed_callbacks.append((candidate, len(artifacts)))

    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="r1", name="render_design", arguments={"patch": patch}),)),
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "Preview looks great.",
                        "patch": None,
                        "selected_render_ref": "render:1",
                    }
                )
            ),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        on_rendered_candidate=on_rendered,
        include_rendered_artifacts_in_main_context=True,
    )

    result = asyncio.run(harness.run(request="Preview and apply.", design=CURRENT_DESIGN, can_edit=True))

    assert [tool.name for tool in model.requests[0].tools] == ["render_design", "commit_render", "view_artifact"]
    assert result.tool_outcomes[0].result == {"render_ref": "render:1", "changed": True, "reviewed": False}
    assert result.design == {"background": "#abcdef", "elements": []}
    assert result.selected_render_ref == "render:1"
    assert len(renderer.designs) == 1
    assert observed_callbacks == [({"background": "#abcdef", "elements": []}, 1)]
    assert [call.purpose for call in result.model_calls] == ["main", "main"]
    # Multimodal main model still saw the rendered image directly on the tool message without a vision model.
    second_step_parts = model.requests[1].messages[-1].content
    assert model.requests[1].messages[-1].role == "tool"
    assert isinstance(second_step_parts, tuple)
    assert any(
        isinstance(part, ImageMessagePart) and part.label == "Rendered candidate: render:1"
        for part in second_step_parts
    )


def test_auto_review_renders_false_separates_render_design_from_review_render() -> None:
    first_patch = [{"op": "replace", "path": "/background", "value": "#111111"}]
    second_patch = [{"op": "replace", "path": "/background", "value": "#222222"}]
    vision_requests: list[VisualReviewRequest] = []

    class RecordingVision:
        async def review(self, request: VisualReviewRequest) -> str:
            vision_requests.append(request)
            return f"Visual review #{len(vision_requests)}."

    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="r1", name="render_design", arguments={"patch": first_patch}),)),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="rev1",
                        name="review_render",
                        arguments={
                            "render_ref": "render:1",
                            "questions": ["Is contrast high enough?"],
                            "reasoning_level": "deep",
                        },
                    ),
                )
            ),
            ModelResponse(tool_calls=(ToolCall(id="r2", name="render_design", arguments={"patch": second_patch}),)),
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "Applied after review.",
                        "patch": None,
                        "selected_render_ref": "render:2",
                    }
                )
            ),
        ]
    )
    renderer = FakeRenderer()
    harness = Myli(
        main_model=model,
        vision_model=RecordingVision(),
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        auto_review_renders=False,
    )

    result = asyncio.run(harness.run(request="Preview then review.", design=CURRENT_DESIGN, can_edit=True))

    assert [tool.name for tool in model.requests[0].tools] == [
        "render_design",
        "review_render",
        "commit_render",
        "view_artifact",
    ]
    assert len(renderer.designs) == 2
    assert len(vision_requests) == 1
    assert vision_requests[0].reasoning_level == ReasoningLevel.DEEP
    assert "Is contrast high enough?" in vision_requests[0].prompt
    assert result.tool_outcomes[0].result == {"render_ref": "render:1", "changed": True, "reviewed": False}
    assert result.tool_outcomes[1].result == {"render_ref": "render:1", "visual_review": "Visual review #1."}
    assert result.tool_outcomes[2].result == {"render_ref": "render:2", "changed": True, "reviewed": False}
    assert result.selected_render_ref == "render:2"
    assert result.design == {"background": "#222222", "elements": []}
    # After 3 main-model calls, superseded render:1 and its review_render are both compacted.
    step3_tool_results = {
        msg.tool_call_id: tool_message_json(msg.content)
        for msg in model.requests[3].messages
        if msg.role == "tool" and msg.tool_call_id is not None
    }
    assert step3_tool_results["r1"]["status"] == "superseded"
    assert step3_tool_results["rev1"]["status"] == "superseded"
    assert step3_tool_results["rev1"]["tool"] == "review_render"
    assert step3_tool_results["r2"] == {"changed": True, "render_ref": "render:2", "reviewed": False}


def test_render_design_review_false_opt_out_exposes_review_render_on_demand() -> None:
    patch = [{"op": "replace", "path": "/background", "value": "#333333"}]
    vision = FakeVisionAgent()
    renderer = FakeRenderer()

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="r-invalid",
                        name="render_design",
                        arguments={"patch": patch, "review": False, "questions": ["Cannot ask?"]},
                    ),
                    ToolCall(
                        id="r-preview",
                        name="render_design",
                        arguments={"patch": patch, "review": False},
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(ToolCall(id="rev-later", name="review_render", arguments={"render_ref": "render:1"}),)
            ),
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "Confirmed.",
                        "patch": None,
                        "selected_render_ref": "render:1",
                    }
                )
            ),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=vision,
        design_spec=DESIGN_SPEC,
        renderer=renderer,
        auto_review_renders=True,
    )

    result = asyncio.run(harness.run(request="Preview first.", design=CURRENT_DESIGN, can_edit=True))

    assert [tool.name for tool in model.requests[0].tools] == ["render_design", "commit_render", "view_artifact"]
    assert "review_render" in {tool.name for tool in model.requests[1].tools}
    assert result.tool_outcomes[0].status == "rejected"
    assert "when review is false" in (result.tool_outcomes[0].message or "")
    assert result.tool_outcomes[1].result == {"render_ref": "render:1", "changed": True, "reviewed": False}
    assert result.tool_outcomes[2].succeeded
    assert len(renderer.designs) == 1
    assert len(vision.reviews) == 1
    assert result.selected_render_ref == "render:1"


def test_direct_main_agent_sight_defaults_for_inputs_and_renders() -> None:
    def inspect_and_finish(request: ModelRequest) -> ModelResponse:
        # Step 0 user message includes the InputArtifact by default.
        initial_user = request.messages[1]
        assert isinstance(initial_user.content, tuple)
        assert any(
            isinstance(part, ImageMessagePart) and part.label == "Input artifact: ref-1"
            for part in initial_user.content
        )
        # Step 1 tool message carries the rendered image directly at configured detail.
        tool_msg = request.messages[-1]
        assert tool_msg.role == "tool"
        assert isinstance(tool_msg.content, tuple)
        image = next(part for part in tool_msg.content if isinstance(part, ImageMessagePart))
        assert image.label == "Rendered candidate: render:1"
        assert image.detail == "low"
        assert image.artifact.data == b"rendered-poster"
        return ModelResponse(content=json.dumps({"message": "Seen directly.", "patch": None}))

    model = FakeMainAgent(
        [
            ModelResponse(tool_calls=(ToolCall(id="r1", name="render_design", arguments={"patch": []}),)),
            inspect_and_finish,
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        renderer=FakeRenderer(),
        rendered_artifact_detail="low",
    )

    assert harness.vision_model is None
    assert harness.auto_review_renders is False
    assert harness.include_rendered_artifacts_in_main_context is True

    result = asyncio.run(
        harness.run(
            request="Check against my reference.",
            design=CURRENT_DESIGN,
            input_artifacts=(InputArtifact(id="ref-1", artifact=RenderedArtifact(b"ref-bytes", "image/png")),),
        )
    )

    assert result.message == "Seen directly."
    assert [call.purpose for call in result.model_calls] == ["main", "main"]


def test_view_artifact_inspects_renders_pages_inputs_assets_and_crops() -> None:
    class PageRenderer(FakeRenderer):
        async def render_pages(
            self, design: dict[str, Any], page_numbers: tuple[int, ...]
        ) -> tuple[RenderedArtifact, ...]:
            del design
            return tuple(
                RenderedArtifact(f"page-{n}".encode(), "image/png", {"width": 800, "height": 600})
                for n in page_numbers
            )

    preview_loads = 0

    async def load_asset_preview() -> RenderedArtifact:
        nonlocal preview_loads
        preview_loads += 1
        return RenderedArtifact(b"asset-preview-bytes", "image/png", {"width": 400, "height": 200})

    crop_calls: list[tuple[bytes, CropRegion]] = []

    async def crop_image(artifact: RenderedArtifact, region: CropRegion) -> RenderedArtifact:
        crop_calls.append((artifact.data, region))
        return RenderedArtifact(b"cropped-bytes", "image/png", {"width": 200, "height": 150})

    photo = Asset(id="photo-1", uri="asset://photo-1", kind="photo", preview_loader=load_asset_preview)
    library = FakeSearch("library", [photo])

    def view_all_sources(request: ModelRequest) -> ModelResponse:
        ref = searched_asset_ref(request, source="library", asset_id="photo-1")
        return ModelResponse(
            tool_calls=(
                # Rejected: missing selector (does not consume view budget)
                ToolCall(id="v-invalid", name="view_artifact", arguments={}),
                # Rejected: crop on multi-page render without page_number
                ToolCall(
                    id="v-bad-crop",
                    name="view_artifact",
                    arguments={
                        "render_ref": "render:1",
                        "crop": {"x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2},
                    },
                ),
                # View page 2 with crop
                ToolCall(
                    id="v-render-crop",
                    name="view_artifact",
                    arguments={
                        "render_ref": "render:1",
                        "page_number": 2,
                        "detail": "original",
                        "crop": {"x": 0.25, "y": 0.0, "width": 0.5, "height": 0.5},
                    },
                ),
                # View hidden input artifact on demand
                ToolCall(
                    id="v-input",
                    name="view_artifact",
                    arguments={"input_artifact_id": "hidden-ref", "detail": "low"},
                ),
                # View discovered asset preview
                ToolCall(
                    id="v-asset",
                    name="view_artifact",
                    arguments={"asset_ref": ref},
                ),
                # Exceeds max_artifact_views=3
                ToolCall(
                    id="v-over-budget",
                    name="view_artifact",
                    arguments={"asset_ref": ref},
                ),
            )
        )

    def verify_viewed_messages(request: ModelRequest) -> ModelResponse:
        tool_messages = {msg.tool_call_id: msg for msg in request.messages if msg.role == "tool"}
        crop_msg = tool_messages["v-render-crop"]
        assert isinstance(crop_msg.content, tuple)
        crop_img = next(part for part in crop_msg.content if isinstance(part, ImageMessagePart))
        assert crop_img.artifact.data == b"cropped-bytes"
        assert crop_img.detail == "original"
        assert "crop x=0.25" in crop_img.label

        input_img = next(
            part
            for part in tool_messages["v-input"].content
            if isinstance(part, ImageMessagePart)  # type: ignore[union-attr]
        )
        assert input_img.artifact.data == b"hidden-input-bytes"
        assert input_img.detail == "low"

        asset_img = next(
            part
            for part in tool_messages["v-asset"].content
            if isinstance(part, ImageMessagePart)  # type: ignore[union-attr]
        )
        assert asset_img.artifact.data == b"asset-preview-bytes"
        assert asset_img.detail == "high"
        return ModelResponse(content=json.dumps({"message": "All inspected.", "patch": None}))

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="r1", name="render_design", arguments={"patch": [], "page_numbers": [1, 2]}),
                    ToolCall(id="s1", name="search_assets_library", arguments={"query": "photo"}),
                )
            ),
            view_all_sources,
            verify_viewed_messages,
        ]
    )
    harness = Myli(
        main_model=model,
        design_spec=DESIGN_SPEC,
        renderer=PageRenderer(),
        asset_search_providers=[library],
        image_cropper=crop_image,
        limits=HarnessLimits(max_artifact_views=3),
    )

    result = asyncio.run(
        harness.run(
            request="Inspect everything closely.",
            design=CURRENT_DESIGN,
            input_artifacts=(
                InputArtifact(
                    id="hidden-ref",
                    artifact=RenderedArtifact(b"hidden-input-bytes", "image/png", {"width": 100, "height": 50}),
                    include_in_main_context=False,
                ),
            ),
        )
    )

    assert result.message == "All inspected."
    assert preview_loads == 1
    assert crop_calls == [(b"page-2", CropRegion(x=0.25, y=0.0, width=0.5, height=0.5))]
    outcomes = {o.call_id: o for o in result.tool_outcomes}
    assert outcomes["v-invalid"].status == "rejected"
    assert outcomes["v-bad-crop"].status == "rejected"
    assert outcomes["v-render-crop"].succeeded
    assert outcomes["v-render-crop"].result["dimensions"] == {"width": 200, "height": 150}
    assert outcomes["v-input"].succeeded
    assert outcomes["v-asset"].succeeded
    assert outcomes["v-over-budget"].status == "rejected"
    assert "budget is exhausted" in (outcomes["v-over-budget"].message or "")
    # Raw artifact bytes never leak into traces.
    trace_json = json.dumps([trace.to_dict() for trace in result.traces])
    assert "cropped-bytes" not in trace_json
    assert "asset-preview-bytes" not in trace_json

    # Disabling view_artifact removes it from tool definitions and rejects direct calls.
    disabled_model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="v-disabled", name="view_artifact", arguments={"input_artifact_id": "a"}),)
            ),
            ModelResponse(content=json.dumps({"message": "Unavailable.", "patch": None})),
        ]
    )
    disabled_harness = Myli(
        main_model=disabled_model,
        design_spec=DESIGN_SPEC,
        enable_view_artifact=False,
    )
    disabled_result = asyncio.run(
        disabled_harness.run(
            request="Check.",
            design=CURRENT_DESIGN,
            input_artifacts=(
                InputArtifact(
                    id="a",
                    artifact=RenderedArtifact(b"bytes", "image/png"),
                    include_in_main_context=False,
                ),
            ),
        )
    )
    assert "view_artifact" not in {tool.name for tool in disabled_model.requests[0].tools}
    assert disabled_result.tool_outcomes[0].status == "rejected"


def test_default_model_context_policy_compacts_superseded_view_artifact_calls() -> None:
    def verify_compaction(request: ModelRequest) -> ModelResponse:
        tool_results = {
            msg.tool_call_id: tool_message_json(msg.content)
            for msg in request.messages
            if msg.role == "tool" and msg.tool_call_id is not None
        }
        assert tool_results["v1"]["status"] == "superseded"
        assert tool_results["v1"]["tool"] == "view_artifact"
        assert tool_results["v2"]["status"] == "superseded"
        assert tool_results["v3"]["input_artifact_id"] == "a3"
        # Only the latest view_artifact retains its ImageMessagePart in tool messages.
        tool_image_labels = [
            part.label
            for msg in request.messages
            if msg.role == "tool" and isinstance(msg.content, tuple)
            for part in msg.content
            if isinstance(part, ImageMessagePart)
        ]
        assert tool_image_labels == ["Input artifact: a3"]
        assert "retrieve_evidence" in {tool.name for tool in request.tools}
        return ModelResponse(content=json.dumps({"message": "Compacted.", "patch": None}))

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="v1", name="view_artifact", arguments={"input_artifact_id": "a1"}),)
            ),
            ModelResponse(
                tool_calls=(ToolCall(id="v2", name="view_artifact", arguments={"input_artifact_id": "a2"}),)
            ),
            ModelResponse(
                tool_calls=(ToolCall(id="v3", name="view_artifact", arguments={"input_artifact_id": "a3"}),)
            ),
            verify_compaction,
        ]
    )
    harness = Myli(main_model=model, design_spec=DESIGN_SPEC)
    inputs = tuple(
        InputArtifact(
            id=f"a{i}",
            artifact=RenderedArtifact(f"img-{i}".encode(), "image/png"),
            include_in_main_context=False,
        )
        for i in range(1, 4)
    )
    result = asyncio.run(
        harness.run(request="Inspect inputs one by one.", design=CURRENT_DESIGN, input_artifacts=inputs)
    )
    assert result.message == "Compacted."


def test_default_model_context_policy_retains_high_severity_review_render_and_counts_image_bytes() -> None:
    class LargeRenderer(FakeRenderer):
        async def render(self, design: dict[str, Any]) -> RenderedArtifact:
            self.designs.append(design)
            return RenderedArtifact(b"x" * 2048, "image/png")

    reviews = iter(
        [
            {"findings": [{"severity": "high", "issue": "Clashing text", "resolved": False}]},
            {"findings": [{"severity": "low", "issue": "Minor margin", "resolved": False}]},
        ]
    )

    class StructuredVision:
        async def review(self, request: VisualReviewRequest) -> dict[str, Any]:
            del request
            return next(reviews)

    def verify_compaction(request: ModelRequest) -> ModelResponse:
        tool_by_id = {
            msg.tool_call_id: msg for msg in request.messages if msg.role == "tool" and msg.tool_call_id is not None
        }
        # render:1 had a separate review_render with an unresolved high-severity finding,
        # so BOTH render:1's render_design (with its image) and its review_render stay uncompacted.
        assert isinstance(tool_by_id["r1"].content, tuple)
        assert tool_message_json(tool_by_id["r1"].content)["render_ref"] == "render:1"
        assert "status" not in tool_message_json(tool_by_id["rev1"].content)

        # render:2 only had a low-severity finding and its image is 2048 bytes (>= min_compacted_bytes=1024),
        # so render:2's render_design IS compacted (dropping its image).
        assert isinstance(tool_by_id["r2"].content, str)
        assert tool_message_json(tool_by_id["r2"].content)["status"] == "superseded"

        # render:3 is the latest render and remains complete with its image.
        assert isinstance(tool_by_id["r3"].content, tuple)
        return ModelResponse(content=json.dumps({"message": "Verified.", "patch": None}))

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="r1",
                        name="render_design",
                        arguments={"patch": [{"op": "replace", "path": "/background", "value": "#111111"}]},
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(ToolCall(id="rev1", name="review_render", arguments={"render_ref": "render:1"}),)
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="r2",
                        name="render_design",
                        arguments={"patch": [{"op": "replace", "path": "/background", "value": "#222222"}]},
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(ToolCall(id="rev2", name="review_render", arguments={"render_ref": "render:2"}),)
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="r3",
                        name="render_design",
                        arguments={"patch": [{"op": "replace", "path": "/background", "value": "#333333"}]},
                    ),
                )
            ),
            verify_compaction,
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=StructuredVision(),
        design_spec=DESIGN_SPEC,
        renderer=LargeRenderer(),
        model_context_policy=DefaultModelContextPolicy(compact_after_model_calls=3, min_compacted_bytes=1024),
    )
    result = asyncio.run(harness.run(request="Iterate background.", design=CURRENT_DESIGN, can_edit=True))
    assert result.message == "Verified."


def test_deeply_nested_final_json_triggers_validation_retry_instead_of_recursion_error() -> None:
    deep_payload = '{"a":' * 1200 + "1" + "}" * 1200
    model = FakeMainAgent(
        [
            ModelResponse(content=deep_payload),
            ModelResponse(content=json.dumps({"message": "Recovered.", "patch": None})),
        ]
    )
    harness = Myli(main_model=model, design_spec=DESIGN_SPEC)

    result = asyncio.run(harness.run(request="Check.", design=CURRENT_DESIGN))

    assert result.message == "Recovered."
    assert len(result.traces) == 2
    assert "strict JSON" in result.traces[0].validation_failures[0]


def test_delta_reference_and_structured_render_reviews_enrich_vision_context() -> None:
    class LayoutRenderer(FakeRenderer):
        async def render(self, design: dict[str, Any]) -> RenderedArtifact:
            self.designs.append(design)
            return RenderedArtifact(
                f"render-{design['background']}".encode(),
                "image/png",
                {
                    "width": 1000,
                    "height": 800,
                    "elements": [{"id": "bg", "pointer": "/background", "bbox": [0, 0, 1000, 800]}],
                },
            )

    vision_requests: list[VisualReviewRequest] = []
    structured_reviews = iter(
        [
            {
                "summary": "Background is too bright.",
                "ready_to_commit": False,
                "findings": [
                    {
                        "id": "f1",
                        "severity": "high",
                        "category": "contrast",
                        "target": "/background",
                        "region": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
                        "issue": "Low text contrast against #111111.",
                        "suggested_fix": "Use #222222.",
                        "resolved": False,
                    }
                ],
                "answers": [],
            },
            {
                "summary": "Contrast improved and matches reference.",
                "ready_to_commit": True,
                "findings": [
                    {
                        "id": "f1",
                        "severity": "high",
                        "category": "contrast",
                        "target": "/background",
                        "region": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
                        "issue": "Low text contrast against #111111.",
                        "suggested_fix": "Use #222222.",
                        "resolved": True,
                    }
                ],
                "answers": [{"question_number": 1, "answer": "Yes, it matches the reference tone."}],
            },
        ]
    )

    class StructuredVision:
        async def review(self, request: VisualReviewRequest) -> dict[str, Any]:
            vision_requests.append(request)
            return next(structured_reviews)

    model = FakeMainAgent(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="r1",
                        name="render_design",
                        arguments={"patch": [{"op": "replace", "path": "/background", "value": "#111111"}]},
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="rev1",
                        name="review_render",
                        arguments={"render_ref": "render:1"},
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="r2",
                        name="render_design",
                        arguments={
                            "base_render_ref": "render:1",
                            "patch": [{"op": "replace", "path": "/background", "value": "#222222"}],
                        },
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="rev2",
                        name="review_render",
                        arguments={
                            "render_ref": "render:2",
                            "compare_with_render_ref": "render:1",
                            "reference_artifact_id": "ref-1",
                            "intent": "Fix low contrast finding f1.",
                            "questions": ["Does the tone match the reference?"],
                        },
                    ),
                )
            ),
            ModelResponse(
                content=json.dumps(
                    {
                        "message": "Fixed and verified.",
                        "patch": None,
                        "selected_render_ref": "render:2",
                    }
                )
            ),
        ]
    )
    harness = Myli(
        main_model=model,
        vision_model=StructuredVision(),
        design_spec=DESIGN_SPEC,
        renderer=LayoutRenderer(),
        render_review_schema=DEFAULT_VISUAL_REVIEW_SCHEMA,
        render_review_schema_name="poster_review",
        reasoning_policy=DefaultReasoningPolicy(),
    )

    result = asyncio.run(
        harness.run(
            request="Match the reference contrast.",
            design=CURRENT_DESIGN,
            can_edit=True,
            input_artifacts=(InputArtifact(id="ref-1", artifact=RenderedArtifact(b"reference-img", "image/png")),),
        )
    )

    assert result.design == {"background": "#222222", "elements": []}
    assert len(vision_requests) == 2

    second_req = vision_requests[1]
    assert second_req.response_schema == DEFAULT_VISUAL_REVIEW_SCHEMA
    assert second_req.response_schema_name == "poster_review"
    assert second_req.reasoning_level == ReasoningLevel.DEEP
    assert [(img.label, img.artifact.data) for img in second_req.images] == [
        ("Reference artifact: ref-1", b"reference-img"),
        ("Previous render (render:1)", b"render-#111111"),
        ("Current render (render:2)", b"render-#222222"),
    ]
    assert second_req.images[0].detail == "auto"
    assert "Fix low contrast finding f1." in second_req.prompt
    assert '"value":"#222222"' in second_req.prompt
    assert "Low text contrast against #111111." in second_req.prompt
    assert '"/background"' in second_req.prompt
    assert "Does the tone match the reference?" in second_req.prompt


def test_new_visual_configuration_validation() -> None:
    with pytest.raises(ConfigurationError, match="auto_review_renders requires a vision_model"):
        Myli(main_model=FakeMainAgent([]), design_spec=DESIGN_SPEC, renderer=FakeRenderer(), auto_review_renders=True)

    with pytest.raises(ConfigurationError, match="require vision_model"):
        Myli(model="openai/test", design_spec=DESIGN_SPEC, vision_base_url="https://vision.example.test")

    with pytest.raises(ConfigurationError, match="rendered_artifact_detail"):
        Myli(
            main_model=FakeMainAgent([]),
            design_spec=DESIGN_SPEC,
            renderer=FakeRenderer(),
            rendered_artifact_detail="ultra",  # type: ignore[arg-type]
        )

    with pytest.raises(ConfigurationError, match="render_review_schema"):
        Myli(
            main_model=FakeMainAgent([]),
            design_spec=DESIGN_SPEC,
            render_review_schema={"type": "not-a-valid-json-schema-type"},
        )

    with pytest.raises(ValueError, match="x \\+ width"):
        CropRegion(x=0.8, y=0.0, width=0.5, height=0.5)
