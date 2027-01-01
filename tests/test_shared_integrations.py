import asyncio
import json
from types import SimpleNamespace

import pytest

from myli import (
    DEFAULT_VISUAL_REVIEW_SCHEMA,
    DesignSpec,
    FailureMode,
    FunctionRenderer,
    HarnessLimits,
    ImageMessagePart,
    InputArtifact,
    LiteLLMVisionModel,
    Message,
    ModelContext,
    ModelProtocolError,
    ModelRequest,
    ModelResponse,
    Myli,
    ProviderRateLimitError,
    ReasoningLevel,
    RenderedArtifact,
    RunLimitExceeded,
    TextMessagePart,
    ToolBudgetContextPolicy,
    ToolCall,
    ToolDefinition,
    ToolOutcome,
    VisualReviewImage,
    VisualReviewRequest,
    format_tool_budget_prompt,
)
from myli.integrations.openai_responses import (
    OpenAIResponsesMainModel,
    OpenAIResponsesVisionModel,
)
from myli.visual_tools import BatchVisualInspector, ReferenceRenderComparator


def test_responses_adapter_replays_only_accepted_reasoning_fields() -> None:
    calls = []

    async def create(**options):
        calls.append(options)
        if len(calls) == 1:
            reasoning = SimpleNamespace(
                type="reasoning",
                model_dump=lambda **kwargs: {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "encrypted_content": "opaque",
                    "status": "completed",
                },
            )
            function = SimpleNamespace(
                type="function_call",
                call_id="call_1",
                name="inspect",
                arguments='{"ref":"a"}',
            )
            return SimpleNamespace(output=[reasoning, function], output_text="", id="r1", model="test")
        return SimpleNamespace(output=[], output_text='{"message":"done"}', id="r2", model="test")

    model = OpenAIResponsesMainModel(
        client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        model="test",
        max_tokens=100,
        reasoning_effort="high",
    )
    image = RenderedArtifact(b"png", "image/png", metadata={"width": 10, "height": 12})
    user = Message(role="user", content=(TextMessagePart("Inspect it."), ImageMessagePart(image, "Sample")))
    tool = ToolDefinition("inspect", "Inspect an asset", {"type": "object"})
    first = asyncio.run(model.complete(ModelRequest((user,), (tool,), {"type": "object"})))
    assert first.tool_calls[0].name == "inspect"
    asyncio.run(
        model.complete(
            ModelRequest(
                (
                    user,
                    Message(role="assistant", tool_calls=first.tool_calls),
                    Message(role="tool", tool_call_id="call_1", content='{"ok":true}'),
                ),
                (tool,),
                {"type": "object"},
            )
        )
    )
    assert calls[0]["reasoning"] == {"effort": "high"}
    assert calls[0]["input"][0]["content"][2]["type"] == "input_image"
    assert calls[1]["input"][1] == {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "encrypted_content": "opaque",
    }
    assert calls[1]["input"][3]["type"] == "function_call_output"


def test_responses_main_sends_native_multimodal_function_call_output() -> None:
    calls = []

    async def create(**options):
        calls.append(options)
        return SimpleNamespace(output=[], output_text='{"message":"Seen.","patch":null}', id="r2", model="test")

    model = OpenAIResponsesMainModel(
        client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        model="test",
        max_tokens=100,
    )
    rendered = RenderedArtifact(b"rendered-png", "image/png", metadata={"width": 640, "height": 480})
    tool_call = ToolCall(id="call_render", name="render_design", arguments={"patch": []})
    messages = (
        Message(role="user", content="Render it."),
        Message(role="assistant", tool_calls=(tool_call,)),
        Message(
            role="tool",
            tool_call_id="call_render",
            content=(
                TextMessagePart('{"changed":false,"render_ref":"render:1","reviewed":false}'),
                ImageMessagePart(artifact=rendered, label="Rendered candidate: render:1", detail="high"),
            ),
        ),
    )

    response = asyncio.run(model.complete(ModelRequest(messages, (), {"type": "object"})))

    assert response.content == '{"message":"Seen.","patch":null}'
    tool_output = calls[0]["input"][2]
    assert tool_output["type"] == "function_call_output"
    assert tool_output["call_id"] == "call_render"
    assert tool_output["output"][0] == {
        "type": "input_text",
        "text": '{"changed":false,"render_ref":"render:1","reviewed":false}',
    }
    assert tool_output["output"][1] == {
        "type": "input_text",
        "text": "Rendered candidate: render:1. Original dimensions: 640 by 480 pixels.",
    }
    assert tool_output["output"][2]["type"] == "input_image"
    assert tool_output["output"][2]["detail"] == "high"


def test_responses_vision_sends_separate_labeled_images_in_one_request() -> None:
    calls = []

    async def create(**options):
        calls.append(options)
        return SimpleNamespace(output_text='{"ok":true}')

    model = OpenAIResponsesVisionModel(
        client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        model="test",
        max_tokens=100,
        system_prompt="Review images.",
    )
    request = VisualReviewRequest(
        images=(
            VisualReviewImage(RenderedArtifact(b"one"), label="Page 1"),
            VisualReviewImage(RenderedArtifact(b"two"), label="Page 2"),
        ),
        prompt="Compare spacing.",
        response_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
    )
    assert asyncio.run(model.review(request)) == '{"ok":true}'
    assert len(calls) == 1
    content = calls[0]["input"][1]["content"]
    assert [part["text"] for part in content if part["type"] == "input_text"] == [
        "Page 1. Original dimensions are unavailable.",
        "Page 2. Original dimensions are unavailable.",
        "Compare spacing.",
    ]
    assert sum(part["type"] == "input_image" for part in content) == 2
    assert calls[0]["text"]["format"]["strict"] is False
    assert calls[0]["text"]["format"]["schema"] == request.response_schema


def test_responses_vision_can_opt_into_strict_schema_mode() -> None:
    calls = []

    async def create(**options):
        calls.append(options)
        return SimpleNamespace(output_text='{"ok":true}')

    model = OpenAIResponsesVisionModel(
        client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        model="test",
        max_tokens=100,
        strict_schema=True,
    )
    request = VisualReviewRequest(
        images=(VisualReviewImage(RenderedArtifact(b"image")),),
        prompt="Return JSON.",
        response_schema={
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        },
    )

    assert asyncio.run(model.review(request)) == '{"ok":true}'
    assert calls[0]["text"]["format"]["strict"] is True


def test_budget_policy_reports_remaining_calls() -> None:
    prompt = format_tool_budget_prompt(
        {"render_design": 4},
        max_repeated_tool_calls=2,
        max_total_tool_result_bytes=100,
    )
    assert "render_design: at most 4 calls" in prompt
    messages = (Message(role="system", content="System"), Message(role="user", content="Run"))
    outcome = ToolOutcome(
        run_id="r",
        call_id="c",
        tool_name="render_design",
        arguments={"patch": []},
        status="succeeded",
        result_size_bytes=25,
    )
    context = ModelContext(
        run_id="r",
        request="Run",
        step=1,
        step_id="s",
        can_edit=True,
        capabilities=frozenset(),
        tool_outcomes=(outcome,),
        pinned_message_indexes=(0, 1),
    )
    policy = ToolBudgetContextPolicy(
        call_limits={"render_design": 4},
        max_repeated_tool_calls=2,
        max_total_tool_result_bytes=100,
    )
    prepared = policy.prepare(messages, context)
    assert "render_design: used 1 of 4; remaining 3" in prepared[2].content
    assert "payloads: used 25 of 100 bytes; remaining 75" in prepared[2].content


def test_visual_helpers_batch_assets_and_compare_a_render() -> None:
    review_requests = []

    class Reviewer:
        async def review(self, request):
            review_requests.append(request)
            return {"refs": ["a", "b"]}

    async def load_asset(ref, context):
        return RenderedArtifact(context.image_prefix + ref.encode(), metadata={"width": 10})

    inspector = BatchVisualInspector(
        vision_model=Reviewer(),
        load_artifact=load_asset,
        response_schema={"type": "object"},
        response_schema_name="inventory",
        system_prompt="Inspect.",
        validate_result=lambda raw, refs: raw,
    )
    arguments = {"asset_refs": ["a", "b"], "questions": ["What differs?"]}
    first_run = SimpleNamespace(run_id="run-1", image_prefix=b"first-")
    result = asyncio.run(inspector.inspect(arguments, first_run))
    assert result == {"refs": ["a", "b"]}
    assert [image.label for image in review_requests[0].images] == ["Asset 1: a", "Asset 2: b"]
    assert asyncio.run(inspector.inspect(arguments, first_run)) == result
    assert len(review_requests) == 1
    second_run = SimpleNamespace(run_id="run-2", image_prefix=b"second-")
    assert asyncio.run(inspector.inspect(arguments, second_run)) == result
    assert len(review_requests) == 2
    assert review_requests[1].images[0].artifact.data == b"second-a"

    comparison_requests = []

    async def compare_images(request):
        comparison_requests.append(request)
        return {"answers": []}

    async def load_input(ref):
        return RenderedArtifact(b"reference", metadata={"width": 20})

    context = SimpleNamespace(
        input_artifacts={"ref": SimpleNamespace(kind="attached_image")},
        rendered_artifacts={"render:1": RenderedArtifact(b"render", metadata={"width": 30})},
        rendered_page_artifacts={},
        load_input_artifact=load_input,
    )
    comparator = ReferenceRenderComparator(
        compare_images=compare_images,
        response_schema={"type": "object"},
        response_schema_name="comparison",
        system_prompt="Compare.",
        validate_result=lambda raw: raw,
    )
    compared = asyncio.run(
        comparator.compare(
            {"reference_image_id": "ref", "render_ref": "render:1"},
            context,
        )
    )
    assert compared["reference_dimensions"]["width"] == 20
    assert compared["render_dimensions"]["width"] == 30
    assert [image.label for image in comparison_requests[0].images] == [
        "Image 1: reference design",
        "Image 2: rendered reconstruction",
    ]

    context.rendered_artifacts["render:2"] = RenderedArtifact(b"page-2")
    context.rendered_page_artifacts["render:2"] = {
        2: RenderedArtifact(b"page-2"),
        1: RenderedArtifact(b"page-1", metadata={"width": 40}),
    }
    page_arguments = {"reference_image_id": "ref", "render_ref": "render:2"}
    with pytest.raises(ValueError, match="page_number is required"):
        asyncio.run(comparator.compare(page_arguments, context))
    page_comparison = asyncio.run(
        comparator.compare(
            {**page_arguments, "page_number": 1},
            context,
        )
    )
    assert page_comparison["page_number"] == 1
    assert page_comparison["render_dimensions"]["width"] == 40
    assert comparison_requests[-1].images[1].artifact.data == b"page-1"
    assert comparison_requests[-1].images[1].label.endswith("page 1")
    with pytest.raises(ValueError, match="selected page"):
        asyncio.run(comparator.compare({**page_arguments, "page_number": 3}, context))


def test_responses_main_bounds_reasoning_cache_sorts_tools_and_enforces_strict_json() -> None:
    calls = []
    step = 0

    async def create(**options):
        nonlocal step
        calls.append(options)
        step += 1
        if step <= 3:
            reasoning = SimpleNamespace(
                type="reasoning",
                model_dump=lambda **kwargs: {
                    "type": "reasoning",
                    "id": f"rs_{step}",
                    "encrypted_content": f"enc_{step}",
                },
            )
            function = SimpleNamespace(
                type="function_call",
                call_id=f"call_{step}",
                name="a_tool",
                arguments='{"z": 2, "a": 1}',
            )
            return SimpleNamespace(output=[reasoning, function], output_text="", id=f"r{step}", model="test")
        return SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="function_call",
                    call_id="call_bad",
                    name="a_tool",
                    arguments='{"x": NaN}',
                )
            ],
            output_text="",
            id="r4",
            model="test",
        )

    model = OpenAIResponsesMainModel(
        client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        model="test",
        max_tokens=100,
        reasoning_effort="low",
        max_cached_reasoning_calls=2,
    )
    tools = (
        ToolDefinition("z_tool", "Z", {"type": "object"}),
        ToolDefinition("a_tool", "A", {"type": "object"}),
    )
    user = Message(role="user", content="Run.")
    for _ in range(3):
        asyncio.run(model.complete(ModelRequest((user,), tools, {"type": "object"})))

    assert [tool["name"] for tool in calls[0]["tools"]] == ["a_tool", "z_tool"]
    assert [call_id for _fp, call_id in model._reasoning_by_call_id] == ["call_2", "call_3"]

    with pytest.raises(ModelProtocolError, match="invalid JSON arguments"):
        asyncio.run(model.complete(ModelRequest((user,), tools, {"type": "object"})))


def test_responses_adapters_translate_provider_errors_and_capture_vision_usage() -> None:
    class FakeRateLimitError(Exception):
        status_code = 429

    async def failing_create(**options):
        del options
        raise FakeRateLimitError("slow down")

    failing_main = OpenAIResponsesMainModel(
        client=SimpleNamespace(responses=SimpleNamespace(create=failing_create)),
        model="test",
        max_tokens=100,
        reasoning_effort=None,
    )
    failing_vision = OpenAIResponsesVisionModel(
        client=SimpleNamespace(responses=SimpleNamespace(create=failing_create)),
        model="vision-test",
        max_tokens=100,
    )
    with pytest.raises(ProviderRateLimitError):
        asyncio.run(failing_main.complete(ModelRequest((Message(role="user", content="Hi"),), (), {"type": "object"})))
    with pytest.raises(ProviderRateLimitError):
        asyncio.run(
            failing_vision.review(
                VisualReviewRequest(images=(VisualReviewImage(RenderedArtifact(b"png")),), prompt="Review.")
            )
        )

    main_turns = iter(
        [
            SimpleNamespace(
                id="resp-main-1",
                model="gpt-main",
                usage={"input_tokens": 50, "output_tokens": 10},
                output=[
                    SimpleNamespace(
                        type="function_call",
                        call_id="render-1",
                        name="render_design",
                        arguments='{"patch":[]}',
                    )
                ],
                output_text="",
            ),
            SimpleNamespace(
                id="resp-main-2",
                model="gpt-main",
                usage={"input_tokens": 70, "output_tokens": 15},
                output=[],
                output_text='{"message":"Reviewed.","patch":null}',
            ),
        ]
    )

    main_options_seen: list[dict] = []
    vision_options_seen: list[dict] = []

    async def main_create(**options):
        main_options_seen.append(options)
        return next(main_turns)

    async def vision_create(**options):
        vision_options_seen.append(options)
        return SimpleNamespace(
            id="resp-vision-1",
            model="gpt-vision",
            usage={"input_tokens": 120, "output_tokens": 30},
            output_text="Balanced layout.",
        )

    async def render(design):
        del design
        return RenderedArtifact(b"png-bytes", "image/png")

    spec = DesignSpec[dict](
        name="poster",
        schema={"type": "object"},
        validator=lambda value: value,
        serializer=lambda value: value,
    )
    harness = Myli(
        design_spec=spec,
        main_model=OpenAIResponsesMainModel(
            client=SimpleNamespace(responses=SimpleNamespace(create=main_create)),
            model="gpt-main",
            max_tokens=200,
            reasoning_effort=None,
        ),
        vision_model=OpenAIResponsesVisionModel(
            client=SimpleNamespace(responses=SimpleNamespace(create=vision_create)),
            model="gpt-vision",
            max_tokens=200,
        ),
        renderer=FunctionRenderer(render),
        auto_review_renders=True,
    )

    result = asyncio.run(harness.run(request="Inspect.", design={}))

    assert result.message == "Reviewed."
    assert all("reasoning" not in opts and "include" not in opts for opts in main_options_seen)
    assert vision_options_seen[0]["reasoning"] == {"effort": "none"}
    vision_calls = [call for call in result.model_calls if call.purpose == "render_review"]
    assert len(vision_calls) == 1
    assert vision_calls[0].input_tokens == 120
    assert vision_calls[0].output_tokens == 30
    assert vision_calls[0].provider == "openai"
    assert result.usage.input_tokens == 50 + 120 + 70
    assert result.usage.output_tokens == 10 + 30 + 15


def test_batch_visual_inspector_bounds_cache_deduplicates_and_cancels_siblings() -> None:
    review_calls = 0

    class SlowReviewer:
        async def review(self, request):
            nonlocal review_calls
            del request
            review_calls += 1
            await asyncio.sleep(0.01)
            return {"ok": True}

    async def load_asset(ref, context):
        del context
        return RenderedArtifact(ref.encode(), "image/png")

    inspector = BatchVisualInspector(
        vision_model=SlowReviewer(),
        load_artifact=load_asset,
        response_schema={"type": "object"},
        response_schema_name="inventory",
        system_prompt="Inspect.",
        validate_result=lambda raw, refs: raw,
        max_cache_entries=2,
    )
    args = {"asset_refs": ["a"], "questions": ["Check."]}

    async def run_concurrent() -> tuple[dict, dict]:
        ctx = SimpleNamespace(run_id="run-1")
        return await asyncio.gather(inspector.inspect(args, ctx), inspector.inspect(args, ctx))

    first, second = asyncio.run(run_concurrent())
    assert first == second == {"ok": True}
    assert review_calls == 1

    asyncio.run(inspector.inspect(args, SimpleNamespace(run_id="run-2")))
    asyncio.run(inspector.inspect(args, SimpleNamespace(run_id="run-3")))
    assert [key[0] for key in inspector.cache] == ["run-2", "run-3"]
    inspector.clear_run_cache("run-2")
    assert [key[0] for key in inspector.cache] == ["run-3"]

    cancelled = False

    async def cancelling_loader(ref, context):
        nonlocal cancelled
        del context
        if ref == "bad":
            await asyncio.sleep(0.005)
            raise RuntimeError("load failed")
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled = True
            raise
        return RenderedArtifact(b"slow", "image/png")

    failing_inspector = BatchVisualInspector(
        vision_model=SlowReviewer(),
        load_artifact=cancelling_loader,
        response_schema={"type": "object"},
        response_schema_name="inventory",
        system_prompt="Inspect.",
        validate_result=lambda raw, refs: raw,
    )
    with pytest.raises(RuntimeError, match="load failed"):
        asyncio.run(
            failing_inspector.inspect(
                {"asset_refs": ["bad", "slow"], "questions": ["Check."]},
                SimpleNamespace(run_id="run-cancel"),
            )
        )
    assert cancelled is True


def test_tool_context_review_images_traces_comparison_and_enforces_token_budget() -> None:
    async def vision_completion(**kwargs):
        del kwargs
        return {
            "id": "v-1",
            "model": "openai/vision",
            "usage": {"prompt_tokens": 80, "completion_tokens": 20},
            "choices": [{"message": {"content": '{"answers":[]}'}}],
        }

    vision = LiteLLMVisionModel(model="openai/vision", completion=vision_completion)
    comparator = ReferenceRenderComparator(
        compare_images=vision.review,
        response_schema={"type": "object", "properties": {"answers": {"type": "array"}}, "required": ["answers"]},
        response_schema_name="comparison",
        system_prompt="Compare.",
        validate_result=lambda raw: raw,
    )

    class CompareTool:
        name = "compare_render"
        description = "Compare render with reference."
        input_schema = {
            "type": "object",
            "properties": {
                "reference_image_id": {"type": "string"},
                "render_ref": {"type": "string"},
            },
            "required": ["reference_image_id", "render_ref"],
        }
        required_capabilities = frozenset()
        max_calls_per_run = 3
        timeout_seconds = 5.0
        max_result_bytes = 10_000
        failure_mode = FailureMode.RETURN_ERROR
        parallel_safe = False

        async def execute(self, arguments, context):
            return await comparator.compare(arguments, context)

    class StubMain:
        def __init__(self, responses):
            self._responses = iter(responses)

        async def complete(self, request):
            del request
            return next(self._responses)

    async def render(design):
        del design
        return RenderedArtifact(b"rendered-png", "image/png")

    spec = DesignSpec[dict](
        name="poster",
        schema={"type": "object"},
        validator=lambda value: value,
        serializer=lambda value: value,
    )
    ref_artifact = InputArtifact(
        id="ref-1",
        kind="attached_image",
        artifact=RenderedArtifact(b"ref-png", "image/png"),
    )

    def make_responses():
        return [
            ModelResponse(
                tool_calls=(ToolCall(id="r1", name="render_design", arguments={"patch": []}),),
                metadata={"usage": {"input_tokens": 10, "output_tokens": 5}},
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="compare_render",
                        arguments={"reference_image_id": "ref-1", "render_ref": "render:1"},
                    ),
                ),
                metadata={"usage": {"input_tokens": 10, "output_tokens": 5}},
            ),
            ModelResponse(
                content='{"message":"Compared.","patch":null}',
                metadata={"usage": {"input_tokens": 10, "output_tokens": 5}},
            ),
        ]

    harness = Myli(
        design_spec=spec,
        main_model=StubMain(make_responses()),
        vision_model=vision,
        renderer=FunctionRenderer(render),
        tools=[CompareTool()],
        auto_review_renders=True,
    )
    result = asyncio.run(harness.run(request="Compare.", design={}, input_artifacts=[ref_artifact]))

    purposes = [call.purpose for call in result.model_calls]
    assert purposes == ["main", "render_review", "main", "comparison", "main"]
    assert result.usage.input_tokens == 10 + 80 + 10 + 80 + 10
    assert result.usage.output_tokens == 5 + 20 + 5 + 20 + 5

    tight_harness = Myli(
        design_spec=spec,
        main_model=StubMain(make_responses()),
        vision_model=vision,
        renderer=FunctionRenderer(render),
        tools=[CompareTool()],
        auto_review_renders=True,
        limits=HarnessLimits(max_total_provider_tokens=150),
    )
    with pytest.raises(RunLimitExceeded, match="token budget"):
        asyncio.run(tight_harness.run(request="Compare.", design={}, input_artifacts=[ref_artifact]))


def test_budget_policy_appends_at_tail_ignores_rejected_calls_and_does_not_fake_compaction() -> None:
    tool_call = ToolCall(id="c1", name="render_design", arguments={"patch": []})
    messages = (
        Message(role="system", content="System"),
        Message(role="user", content="Run"),
        Message(role="assistant", tool_calls=(tool_call,)),
        Message(role="tool", tool_call_id="c1", content='{"status":"rejected","error":"bad"}'),
    )
    rejected = ToolOutcome(
        run_id="r",
        call_id="c1",
        tool_name="render_design",
        arguments={"patch": []},
        status="rejected",
    )
    context = ModelContext(
        run_id="r",
        request="Run",
        step=1,
        step_id="s1",
        can_edit=True,
        capabilities=frozenset(),
        tool_outcomes=(rejected,),
        pinned_message_indexes=(0, 1),
    )
    policy = ToolBudgetContextPolicy(call_limits={"render_design": 2})
    prepared = policy.prepare(messages, context)

    # Prefix before the appended status message stays byte-identical for prompt caching.
    assert prepared[:4] == messages
    assert len(prepared) == 5
    assert "render_design: used 0 of 2; remaining 2." in (prepared[-1].content or "")
    assert ToolBudgetContextPolicy().prepare(messages, context) == messages

    requests: list[ModelRequest] = []

    class CaptureMain:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            requests.append(request)
            return ModelResponse(content='{"message":"Done.","patch":null}')

    async def render(design):
        del design
        return RenderedArtifact(b"png", "image/png")

    async def review(request):
        del request
        return "Good."

    spec = DesignSpec[dict](
        name="poster",
        schema={"type": "object"},
        validator=lambda value: value,
        serializer=lambda value: value,
    )
    harness = Myli(
        design_spec=spec,
        main_model=CaptureMain(),
        vision_model=SimpleNamespace(review=review),
        renderer=FunctionRenderer(render),
        model_context_policy=ToolBudgetContextPolicy(call_limits={"render_design": 2}),
    )
    asyncio.run(harness.run(request="Inspect.", design={}))
    assert "retrieve_evidence" not in {tool.name for tool in requests[0].tools}

    stable_requests: list[ModelRequest] = []

    class CaptureStableMain:
        async def complete(self, request: ModelRequest) -> ModelResponse:
            stable_requests.append(request)
            return ModelResponse(content='{"message":"Done.","patch":null}')

    stable_harness = Myli(
        design_spec=spec,
        main_model=CaptureStableMain(),
        vision_model=SimpleNamespace(review=review),
        renderer=FunctionRenderer(render),
        stable_tool_definitions=True,
    )
    asyncio.run(stable_harness.run(request="Inspect.", design={}))
    assert "retrieve_evidence" in {tool.name for tool in stable_requests[0].tools}


def test_responses_adapters_and_visual_helpers_support_per_request_reasoning_level() -> None:
    main_calls = []
    vision_calls = []

    async def main_create(**options):
        main_calls.append(options)
        return SimpleNamespace(output=[], output_text='{"message":"Ok.","patch":null}', id="r1", model="test")

    async def vision_create(**options):
        vision_calls.append(options)
        return SimpleNamespace(output_text='{"answers":[]}', id="v1", model="vision-test")

    main = OpenAIResponsesMainModel(
        client=SimpleNamespace(responses=SimpleNamespace(create=main_create)),
        model="test",
        max_tokens=100,
        reasoning_effort="medium",
    )
    vision = OpenAIResponsesVisionModel(
        client=SimpleNamespace(responses=SimpleNamespace(create=vision_create)),
        model="vision-test",
        max_tokens=100,
        reasoning_effort="none",
    )

    user = Message(role="user", content="Hi")
    for level in (None, ReasoningLevel.OFF, ReasoningLevel.FAST, ReasoningLevel.DEEP):
        asyncio.run(main.complete(ModelRequest((user,), (), {"type": "object"}, reasoning_level=level)))
    assert [call["reasoning"]["effort"] for call in main_calls] == ["medium", "none", "low", "high"]

    for level in (None, ReasoningLevel.FAST, ReasoningLevel.DEEP):
        asyncio.run(
            vision.review(
                VisualReviewRequest(
                    images=(VisualReviewImage(RenderedArtifact(b"png")),),
                    prompt="Review.",
                    reasoning_level=level,
                )
            )
        )
    assert [call["reasoning"]["effort"] for call in vision_calls] == ["none", "low", "high"]

    recorded_requests: list[VisualReviewRequest] = []

    class CaptureVision:
        async def review(self, request: VisualReviewRequest):
            recorded_requests.append(request)
            return {"ok": True}

    async def load_asset(ref, context):
        del context
        return RenderedArtifact(ref.encode(), "image/png")

    auto_inspector = BatchVisualInspector(
        vision_model=CaptureVision(),
        load_artifact=load_asset,
        response_schema={"type": "object"},
        response_schema_name="inv",
        system_prompt="Inspect.",
        validate_result=lambda raw, refs: raw,
    )
    ctx = SimpleNamespace(run_id="r-1")
    asyncio.run(auto_inspector.inspect({"asset_refs": ["a"], "questions": ["Q?"], "reasoning_level": "fast"}, ctx))
    asyncio.run(auto_inspector.inspect({"asset_refs": ["a"], "questions": ["Q?"], "reasoning_level": "deep"}, ctx))
    assert [req.reasoning_level for req in recorded_requests] == [ReasoningLevel.FAST, ReasoningLevel.DEEP]

    fixed_inspector = BatchVisualInspector(
        vision_model=CaptureVision(),
        load_artifact=load_asset,
        response_schema={"type": "object"},
        response_schema_name="inv",
        system_prompt="Inspect.",
        validate_result=lambda raw, refs: raw,
        reasoning_level=ReasoningLevel.OFF,
    )
    with pytest.raises(ValueError, match="cannot be overridden"):
        asyncio.run(
            fixed_inspector.inspect({"asset_refs": ["a"], "questions": ["Q?"], "reasoning_level": "deep"}, ctx)
        )
    asyncio.run(fixed_inspector.inspect({"asset_refs": ["a"], "questions": ["Q?"]}, ctx))
    assert recorded_requests[-1].reasoning_level == ReasoningLevel.OFF

    comp_requests: list[VisualReviewRequest] = []

    async def compare_images(request: VisualReviewRequest):
        comp_requests.append(request)
        return {"answers": []}

    async def load_input(ref):
        del ref
        return RenderedArtifact(b"ref", "image/png")

    comp_ctx = SimpleNamespace(
        input_artifacts={"ref": SimpleNamespace(kind="attached_image")},
        rendered_artifacts={"render:1": RenderedArtifact(b"ren", "image/png")},
        rendered_page_artifacts={},
        load_input_artifact=load_input,
    )
    comparator = ReferenceRenderComparator(
        compare_images=compare_images,
        response_schema={"type": "object"},
        response_schema_name="cmp",
        system_prompt="Compare.",
        validate_result=lambda raw: raw,
    )
    asyncio.run(
        comparator.compare(
            {"reference_image_id": "ref", "render_ref": "render:1", "reasoning_level": "deep"}, comp_ctx
        )
    )
    assert comp_requests[-1].reasoning_level == ReasoningLevel.DEEP


def test_myli_enforces_render_review_schema_for_responses_and_custom_vision_models() -> None:
    vision_prompts: list[str] = []
    valid_review_1 = {
        "summary": "Low contrast title.",
        "ready_to_commit": False,
        "findings": [
            {
                "id": "f1",
                "severity": "high",
                "category": "contrast",
                "target": "/title",
                "region": None,
                "issue": "Title blends into background.",
                "suggested_fix": "Darken background.",
                "resolved": False,
            }
        ],
        "answers": [],
    }
    valid_review_2 = {
        "summary": "Fixed.",
        "ready_to_commit": True,
        "findings": [],
        "answers": [],
    }
    vision_outputs = iter(
        [
            json.dumps(valid_review_1),
            '{"summary":"Missing required fields"}',
            json.dumps(valid_review_2),
        ]
    )

    async def vision_create(**options):
        user_content = options["input"][-1]["content"]
        vision_prompts.append(user_content[-1]["text"])
        return SimpleNamespace(id="v", model="gpt-vision", output_text=next(vision_outputs))

    class StubMain:
        def __init__(self, responses):
            self._responses = iter(responses)

        async def complete(self, request):
            del request
            return next(self._responses)

    async def render(design):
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
        main_model=StubMain(
            [
                ModelResponse(tool_calls=(ToolCall(id="r1", name="render_design", arguments={"patch": []}),)),
                ModelResponse(
                    tool_calls=(
                        ToolCall(id="rev1", name="review_render", arguments={"render_ref": "render:1"}),
                        ToolCall(id="rev_bad", name="review_render", arguments={"render_ref": "render:1"}),
                    )
                ),
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="r2",
                            name="render_design",
                            arguments={
                                "base_render_ref": "render:1",
                                "patch": [{"op": "add", "path": "/bg", "value": "#000"}],
                            },
                        ),
                    )
                ),
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="rev2",
                            name="review_render",
                            arguments={"render_ref": "render:2", "compare_with_render_ref": "render:1"},
                        ),
                    )
                ),
                ModelResponse(content='{"message":"Done.","patch":null,"selected_render_ref":"render:2"}'),
            ]
        ),
        vision_model=OpenAIResponsesVisionModel(
            client=SimpleNamespace(responses=SimpleNamespace(create=vision_create)),
            model="gpt-vision",
            max_tokens=200,
        ),
        renderer=FunctionRenderer(render),
        render_review_schema=DEFAULT_VISUAL_REVIEW_SCHEMA,
    )

    result = asyncio.run(harness.run(request="Fix contrast.", design={}, can_edit=True))

    # First review parsed JSON string into a validated dict.
    rev1_outcome = next(o for o in result.tool_outcomes if o.call_id == "rev1")
    assert rev1_outcome.succeeded
    assert rev1_outcome.result["visual_review"] == valid_review_1

    # Second review returned invalid schema -> failed tool call and failed ModelCallTrace.
    rev_bad_outcome = next(o for o in result.tool_outcomes if o.call_id == "rev_bad")
    assert rev_bad_outcome.status == "failed"
    vision_traces = [c for c in result.model_calls if c.purpose == "render_review"]
    assert [c.success for c in vision_traces] == [True, False, True]

    # Third review extracted structured unresolved findings from the parsed dict of render:1.
    assert "Unresolved findings from the previous render review" in vision_prompts[2]
    assert "Title blends into background." in vision_prompts[2]


def test_visual_helpers_default_to_high_image_detail_and_allow_override() -> None:
    inspector_requests: list[VisualReviewRequest] = []

    class RecordingVision:
        async def review(self, request: VisualReviewRequest):
            inspector_requests.append(request)
            return {"ok": True}

    async def load_asset(ref, context):
        del context
        return RenderedArtifact(ref.encode(), "image/png")

    default_inspector = BatchVisualInspector(
        vision_model=RecordingVision(),
        load_artifact=load_asset,
        response_schema={"type": "object"},
        response_schema_name="inventory",
        system_prompt="Inspect.",
        validate_result=lambda raw, refs: raw,
    )
    original_inspector = BatchVisualInspector(
        vision_model=RecordingVision(),
        load_artifact=load_asset,
        response_schema={"type": "object"},
        response_schema_name="inventory",
        system_prompt="Inspect.",
        validate_result=lambda raw, refs: raw,
        image_detail="original",
    )
    ctx = SimpleNamespace(run_id="r1")
    asyncio.run(default_inspector.inspect({"asset_refs": ["a", "b"], "questions": ["Q?"]}, ctx))
    asyncio.run(original_inspector.inspect({"asset_refs": ["a"], "questions": ["Q?"]}, ctx))

    assert [img.detail for img in inspector_requests[0].images] == ["high", "high"]
    assert [img.detail for img in inspector_requests[1].images] == ["original"]

    with pytest.raises(ValueError, match="image_detail"):
        BatchVisualInspector(
            vision_model=RecordingVision(),
            load_artifact=load_asset,
            response_schema={"type": "object"},
            response_schema_name="inventory",
            system_prompt="Inspect.",
            validate_result=lambda raw, refs: raw,
            image_detail="ultra",  # type: ignore[arg-type]
        )

    comp_requests: list[VisualReviewRequest] = []

    async def compare_images(request: VisualReviewRequest):
        comp_requests.append(request)
        return {"answers": []}

    async def load_input(ref):
        del ref
        return RenderedArtifact(b"ref", "image/png")

    comp_ctx = SimpleNamespace(
        input_artifacts={"ref": SimpleNamespace(kind="attached_image")},
        rendered_artifacts={"render:1": RenderedArtifact(b"ren", "image/png")},
        rendered_page_artifacts={},
        load_input_artifact=load_input,
    )
    default_comp = ReferenceRenderComparator(
        compare_images=compare_images,
        response_schema={"type": "object"},
        response_schema_name="cmp",
        system_prompt="Compare.",
        validate_result=lambda raw: raw,
    )
    original_comp = ReferenceRenderComparator(
        compare_images=compare_images,
        response_schema={"type": "object"},
        response_schema_name="cmp",
        system_prompt="Compare.",
        validate_result=lambda raw: raw,
        image_detail="original",
    )
    asyncio.run(default_comp.compare({"reference_image_id": "ref", "render_ref": "render:1"}, comp_ctx))
    asyncio.run(original_comp.compare({"reference_image_id": "ref", "render_ref": "render:1"}, comp_ctx))

    assert [img.detail for img in comp_requests[0].images] == ["high", "high"]
    assert [img.detail for img in comp_requests[1].images] == ["original", "original"]

    with pytest.raises(ValueError, match="image_detail"):
        ReferenceRenderComparator(
            compare_images=compare_images,
            response_schema={"type": "object"},
            response_schema_name="cmp",
            system_prompt="Compare.",
            validate_result=lambda raw: raw,
            image_detail="ultra",  # type: ignore[arg-type]
        )


def test_responses_main_isolates_reasoning_cache_across_runs_and_handles_deep_json() -> None:
    calls: list[dict] = []
    step = 0

    async def create(**options):
        nonlocal step
        calls.append(options)
        step += 1
        if step == 1:
            return SimpleNamespace(
                output=[
                    {"type": "reasoning", "id": "rs_a", "encrypted_content": "secret-run-a"},
                    {"type": "function_call", "call_id": "call_1", "name": "ping", "arguments": "{}"},
                ],
                output_text="",
                id="r1",
                model="test",
            )
        if step == 2:
            return SimpleNamespace(output=[], output_text='{"message":"Run B.","patch":null}', id="r2", model="test")
        deep_args = '{"a":' * 1200 + "1" + "}" * 1200
        return SimpleNamespace(
            output=[{"type": "function_call", "call_id": "call_deep", "name": "ping", "arguments": deep_args}],
            output_text="",
            id="r3",
            model="test",
        )

    model = OpenAIResponsesMainModel(
        client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        model="test",
        max_tokens=100,
        reasoning_effort="low",
    )
    tool = ToolDefinition("ping", "Ping.", {"type": "object"})
    run_a_user = Message(role="user", content="Run A secret design")
    first = asyncio.run(model.complete(ModelRequest((run_a_user,), (tool,), {"type": "object"})))

    # A separate run sharing the adapter and reusing call_1 must not receive Run A's encrypted reasoning.
    run_b_user = Message(role="user", content="Run B unrelated design")
    asyncio.run(
        model.complete(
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
    assert not any(item.get("type") == "reasoning" for item in calls[1]["input"])

    # Deeply nested JSON arguments raise ModelProtocolError instead of crashing with RecursionError.
    with pytest.raises(ModelProtocolError, match="invalid JSON arguments"):
        asyncio.run(model.complete(ModelRequest((run_b_user,), (tool,), {"type": "object"})))
