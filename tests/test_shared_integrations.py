import asyncio
from types import SimpleNamespace

import pytest

from myli import (
    DesignSpec,
    FunctionRenderer,
    ImageMessagePart,
    Message,
    ModelContext,
    ModelProtocolError,
    ModelRequest,
    Myli,
    ProviderRateLimitError,
    RenderedArtifact,
    TextMessagePart,
    ToolBudgetContextPolicy,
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
        "Page 1",
        "Page 2",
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
    assert list(model._reasoning_by_call_id) == ["call_2", "call_3"]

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

    async def main_create(**options):
        del options
        return next(main_turns)

    async def vision_create(**options):
        del options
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
    )

    result = asyncio.run(harness.run(request="Inspect.", design={}))

    assert result.message == "Reviewed."
    vision_calls = [call for call in result.model_calls if call.purpose == "render_review"]
    assert len(vision_calls) == 1
    assert vision_calls[0].input_tokens == 120
    assert vision_calls[0].output_tokens == 30
    assert vision_calls[0].provider == "openai"
    assert result.usage.input_tokens == 50 + 120 + 70
    assert result.usage.output_tokens == 10 + 30 + 15
