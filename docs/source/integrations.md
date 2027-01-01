# Integrating Myli

MainModel and VisionModel are public injectable protocols. LiteLLM is the
default provider, while applications can still inject custom transports and
fakes.

## Models

```console
$ python -m pip install myli
```

```python
import os

from myli import FailureMode, FunctionRenderer, Myli

myli = Myli(
    model="provider/your-main-model-api-name",
    vision_model="provider/your-vision-model-api-name",
    base_url="https://your-provider.example/v1",  # optional
    api_key=os.environ["MODEL_API_KEY"],  # or omit for provider env vars
    model_options={"temperature": 0.2, "timeout": 120},
    vision_options={"max_tokens": 1200},
    design_spec=design_spec,
    renderer=FunctionRenderer(render),
)
```

`vision_model` is optional and is **not** created automatically when only
`model` is supplied. When `vision_model` is provided as a model string, it
inherits `base_url` and `api_key` unless `vision_base_url` or `vision_api_key`
overrides them.

`output_mode` supports three portability modes:

- `"structured"` (default) requests schema-constrained output (`strict_schema=True`
  by default on `LiteLLMMainModel` and `LiteLLMVisionModel`; set
  `strict_schema=False` when a provider rejects non-strict JSON Schema keywords);
- `"json"` requests a JSON object without provider-side schema enforcement;
- `"text"` relies on Myli's final parsing, validation, and retry.

When a request has no available tools, `LiteLLMMainModel` omits the `tools`
wire field instead of sending an empty array.

Pass generation settings such as `timeout`, `temperature`, or token limits via
`model_options` and `vision_options`. Model names, connection values, messages,
tools, output format, and streaming are client-owned and cannot be overridden
through those option mappings.

### Per-request reasoning effort

Reasoning effort is a per-request, provider-neutral
{py:class}`~myli.ReasoningLevel` (`OFF`, `FAST`, `DEEP`) carried on
{py:class}`~myli.ModelRequest`, {py:class}`~myli.VisualReviewRequest`, and
{py:class}`~myli.ModelCallTrace`.

- **Top-level (main model)** reasoning is strictly user-configured on
  {py:class}`~myli.Myli` or per run via `Myli.run(reasoning_level=...)` and
  `reasoning_policy`:
  - {py:class}`~myli.DefaultReasoningPolicy` (default) starts simple requests in
    `FAST`, escalates to `DEEP` on complex initial requests, multiple renders,
    unresolved high-severity findings, failed tool steps, or validation/protocol
    retries, and returns to `FAST` for routine follow-ups and final output after
    `commit_render`. Passing `reasoning_level` caps the policy at that level.
  - {py:class}`~myli.FixedReasoningPolicy` pins every main step to one level, or
    applications can inject a custom {py:class}`~myli.ReasoningPolicy`.
- **Vision sub-calls** (`render_review_reasoning_level`,
  `asset_inspection_reasoning_level`, `BatchVisualInspector.reasoning_level`,
  and `ReferenceRenderComparator.reasoning_level`) can either be fixed to a
  `ReasoningLevel` or left at `"auto"` (default) so the main agent can choose
  `"off"`, `"fast"`, or `"deep"` per tool call. When fixed, the `reasoning_level`
  argument is omitted from the tool schema and agent overrides are rejected.

```python
from myli import DefaultReasoningPolicy, Myli, ReasoningLevel

myli = Myli(
    ...,
    reasoning_level=ReasoningLevel.DEEP,
    reasoning_policy=DefaultReasoningPolicy(),
    render_review_reasoning_level="auto",
    asset_inspection_reasoning_level=ReasoningLevel.FAST,
)
```

Provider adapters translate `ReasoningLevel` to provider-specific wire options
via `reasoning_effort_map` (defaulting to `OFF -> "none"`, `FAST -> "low"`,
`DEEP -> "high"`; map a level to `None` to omit the wire field).

LiteLLM prompt-cache controls remain provider configuration. They can be passed
through the options mappings used by {py:class}`~myli.Myli`:

```python
myli = Myli(
    ...,
    model_options={
        "cache_control_injection_points": [
            {"location": "message", "role": "system"},
            {"location": "tool_config"},
        ]
    },
)
```

Direct users of {py:class}`~myli.LiteLLMMainModel` and
{py:class}`~myli.LiteLLMVisionModel` may instead supply the same
`cache_control_injection_points` keyword. Myli orders those points and the stable
request prefix deterministically, but does not infer that configuration produced
a cache hit. Adapter metadata includes `cache_usage` when the provider reports
cache reads or writes and includes `cache_hit` only when the backend supplies an
explicit boolean.

### OpenAI Responses adapters

`myli.integrations.openai_responses` provides adapters for an injected client
whose `responses.create` method is asynchronous:

```python
from myli.integrations.openai_responses import (
    OpenAIResponsesMainModel,
    OpenAIResponsesVisionModel,
)

main_model = OpenAIResponsesMainModel(
    client=async_client,
    model="your-main-model",
    max_tokens=4096,
    reasoning_effort="medium",
)
vision_model = OpenAIResponsesVisionModel(
    client=async_client,
    model="your-vision-model",
    max_tokens=1200,
)
myli = Myli(
    design_spec=design_spec,
    main_model=main_model,
    vision_model=vision_model,
    renderer=renderer,
)
```

The main adapter sends stateless Responses requests, carries encrypted reasoning
forward with function-call results in a bounded LRU cache
(`max_cached_reasoning_calls=1024`), sorts tool definitions deterministically,
validates tool arguments with strict JSON parsing, and translates SDK errors
into Myli's provider exception hierarchy. Myli still validates final model
output against its response and design contracts. Both adapters translate
per-request `ReasoningLevel` via `reasoning_effort_map` (falling back to
`reasoning_effort` when `reasoning_level` is `None`). The vision adapter sends
all labeled images in one request and publishes usage metadata so vision tokens
appear in `ModelCallTrace`, `RunUsage`, and `max_total_provider_tokens`. When a
review supplies a JSON Schema, it uses non-strict schema mode by default. Set
`strict_schema=True` only when that schema satisfies OpenAI's strict schema
requirements; callers should validate the returned review either way.

### Model-context policy

Myli calls a synchronous {py:class}`~myli.ModelContextPolicy` immediately before
every `MainModel.complete` call. Through the first three calls, the default policy
preserves the complete message sequence. Later calls replace superseded successful
render arguments and reviews with compact `render_ref`/`evidence_ref` records. The
latest render remains complete, as do unresolved high-severity findings, tool
errors, commits, and all non-render evidence. Applications can inject a policy to
apply a different token budget or rank context with application-specific relevance:

```python
class ApplicationContextPolicy:
    def prepare(self, messages, context):
        pinned = set(context.pinned_message_indexes)
        selected = select_relevant_indexes(messages, context.tool_outcomes)
        selected.update(pinned)
        return tuple(messages[index] for index in sorted(selected))


myli = Myli(..., model_context_policy=ApplicationContextPolicy())
```

{py:class}`~myli.ModelContext` exposes the run request, step identity,
capabilities, completed tool outcomes, and pinned system/current-run message
indexes. A policy receives an isolated copy and affects only the next provider
request; Myli retains its complete internal run history. Returned messages must
keep every pinned message and complete assistant tool-call/result group. Myli
rejects orphaned, partial, or duplicate tool exchanges before calling a
provider. This lets relevance policies retain errors and recent evidence without
creating provider-invalid request histories.

The default compaction threshold is configurable with
`DefaultModelContextPolicy(compact_after_model_calls=..., min_compacted_bytes=...)`.
Committed renders remain uncompacted alongside the latest render. A compact
render's `evidence_ref` resolves to an object containing the original tool name,
arguments, and complete result through `retrieve_evidence`. Pass
`Myli(..., stable_tool_definitions=True)` when using prompt caching to keep
`retrieve_evidence` stably present in tool definitions from step 0 instead of
adding it mid-run.

`ToolBudgetContextPolicy` extends the default policy by appending a model-facing
status message at the end of the message list (preserving the cached
conversation prefix) showing remaining allowances for non-rejected, non-deferred
calls. Pair it with `format_tool_budget_prompt` to describe the ceilings at the
start of the run:

```python
from myli import ToolBudgetContextPolicy, format_tool_budget_prompt

call_limits = {"lookup_brand": 3}
myli = Myli(
    ...,
    instructions=format_tool_budget_prompt(call_limits),
    model_context_policy=ToolBudgetContextPolicy(call_limits=call_limits),
)
```

These helpers describe configured limits; `AgentTool.max_calls_per_run` and
`HarnessLimits` enforce them. Keep the described values in sync with those
limits. The policy can also report repeated-call and total tool-result-byte
allowances.

## Rendering

The renderer receives a document that already passed the `DesignSpec` validator
and every candidate policy. It must return non-empty bytes with an `image/*`
media type.

```python
from myli import FunctionRenderer, RenderedArtifact


async def render(design: dict) -> RenderedArtifact:
    png = await application_renderer.render_png(design)
    return RenderedArtifact(data=png, media_type="image/png")


renderer = FunctionRenderer(render)
```

Myli sends the rendered artifact to its vision client and returns factual visual
feedback to the main model. The vision client does not receive authority to
mutate or persist the document. Calls to `render_design` may include a `questions`
array, allowing the main model to ask one or more open questions about visible
details. `inspect_asset` supports the same optional array for asset previews.
Questions are bounded by {py:class}`~myli.HarnessLimits`, treated as untrusted
data, and must be answered only from visible evidence.

For a document with pages, a renderer may also implement
`async render_pages(design, page_numbers)`. The model can then pass one to four
distinct positive `page_numbers` to `render_design`; the method must return one
`RenderedArtifact` per requested page in the same order. Myli validates each
image and sends them together to the vision model with page labels. Calls without
`page_numbers` still use `render(design)`. Successful page images are available to
application tools in `ToolContext.rendered_page_artifacts[render_ref]`, keyed by
page number. `ToolContext.rendered_artifacts[render_ref]` retains the first image
for compatibility.

The optional async `on_rendered_candidate(candidate, artifacts, page_numbers)`
callback receives a copy of the validated candidate and all rendered images
after rendering, before visual review. `page_numbers` is empty for a normal
`render(design)` call. Because the callback runs before review, it can run even
when review later fails and no successful `render_ref` is created. Its exceptions
make the render tool call fail.

A successful `render_design` call returns a run-scoped `render_ref`. Pass that
reference back to `render_design` as `base_render_ref` to apply a revision patch
to that rendered candidate. Incremental renders can be chained, and Myli composes
their patches so the selected proposal remains relative to the original document.

Rendering, direct main-agent sight, and optional visual review are decoupled:

- By default, multimodal main models see images directly:
  `InputArtifact.include_in_main_context` defaults to `True`,
  `include_rendered_artifacts_in_main_context` defaults to `True` whenever a
  `renderer` is configured (with configurable `rendered_artifact_detail="high"`),
  and `auto_review_renders` defaults to `False`.
- Rendered images and on-demand `view_artifact` results are attached directly to
  `Message(role="tool")` payloads—sent natively inside `function_call_output`
  on `OpenAIResponsesMainModel`, and translated to a trailing synthetic user
  message on `LiteLLMMainModel` (or sent natively when
  `native_multimodal_tool_results=True`).
- The built-in `view_artifact` tool lets the main model inspect any run-scoped
  `render_ref` (with optional `page_number`), `input_artifact_id`, or discovered
  `asset_ref` on demand with chosen `detail` and optional normalized `crop`
  (when `image_cropper` is configured). Set `enable_view_artifact=False` and
  `include_rendered_artifacts_in_main_context=False` for text-only main models.
- When an optional `vision_model` is configured, `review_render` is available on
  demand (bounded by `HarnessLimits.max_render_reviews`) and accepts optional
  `intent`, `questions`, `compare_with_render_ref` (before/after comparison),
  `reference_artifact_id` (reference comparison), and `reasoning_level`.
  Incremental reviews automatically include the applied RFC 6902 patch,
  unresolved prior findings, and any `elements`/`layout` metadata attached by
  the renderer. Pass `render_review_schema=DEFAULT_VISUAL_REVIEW_SCHEMA` (or a
  custom JSON Schema) for structured review outputs.
- Set `Myli(..., auto_review_renders=True)` with a configured `vision_model` to
  run inline visual review on every `render_design` call (the model can still
  pass `review=False` for a preview-only render).

To select a previously rendered candidate without an extra `commit_render` tool
round-trip, the model can set `selected_render_ref` to its `render_ref` with
`patch: null` directly in the final JSON response (`commit_render` remains
supported for compatibility). Selection is never persistence: the application
still decides whether to save {py:attr}`myli.RunResult.design`. Myli also accepts
a final patch that produces a canonically identical document; a conflicting patch
or conflicting `selected_render_ref` is a normal validation failure and retry.
Before returning, candidate policies run in the `final` phase with every completed
tool outcome and `CandidateContext.selected_render_ref`. `RunResult.design`,
`changed`, `patch`, and `selected_render_ref` describe the selected render, while
unselected renders remain previews only. Selecting a render requires
`can_edit=True`.

### Shared visual tools

`myli.visual_tools` supplies helpers for application-defined `AgentTool`
implementations. `BatchVisualInspector` loads a requested set of asset refs and
reviews the images together. The application provides the loader, response
schema, and result validator. Its bounded LRU cache (`max_cache_entries=256`,
with `clear_run_cache(run_id)`) is keyed by run ID, refs, questions,
presentation, and reasoning level, deduplicates concurrent identical calls, and
cancels sibling loads on failure. By default, one request can include up to 16
distinct refs and eight questions. An optional contact-sheet builder supports a
combined presentation.

`ReferenceRenderComparator` compares a registered input image with a successful
render. The application provides the comparison request handler, response
schema, and result validator. Pass `reference_image_id` and `render_ref`; for a
render with several selected pages, also pass `page_number`. The helper rejects
an ambiguous or unselected page instead of silently comparing the first image.
For a single selected page, it uses that page automatically. The default input
kind is `attached_image`; any additional questions require answers numbered from
one in the supplied order.

Both helpers accept `reasoning_level` (fixed `ReasoningLevel` or `"auto"` for
main-agent choice) and automatically route vision calls through
`ToolContext.review_images()` when run inside Myli so nested calls are recorded
in `StepTrace.model_calls`, `RunResult.usage`, and `max_total_provider_tokens`.
These helpers do not register model tools on their own.

## Asset search

Each asset search adapter becomes a separately named model tool such as
`search_assets_brand_library`. Names must match
`^[a-z][a-z0-9_]{0,31}$`.

```python
from myli import Asset, FunctionAssetSearch, RenderedArtifact


async def search_brand_library(query: str, limit: int) -> list[Asset]:
    matches = await brand_client.search(query=query, limit=limit)
    return [
        Asset(
            id=item.id,
            uri=item.application_uri,
            kind=item.kind,
            description=item.description,
            preview=RenderedArtifact(item.preview_bytes, item.preview_media_type),
            metadata={"license": item.license},
        )
        for item in matches
    ]


brand_search = FunctionAssetSearch(
    name="brand_library",
    description="Search approved brand assets, fonts, palettes, and templates.",
    function=search_brand_library,
)
```

Pass this adapter through `Myli(asset_search_providers=[brand_search], ...)`. Asset
`kind` values are application-defined and can represent photos, stickers,
icons, fonts, templates, palettes, video, or brand-library components.

Only an asset returned during the current run can be passed to `inspect_asset`.
A preview is optional and can be supplied eagerly or through `preview_loader`.
It is resolved only after discovery and explicit inspection. The preview itself
must be an image even when the underlying asset is another application kind.

## Candidate policies

`DesignSpec.validator` establishes the document's type and structural validity.
Candidate policies add application semantics such as bounds, immutable nodes,
design tokens, permissions, and searched-asset provenance.

```python
from myli import CandidateContext


def require_approved_images(
    candidate: dict,
    current: dict,
    context: CandidateContext,
) -> None:
    del current
    approved_uris = {asset.uri for asset in context.approved_assets}
    for element in candidate["elements"]:
        if element.get("type") == "image":
            if element.get("uri") not in approved_uris:
                raise ValueError("image did not come from an approved search")
```

The same policies run before a candidate render and before the final result.
Use {py:attr}`myli.CandidateContext.phase` when a rule legitimately differs
between those phases.

## Custom agent tools

Implement {py:class}`~myli.AgentTool` to expose an application operation to the
main model. Tool names must be unique, and results must be JSON-serializable.
The harness checks `required_capabilities`, `max_calls_per_run`,
`timeout_seconds`, and `max_result_bytes` for every run. It also validates each
model-produced argument object against `input_schema` before calling `execute`.

```python
class BrandLookup:
    name = "lookup_brand"
    description = "Look up one approved brand token."
    input_schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    required_capabilities = frozenset({"brand.read"})
    max_calls_per_run = 3
    timeout_seconds = 2.0
    max_result_bytes = 16_384

    failure_mode = FailureMode.RETURN_ERROR
    parallel_safe = False

    async def execute(self, arguments, context):
        return await brand_store.lookup(arguments["name"])

    def model_view(self, result, context):
        # Keep complete store metadata in ToolOutcome, but spend model context
        # only on the value needed for the next step.
        return {"value": result["value"]}


myli = Myli(..., tools=[BrandLookup()])
result = await myli.run(
    request="Use our primary brand color.",
    design=current_design,
    capabilities={"brand.read"},
)
```

`model_view` is optional and synchronous. Its return value must be strict JSON
and fit the tool's `max_result_bytes` limit. It affects only the tool message sent
to the model; candidate policies, middleware, traces, and `RunResult` retain the
complete validated result returned by `execute`.

If the model view differs from the complete result, its tool message also contains
a run-scoped `evidence_ref`. Myli then exposes
`retrieve_evidence(evidence_ref, json_pointer?)`: omitting `json_pointer` requests
the complete result, while an RFC 6901 pointer requests one subtree. Retrieval is
bounded by `HarnessLimits.max_evidence_retrievals`,
`max_evidence_result_bytes`, `max_evidence_pointer_chars`, and
`max_pointer_depth`. References from other runs are rejected.

Capability names are application-defined and independent of `can_edit`, which
continues to guard design patches.

## Budgets, events, traces, and history

Use {py:class}`~myli.HarnessLimits` to bound model steps, validation retries,
renders, searches, inspections, and returned search results.

```python
from myli import HarnessLimits

limits = HarnessLimits(
    max_model_steps=10,
    max_model_response_retries=1,
    max_validation_retries=1,
    max_provider_retries=2,
    provider_retry_base_delay_seconds=0.5,
    provider_retry_max_delay_seconds=10.0,
    max_renders=2,
    max_searches_per_provider=2,
    max_asset_inspections=4,
    max_vision_questions=6,
    max_vision_question_chars=1000,
    max_search_results=6,
    max_total_provider_tokens=100_000,
    max_total_tool_result_bytes=1_000_000,
    max_repeated_tool_calls=2,
    max_identical_candidates=2,
    max_consecutive_noop_renders=1,
    model_timeout_seconds=90,
    render_timeout_seconds=20,
    rendered_candidate_callback_timeout_seconds=30,
    vision_timeout_seconds=60,
    search_timeout_seconds=10,
)
```

Timeouts are finite positive seconds and apply independently to each external
operation. Setting `max_provider_retries > 0` retries transient
`ProviderRateLimitError`, `ProviderConnectionError`, `ProviderTimeoutError`, and
timeout failures on main and vision calls with exponential backoff and jitter
without consuming `max_model_steps`. Patch, document, artifact, history, and
optional total-run limits are available on the same object. The five generic
controls shown above default to ``None``. Tool-call identity uses the tool name
and canonical strict-JSON arguments (deferred calls are rolled back so retries
do not trip `max_repeated_tool_calls`). Candidate identity uses canonical
serialized documents within the render or final validation phase. A render is a
no-op when its validated document is identical to the current document or to the
``base_render_ref`` candidate it revises. Crossing one of these run-wide limits
raises {py:class}`~myli.RunLimitExceeded`.

Pass an async `on_event` handler to {py:meth}`myli.Myli.run` for progress UI or
telemetry. Deterministic model, tool, and validation events carry run and step
IDs, phase, optional tool name, status, a safe message, and elapsed time. The
`kind` field combines phase and status, such as
`tool.started`, `model.completed`, or `validation.failed`.

Use async `on_step` to persist each completed model/tool iteration immediately.
Step traces include assistant and provider-exposed reasoning content, tool calls
and outcomes, provider metadata, model/tool latency, validation errors, and the
{py:class}`~myli.ModelCallTrace` values associated with the step. The complete
ordered call sequence is available on {py:attr}`myli.RunResult.model_calls`, and
{py:attr}`myli.RunResult.usage` aggregates reported input, output, cached,
cache-write, and reasoning tokens with request counts, retries, and latency.
Per-call `cache_hit` is tri-state: `True` or `False` only when reported by the
adapter, otherwise `None`. Model-call purposes
identify main, render-review, asset-inspection, and comparison requests.
Configure `trace_redactor` on {py:class}`~myli.Myli` to synchronously or
asynchronously replace each trace before `on_step` and the final result receive
it.

Conversation history may contain only plain-text user and assistant
{py:class}`~myli.Message` values. System messages, tool calls, and tool results
are owned by the current harness run and are rejected in supplied history.

## Application instructions

The `instructions` argument to {py:class}`~myli.Myli` can describe document
conventions or design-system guidance. It cannot override Myli's safety,
capability, or output rules. Do not place secrets in instructions because they
are sent to the main model on every step.

`main_prompt` and `vision_prompt` replace the default main-agent and visual-review
system prompts. Applications that override them are responsible for retaining
the required safety, trust-boundary, and structured-output instructions.
