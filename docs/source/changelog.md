# Changelog

Myli is pre-alpha. This page records user-visible changes and migration notes as
the public contracts evolve.

## Unreleased

## 0.9.1

- Defaulted `strict_schema` to `False` on `LiteLLMMainModel` and
  `LiteLLMVisionModel` (matching `OpenAIResponsesVisionModel` and avoiding
  provider rejections on RFC 6902 patch schemas) and exposed `strict_schema` on
  `Myli(...)`.
- Made adaptive reasoning opt-in (`Myli(..., reasoning_policy=None)` by default)
  so non-reasoning models do not receive unsolicited `reasoning_effort` /
  `reasoning` parameters and explicit adapter settings are preserved; exposed
  `reasoning_effort_map` and `vision_reasoning_effort_map` on `Myli(...)` and
  omitted `include=["reasoning.encrypted_content"]` on `OpenAIResponsesMainModel`
  when reasoning is disabled.
- Preserved and replayed opaque provider reasoning state (`thinking_blocks`,
  `reasoning_content`, and message/tool-call `provider_specific_fields` such as
  Gemini `thought_signature`) across tool-call turns in `LiteLLMMainModel`,
  scoped by conversation fingerprint in a bounded LRU cache.
- Allowed exact, lossless JSON `int`-to-`float` round-trips in
  `PydanticDesignSpec` (`DesignSpec(..., allow_int_to_float=True)`).
- Enforced `request.response_schema` JSON parsing and schema validation
  centrally in `Myli._review_with_trace()` for all `VisionModel`
  implementations, including `OpenAIResponsesVisionModel`.
- Made vision review image `detail` configurable instead of hardcoding
  `"original"`: `review_render` uses `InputArtifact.detail` for reference
  artifacts, and `BatchVisualInspector` / `ReferenceRenderComparator` expose
  `image_detail` (default `"high"`).
- Enforced the run-level `reasoning_level` ceiling across custom
  `ReasoningPolicy` implementations and agent-supplied vision-tool
  `reasoning_level` arguments.
- Fixed `DefaultModelContextPolicy` compaction to retain `render_design`
  evidence when a separate `review_render` reports unresolved high-severity
  findings and to include attached `ImageMessagePart` bytes in
  `min_compacted_bytes`.
- Hardened adapters and JSON parsing: scoped `OpenAIResponsesMainModel`'s
  reasoning cache by conversation fingerprint, deep-copied LiteLLM `options`
  per request, removed the process-global `@lru_cache` on
  `_stable_tool_content`, and caught `RecursionError` on deeply nested JSON
  inputs.

## 0.9.0

- **Breaking alpha defaults for direct main-agent sight:** multimodal main models
  now see user-supplied images and rendered candidates directly by default.
  `InputArtifact.include_in_main_context` defaults to `True`,
  `Myli(include_rendered_artifacts_in_main_context=...)` defaults to
  `renderer is not None` (with configurable `rendered_artifact_detail="high"`),
  `Myli(auto_review_renders=...)` defaults to `False` (and requires a configured
  `vision_model` when `True`), and passing only `model=...` no longer
  auto-creates a `LiteLLMVisionModel`.
- Added native multimodal `Message(role="tool")` support: `render_design` and
  `view_artifact` attach rendered/viewed images directly to their tool result
  message. `OpenAIResponsesMainModel` emits multimodal `function_call_output`
  arrays natively, `LiteLLMMainModel` translates them to a trailing synthetic
  user message by default (or sends native multimodal tool messages with
  `native_multimodal_tool_results=True`), and `OpenAIResponsesVisionModel` now
  includes image dimension labels matching `LiteLLMVisionModel`.
- Added the built-in `parallel_safe` `view_artifact` tool (`enable_view_artifact`,
  `HarnessLimits.max_artifact_views`, `HarnessLimits.crop_timeout_seconds`) for
  on-demand inspection of `render_ref` (including `page_number`),
  `input_artifact_id`, and discovered `asset_ref` previews with configurable
  `detail` and optional normalized `[0, 1]` cropping via `CropRegion` and
  injectable `ImageCropper`. `DefaultModelContextPolicy` now compacts superseded
  `view_artifact` image payloads alongside superseded renders.
- Enriched optional `vision_model` reviews (`review_render` and inline
  `render_design`): added optional `intent`, `compare_with_render_ref`
  (before/after comparison), and `reference_artifact_id` arguments, automatic
  injection of the applied RFC 6902 revision patch, unresolved findings from the
  prior render review, and renderer `elements`/`layout` metadata, plus
  `DEFAULT_VISUAL_REVIEW_SCHEMA` and `Myli(render_review_schema=...)`.

Migration: pass `auto_review_renders=True` with an explicit `vision_model=...`
to retain the `0.8.0` inline visual-review default, and pass
`include_rendered_artifacts_in_main_context=False`, `enable_view_artifact=False`,
and `InputArtifact(..., include_in_main_context=False)` for text-only main
models.

## 0.8.0

- Final responses can now include optional `selected_render_ref` (with
  `patch: null`) to select a previously rendered candidate directly without an
  extra `commit_render` model round-trip. Exposed `selected_render_ref` on
  `CandidateContext` and `RunResult`; `commit_render` remains supported.
- Separated rendering from visual review: `renderer`, `render_design`,
  `commit_render`, `on_rendered_candidate`, and
  `include_rendered_artifacts_in_main_context=True` now work without a
  `vision_model`. Added `Myli(..., auto_review_renders=False)`, per-call
  `render_design(..., review=False)` opt-out, a separate `parallel_safe`
  `review_render` tool, and `HarnessLimits.max_render_reviews`.

## 0.7.1

- Streamlined `README.md` for PyPI and updated the Sphinx reference and guides
  for the `0.7.0` per-request reasoning, retry, caching, and parallel-tool
  updates.

## 0.7.0

- Added provider-neutral, per-request reasoning controls via `ReasoningLevel`
  (`OFF`, `FAST`, `DEEP`), `ReasoningContext`, `ReasoningPolicy`,
  `DefaultReasoningPolicy`, and `FixedReasoningPolicy` on `ModelRequest`,
  `VisualReviewRequest`, and `ModelCallTrace`.
- Top-level main-model reasoning is user-configured (`Myli` and `Myli.run`
  `reasoning_level` / `reasoning_policy`), while vision sub-calls
  (`render_review_reasoning_level`, `asset_inspection_reasoning_level`,
  `BatchVisualInspector.reasoning_level`, and
  `ReferenceRenderComparator.reasoning_level`) can be fixed or left at `"auto"`
  for the main agent to select per call.
- `LiteLLMMainModel`, `LiteLLMVisionModel`, `OpenAIResponsesMainModel`, and
  `OpenAIResponsesVisionModel` map per-request `ReasoningLevel` through
  customizable `reasoning_effort_map` settings.
- Added configurable transient provider retries with exponential backoff and
  jitter (`max_provider_retries`, `provider_retry_base_delay_seconds`,
  `provider_retry_max_delay_seconds`) and `rendered_candidate_callback_timeout_seconds`.
- Added `ToolContext.review_images()` so `BatchVisualInspector`,
  `ReferenceRenderComparator`, and custom tools record nested vision calls in
  `StepTrace.model_calls`, `RunResult.usage`, and `max_total_provider_tokens`.
- Hardened reliability and efficiency: retried tool-call protocol errors, fixed
  premature budget consumption on rejected/deferred calls, omitted empty `tools`
  and added `strict_schema` on LiteLLM adapters, bounded LRU caches in
  `OpenAIResponsesMainModel` and `BatchVisualInspector`, preserved prompt caches
  in `ToolBudgetContextPolicy` and added `stable_tool_definitions`, optimized
  `apply_json_patch` and JSON canonical/comparison helpers, cached
  `RenderedArtifact.data_url()` base64 encodings, and parallelized read-only
  built-in tools and concurrent visible input-artifact loading.

## 0.6.0

- `render_design` can select one to four pages through a renderer's
  `render_pages(design, page_numbers)` method. Reviews and optional main-model
  image context label each page; superseded page images compact with their
  render evidence.
- `Myli(on_rendered_candidate=...)` provides an async callback with the validated
  candidate and rendered images before visual review. Tools can access selected
  pages through `ToolContext.rendered_page_artifacts`.
- New injected OpenAI Responses main and vision adapters support stateless
  function-call continuation and multi-image review. Vision schemas use
  non-strict mode by default, with `strict_schema=True` available for compatible
  schemas.
- New batch asset-inspection and reference/render comparison helpers are
  available in `myli.visual_tools`. Inspection caches are scoped by run, and
  comparisons of multi-page renders require a selected `page_number`.
- `format_tool_budget_prompt` and `ToolBudgetContextPolicy` expose configured
  tool ceilings and remaining allowances to the model.

## 0.5.2

- Candidate policies that reject a proposed design no longer consume the
  identical-candidate limit, allowing committed final responses to be corrected
  within the validation retry budget.

## 0.5.1

- Final no-op candidate decisions now run candidate policies with render outcomes,
  including whether each successful render changed the current design, so policies
  can require changed renders to be committed before a run finishes.

## 0.5.0

- Main-model messages now support provider-neutral text and image parts. Input
  artifacts and successful rendered candidates can opt into direct multimodal
  visibility while retaining their run-scoped labels and trust boundaries.
- JSON Patch operation counts are unlimited by default. Applications can still
  configure explicit positive operation limits for harness and standalone patch
  evaluation.

## 0.4.0

- Invalid JSON Patches and render candidates that fail schema validation no
  longer consume the per-run render budget.

## 0.3.1

- The default `ModelContextPolicy` now compacts superseded render patches and
  reviews after three completed calls into retrievable evidence references while
  retaining the latest render, current candidate references, unresolved
  high-severity findings, tool errors, and authorization evidence.

## 0.3.0

- Model requests now canonicalize JSON Schema and tool-result object keys,
  stabilize configurable tool ordering and system-instruction assembly, and sort
  LiteLLM wire tools by name. LiteLLM cache-control injection points are accepted
  directly or through model options. Provider-reported cache reads, writes, and
  explicit hit state are exposed without inferring a hit from configuration.
- `HarnessLimits` now offers optional aggregate provider-token and tool-result
  budgets plus generic guards for repeated canonical tool calls, identical
  candidates, and consecutive no-op renders. Crossing these controls stops the
  run with `RunLimitExceeded`.
- `DesignSpec.prompt_schema` can now explicitly provide a compact, model-facing
  schema while `DesignSpec.schema` remains the full authoritative runtime schema.
  Both schemas are checked independently; Myli does not attempt to prove their
  semantic equivalence.
- Every main and internal vision request now produces a provider-neutral
  `ModelCallTrace` with its purpose, model/provider identity, latency, outcome,
  retry count, and reported input, output, cached, cache-write, and reasoning
  tokens. Explicit provider cache-hit state remains tri-state per call.
  `RunResult` exposes the ordered calls and aggregate `RunUsage`; each
  `StepTrace` includes the calls associated with that model step.
- A synchronous `ModelContextPolicy` hook now runs before every main-model
  completion. `ModelContext` exposes run and step metadata, complete tool
  outcomes, and pinned message indexes. The safe default retains all messages;
  injected policies may compact or relevance-rank context while Myli enforces
  pinned prompts and provider-valid tool-call/result groups.
- Custom `AgentTool` implementations may define a synchronous `model_view` to
  send a smaller strict-JSON result to the model while retaining the complete
  `ToolOutcome` for policies, middleware, traces, and application persistence.
  Reduced projections receive a run-scoped `evidence_ref`; the bounded built-in
  `retrieve_evidence` tool can retrieve the complete result or an RFC 6901
  subtree on demand.
- `render_design` accepts `base_render_ref` for incremental revisions of a
  successful rendered candidate. Patch chains are composed so `commit_render`
  still returns a proposal relative to the original document.

## 0.2.0

- `VisualReviewRequest` and `VisualReviewImage` now carry labeled one- or
  multi-image reviews, image-detail hints, per-request system guidance, and an
  optional strict JSON output schema across the provider-neutral vision boundary.
- `LiteLLMVisionModel` transports multi-image requests and validates structured
  results against the requested JSON Schema before returning them.
- `Myli.run(input_artifacts=...)` registers eager or lazy application inputs for
  one run. Tools see descriptors in `ToolContext.input_artifacts` and load bounded,
  cached bytes with `ToolContext.load_input_artifact()`.
- Input descriptors are included in the main-model run prompt while artifact bytes,
  loaders, and credentials remain excluded.

Migration: implementations of `VisionModel.review` now accept one
`VisualReviewRequest` instead of separate `RenderedArtifact` and `prompt`
arguments.

## 0.1.4

- Successful run-scoped render artifacts are available transiently to application
  tools through `ToolContext.rendered_artifacts`, keyed by the `render_ref` returned
  by `render_design`. Artifact bytes remain excluded from outcomes and traces.
- Vision models may return either text or a structured JSON object; structured
  reviews remain objects in render and asset-inspection tool results.

## 0.1.3

- A successful `render_design` call returns a run-scoped reference that
  `commit_render` can select without rendering again. Final responses may use
  `patch: null` or an equivalent patch; committed proposals are rechecked by
  final-phase policies with all outcomes.
- The main model can ask one or more bounded, open, image-grounded questions when
  rendering a design or inspecting an asset preview.
- LiteLLM is now the default model provider and is installed with Myli; custom
  MainModel and VisionModel implementations remain injectable. The previous
  `litellm` extra remains available as a compatibility alias.

## 0.1.1

- custom tools honor per-run `tool_failure_modes` overrides consistently;
- candidate round-trip failures identify the first differing RFC 6901 JSON
  Pointer, including escaped object keys;
- ToolContext exposes model-step and tool-batch identity, position, and size for
  reliable once-per-work-phase middleware;
- validation retry prompts retain successive failures from the current work
  phase;
- public injectable MainModel and VisionModel protocols with optional LiteLLM
  implementations and separate provider settings;
- strict DesignSpec trust boundaries for stored-input migration/normalization
  and untrusted candidate validation;
- run-scoped ToolContext and ToolOutcome evidence, configurable failure modes,
  safe optional parallelism, and generic tool middleware;
- generic candidate policies with successful prerequisite-tool evidence;
- run-scoped asset provenance, conflict detection, and lazy cached previews;
- full run lifecycle events, complete serializable/redactable step traces, and
  expanded document, history, artifact, patch, and total-run limits;
- bounded RFC 6902 pointer depth, values, patch bytes, and result expansion;
- strict JSON parsing and serialization that rejects non-finite numbers;
- isolated current-design snapshots for the complete asynchronous run;
- runtime JSON Schema validation for custom-tool arguments;
- default timeouts for model, renderer, vision, and asset-search operations;
- stable provider, model-protocol, tool-execution, design-validation, and run-limit
  exception taxonomy;
- public bounded `AgentTool` protocol with run capabilities;
- configurable main and vision system prompts;
- incremental `on_step` callbacks and trace redaction;
- provider reasoning, identifiers, usage, finish details, and latency in traces;
- structured progress events with run/step IDs, phase, status, safe messages,
  and elapsed time.

## 0.1.0

Initial provider-neutral harness release:

- structured design validation and candidate policies;
- minimal RFC 6902 model output with safe, deep-copy patch application;
- render and vision-review loop;
- multiple named asset-search adapters and asset-preview inspection;
- edit-capability enforcement and run budgets;
- progress events, step traces, and function adapters;
- a generic `Myli` constructor that owns main and vision client creation from
  model API names, optional base URLs, keys, and model options.

No earlier public version requires migration.
