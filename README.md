# Myli

Myli is a provider-neutral, pre-alpha Python harness for agents that propose
bounded RFC 6902 changes to application-owned JSON design documents. It never
persists or applies returned candidates to application state.

Core Myli is independent of Pydantic, canvas formats, rendering stacks, model
providers, ORMs, progress transports, and persistence layers.

Read the [full documentation](https://myli.readthedocs.io/en/latest/) for
architecture, integrations, safety guidance, and the complete API reference.

## Install

```bash
python -m pip install myli
# Optional Pydantic v2 helper:
python -m pip install "myli[pydantic]"
```

## Quick start

```python
from myli import DesignSpec, FunctionRenderer, Myli, ReasoningLevel, RenderedArtifact

design_spec = DesignSpec(
    name="poster",
    schema={"type": "object"},
    validator=validate_untrusted_candidate,
    serializer=lambda doc: doc,
    normalizer=normalize_trusted_input,  # optional
    input_migrator=migrate_stored_document,  # optional
)

myli = Myli(
    design_spec=design_spec,
    model="provider/main-model",  # or inject main_model=MainModel(...)
    vision_model="provider/vision-model",  # or inject vision_model=VisionModel(...)
    renderer=FunctionRenderer(render_png),
    reasoning_level=ReasoningLevel.DEEP,  # top-level ceiling (user-configured)
    render_review_reasoning_level="auto",  # fixed level or "auto" for agent choice
)

result = await myli.run(
    request="Make the title higher contrast.",
    design=current_design,
    can_edit=True,
    capabilities={"brand.read"},
    on_event=handle_event,
    on_step=persist_step,
)
```

`RunResult` returns `message`, optional validated `design`, `changed`,
RFC 6902 `patch`, `approved_assets`, `tool_outcomes`, `traces`, `model_calls`,
and aggregated `usage`.

## Key capabilities

| Area | What Myli provides |
| --- | --- |
| **Strict document boundaries** | Separate trusted-input normalization vs. strict untrusted-candidate validation (runtime JSON Schema + exact round-trip check), optional `prompt_schema`, and bounded RFC 6902 `apply_json_patch`. |
| **Provider-neutral models** | Injectable `MainModel` and `VisionModel` protocols, built-in `LiteLLMMainModel`/`LiteLLMVisionModel`, and `myli.integrations.openai_responses` adapters with stable error taxonomy and optional transient retries. |
| **Per-request reasoning** | `ReasoningLevel` (`OFF`, `FAST`, `DEEP`) controlled by `ReasoningPolicy` (`DefaultReasoningPolicy` / `FixedReasoningPolicy`) for the main model, and fixed or `"auto"` agent-chosen levels for vision sub-calls. |
| **Visual review & selection** | `render_design` (single or multi-page `render_pages`, incremental `base_render_ref`, `on_rendered_candidate`, optional direct image context, `auto_review_renders=False` or `review=False` preview mode), separate `review_render`, and `selected_render_ref` in the final response (or `commit_render`) without re-rendering or persisting. |
| **Tools, middleware & assets** | Typed `AgentTool` with capabilities, timeouts, `model_view` projections + `retrieve_evidence`, `ToolMiddleware` (`Allow`/`Reject`/`Defer`), `CandidatePolicy`, run-scoped `AssetSearchProvider`s, `InputArtifact`s, and `myli.visual_tools`. |
| **Cache & context control** | Canonical JSON/tool ordering, `DefaultModelContextPolicy` compaction, `ToolBudgetContextPolicy`, `stable_tool_definitions`, and cached artifact base64 encoding. |
| **Safety, budgets & tracing** | `HarnessLimits` for steps, retries, renders, tokens, result bytes, stagnation, and timeouts; `RunEvent`s, `StepTrace`/`ModelCallTrace`, `RunUsage`, `trace_redactor`, parallel read-only tools, and run-isolated state. |

## Development

```bash
uv sync
uv run ruff format --check .
uv run ruff check .
uv run pytest
```

Myli is distributed under the MIT License.
