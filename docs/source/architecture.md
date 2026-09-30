# Architecture

Myli is an orchestration boundary, not a provider client, document model,
rendering stack, or persistence layer.

~~~text
request + trusted stored input
             |
             v
       isolated run state <------ application policies
        /       |       \
 main model   tools    asset providers
                  \       /
                   renderer -> vision model
                         |
                         v
             bounded RFC 6902 proposal
~~~

## Trust boundaries

DesignSpec separates trusted-input migration and normalization from strict
untrusted-candidate validation. The latter always performs runtime JSON Schema
validation and rejects a validator or serializer that silently changes model
output. Applications may explicitly supply a smaller `prompt_schema` for model
context, but validation always uses the complete `schema`; Myli validates each
schema independently without trying to infer semantic equivalence.

MainModel and VisionModel are public protocols. Applications can inject fakes,
custom transports, or different providers. LiteLLM is the default integration
and supports separate main and vision configuration.

A `ModelContextPolicy` prepares an isolated message view immediately before each
main-model completion. After three completed main-model calls, its default
implementation compacts superseded successful render exchanges while retaining
the latest review, candidate references, unresolved high-severity findings, tool
errors, and authorization evidence. Application policies may select or summarize
context using run metadata and tool outcomes, while Myli keeps the original run
history and enforces pinned prompts plus complete, uniquely identified assistant
tool-call/result groups.

VisionModel receives a VisualReviewRequest containing one or more labeled images,
the review prompt, optional system guidance, detail hints, and an optional JSON
Schema. This keeps image order and semantic roles explicit across the main-agent to
vision-agent boundary. The LiteLLM adapter validates structured responses before
they become tool evidence. The injected OpenAI Responses adapters can also carry
main-model function calls and labeled multi-image reviews; their vision adapter
uses non-strict schema mode by default, leaving result validation to the caller.

## Evidence and policy

Every tool call produces a run-scoped ToolOutcome. CandidateContext exposes all
outcomes with explicit status and provides successful_tool_outcomes as the
authorization-safe subset. CandidatePolicy runs before proposed rendering and
before final return, allowing the host to enforce prerequisites, permissions,
provenance, licensing, tenant access, geometry, tokens, and invariants.

Custom tools may define a synchronous `model_view(result, context)` projection.
The projection is strict JSON used only for the next model tool message. The
complete `execute` result remains in ToolOutcome for policies, middleware,
traces, and application persistence; omitting `model_view` preserves the default
of showing the complete result to the model.

When a projection differs from its complete result, Myli assigns the originating
outcome a run-scoped `evidence_ref` and includes that reference in the model
view. The built-in `retrieve_evidence` tool resolves only references from the
active run. It can return the complete result or an RFC 6901 subtree selected by
`json_pointer`, subject to pointer-length, pointer-depth, response-size, and
per-run call limits.

Successful renders are also registered as evidence when the default context policy
is active. A superseded render's compact model view contains its `render_ref` and
`evidence_ref`; retrieval returns the original render tool arguments and complete
visual-review result without rebilling that data on every later model step.

ToolMiddleware sits around every built-in and application tool. It can allow,
reject, or defer work and can observe the resulting outcome. This supports
approval, audit, ordering, transactions, rate limits, and tenant boundaries
without embedding an application progress protocol in Myli.

## Assets and rendering

Each named provider returns generic Asset values. Myli creates run references,
tracks provider provenance, detects conflicts, and bounds discovery. Preview
artifacts can be eager or lazy. Lazy resolution is cached only within the run,
is available only after discovery, and is guarded by timeout, size, and media
validation.

Application-provided inputs use a separate run-scoped InputArtifact registry.
Descriptors are visible to the main model and application tools, while eager bytes
or lazy loaders remain in memory. `ToolContext.load_input_artifact()` validates and
caches the resolved image for that run, so inspection and comparison tools share the
same artifact without owning duplicate caches.

Rendering receives a strictly validated candidate. The returned artifact is
validated before the configured vision model receives it. The model's textual or
structured JSON review is a normal tool result; raw artifact bytes are excluded
from traces. Renderers that implement `render_pages` may return selected page
artifacts in one call, and Myli reviews them together with page labels. The
optional `on_rendered_candidate` callback runs after artifact validation and
before vision review, so it can observe a candidate even if review fails. A
successful render receives a run-scoped reference and can later be committed as
the run proposal without rendering again. A subsequent render may use a successful
reference as its base; its patch is applied to that candidate and the resulting
patch chain is composed relative to the original document. The selection remains
isolated run state and is revalidated with final-phase policy evidence; Myli never
applies or persists it.

Application tools can access successful run-scoped render artifacts through
``ToolContext.rendered_artifacts``. For selected page renders,
``ToolContext.rendered_page_artifacts`` maps each ``render_ref`` to its page-numbered
artifacts. Both mappings are transient; artifact bytes remain excluded from
outcomes and persisted traces. The shared batch visual inspector caches reviews
under the run ID so a reused asset ref cannot return another run's result.

## Isolation and ownership

Core Myli run state holds tool counters, search budgets, aggregate provider and
tool-result usage, canonical repetition signatures, assets, outcomes, preview
caches, traces, and identifiers. Reusable application helpers may hold their own
cache; `BatchVisualInspector` isolates entries with the run ID. Cancellation
propagates through awaited work and is never wrapped. The application remains
solely responsible for accepting, applying, and persisting a returned candidate.
