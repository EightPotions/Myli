"""Rendering, asset search, and visual inspection tools."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Mapping
from itertools import islice
from typing import Any

from .._json import canonical_json_dumps, validate_json_value
from ..contracts import (
    Asset,
    AssetSearchProvider,
    CropRegion,
    FailureMode,
    ImageDetail,
    ImageMessagePart,
    MessageContent,
    ReasoningLevel,
    ReasoningSetting,
    RenderedArtifact,
    TDesign,
    TextMessagePart,
    ToolCall,
    ToolContext,
    VisualReviewImage,
    VisualReviewRequest,
    _coerce_reasoning_level,
    _min_reasoning_level,
)
from ..errors import (
    DesignValidationError,
    RunLimitExceeded,
)
from ._helpers import (
    _canonical_json,
    _same_asset,
)
from ._types import (
    _CallExecution,
    _RenderProposal,
    _RunState,
)


class VisualToolsMixin:
    def _resolve_sub_reasoning_level(
        self,
        *,
        configured: ReasoningSetting,
        arguments: Mapping[str, Any],
        default_auto: ReasoningLevel,
        state: _RunState[Any],
        tool_name: str,
    ) -> ReasoningLevel | None:
        has_argument = "reasoning_level" in arguments
        if configured != "auto":
            if has_argument:
                raise ValueError(
                    f"{tool_name} reasoning_level is configured by the application and cannot be overridden."
                )
            return configured
        if has_argument:
            raw = arguments["reasoning_level"]
            if not isinstance(raw, str):
                raise ValueError(f"{tool_name} reasoning_level must be off, fast, or deep.")
            requested = _coerce_reasoning_level(raw, name=f"{tool_name} reasoning_level")
            if state.reasoning_level is not None:
                return _min_reasoning_level(requested, state.reasoning_level)
            return requested
        if self.reasoning_policy is None and state.reasoning_level is None:
            return None
        if state.reasoning_level is not None:
            return _min_reasoning_level(default_auto, state.reasoning_level)
        return default_auto

    async def _render_design(
        self,
        call: ToolCall,
        state: _RunState[TDesign],
        failure_mode: FailureMode,
        context: ToolContext,
    ) -> _CallExecution:
        argument_names = set(call.arguments)
        inline_review_enabled = self.vision_model is not None and self.auto_review_renders
        allowed = {"base_render_ref", "patch", "page_numbers"}
        review_only_args = {"questions", "intent", "compare_with_render_ref", "reference_artifact_id"}
        if inline_review_enabled:
            allowed.update({"review", *review_only_args})
            if state.render_review_reasoning_level == "auto":
                allowed.add("reasoning_level")
        if "patch" not in argument_names or not argument_names.issubset(allowed):
            if "reasoning_level" in argument_names and (
                not inline_review_enabled or state.render_review_reasoning_level != "auto"
            ):
                message = (
                    "render_design does not run visual review in this configuration; use review_render instead."
                    if not inline_review_enabled
                    else "render_design reasoning_level is configured by the application and cannot be overridden."
                )
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message=message,
                )
            if not inline_review_enabled and argument_names.intersection({"review", *review_only_args}):
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message=(
                        "render_design does not run visual review in this configuration; "
                        "render first and call review_render if visual review is configured."
                    ),
                )
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message=(
                    "render_design requires patch and accepts optional base_render_ref, "
                    "questions, intent, compare_with_render_ref, reference_artifact_id, "
                    "page_numbers, and review."
                    if inline_review_enabled
                    else "render_design requires patch and accepts optional base_render_ref and page_numbers."
                ),
            )
        should_review = inline_review_enabled
        if inline_review_enabled and "review" in argument_names:
            raw_review = call.arguments["review"]
            if not isinstance(raw_review, bool):
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="render_design review must be boolean.",
                )
            should_review = raw_review
            if not should_review and argument_names.intersection({"reasoning_level", *review_only_args}):
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message=(
                        "questions, intent, compare_with_render_ref, reference_artifact_id, "
                        "and reasoning_level cannot be supplied when review is false."
                    ),
                )
        page_numbers: tuple[int, ...] | None = None
        if "page_numbers" in argument_names:
            raw_pages = call.arguments["page_numbers"]
            if (
                not isinstance(raw_pages, list)
                or not 1 <= len(raw_pages) <= 4
                or any(type(number) is not int or number < 1 for number in raw_pages)
                or len(set(raw_pages)) != len(raw_pages)
            ):
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="render_design page_numbers must contain 1 to 4 distinct positive integers.",
                )
            if not callable(getattr(self.renderer, "render_pages", None)):
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="This renderer does not support page_numbers.",
                )
            page_numbers = tuple(raw_pages)
        questions: tuple[str, ...] = ()
        intent: str | None = None
        compare_with_render_ref: str | None = None
        reference_artifact_id: str | None = None
        review_reasoning_level: ReasoningLevel | None = None
        if should_review:
            try:
                questions = (
                    self._vision_questions(call.arguments["questions"]) if "questions" in argument_names else ()
                )
                intent = self._validate_review_intent(call.arguments["intent"]) if "intent" in argument_names else None
                compare_with_render_ref, reference_artifact_id = self._validate_review_comparison_refs(
                    call.arguments,
                    state,
                )
            except (TypeError, ValueError) as exc:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message=f"Invalid visual review arguments: {exc}",
                    cause=exc,
                )
            try:
                review_reasoning_level = self._resolve_sub_reasoning_level(
                    configured=state.render_review_reasoning_level,
                    arguments=call.arguments,
                    default_auto=(
                        ReasoningLevel.DEEP
                        if questions
                        or compare_with_render_ref is not None
                        or reference_artifact_id is not None
                        or (page_numbers is not None and len(page_numbers) > 1)
                        else ReasoningLevel.FAST
                    ),
                    state=state,
                    tool_name="render_design",
                )
            except (TypeError, ValueError) as exc:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message=str(exc),
                    cause=exc,
                )
        base_document: Mapping[str, Any] = state.current_document
        base_document_canonical = state.current_document_canonical
        base_patch: tuple[Mapping[str, Any], ...] = ()
        base_render_ref_value: str | None = None
        if "base_render_ref" in argument_names:
            base_render_ref = call.arguments["base_render_ref"]
            if not isinstance(base_render_ref, str) or not base_render_ref:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="render_design base_render_ref must be non-empty text.",
                )
            base_proposal = state.render_proposals.get(base_render_ref)
            if base_proposal is None:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="The base_render_ref does not identify a successful render from this run.",
                )
            base_document = base_proposal.document
            base_document_canonical = base_proposal.document_canonical
            base_patch = base_proposal.patch
            base_render_ref_value = base_render_ref
        if state.render_calls >= self.limits.max_renders:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="The render budget is exhausted.",
            )
        try:
            revision_patch = call.arguments["patch"]
            patched = self._apply_patch(base_document, revision_patch)
            composed_patch = base_patch + tuple(copy.deepcopy(operation) for operation in revision_patch)
            if base_patch:
                composed_document = self._apply_patch(
                    state.current_document,
                    list(composed_patch),
                )
                if _canonical_json(composed_document) != _canonical_json(patched):
                    raise DesignValidationError(
                        "The incremental render patch could not be composed from the current document."
                    )
            candidate = self.design_spec.validate_candidate(patched)
            candidate_document, candidate_canonical = self._validate_candidate_and_serialize(
                candidate,
                patched,
                state,
                phase="render",
            )
            changed = candidate_canonical != state.current_document_canonical
            if changed and not state.can_edit:
                raise DesignValidationError("Editing is disabled; a changed candidate cannot be rendered.")
            self._record_render_progress(
                state,
                base_document=base_document,
                candidate_document=candidate_document,
                base_canonical=base_document_canonical,
                candidate_canonical=candidate_canonical,
            )
        except asyncio.CancelledError:
            raise
        except RunLimitExceeded:
            raise
        except Exception as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message=f"Render candidate validation failed: {exc}",
                cause=exc,
            )
        state.render_calls += 1
        render_ref = f"render:{state.render_calls}"
        revision_patch_copy = tuple(copy.deepcopy(operation) for operation in revision_patch)
        review: str | dict[str, Any] | None = None
        try:
            render_result = (
                self.renderer.render(candidate)  # type: ignore[union-attr]
                if page_numbers is None
                else self.renderer.render_pages(candidate, page_numbers)  # type: ignore[union-attr, attr-defined]
            )
            rendered = await asyncio.wait_for(
                render_result,
                timeout=self.limits.render_timeout_seconds,
            )
            artifacts = (rendered,) if page_numbers is None else tuple(rendered)
            if page_numbers is not None and len(artifacts) != len(page_numbers):
                raise ValueError("The renderer returned the wrong number of page images.")
            for artifact in artifacts:
                self._validate_artifact(artifact)
            if self.on_rendered_candidate is not None:
                await asyncio.wait_for(
                    self.on_rendered_candidate(copy.deepcopy(candidate), artifacts, page_numbers or ()),
                    timeout=self.limits.rendered_candidate_callback_timeout_seconds,
                )
            if should_review:
                review = await self._run_render_review(
                    state=state,
                    context=context,
                    candidate=candidate,
                    render_ref=render_ref,
                    artifacts=artifacts,
                    page_numbers=page_numbers,
                    questions=questions,
                    intent=intent,
                    base_render_ref=base_render_ref_value,
                    revision_patch=revision_patch_copy,
                    compare_with_render_ref=compare_with_render_ref,
                    reference_artifact_id=reference_artifact_id,
                    review_reasoning_level=review_reasoning_level,
                )
        except asyncio.TimeoutError as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="timed_out",
                message="Rendering or visual review timed out.",
                cause=exc,
            )
        except asyncio.CancelledError:
            raise
        except RunLimitExceeded:
            raise
        except Exception as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="failed",
                message="Rendering or visual review failed.",
                cause=exc,
            )
        state.render_proposals[render_ref] = _RenderProposal(
            document=copy.deepcopy(candidate_document),
            document_canonical=candidate_canonical,
            patch=composed_patch,
            artifact=artifacts[0],
            artifacts=artifacts,
            page_numbers=page_numbers or (),
            render_ref=render_ref,
            candidate=copy.deepcopy(candidate),
            base_render_ref=base_render_ref_value,
            revision_patch=revision_patch_copy,
        )
        if should_review:
            assert review is not None
            state.render_reviews[render_ref] = review
            payload: dict[str, Any] = {
                "visual_review": review,
                "render_ref": render_ref,
                "changed": changed,
            }
        else:
            state.has_unreviewed_render = True
            payload = {
                "render_ref": render_ref,
                "changed": changed,
                "reviewed": False,
            }
        model_content: MessageContent = None
        if self.include_rendered_artifacts_in_main_context:
            model_content = (
                TextMessagePart(canonical_json_dumps(payload)),
                *(
                    ImageMessagePart(
                        artifact=artifact,
                        label=(
                            f"Rendered candidate: {render_ref}"
                            if not page_numbers
                            else f"Rendered candidate: {render_ref}, page {page_numbers[index]}"
                        ),
                        detail=self.rendered_artifact_detail,
                    )
                    for index, artifact in enumerate(artifacts)
                ),
            )
        return self._call_success(
            state,
            call,
            failure_mode,
            payload,
            retain_context_evidence=self._compact_render_context,
            model_content=model_content,
        )

    async def _review_render(
        self,
        call: ToolCall,
        state: _RunState[TDesign],
        failure_mode: FailureMode,
        context: ToolContext,
    ) -> _CallExecution:
        argument_names = set(call.arguments)
        allowed = {"render_ref", "questions", "intent", "compare_with_render_ref", "reference_artifact_id"}
        if state.render_review_reasoning_level == "auto":
            allowed.add("reasoning_level")
        if "render_ref" not in argument_names or not argument_names.issubset(allowed):
            if "reasoning_level" in argument_names and state.render_review_reasoning_level != "auto":
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="review_render reasoning_level is configured by the application and cannot be overridden.",
                )
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message=(
                    "review_render requires render_ref and accepts optional questions, "
                    "intent, compare_with_render_ref, and reference_artifact_id."
                ),
            )
        render_ref = call.arguments["render_ref"]
        if not isinstance(render_ref, str) or not render_ref:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="review_render render_ref must be non-empty text.",
            )
        proposal = state.render_proposals.get(render_ref)
        if proposal is None:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="The render_ref does not identify a successful render from this run.",
            )
        try:
            questions = self._vision_questions(call.arguments["questions"]) if "questions" in argument_names else ()
            intent = self._validate_review_intent(call.arguments["intent"]) if "intent" in argument_names else None
            compare_with_render_ref, reference_artifact_id = self._validate_review_comparison_refs(
                call.arguments,
                state,
                current_render_ref=render_ref,
            )
        except (TypeError, ValueError) as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message=f"Invalid visual review arguments: {exc}",
                cause=exc,
            )
        page_numbers = proposal.page_numbers or None
        try:
            review_reasoning_level = self._resolve_sub_reasoning_level(
                configured=state.render_review_reasoning_level,
                arguments=call.arguments,
                default_auto=(
                    ReasoningLevel.DEEP
                    if questions
                    or compare_with_render_ref is not None
                    or reference_artifact_id is not None
                    or (page_numbers is not None and len(page_numbers) > 1)
                    else ReasoningLevel.FAST
                ),
                state=state,
                tool_name="review_render",
            )
        except (TypeError, ValueError) as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message=str(exc),
                cause=exc,
            )
        if state.render_review_calls >= self.limits.max_render_reviews:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="The render review budget is exhausted.",
            )
        state.render_review_calls += 1
        artifacts = proposal.artifacts or (proposal.artifact,)
        try:
            candidate = (
                proposal.candidate
                if proposal.candidate is not None
                else self.design_spec.validate_candidate(proposal.document)
            )
            review = await self._run_render_review(
                state=state,
                context=context,
                candidate=candidate,
                render_ref=render_ref,
                artifacts=artifacts,
                page_numbers=page_numbers,
                questions=questions,
                intent=intent,
                base_render_ref=proposal.base_render_ref,
                revision_patch=proposal.revision_patch,
                compare_with_render_ref=compare_with_render_ref,
                reference_artifact_id=reference_artifact_id,
                review_reasoning_level=review_reasoning_level,
            )
        except asyncio.TimeoutError as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="timed_out",
                message="Visual review timed out.",
                cause=exc,
            )
        except asyncio.CancelledError:
            raise
        except RunLimitExceeded:
            raise
        except Exception as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="failed",
                message="Visual review failed.",
                cause=exc,
            )
        state.render_reviews[render_ref] = review
        return self._call_success(
            state,
            call,
            failure_mode,
            {
                "render_ref": render_ref,
                "visual_review": review,
            },
            retain_context_evidence=self._compact_render_context,
        )

    def _validate_review_intent(self, value: Any) -> str:
        if not isinstance(value, str):
            raise TypeError("intent must be text.")
        stripped = value.strip()
        if not stripped:
            raise ValueError("intent cannot be empty.")
        if len(stripped) > self.limits.max_vision_question_chars:
            raise ValueError(f"intent cannot exceed {self.limits.max_vision_question_chars} characters.")
        return stripped

    @staticmethod
    def _validate_review_comparison_refs(
        arguments: Mapping[str, Any],
        state: _RunState[Any],
        *,
        current_render_ref: str | None = None,
    ) -> tuple[str | None, str | None]:
        compare_ref: str | None = None
        if "compare_with_render_ref" in arguments:
            raw_compare = arguments["compare_with_render_ref"]
            if not isinstance(raw_compare, str) or not raw_compare:
                raise ValueError("compare_with_render_ref must be non-empty text.")
            if raw_compare not in state.render_proposals:
                raise ValueError("compare_with_render_ref does not identify a successful render from this run.")
            if current_render_ref is not None and raw_compare == current_render_ref:
                raise ValueError("compare_with_render_ref must differ from render_ref.")
            compare_ref = raw_compare

        reference_id: str | None = None
        if "reference_artifact_id" in arguments:
            raw_reference = arguments["reference_artifact_id"]
            if not isinstance(raw_reference, str) or not raw_reference:
                raise ValueError("reference_artifact_id must be non-empty text.")
            if raw_reference not in state.input_artifacts:
                raise ValueError("reference_artifact_id does not identify a registered input artifact from this run.")
            reference_id = raw_reference

        return compare_ref, reference_id

    async def _run_render_review(
        self,
        *,
        state: _RunState[TDesign],
        context: ToolContext,
        candidate: TDesign,
        render_ref: str,
        artifacts: tuple[RenderedArtifact, ...],
        page_numbers: tuple[int, ...] | None,
        questions: tuple[str, ...],
        intent: str | None,
        base_render_ref: str | None,
        revision_patch: tuple[Mapping[str, Any], ...],
        compare_with_render_ref: str | None,
        reference_artifact_id: str | None,
        review_reasoning_level: ReasoningLevel | None,
    ) -> str | dict[str, Any]:
        images: list[VisualReviewImage] = []
        if reference_artifact_id is not None:
            reference_artifact = await self._load_input_artifact(state, reference_artifact_id)
            reference_detail = state.input_artifacts[reference_artifact_id].detail
            images.append(
                VisualReviewImage(
                    artifact=reference_artifact,
                    label=f"Reference artifact: {reference_artifact_id}",
                    detail=reference_detail,
                )
            )
        if compare_with_render_ref is not None:
            previous_proposal = state.render_proposals[compare_with_render_ref]
            previous_artifacts = previous_proposal.artifacts or (previous_proposal.artifact,)
            previous_pages = previous_proposal.page_numbers or None
            for index, artifact in enumerate(previous_artifacts):
                label = (
                    f"Previous render ({compare_with_render_ref})"
                    if previous_pages is None
                    else f"Previous render ({compare_with_render_ref}), page {previous_pages[index]}"
                )
                images.append(VisualReviewImage(artifact=artifact, label=label))
        comparing = compare_with_render_ref is not None or reference_artifact_id is not None
        for index, artifact in enumerate(artifacts):
            if page_numbers is None:
                label = f"Current render ({render_ref})" if comparing else "Rendered design"
            else:
                label = (
                    f"Current render ({render_ref}), page {page_numbers[index]}"
                    if comparing
                    else f"Page {page_numbers[index]}"
                )
            images.append(VisualReviewImage(artifact=artifact, label=label))

        prior_ref = compare_with_render_ref or base_render_ref
        previous_review = state.render_reviews.get(prior_ref) if prior_ref is not None else None
        review_prompt = self._render_prompt(
            state,
            candidate,
            questions,
            intent=intent,
            revision_patch=revision_patch,
            previous_review=previous_review,
            compared_render_ref=compare_with_render_ref,
            reference_artifact_id=reference_artifact_id,
            artifacts=artifacts,
        )
        if page_numbers is not None:
            review_prompt += "\nRendered page numbers: " + ", ".join(map(str, page_numbers)) + "."
        return await self._review_with_trace(
            VisualReviewRequest(
                images=tuple(images),
                prompt=review_prompt,
                response_schema=self.render_review_schema,
                response_schema_name=self.render_review_schema_name,
                purpose="render_review",
                reasoning_level=review_reasoning_level,
            ),
            state=state,
            context=context,
        )

    def _commit_render(
        self,
        call: ToolCall,
        state: _RunState[TDesign],
        failure_mode: FailureMode,
    ) -> _CallExecution:
        if set(call.arguments) != {"render_ref"}:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="commit_render requires exactly render_ref.",
            )
        if not state.can_edit:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="Editing is disabled; a render cannot be committed.",
            )
        render_ref = call.arguments["render_ref"]
        if not isinstance(render_ref, str) or not render_ref:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="commit_render render_ref must be non-empty text.",
            )
        proposal = state.render_proposals.get(render_ref)
        if proposal is None:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="The render_ref does not identify a successful render from this run.",
            )
        state.committed_render = _RenderProposal(
            document=copy.deepcopy(proposal.document),
            document_canonical=proposal.document_canonical,
            patch=tuple(copy.deepcopy(operation) for operation in proposal.patch),
            artifact=proposal.artifact,
            artifacts=proposal.artifacts,
            page_numbers=proposal.page_numbers,
            render_ref=render_ref,
        )
        return self._call_success(
            state,
            call,
            failure_mode,
            {"render_ref": render_ref, "committed": True},
        )

    async def _search_assets(
        self,
        call: ToolCall,
        provider: AssetSearchProvider,
        state: _RunState[TDesign],
        failure_mode: FailureMode,
    ) -> _CallExecution:
        if "query" not in call.arguments or not set(call.arguments).issubset({"query", "limit"}):
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="Asset search requires query and optional limit.",
            )
        query = call.arguments["query"]
        limit = call.arguments.get(
            "limit",
            min(6, self.limits.max_search_results),
        )
        if not isinstance(query, str) or not query.strip():
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="Asset search query must be non-empty text.",
            )
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= self.limits.max_search_results:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message=(f"Asset search limit must be between 1 and {self.limits.max_search_results}."),
            )
        calls = state.search_calls.get(call.name, 0)
        if calls >= self.limits.max_searches_per_provider:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="The search budget for this provider is exhausted.",
            )
        state.search_calls[call.name] = calls + 1
        try:
            found = await asyncio.wait_for(
                provider.search(query.strip(), limit=limit),
                timeout=self.limits.search_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="timed_out",
                message="Asset search timed out.",
                cause=exc,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="failed",
                message="Asset search failed.",
                cause=exc,
            )

        try:
            pending: dict[str, Asset] = {}
            payload: list[dict[str, Any]] = []
            for asset in islice(found, limit):
                self._validate_asset(asset)
                reference = f"{state.run_id}:{provider.name}:{asset.id}"
                scoped = asset.for_run(
                    run_id=state.run_id,
                    source=provider.name,
                    reference=reference,
                )
                existing = pending.get(reference) or state.assets.get(reference)
                if existing is not None:
                    if not _same_asset(existing, scoped):
                        raise ValueError(f"Conflicting asset identity from provider {provider.name}: {asset.id}.")
                    continue
                pending[reference] = scoped
                payload.append(
                    {
                        "asset_ref": reference,
                        "id": scoped.id,
                        "uri": scoped.uri,
                        "kind": scoped.kind,
                        "description": scoped.description,
                        "metadata": dict(scoped.metadata),
                        "provenance": dict(scoped.provenance),
                        "preview_available": (scoped.preview is not None or scoped.preview_loader is not None),
                    }
                )
            state.assets.update(pending)
            result = {"source": provider.name, "assets": payload}
            validate_json_value(result)
        except Exception as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="failed",
                message=f"Asset search returned invalid or conflicting assets: {exc}",
                cause=exc,
            )
        return self._call_success(state, call, failure_mode, result)

    async def _inspect_asset(
        self,
        call: ToolCall,
        state: _RunState[TDesign],
        failure_mode: FailureMode,
        context: ToolContext,
    ) -> _CallExecution:
        argument_names = set(call.arguments)
        allowed = {"asset_ref", "questions"}
        if state.asset_inspection_reasoning_level == "auto":
            allowed.add("reasoning_level")
        if "asset_ref" not in argument_names or not argument_names.issubset(allowed):
            if "reasoning_level" in argument_names and state.asset_inspection_reasoning_level != "auto":
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="inspect_asset reasoning_level is configured by the application and cannot be overridden.",
                )
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="inspect_asset requires asset_ref and accepts optional questions.",
            )
        try:
            questions = self._vision_questions(call.arguments["questions"]) if "questions" in argument_names else ()
        except (TypeError, ValueError) as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message=f"Invalid vision questions: {exc}",
                cause=exc,
            )
        try:
            review_reasoning_level = self._resolve_sub_reasoning_level(
                configured=state.asset_inspection_reasoning_level,
                arguments=call.arguments,
                default_auto=ReasoningLevel.DEEP if questions else ReasoningLevel.FAST,
                state=state,
                tool_name="inspect_asset",
            )
        except (TypeError, ValueError) as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message=str(exc),
                cause=exc,
            )
        reference = call.arguments["asset_ref"]
        if state.inspection_calls >= self.limits.max_asset_inspections:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="The asset inspection budget is exhausted.",
            )
        loaded = await self._load_asset_preview(reference, state, call, failure_mode)
        if isinstance(loaded, _CallExecution):
            return loaded
        asset, artifact = loaded
        if state.inspection_calls >= self.limits.max_asset_inspections:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="The asset inspection budget is exhausted.",
            )
        state.inspection_calls += 1
        try:
            review = await self._review_with_trace(
                VisualReviewRequest(
                    images=(
                        VisualReviewImage(
                            artifact=artifact,
                            label="Asset preview",
                        ),
                    ),
                    prompt=self._asset_prompt(asset, questions),
                    purpose="asset_inspection",
                    reasoning_level=review_reasoning_level,
                ),
                state=state,
                context=context,
            )
        except asyncio.TimeoutError as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="timed_out",
                message="Asset visual review timed out.",
                cause=exc,
            )
        except asyncio.CancelledError:
            raise
        except RunLimitExceeded:
            raise
        except Exception as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="failed",
                message="Asset visual review failed.",
                cause=exc,
            )
        return self._call_success(
            state,
            call,
            failure_mode,
            {"asset_ref": reference, "visual_review": review},
        )

    async def _load_asset_preview(
        self,
        reference: Any,
        state: _RunState[TDesign],
        call: ToolCall,
        failure_mode: FailureMode,
    ) -> tuple[Asset, RenderedArtifact] | _CallExecution:
        if not isinstance(reference, str) or reference not in state.assets:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="The asset reference must come from this run.",
            )
        asset = state.assets[reference]
        artifact = state.preview_cache.get(reference)
        if artifact is None and asset.preview is None and asset.preview_loader is None:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="This asset has no inspectable preview.",
            )
        if artifact is None:
            lock = state.preview_locks.setdefault(reference, asyncio.Lock())
            async with lock:
                artifact = state.preview_cache.get(reference)
                if artifact is None:
                    if asset.preview is not None:
                        artifact = asset.preview
                    else:
                        try:
                            artifact = await asyncio.wait_for(
                                asset.preview_loader(),  # type: ignore[misc]
                                timeout=self.limits.asset_load_timeout_seconds,
                            )
                        except asyncio.TimeoutError as exc:
                            return self._call_error(
                                state,
                                call,
                                failure_mode,
                                status="timed_out",
                                message="Asset preview loading timed out.",
                                cause=exc,
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            return self._call_error(
                                state,
                                call,
                                failure_mode,
                                status="failed",
                                message="Asset preview loading failed.",
                                cause=exc,
                            )
                    try:
                        self._validate_artifact(artifact)
                    except Exception as exc:
                        return self._call_error(
                            state,
                            call,
                            failure_mode,
                            status="failed",
                            message=f"The loaded asset preview is invalid: {exc}",
                            cause=exc,
                        )
                    state.preview_cache[reference] = artifact
        return asset, artifact

    async def _view_artifact(
        self,
        call: ToolCall,
        state: _RunState[TDesign],
        failure_mode: FailureMode,
    ) -> _CallExecution:
        argument_names = set(call.arguments)
        allowed = {"render_ref", "page_number", "input_artifact_id", "asset_ref", "detail"}
        if self.image_cropper is not None:
            allowed.add("crop")
        if not argument_names.issubset(allowed):
            if "crop" in argument_names and self.image_cropper is None:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="view_artifact crop requires an image_cropper to be configured.",
                )
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message=(
                    "view_artifact accepts exactly one of render_ref, input_artifact_id, or asset_ref, "
                    "plus optional page_number, detail" + (", and crop." if self.image_cropper is not None else ".")
                ),
            )
        selectors = [name for name in ("render_ref", "input_artifact_id", "asset_ref") if name in argument_names]
        if len(selectors) != 1:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="view_artifact requires exactly one of render_ref, input_artifact_id, or asset_ref.",
            )
        selector = selectors[0]
        if "page_number" in argument_names and selector != "render_ref":
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="view_artifact page_number can only be used with render_ref.",
            )

        raw_detail = call.arguments.get("detail", "high")
        if not isinstance(raw_detail, str) or raw_detail not in {"auto", "low", "high", "original"}:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="view_artifact detail must be auto, low, high, or original.",
            )
        detail: ImageDetail = raw_detail  # type: ignore[assignment]

        crop_region: CropRegion | None = None
        if "crop" in argument_names:
            raw_crop = call.arguments["crop"]
            if not isinstance(raw_crop, Mapping) or set(raw_crop) != {"x", "y", "width", "height"}:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="view_artifact crop must be an object with x, y, width, and height.",
                )
            try:
                crop_region = CropRegion(
                    x=raw_crop["x"],
                    y=raw_crop["y"],
                    width=raw_crop["width"],
                    height=raw_crop["height"],
                )
            except (TypeError, ValueError) as exc:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message=f"Invalid crop region: {exc}",
                    cause=exc,
                )

        if state.artifact_view_calls >= self.limits.max_artifact_views:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="The artifact view budget is exhausted.",
            )

        target_items: list[tuple[RenderedArtifact, str]] = []
        payload: dict[str, Any] = {"detail": detail}
        if selector == "render_ref":
            render_ref = call.arguments["render_ref"]
            if not isinstance(render_ref, str) or not render_ref:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="view_artifact render_ref must be non-empty text.",
                )
            proposal = state.render_proposals.get(render_ref)
            if proposal is None:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="The render_ref does not identify a successful render from this run.",
                )
            payload["source"] = "render"
            payload["render_ref"] = render_ref
            artifacts = proposal.artifacts or (proposal.artifact,)
            if proposal.page_numbers:
                page_map = dict(zip(proposal.page_numbers, artifacts, strict=True))
                if "page_number" in argument_names:
                    page_number = call.arguments["page_number"]
                    if type(page_number) is not int or page_number not in page_map:
                        return self._call_error(
                            state,
                            call,
                            failure_mode,
                            status="rejected",
                            message="page_number must identify a rendered page in this render.",
                        )
                    payload["page_number"] = page_number
                    target_items.append(
                        (page_map[page_number], f"Rendered candidate: {render_ref}, page {page_number}")
                    )
                else:
                    if crop_region is not None and len(artifacts) > 1:
                        return self._call_error(
                            state,
                            call,
                            failure_mode,
                            status="rejected",
                            message="page_number is required when cropping a multi-page render.",
                        )
                    payload["page_numbers"] = list(proposal.page_numbers)
                    for page_number, artifact in zip(proposal.page_numbers, artifacts, strict=True):
                        target_items.append((artifact, f"Rendered candidate: {render_ref}, page {page_number}"))
            else:
                if "page_number" in argument_names:
                    return self._call_error(
                        state,
                        call,
                        failure_mode,
                        status="rejected",
                        message="page_number is available only for page renders.",
                    )
                target_items.append((proposal.artifact, f"Rendered candidate: {render_ref}"))
        elif selector == "input_artifact_id":
            artifact_id = call.arguments["input_artifact_id"]
            if not isinstance(artifact_id, str) or artifact_id not in state.input_artifacts:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="The input_artifact_id must identify a registered input artifact from this run.",
                )
            try:
                artifact = await self._load_input_artifact(state, artifact_id)
            except TimeoutError as exc:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="timed_out",
                    message="Input artifact loading timed out.",
                    cause=exc,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="failed",
                    message="Input artifact loading failed.",
                    cause=exc,
                )
            payload["source"] = "input_artifact"
            payload["input_artifact_id"] = artifact_id
            target_items.append((artifact, f"Input artifact: {artifact_id}"))
        else:
            asset_ref = call.arguments["asset_ref"]
            loaded = await self._load_asset_preview(asset_ref, state, call, failure_mode)
            if isinstance(loaded, _CallExecution):
                return loaded
            _asset, artifact = loaded
            payload["source"] = "asset"
            payload["asset_ref"] = asset_ref
            target_items.append((artifact, f"Asset preview: {asset_ref}"))

        if crop_region is not None:
            source_artifact, source_label = target_items[0]
            try:
                cropped = await self._crop_artifact(source_artifact, crop_region)
            except asyncio.TimeoutError as exc:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="timed_out",
                    message="Image cropping timed out.",
                    cause=exc,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="failed",
                    message="Image cropping failed.",
                    cause=exc,
                )
            crop_dict = crop_region.to_dict()
            payload["crop"] = crop_dict
            target_items = [
                (
                    cropped,
                    (
                        f"{source_label} (crop x={crop_region.x:g}, y={crop_region.y:g}, "
                        f"w={crop_region.width:g}, h={crop_region.height:g})"
                    ),
                )
            ]

        if state.artifact_view_calls >= self.limits.max_artifact_views:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="The artifact view budget is exhausted.",
            )
        state.artifact_view_calls += 1

        if len(target_items) == 1:
            artifact = target_items[0][0]
            payload["media_type"] = artifact.media_type
            payload["dimensions"] = {
                "width": artifact.metadata.get("width"),
                "height": artifact.metadata.get("height"),
            }
        else:
            payload["images"] = [
                {
                    "label": label,
                    "media_type": artifact.media_type,
                    "dimensions": {
                        "width": artifact.metadata.get("width"),
                        "height": artifact.metadata.get("height"),
                    },
                }
                for artifact, label in target_items
            ]

        model_content: MessageContent = (
            TextMessagePart(canonical_json_dumps(payload)),
            *(ImageMessagePart(artifact=artifact, label=label, detail=detail) for artifact, label in target_items),
        )
        return self._call_success(
            state,
            call,
            failure_mode,
            payload,
            retain_context_evidence=self._compact_visual_context,
            model_content=model_content,
        )

    async def _crop_artifact(
        self,
        artifact: RenderedArtifact,
        region: CropRegion,
    ) -> RenderedArtifact:
        cropper = self.image_cropper
        crop_fn = getattr(cropper, "crop", None)
        invoke = crop_fn if callable(crop_fn) else cropper
        cropped = await asyncio.wait_for(
            invoke(artifact, region),  # type: ignore[misc]
            timeout=self.limits.crop_timeout_seconds,
        )
        self._validate_artifact(cropped)
        return cropped
