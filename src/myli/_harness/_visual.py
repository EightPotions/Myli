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
    FailureMode,
    ImageMessagePart,
    MessageContent,
    ReasoningLevel,
    ReasoningSetting,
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
    @staticmethod
    def _resolve_sub_reasoning_level(
        *,
        configured: ReasoningSetting,
        arguments: Mapping[str, Any],
        default_auto: ReasoningLevel,
        state: _RunState[Any],
        tool_name: str,
    ) -> ReasoningLevel:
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
            return _coerce_reasoning_level(raw, name=f"{tool_name} reasoning_level")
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
        if inline_review_enabled:
            allowed.update({"review", "questions"})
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
            if not inline_review_enabled and argument_names.intersection({"questions", "review"}):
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
                    "questions, page_numbers, and review."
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
            if not should_review and argument_names.intersection({"questions", "reasoning_level"}):
                return self._call_error(
                    state,
                    call,
                    failure_mode,
                    status="rejected",
                    message="questions and reasoning_level cannot be supplied when review is false.",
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
        review_reasoning_level: ReasoningLevel | None = None
        if should_review:
            try:
                questions = (
                    self._vision_questions(call.arguments["questions"]) if "questions" in argument_names else ()
                )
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
                    configured=state.render_review_reasoning_level,
                    arguments=call.arguments,
                    default_auto=(
                        ReasoningLevel.DEEP
                        if questions or (page_numbers is not None and len(page_numbers) > 1)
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
                review_prompt = self._render_prompt(state, candidate, questions)
                if page_numbers is not None:
                    review_prompt += "\nRendered page numbers: " + ", ".join(map(str, page_numbers)) + "."
                review = await self._review_with_trace(
                    VisualReviewRequest(
                        images=tuple(
                            VisualReviewImage(
                                artifact=artifact,
                                label=("Rendered design" if page_numbers is None else f"Page {page_numbers[index]}"),
                            )
                            for index, artifact in enumerate(artifacts)
                        ),
                        prompt=review_prompt,
                        purpose="render_review",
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
        render_ref = f"render:{state.render_calls}"
        state.render_proposals[render_ref] = _RenderProposal(
            document=copy.deepcopy(candidate_document),
            document_canonical=candidate_canonical,
            patch=composed_patch,
            artifact=artifacts[0],
            artifacts=artifacts,
            page_numbers=page_numbers or (),
            render_ref=render_ref,
            candidate=copy.deepcopy(candidate),
        )
        if should_review:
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
        allowed = {"render_ref", "questions"}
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
                message="review_render requires render_ref and accepts optional questions.",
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
        except (TypeError, ValueError) as exc:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message=f"Invalid vision questions: {exc}",
                cause=exc,
            )
        page_numbers = proposal.page_numbers or None
        try:
            review_reasoning_level = self._resolve_sub_reasoning_level(
                configured=state.render_review_reasoning_level,
                arguments=call.arguments,
                default_auto=(
                    ReasoningLevel.DEEP
                    if questions or (page_numbers is not None and len(page_numbers) > 1)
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
            review_prompt = self._render_prompt(state, candidate, questions)
            if page_numbers is not None:
                review_prompt += "\nRendered page numbers: " + ", ".join(map(str, page_numbers)) + "."
            review = await self._review_with_trace(
                VisualReviewRequest(
                    images=tuple(
                        VisualReviewImage(
                            artifact=artifact,
                            label=("Rendered design" if page_numbers is None else f"Page {page_numbers[index]}"),
                        )
                        for index, artifact in enumerate(artifacts)
                    ),
                    prompt=review_prompt,
                    purpose="render_review",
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
        if state.inspection_calls >= self.limits.max_asset_inspections:
            return self._call_error(
                state,
                call,
                failure_mode,
                status="rejected",
                message="The asset inspection budget is exhausted.",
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
