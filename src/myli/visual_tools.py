"""Reusable multi-image inspection and render comparison helpers."""

from __future__ import annotations

import asyncio
import copy
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .contracts import (
    ImageDetail,
    ReasoningLevel,
    ReasoningSetting,
    RenderedArtifact,
    ToolContext,
    VisionModel,
    VisualReviewImage,
    VisualReviewRequest,
    _coerce_reasoning_level,
)


ArtifactLoader = Callable[[str, ToolContext], Awaitable[RenderedArtifact]]
ContactSheetBuilder = Callable[[Sequence[str], Sequence[RenderedArtifact]], tuple[tuple[VisualReviewImage, ...], str]]
_CacheKey = tuple[str, tuple[str, ...], tuple[str, ...], str, ReasoningLevel | None]


def _validate_reasoning_setting(value: Any, *, name: str) -> ReasoningSetting:
    if isinstance(value, ReasoningLevel):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "auto":
            return "auto"
        return _coerce_reasoning_level(normalized, name=name)
    raise TypeError(f"{name} must be auto, off, fast, or deep.")


def _resolve_helper_reasoning_level(
    configured: ReasoningSetting,
    arguments: Mapping[str, Any],
    *,
    name: str,
) -> ReasoningLevel | None:
    if configured != "auto":
        if "reasoning_level" in arguments:
            raise ValueError(f"{name} reasoning_level is configured by the application and cannot be overridden.")
        return configured
    if "reasoning_level" not in arguments or arguments["reasoning_level"] is None:
        return None
    raw = arguments["reasoning_level"]
    if not isinstance(raw, str):
        raise ValueError(f"{name} reasoning_level must be off, fast, or deep.")
    return _coerce_reasoning_level(raw, name=f"{name} reasoning_level")


async def _gather_cancelling(coroutines: Sequence[Awaitable[Any]]) -> list[Any]:
    tasks = [asyncio.create_task(coro) for coro in coroutines]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


@dataclass(slots=True)
class BatchVisualInspector:
    """Review a chosen set of app-resolved assets in one vision request."""

    vision_model: VisionModel
    load_artifact: ArtifactLoader
    response_schema: Mapping[str, Any]
    response_schema_name: str
    system_prompt: str
    validate_result: Callable[[Any, Sequence[str]], Mapping[str, Any]]
    max_assets: int = 16
    max_questions: int = 8
    max_cache_entries: int = 256
    image_detail: ImageDetail = "high"
    reasoning_level: ReasoningSetting = "auto"
    analysis_prompt: str = "Inspect every supplied image. Use these shared questions as guidance:"
    contact_sheet_builder: ContactSheetBuilder | None = None
    cache: OrderedDict[_CacheKey, dict[str, Any]] = field(default_factory=OrderedDict)
    _locks: dict[_CacheKey, asyncio.Lock] = field(default_factory=dict, repr=False, compare=False)
    _lock_waiters: dict[_CacheKey, int] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_cache_entries, bool)
            or not isinstance(self.max_cache_entries, int)
            or self.max_cache_entries < 1
        ):
            raise ValueError("max_cache_entries must be a positive integer.")
        if self.image_detail not in {"auto", "low", "high", "original"}:
            raise ValueError("image_detail must be auto, low, high, or original.")
        self.reasoning_level = _validate_reasoning_setting(
            self.reasoning_level,
            name="BatchVisualInspector.reasoning_level",
        )
        if not isinstance(self.cache, OrderedDict):
            self.cache = OrderedDict(self.cache)

    def clear_run_cache(self, run_id: str) -> None:
        """Remove all cached entries belonging to one completed run."""

        stale_keys = [key for key in self.cache if key[0] == run_id]
        for key in stale_keys:
            self.cache.pop(key, None)

    def _get_cached(self, key: _CacheKey) -> dict[str, Any] | None:
        cached = self.cache.get(key)
        if cached is not None:
            self.cache.move_to_end(key)
            return copy.deepcopy(cached)
        return None

    def _store_cached(self, key: _CacheKey, value: dict[str, Any]) -> None:
        self.cache[key] = copy.deepcopy(value)
        self.cache.move_to_end(key)
        while len(self.cache) > self.max_cache_entries:
            self.cache.popitem(last=False)

    async def inspect(self, arguments: Mapping[str, Any], context: ToolContext) -> dict[str, Any]:
        raw_questions = arguments["questions"]
        if not isinstance(raw_questions, Sequence) or isinstance(raw_questions, (str, bytes)):
            raise ValueError("questions must be an array.")
        questions = [str(value).strip() for value in raw_questions]
        if not questions or len(questions) > self.max_questions or any(not question for question in questions):
            raise ValueError(f"questions must contain 1 to {self.max_questions} non-empty values.")

        raw_refs = arguments["asset_refs"]
        if not isinstance(raw_refs, Sequence) or isinstance(raw_refs, (str, bytes)):
            raise ValueError("asset_refs must be an array.")
        refs = [str(value).strip() for value in raw_refs]
        if not refs or len(refs) > self.max_assets or any(not ref for ref in refs):
            raise ValueError(f"asset_refs must contain 1 to {self.max_assets} non-empty values.")
        if len(set(refs)) != len(refs):
            raise ValueError("asset_refs cannot contain duplicate values.")

        presentation = str(arguments.get("presentation", "separate")).strip()
        if presentation not in {"separate", "contact_sheet"}:
            raise ValueError('presentation must be either "separate" or "contact_sheet".')
        resolved_reasoning = _resolve_helper_reasoning_level(
            self.reasoning_level,
            arguments,
            name="BatchVisualInspector",
        )
        cache_key: _CacheKey = (context.run_id, tuple(refs), tuple(questions), presentation, resolved_reasoning)
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        lock = self._locks.get(cache_key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[cache_key] = lock
        self._lock_waiters[cache_key] = self._lock_waiters.get(cache_key, 0) + 1
        try:
            async with lock:
                cached = self._get_cached(cache_key)
                if cached is not None:
                    return cached

                artifacts = await _gather_cancelling([self.load_artifact(ref, context) for ref in refs])
                if len(artifacts) == 1:
                    images = (
                        VisualReviewImage(artifact=artifacts[0], label=f"Asset: {refs[0]}", detail=self.image_detail),
                    )
                    layout_prompt = (
                        "The supplied image is the single requested asset at its original "
                        f"resolution. Its exact ref is {refs[0]}."
                    )
                elif presentation == "contact_sheet":
                    if self.contact_sheet_builder is None:
                        raise ValueError("Contact sheets are not available for this inspector.")
                    images, layout_prompt = self.contact_sheet_builder(refs, artifacts)
                else:
                    images = tuple(
                        VisualReviewImage(artifact=artifact, label=f"Asset {index}: {ref}", detail=self.image_detail)
                        for index, (ref, artifact) in enumerate(zip(refs, artifacts, strict=True), start=1)
                    )
                    layout_prompt = (
                        "The supplied assets must be inspected together in detail. Each is a "
                        "separate original-resolution image in this single vision request. "
                        "Match each image to the exact ref in its label and return inventory "
                        "refs in the supplied order."
                    )

                prompt = (
                    layout_prompt
                    + "\n"
                    + self.analysis_prompt
                    + "\n"
                    + "\n".join(f"{index}. {question}" for index, question in enumerate(questions, start=1))
                )
                review_request = VisualReviewRequest(
                    images=images,
                    prompt=prompt,
                    system_prompt=self.system_prompt,
                    response_schema=self.response_schema,
                    response_schema_name=self.response_schema_name,
                    purpose="asset_inspection",
                    reasoning_level=resolved_reasoning,
                )
                review_images = getattr(context, "review_images", None)
                if callable(review_images):
                    answer = await review_images(review_request, vision_model=self.vision_model)
                else:
                    answer = await self.vision_model.review(review_request)
                if isinstance(answer, str) and not answer.strip():
                    raise ValueError("The vision model returned an empty answer.")
                result = dict(self.validate_result(answer, refs))
                self._store_cached(cache_key, result)
                return result
        finally:
            remaining = self._lock_waiters.get(cache_key, 1) - 1
            if remaining <= 0:
                self._lock_waiters.pop(cache_key, None)
                self._locks.pop(cache_key, None)
            else:
                self._lock_waiters[cache_key] = remaining


@dataclass(frozen=True, slots=True)
class ReferenceRenderComparator:
    """Compare a registered input artifact with a successful render."""

    compare_images: Callable[[VisualReviewRequest], Awaitable[Any]]
    response_schema: Mapping[str, Any]
    response_schema_name: str
    system_prompt: str
    validate_result: Callable[[Any], Mapping[str, Any]]
    prompt: str = "Compare the supplied reference and rendered reconstruction."
    input_kind: str = "attached_image"
    image_detail: ImageDetail = "high"
    reasoning_level: ReasoningSetting = "auto"

    def __post_init__(self) -> None:
        if self.image_detail not in {"auto", "low", "high", "original"}:
            raise ValueError("image_detail must be auto, low, high, or original.")
        object.__setattr__(
            self,
            "reasoning_level",
            _validate_reasoning_setting(
                self.reasoning_level,
                name="ReferenceRenderComparator.reasoning_level",
            ),
        )

    async def compare(self, arguments: Mapping[str, Any], context: ToolContext) -> dict[str, Any]:
        resolved_reasoning = _resolve_helper_reasoning_level(
            self.reasoning_level,
            arguments,
            name="ReferenceRenderComparator",
        )
        reference_id = str(arguments["reference_image_id"])
        registered = context.input_artifacts.get(reference_id)
        if registered is None or registered.kind != self.input_kind:
            raise ValueError("reference_image_id must identify a registered reference image.")
        render_ref = str(arguments["render_ref"])
        rendered = context.rendered_artifacts.get(render_ref)
        if rendered is None:
            raise ValueError("render_ref must identify a successful render from this run.")
        selected_page: int | None = None
        page_artifacts = context.rendered_page_artifacts.get(render_ref, {})
        if page_artifacts:
            requested_page = arguments.get("page_number")
            if requested_page is None:
                if len(page_artifacts) != 1:
                    raise ValueError("page_number is required for a multi-page render.")
                selected_page = next(iter(page_artifacts))
            elif type(requested_page) is not int or requested_page not in page_artifacts:
                raise ValueError("page_number must identify a selected page in this render.")
            else:
                selected_page = requested_page
            rendered = page_artifacts[selected_page]
        elif "page_number" in arguments:
            raise ValueError("page_number is available only for page renders.")
        reference = await context.load_input_artifact(reference_id)
        questions = [str(value).strip() for value in arguments.get("questions", [])]
        if any(not question for question in questions):
            raise ValueError("questions cannot contain empty values.")
        prompt = self.prompt
        if questions:
            prompt += " Answer these additional questions in order:\n" + "\n".join(
                f"{index}. {question}" for index, question in enumerate(questions, start=1)
            )
        review_request = VisualReviewRequest(
            images=(
                VisualReviewImage(artifact=reference, label="Image 1: reference design", detail=self.image_detail),
                VisualReviewImage(
                    artifact=rendered,
                    label=(
                        "Image 2: rendered reconstruction"
                        if selected_page is None
                        else f"Image 2: rendered reconstruction, page {selected_page}"
                    ),
                    detail=self.image_detail,
                ),
            ),
            prompt=prompt,
            system_prompt=self.system_prompt,
            response_schema=self.response_schema,
            response_schema_name=self.response_schema_name,
            reasoning_level=resolved_reasoning,
        )
        review_images = getattr(context, "review_images", None)
        if callable(review_images):
            raw = await review_images(review_request, vision_model=self.compare_images)
        else:
            raw = await self.compare_images(review_request)
        comparison = dict(self.validate_result(raw))
        answers = comparison.get("answers", [])
        actual_numbers = [answer.get("question_number") for answer in answers]
        if actual_numbers != list(range(1, len(questions) + 1)):
            raise ValueError("The comparison must answer every additional question exactly once and in order.")
        result = {
            "reference_image_id": reference_id,
            "render_ref": render_ref,
            "reference_dimensions": {
                "width": reference.metadata.get("width"),
                "height": reference.metadata.get("height"),
            },
            "render_dimensions": {
                "width": rendered.metadata.get("width"),
                "height": rendered.metadata.get("height"),
            },
            "comparison": comparison,
        }
        if selected_page is not None:
            result["page_number"] = selected_page
        return result
