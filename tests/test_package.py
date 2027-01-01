"""Tests for the public Myli package interface."""

import importlib.metadata
import inspect

import myli


def test_version_is_exposed() -> None:
    """The package exposes its current release version."""
    assert myli.__version__ == "0.9.1"


def test_core_harness_is_exposed() -> None:
    """Applications can import the harness from the package root."""
    assert myli.Myli.__name__ == "Myli"
    assert myli.FunctionRenderer.__name__ == "FunctionRenderer"
    assert myli.FunctionAssetSearch.__name__ == "FunctionAssetSearch"
    assert myli.AssetSearchProvider.__name__ == "AssetSearchProvider"
    assert myli.AgentTool.__name__ == "AgentTool"
    assert myli.InputArtifact.__name__ == "InputArtifact"
    assert myli.ImageMessagePart.__name__ == "ImageMessagePart"
    assert myli.TextMessagePart.__name__ == "TextMessagePart"
    assert myli.VisualReviewImage.__name__ == "VisualReviewImage"
    assert myli.VisualReviewRequest.__name__ == "VisualReviewRequest"
    assert myli.CropRegion.__name__ == "CropRegion"
    assert myli.ImageCropper.__name__ == "ImageCropper"
    assert isinstance(myli.DEFAULT_VISUAL_REVIEW_SCHEMA, dict)
    assert myli.ModelContext.__name__ == "ModelContext"
    assert myli.ModelContextPolicy.__name__ == "ModelContextPolicy"
    assert myli.DefaultModelContextPolicy.__name__ == "DefaultModelContextPolicy"
    assert myli.ReasoningLevel.__name__ == "ReasoningLevel"
    assert myli.ReasoningContext.__name__ == "ReasoningContext"
    assert myli.ReasoningPolicy.__name__ == "ReasoningPolicy"
    assert myli.DefaultReasoningPolicy.__name__ == "DefaultReasoningPolicy"
    assert myli.FixedReasoningPolicy.__name__ == "FixedReasoningPolicy"
    assert myli.ModelCallTrace.__name__ == "ModelCallTrace"
    assert myli.RunUsage.__name__ == "RunUsage"
    assert not hasattr(myli, "ImageAsset")
    assert not hasattr(myli, "ImageSearchTool")
    assert not hasattr(myli, "FunctionImageSearch")


def test_model_backend_is_not_part_of_the_public_api() -> None:
    parameters = inspect.signature(myli.Myli).parameters

    assert "model" in parameters
    assert "base_url" in parameters
    assert "main_agent" not in parameters
    assert "vision_agent" not in parameters
    assert not hasattr(myli, "LiteLLMMainAgent")
    assert not hasattr(myli, "LiteLLMVisionAgent")


def test_litellm_is_a_default_dependency() -> None:
    requirements = importlib.metadata.requires("myli") or []
    litellm_requirements = [requirement for requirement in requirements if requirement.lower().startswith("litellm")]
    provided_extras = importlib.metadata.metadata("myli").get_all("Provides-Extra") or []

    assert litellm_requirements
    assert all("extra ==" not in requirement for requirement in litellm_requirements)
    assert "litellm" in provided_extras


def test_stable_exception_taxonomy_is_public() -> None:
    assert issubclass(myli.ProviderError, myli.MyliError)
    assert issubclass(myli.ProviderConnectionError, myli.ProviderError)
    assert issubclass(myli.ProviderTimeoutError, myli.ProviderConnectionError)
    assert issubclass(myli.ProviderRateLimitError, myli.ProviderError)
    assert issubclass(myli.ModelProtocolError, myli.MyliError)
    assert issubclass(myli.ToolExecutionError, myli.MyliError)
    assert issubclass(myli.DesignValidationError, myli.MyliError)
    assert issubclass(myli.RunLimitExceeded, myli.MyliError)
