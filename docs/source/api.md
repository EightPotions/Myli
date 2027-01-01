# API reference

The package root exports the provider-neutral core. Optional integrations are
available below myli.integrations.

## Harness and results

~~~{eval-rst}
.. currentmodule:: myli

.. autoclass:: Myli
   :members:

.. autoclass:: HarnessLimits
   :members:

.. autoclass:: RunResult
   :members:

.. autoclass:: RunEvent
   :members:

.. autoclass:: StepTrace
   :members:

.. autoclass:: ModelCallTrace
   :members:

.. autoclass:: RunUsage
   :members:

.. autoclass:: ToolOutcome
   :members:
~~~

## Documents and policies

~~~{eval-rst}
.. autoclass:: DesignSpec
   :members:

.. autoclass:: CandidatePolicy
   :members:

.. autoclass:: CandidateContext
   :members:

.. autoclass:: DesignRenderer
   :members:

.. autoclass:: CropRegion
   :members:

.. autoclass:: ImageCropper
   :members:

.. autoclass:: RenderedArtifact
   :members:

.. autoclass:: VisualReviewImage
   :members:

.. autoclass:: VisualReviewRequest
   :members:
~~~

## Models and messages

~~~{eval-rst}
.. autoclass:: ReasoningLevel
   :members:

.. autoclass:: ReasoningContext
   :members:

.. autoclass:: ReasoningPolicy
   :members:

.. autoclass:: DefaultReasoningPolicy
   :members:

.. autoclass:: FixedReasoningPolicy
   :members:

.. autoclass:: ModelContextPolicy
   :members:

.. autoclass:: DefaultModelContextPolicy
   :members:

.. autoclass:: ToolBudgetContextPolicy
   :members:

.. autofunction:: format_tool_budget_prompt

.. autoclass:: ModelContext
   :members:

.. autoclass:: MainModel
   :members:

.. autoclass:: VisionModel
   :members:

.. autoclass:: LiteLLMMainModel
   :members:

.. autoclass:: LiteLLMVisionModel
   :members:

.. autoclass:: myli.integrations.openai_responses.OpenAIResponsesMainModel
   :members:

.. autoclass:: myli.integrations.openai_responses.OpenAIResponsesVisionModel
   :members:

.. autoclass:: ModelRequest
   :members:

.. autoclass:: ModelResponse
   :members:

.. autoclass:: Message
   :members:

.. autoclass:: TextMessagePart
   :members:

.. autoclass:: ImageMessagePart
   :members:
~~~

## Tools, middleware, and assets

~~~{eval-rst}
.. autoclass:: InputArtifact
   :members:

.. autoclass:: AgentTool
   :members:

.. autoclass:: ToolContext
   :members:

.. autoclass:: myli.visual_tools.BatchVisualInspector
   :members:

.. autoclass:: myli.visual_tools.ReferenceRenderComparator
   :members:

.. autoclass:: ToolMiddleware
   :members:

.. autoclass:: Allow

.. autoclass:: Reject

.. autoclass:: Defer

.. autoclass:: FailureMode
   :members:

.. autoclass:: AssetSearchProvider
   :members:

.. autoclass:: Asset
   :members:
~~~

## Patch engine and exceptions

~~~{eval-rst}
.. autofunction:: apply_json_patch

.. autoclass:: JsonPatchLimits
   :members:
~~~

All public failures derive from MyliError. Provider,
model-protocol, tool-execution, design-validation, patch, run-limit, and
run-timeout subclasses let applications handle failures without depending on a
provider SDK.
