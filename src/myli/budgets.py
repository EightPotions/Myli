"""Model-facing descriptions of tool budgets enforced by a Myli run."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .contracts import DefaultModelContextPolicy, Message, ModelContext


def format_tool_budget_prompt(
    call_limits: Mapping[str, int],
    *,
    details: Mapping[str, str] | None = None,
    max_repeated_tool_calls: int | None = None,
    max_total_tool_result_bytes: int | None = None,
) -> str:
    """Describe hard tool ceilings without treating them as targets."""
    if not call_limits:
        return ""
    details = details or {}
    lines = [
        f"- {name}: at most {limit} {'call' if limit == 1 else 'calls'}{details.get(name, '')}."
        for name, limit in call_limits.items()
    ]
    if max_repeated_tool_calls is not None:
        lines.append(
            f"- Identical tool calls: at most {max_repeated_tool_calls} calls with the same name and arguments."
        )
    if max_total_tool_result_bytes is not None:
        lines.append(f"- Successful tool-result payloads: at most {max_total_tool_result_bytes} bytes in total.")
    return (
        "Tool budgets for this run:\n"
        + "\n".join(lines)
        + "\nThese are hard per-run maximums, not targets. A tool attempt can "
        "consume its allowance even when it fails.\n"
    )


@dataclass(frozen=True, slots=True)
class ToolBudgetContextPolicy(DefaultModelContextPolicy):
    """Put remaining tool allowances next to the current run prompt."""

    call_limits: Mapping[str, int] = field(default_factory=dict)
    max_repeated_tool_calls: int | None = None
    max_total_tool_result_bytes: int | None = None

    def prepare(
        self,
        messages: Sequence[Message],
        context: ModelContext,
    ) -> Sequence[Message]:
        prepared = tuple(DefaultModelContextPolicy.prepare(self, messages, context))
        calls_used = Counter(
            outcome.tool_name for outcome in context.tool_outcomes if outcome.tool_name in self.call_limits
        )
        lines = [
            f"- {name}: used {calls_used[name]} of {limit}; remaining {max(0, limit - calls_used[name])}."
            for name, limit in self.call_limits.items()
        ]
        if self.max_repeated_tool_calls is not None:
            repeated_calls = Counter(
                (
                    outcome.tool_name,
                    json.dumps(
                        dict(outcome.arguments),
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        default=str,
                    ),
                )
                for outcome in context.tool_outcomes
            )
            most_repeated = max(repeated_calls.values(), default=0)
            limit = self.max_repeated_tool_calls
            lines.append(
                "- Most-used identical call signature: used "
                f"{most_repeated} of {limit}; remaining {max(0, limit - most_repeated)}."
            )
        if self.max_total_tool_result_bytes is not None:
            used = sum(outcome.result_size_bytes or 0 for outcome in context.tool_outcomes if outcome.succeeded)
            limit = self.max_total_tool_result_bytes
            lines.append(
                f"- Successful tool-result payloads: used {used} of {limit} bytes; "
                f"remaining {max(0, limit - used)} bytes."
            )
        status = Message(
            role="user",
            content="Current tool-budget counters for this run:\n"
            + "\n".join(lines)
            + "\nThe call counters include every completed tool attempt, so remaining values "
            "are conservative planning ceilings. Do not exceed a remaining value of zero.\n",
        )
        run_prompt = messages[context.pinned_message_indexes[-1]]
        run_prompt_index = prepared.index(run_prompt)
        return (*prepared[: run_prompt_index + 1], status, *prepared[run_prompt_index + 1 :])
