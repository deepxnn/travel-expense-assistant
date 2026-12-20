"""Turn the runner's events into progress lines and a record of the run, for the web UI.

Free of Streamlit, so it can be unit tested without a browser or a model.
"""

import json
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from expense_agent.answer_guard import REJECTION_PREFIX
from expense_agent.runner import AllModelsUnavailableError, ModelCallLimitError, RunEvent
from expense_agent.schemas import ExpenseAnswer
from expense_agent.subagents import POLICY_RESEARCHER_NAME

MAIN_AGENT = "main agent"
# write_todos is shown as the plan; the ExpenseAnswer call is the answer itself.
HIDDEN_TOOLS = {"write_todos", ExpenseAnswer.__name__}
FILE_TOOLS = {"ls", "read_file", "grep", "glob"}
RESEARCH_TOOL = "task"


@dataclass
class ToolCallRecord:
    """One tool call made during a run, with its result once it arrives."""

    agent: str
    name: str
    args: dict[str, Any]
    call_id: str | None = None
    result: str | None = None


@dataclass
class RunTrace:
    """What happened in one question's run, built up event by event with `add`.

    A fallback restarts the run from scratch, so the plan and tool calls are reset on
    each new attempt. `model_calls` counts every model call across all attempts, since
    they all use the API quota.
    """

    model: str | None = None
    model_calls: int = 0
    todos: list[dict] = field(default_factory=list)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    answer: ExpenseAnswer | None = None
    finished: bool = False
    # A retry or model switch, shown in the status label until the model makes progress.
    notice: str | None = None

    def status_label(self, stopped: bool = False) -> str:
        """One-line status for the progress box, e.g. "Working… Plan: 1 of 4 steps done".

        `stopped` marks a run that ended without an answer (an error or interruption).
        """
        if self.finished:
            return f"Done ({_model_calls_text(self.model_calls)})"
        if stopped:
            return f"Stopped ({_model_calls_text(self.model_calls)})"
        if self.notice:
            return f"Working… {self.notice}"
        if self.todos:
            return f"Working… {_plan_line(self.todos)}"
        return "Working… getting started"

    @property
    def documents_read(self) -> list[str]:
        """One line per file action, e.g. "Read travel_policy.md", in order, without repeats."""
        lines: list[str] = []
        for call in self.tool_calls:
            if call.name in FILE_TOOLS:
                line = _file_action(call)
                if line not in lines:
                    lines.append(line)
        return lines

    @property
    def briefs(self) -> list[str]:
        """The policy-researcher's briefs to the main agent, in order."""
        return [
            call.result
            for call in self.tool_calls
            if call.name == RESEARCH_TOOL and call.result is not None
        ]

    @property
    def calculator_calls(self) -> list[ToolCallRecord]:
        """Calls to the lookup and calculator tools, which are shown with full detail."""
        return [c for c in self.tool_calls if c.name not in FILE_TOOLS and c.name != RESEARCH_TOOL]

    def add(self, event: RunEvent) -> list[str]:
        """Record `event` and return the progress lines to show for it (often none)."""
        if event.kind == "attempt":
            line = (
                f"Using model `{event.model}`"
                if self.model is None
                else f"Restarting from scratch with `{event.model}`"
            )
            self.notice = None if self.model is None else f"switched to `{event.model}`, starting again"
            self.model = event.model
            self.todos, self.tool_calls = [], []
            return [line]
        if event.kind == "retry":
            self.notice = f"model busy, retrying in {event.wait_seconds}s"
            return [
                f"`{event.model}` is busy ({event.status_code}); "
                f"retrying in {event.wait_seconds}s"
            ]
        if event.kind == "fallback":
            line = f"`{event.model}` is unavailable ({event.status_code})"
            self.notice = "model unavailable, switching models"
            return [f"{line}; switching to `{event.next_model}`" if event.next_model else line]
        if event.kind == "done":
            self.answer, self.finished = event.answer, True
            return ["Answer ready"]
        return self._add_update(event)

    def _add_update(self, event: RunEvent) -> list[str]:
        # policy-researcher is the only subagent, so any subgraph update is its own.
        agent = POLICY_RESEARCHER_NAME if event.namespace else MAIN_AGENT
        self.notice = None
        lines: list[str] = []
        for node, update in (event.update or {}).items():
            if node == "model":
                self.model_calls += 1
            for item in _as_list(update):
                if "todos" in item:
                    self.todos = item["todos"] or []
                    lines.append(_plan_line(self.todos))
                # Middleware nodes (e.g. summarization) can re-emit the whole history.
                if node in ("model", "tools"):
                    for message in item.get("messages") or []:
                        lines += self._add_message(message, agent)
        return lines

    def _add_message(self, message, agent: str) -> list[str]:
        if message.type == "ai":
            lines = []
            for call in message.tool_calls:
                if call["name"] == ExpenseAnswer.__name__:
                    lines.append("Writing the final answer")
                elif call["name"] not in HIDDEN_TOOLS:
                    self.tool_calls.append(
                        ToolCallRecord(agent, call["name"], call["args"], call.get("id"))
                    )
                    lines.append(_call_line(agent, call["name"], call["args"]))
            return lines
        if message.type == "tool":
            if message.text.startswith(REJECTION_PREFIX):
                return ["Answer check sent the draft back for fixes"]
            record = self._pending_call(message.tool_call_id, message.name)
            if record is not None:
                record.result = message.text
        return []

    def _pending_call(self, call_id: str | None, name: str | None) -> ToolCallRecord | None:
        """The call a tool result belongs to: by id, else the latest unanswered call by name."""
        pending = [r for r in self.tool_calls if r.result is None]
        for record in pending:
            if call_id and record.call_id == call_id:
                return record
        for record in reversed(pending):
            if record.name == name:
                return record
        return None


def friendly_error(error: Exception) -> str:
    """A message for the employee explaining why the run stopped, without technical detail."""
    if isinstance(error, AllModelsUnavailableError):
        return (
            "All the AI models are busy or out of quota right now, so I could not answer. "
            "Please try again in a minute."
        )
    if isinstance(error, ModelCallLimitError):
        return (
            f"Sorry, I could not finish this answer: {error.model} went round in circles and "
            f"was stopped after {error.calls} model calls. Please try again, or ask a "
            "shorter, more specific question."
        )
    return "Sorry, something went wrong while answering your question. Please try again."


def _as_list(update: Any) -> list[dict]:
    """A node update is a dict, a list of dicts (several tool Commands) or None."""
    if update is None:
        return []
    items = update if isinstance(update, list) else [update]
    return [item for item in items if isinstance(item, dict)]


def _plan_line(todos: list[dict]) -> str:
    done = sum(todo.get("status") == "completed" for todo in todos)
    if done == 0:
        return f"Planning: {len(todos)} steps"
    return f"Plan: {done} of {len(todos)} steps done"


def _model_calls_text(count: int) -> str:
    return f"{count} model call" + ("" if count == 1 else "s")


def _file_action(call: ToolCallRecord) -> str:
    if call.name == "read_file":
        return f"Read {PurePosixPath(str(call.args.get('file_path', '?'))).name}"
    if call.name == "grep":
        return f"Searched for `{call.args.get('pattern', '?')}`"
    return "Listed the policy documents"


def _call_line(agent: str, name: str, args: dict[str, Any]) -> str:
    if name == RESEARCH_TOOL:
        return f"Asking {POLICY_RESEARCHER_NAME}: {_short(args.get('description', ''), 120)}"
    if name == "read_file":
        return f"{agent} reading `{args.get('file_path', '?')}`"
    if name == "grep":
        return f"{agent} searching for `{args.get('pattern', '?')}`"
    if name in ("ls", "glob"):
        return f"{agent} listing the policy documents"
    return f"Running `{name}` with {_short(json.dumps(args, ensure_ascii=False), 160)}"


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + " ..."
