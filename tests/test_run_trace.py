"""Tests for RunTrace and friendly_error, using hand-made runner events (no model calls)."""

from langchain.messages import AIMessage, ToolMessage

from expense_agent.answer_guard import REJECTION_PREFIX
from expense_agent.run_trace import MAIN_AGENT, RunTrace, friendly_error
from expense_agent.runner import AllModelsUnavailableError, ModelCallLimitError, RunEvent
from expense_agent.schemas import ExpenseAnswer
from expense_agent.subagents import POLICY_RESEARCHER_NAME

MODEL = "gemini-test"
SUBAGENT = ("tools:task-1",)
ANSWER = ExpenseAnswer(verdict="Yes.", approval="Reporting Manager.", next_steps=[], sources=[])


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def update(node: str, *messages, namespace=(), **extra) -> RunEvent:
    return RunEvent(
        "update", MODEL, update={node: {"messages": list(messages), **extra}}, namespace=namespace
    )


def test_attempt_names_the_model():
    trace = RunTrace()
    assert trace.add(RunEvent("attempt", MODEL)) == [f"Using model `{MODEL}`"]
    assert trace.model == MODEL


def test_calculator_call_and_result_are_recorded():
    trace = RunTrace()
    args = {"nights": 2, "rate_per_night": 5500, "limit_per_night": 4500}
    lines = trace.add(update("model", tool_call("calculate_hotel_claim", args, "c1")))
    trace.add(update("tools", ToolMessage('{"eligible": 9000}', tool_call_id="c1", name="calculate_hotel_claim")))

    assert lines == [
        'Running `calculate_hotel_claim` with {"nights": 2, "rate_per_night": 5500, "limit_per_night": 4500}'
    ]
    [record] = trace.tool_calls
    assert (record.agent, record.name, record.args) == (MAIN_AGENT, "calculate_hotel_claim", args)
    assert record.result == '{"eligible": 9000}'
    assert trace.model_calls == 1


def test_subagent_file_reads_are_labelled_and_counted():
    trace = RunTrace()
    trace.add(update("model", tool_call("task", {"description": "Find hotel limits"}, "t1")))
    lines = trace.add(
        update("model", tool_call("read_file", {"file_path": "/travel_policy.md"}, "r1"), namespace=SUBAGENT)
    )

    assert lines == [f"{POLICY_RESEARCHER_NAME} reading `/travel_policy.md`"]
    assert [r.agent for r in trace.tool_calls] == [MAIN_AGENT, POLICY_RESEARCHER_NAME]
    assert trace.model_calls == 2


def test_research_is_split_into_documents_read_briefs_and_calculator_calls():
    trace = RunTrace()
    trace.add(update("model", tool_call("task", {"description": "Hotel limits?"}, "t1")))
    for call_id, name, args in [
        ("l1", "ls", {"path": "/"}),
        ("r1", "read_file", {"file_path": "/travel_policy.md"}),
        ("r2", "read_file", {"file_path": "/travel_policy.md", "offset": 100}),
        ("g1", "grep", {"pattern": "SD-1"}),
    ]:
        trace.add(update("model", tool_call(name, args, call_id), namespace=SUBAGENT))
        trace.add(update("tools", ToolMessage("file text", tool_call_id=call_id, name=name), namespace=SUBAGENT))
    trace.add(update("tools", ToolMessage("BRIEF: limit ₹4,500", tool_call_id="t1", name="task")))
    trace.add(update("model", tool_call("sum_claim_total", {"items": []}, "s1")))

    assert trace.documents_read == [
        "Listed the policy documents",
        "Read travel_policy.md",
        "Searched for `SD-1`",
    ]
    assert trace.briefs == ["BRIEF: limit ₹4,500"]
    assert [c.name for c in trace.calculator_calls] == ["sum_claim_total"]


def test_brief_without_result_is_not_listed():
    trace = RunTrace()
    trace.add(update("model", tool_call("task", {"description": "x"}, "t1")))
    assert trace.briefs == []


def test_todos_update_the_plan():
    trace = RunTrace()
    todos = [
        {"content": "Look up limits", "status": "completed"},
        {"content": "Calculate", "status": "in_progress"},
    ]
    lines = trace.add(update("tools", todos=todos))
    assert lines == ["Plan: 1 of 2 steps done"]
    assert trace.todos == todos


def test_hidden_tools_are_not_listed_as_tool_calls():
    trace = RunTrace()
    lines = trace.add(update("model", tool_call(ExpenseAnswer.__name__, {}, "a1")))
    trace.add(update("model", tool_call("write_todos", {"todos": []}, "w1")))
    assert lines == ["Writing the final answer"]
    assert trace.tool_calls == []


def test_answer_guard_rejection_is_reported():
    trace = RunTrace()
    message = ToolMessage(f"{REJECTION_PREFIX} Call get_trip_limits.", tool_call_id="a1", name="ExpenseAnswer")
    assert trace.add(update("tools", message)) == ["Answer check sent the draft back for fixes"]


def test_fallback_restarts_plan_and_tool_calls_but_keeps_call_count():
    trace = RunTrace()
    trace.add(RunEvent("attempt", MODEL))
    trace.add(update("model", tool_call("sum_claim_total", {"items": []}, "s1")))
    trace.add(update("tools", todos=[{"content": "x", "status": "pending"}]))
    lines = trace.add(RunEvent("fallback", MODEL, status_code=429, next_model="gemini-backup"))
    lines += trace.add(RunEvent("attempt", "gemini-backup"))

    assert lines == [
        f"`{MODEL}` is unavailable (429); switching to `gemini-backup`",
        "Restarting from scratch with `gemini-backup`",
    ]
    assert trace.model == "gemini-backup"
    assert trace.tool_calls == [] and trace.todos == []
    assert trace.model_calls == 1


def test_retry_and_done():
    trace = RunTrace()
    assert trace.add(RunEvent("retry", MODEL, status_code=503, wait_seconds=15)) == [
        f"`{MODEL}` is busy (503); retrying in 15s"
    ]
    trace.add(RunEvent("done", MODEL, answer=ANSWER))
    assert trace.finished and trace.answer is ANSWER


def test_status_label_follows_the_plan():
    trace = RunTrace()
    trace.add(RunEvent("attempt", MODEL))
    assert trace.status_label() == "Working… getting started"
    todos = [{"content": "a", "status": "completed"}] + [{"content": "b", "status": "pending"}] * 3
    trace.add(update("tools", todos=todos))
    assert trace.status_label() == "Working… Plan: 1 of 4 steps done"


def test_status_label_shows_retry_until_the_model_makes_progress():
    trace = RunTrace()
    trace.add(RunEvent("attempt", MODEL))
    trace.add(RunEvent("retry", MODEL, status_code=503, wait_seconds=30))
    assert trace.status_label() == "Working… model busy, retrying in 30s"
    trace.add(update("model", tool_call("sum_claim_total", {"items": []}, "s1")))
    assert trace.status_label() == "Working… getting started"


def test_status_label_shows_model_switch():
    trace = RunTrace()
    trace.add(RunEvent("attempt", MODEL))
    trace.add(RunEvent("fallback", MODEL, status_code=429, next_model="gemini-backup"))
    assert trace.status_label() == "Working… model unavailable, switching models"
    trace.add(RunEvent("attempt", "gemini-backup"))
    assert trace.status_label() == "Working… switched to `gemini-backup`, starting again"


def test_status_label_when_done_or_stopped():
    trace = RunTrace()
    trace.add(update("model", tool_call("sum_claim_total", {"items": []}, "s1")))
    assert trace.status_label(stopped=True) == "Stopped (1 model call)"
    trace.add(update("model", tool_call("sum_claim_total", {"items": []}, "s2")))
    trace.add(RunEvent("done", MODEL, answer=ANSWER))
    assert trace.status_label() == "Done (2 model calls)"


def test_list_update_and_none_update_are_handled():
    trace = RunTrace()
    event = RunEvent(
        "update", MODEL, update={"tools": [{"todos": []}, None], "SummarizationMiddleware.before_model": None}
    )
    assert trace.add(event) == ["Planning: 0 steps"]


def test_friendly_errors_hide_technical_detail():
    assert "try again in a minute" in friendly_error(AllModelsUnavailableError("x (429)"))
    limit = friendly_error(ModelCallLimitError(MODEL, 30))
    assert MODEL in limit and "30 model calls" in limit
    other = friendly_error(ValueError("secret internals"))
    assert "secret internals" not in other
    assert other.startswith("Sorry")
