"""Streamlit web UI for the travel & expense assistant.

Each question is a fresh agent run; earlier questions and answers stay on the page for
the browser session only.

The agent runs in a background thread (expense_agent.background_run) that never
touches Streamlit. A fragment polls its events every second, so the sidebar, the
policy dialog and earlier answers keep working while a question is answered.

Settings come from .env locally and from the app's secrets when deployed (see
expense_agent.settings). An optional APP_PASSWORD gates the page, and question limits
per session and per day protect the free Gemini quota (expense_agent.usage_limits).

Only the daily quota counter is cached (st.cache_resource); every question builds a
new agent, so with runOnSave (.streamlit/config.toml) a saved change to app.py or any
src/expense_agent module applies to the next question without a restart.

Usage:
    .venv\\Scripts\\streamlit.exe run app.py
"""

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

# src/ layout without an installed package; pytest gets the same via pytest.ini.
# Streamlit re-executes this file on every rerun, so add the path only once.
SRC_DIR = str(Path(__file__).parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from expense_agent.background_run import RunStore  # noqa: E402
from expense_agent.policy_lookup import (  # noqa: E402
    PolicyDocument,
    PolicyParseError,
    find_policy_document,
    group_sources,
    list_policy_documents,
    read_policy_document,
)
from expense_agent.run_trace import RunTrace, friendly_error  # noqa: E402
from expense_agent.runner import (  # noqa: E402
    AllModelsUnavailableError,
    ModelCallLimitError,
    model_chain,
    stream_with_fallback,
)
from expense_agent.settings import (  # noqa: E402
    AppSettings,
    SettingsError,
    apply_secrets,
    load_app_settings,
    password_matches,
)
from expense_agent.usage_limits import DailyQuota, check_question_allowed  # noqa: E402

TODO_ICON = {"completed": "✅", "in_progress": "⏳", "pending": "⬜"}
TURNS_KEY = "turns"
# The turn whose background run is in progress.
ACTIVE_KEY = "active_turn"
# History index of a failed question the user asked to run again.
RUN_AGAIN_KEY = "run_again"
QUESTIONS_USED_KEY = "questions_used"
AUTHENTICATED_KEY = "authenticated"
# Document ID of the policy dialog to show; cleared when the dialog is closed.
OPEN_POLICY_KEY = "open_policy"
PROGRESS_POLL_SECONDS = 1
# Whether the running question's progress details are shown. A keyed toggle, because
# st.status has no key and a stateful st.expander puts its label in the widget ID, so a
# label that changes every second would reset the open state on every poll.
PROGRESS_DETAILS_KEY = "progress_details"
POLICY_BODY_HEIGHT = 480
# Containers whose key starts with this show their policy buttons as a tight text list.
POLICY_LIST_KEY = "policy-list"
# Tertiary buttons keep a minimum height and their own font size, which no Streamlit
# option changes; this makes them sit like lines of a bullet list in the body font.
POLICY_LIST_CSS = f"""<style>
[class*="st-key-{POLICY_LIST_KEY}"] button {{
    min-height: 0;
    padding: 0;
    font-size: inherit;
    line-height: 1.6;
    text-align: left;
}}
[class*="st-key-{POLICY_LIST_KEY}"] button p {{ font-size: inherit; }}
</style>"""

logger = logging.getLogger(__name__)


@dataclass
class Turn:
    """One question and what is known about its run so far."""

    question: str
    store: RunStore
    trace: RunTrace = field(default_factory=RunTrace)
    progress: list[str] = field(default_factory=list)
    error: str | None = None
    interrupted: bool = False
    # Number of store events already applied to `trace`.
    applied: int = 0


def show_markdown(body: str) -> None:
    """st.markdown without the link icons Streamlit adds next to headings."""
    st.markdown(body, anchors=False)


# --- Policy dialog -------------------------------------------------------------------


def request_policy(document_id: str) -> None:
    """Button callback: show this policy; a later click just replaces the request."""
    st.session_state[OPEN_POLICY_KEY] = document_id


def close_policy() -> None:
    st.session_state.pop(OPEN_POLICY_KEY, None)


def policy_button(doc: PolicyDocument, label: str, key: str) -> None:
    st.button(label, key=key, type="tertiary", on_click=request_policy, args=(doc.document_id,))


def render_policy_dialog() -> None:
    """Show the requested policy, if any. The only place a dialog is opened."""
    document_id = st.session_state.get(OPEN_POLICY_KEY)
    if not document_id:
        return
    try:
        doc = find_policy_document(document_id)
        body = read_policy_document(document_id)
    except PolicyParseError:
        close_policy()
        st.toast(f"Policy document {document_id} could not be opened.")
        return

    def content() -> None:
        st.caption(f"Document ID: **{doc.document_id}** · `{doc.file_name}`")
        with st.container(height=POLICY_BODY_HEIGHT):
            show_markdown(body)
        # The click reruns only the dialog; a full rerun without the request closes it.
        if st.button("Close", key="close-policy", on_click=close_policy):
            st.rerun()

    st.dialog(doc.title, width="large", on_dismiss=close_policy)(content)()


# --- Sidebar ---------------------------------------------------------------------------


def render_sidebar(settings: AppSettings) -> None:
    with st.sidebar:
        st.header("About", anchor=False)
        show_markdown(
            "Answers questions about travel policy, hotel and food limits, reimbursement, "
            "missing bills, approvals and exceptions, using these policies (click one to "
            "read it):"
        )
        with st.container(key=f"{POLICY_LIST_KEY}-sidebar", gap=None):
            for doc in list_policy_documents():
                label = f"• **{doc.document_id}**: {doc.title}"
                policy_button(doc, label, key=f"sidebar-{doc.document_id}")
        show_markdown(
            "Amounts are calculated by tested code, not by the AI model. The model reads the "
            "policies and decides which calculations to run."
        )
        st.header("Models", anchor=False)
        st.caption("Tried in this order; the next one is used if a model is unavailable.")
        show_markdown("\n".join(f"{n}. `{name}`" for n, name in enumerate(model_chain(), start=1)))
        st.header("Limits", anchor=False)
        st.caption(
            f"Up to {settings.max_questions_per_session} questions per session and "
            f"{settings.max_questions_per_day} per day for the whole app (resets at midnight "
            "Pacific time), to stay within the free AI quota."
        )


# --- Settings, access and limits -------------------------------------------------------


def read_secrets() -> dict[str, Any]:
    """The app's Streamlit secrets, or {} when there is no secrets.toml (local runs)."""
    try:
        return dict(st.secrets)
    except (StreamlitSecretNotFoundError, FileNotFoundError):
        return {}


def load_settings_or_stop() -> AppSettings:
    apply_secrets(read_secrets())
    try:
        return load_app_settings()
    except SettingsError as error:
        st.error(f"The app is not configured: {error}")
        st.stop()


def password_accepted(settings: AppSettings) -> bool:
    """True if no password is set or this session entered it; otherwise show the form."""
    if settings.app_password is None or st.session_state.get(AUTHENTICATED_KEY):
        return True
    with st.form("password"):
        given = st.text_input("Password", type="password")
        if st.form_submit_button("Enter"):
            if password_matches(given, settings.app_password):
                st.session_state[AUTHENTICATED_KEY] = True
                st.rerun()
            st.error("That password is not correct.")
    return False


@st.cache_resource
def daily_quota(limit: int) -> DailyQuota:
    """One quota object shared by every session of this app process."""
    return DailyQuota(limit)


# --- Running a question ----------------------------------------------------------------


def start_run(question: str) -> None:
    store = RunStore(question)
    st.session_state.pop(PROGRESS_DETAILS_KEY, None)
    st.session_state[ACTIVE_KEY] = Turn(question, store)
    store.start(stream_with_fallback)


def sync_turn(turn: Turn) -> bool:
    """Apply the run's new events to `turn`; True once the run has ended."""
    snapshot = turn.store.snapshot(turn.applied)
    turn.applied += len(snapshot.events)
    for event in snapshot.events:
        turn.progress += turn.trace.add(event)
    if snapshot.done:
        if snapshot.error is not None:
            # Expected failures need no traceback; anything else is logged for the developer.
            if not isinstance(snapshot.error, (AllModelsUnavailableError, ModelCallLimitError)):
                logger.error("Agent run failed", exc_info=snapshot.error)
            turn.error = friendly_error(snapshot.error)
        return True
    turn.interrupted = snapshot.interrupted
    return snapshot.interrupted


@st.fragment(run_every=PROGRESS_POLL_SECONDS)
def render_active_turn() -> None:
    """Live progress of the running question; moves it into the history when it ends."""
    turn: Turn | None = st.session_state.get(ACTIVE_KEY)
    if turn is None:
        return
    if sync_turn(turn):
        st.session_state[TURNS_KEY].append(turn)
        del st.session_state[ACTIVE_KEY]
        # A full rerun draws the answer in the history, re-enables the chat input and,
        # by no longer calling this fragment, stops the polling.
        st.rerun()
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            show_markdown(f"⏳ {turn.trace.status_label()}")
            show_details = st.toggle("Show details", key=PROGRESS_DETAILS_KEY, width="content")
        if show_details:
            for line in turn.progress:
                show_markdown(line)


def request_run_again(number: int) -> None:
    """Button callback: ask a failed question again (it leaves the history once it starts)."""
    st.session_state[RUN_AGAIN_KEY] = number


# --- Answers ---------------------------------------------------------------------------


def render_reply(turn: Turn, number: int, running: bool) -> None:
    """Show a finished turn; `number` keeps widget keys unique."""
    stopped = turn.interrupted or turn.error is not None
    if turn.progress:
        label = turn.trace.status_label(stopped=stopped)
        with st.status(label, state="error" if stopped else "complete", expanded=False):
            for line in turn.progress:
                show_markdown(line)
    if stopped:
        if turn.interrupted:
            st.warning("This question was interrupted before the answer was finished.")
        else:
            st.error(turn.error)
        st.button(
            "Run again",
            key=f"run-again-{number}",
            on_click=request_run_again,
            args=(number,),
            disabled=running,
        )
    elif turn.trace.answer is None:
        st.warning("The model finished without a structured answer. Please try again.")
    else:
        show_markdown(turn.trace.answer.to_markdown(include_sources=False))
        render_sources(turn.trace.answer.sources, number)
    if turn.trace.model:
        render_working(turn.trace)


def render_sources(sources: list[str], number: int) -> None:
    """The answer's Sources section: one clickable line per policy document."""
    groups, other = group_sources(sources)
    show_markdown("## Sources")
    if not groups and not other:
        show_markdown("- None")
    with st.container(key=f"{POLICY_LIST_KEY}-sources-{number}", gap=None):
        for group in groups:
            doc = group.document
            label = f"• **{doc.document_id}**{group.label.removeprefix(doc.document_id)}"
            policy_button(doc, label, key=f"source-{number}-{doc.document_id}")
    if other:
        show_markdown("\n".join(f"- {source}" for source in other))


def render_working(trace: RunTrace) -> None:
    with st.expander("How I worked it out"):
        show_markdown(f"**Model used:** `{trace.model}`  \n**Model calls:** {trace.model_calls}")

        show_markdown("**Plan**")
        if trace.todos:
            show_markdown(
                "\n".join(
                    f"- {TODO_ICON.get(todo.get('status'), '•')} {todo.get('content', '')}"
                    for todo in trace.todos
                )
            )
        else:
            st.caption("No plan was written.")

        show_markdown("**Policy research**")
        if trace.documents_read:
            show_markdown("\n".join(f"- {line}" for line in trace.documents_read))
        else:
            st.caption("No policy documents were read.")
        for number, brief in enumerate(trace.briefs, start=1):
            label = "Policy-researcher brief" + (f" {number}" if len(trace.briefs) > 1 else "")
            with st.expander(label):
                show_markdown(brief)

        show_markdown("**Lookups and calculations**")
        if not trace.calculator_calls:
            st.caption("No calculator tools were called.")
        for number, call in enumerate(trace.calculator_calls, start=1):
            show_markdown(f"{number}. `{call.name}`")
            st.code(json.dumps(call.args, ensure_ascii=False, indent=2), language="json")
            st.code(call.result if call.result is not None else "(no result)", language=None)


# --- Page ------------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Travel & Expense Assistant")
    st.html(POLICY_LIST_CSS)
    st.title("Travel & Expense Assistant", anchor=False)
    st.caption("Almost Done Technologies Pvt. Ltd.: answers from the company's travel and expense policies")
    settings = load_settings_or_stop()
    if not password_accepted(settings):
        st.stop()
    render_sidebar(settings)

    turns: list[Turn] = st.session_state.setdefault(TURNS_KEY, [])
    running = ACTIVE_KEY in st.session_state
    used = st.session_state.get(QUESTIONS_USED_KEY, 0)
    out_of_questions = used >= settings.max_questions_per_session
    if running:
        placeholder = "Wait for the current answer ..."
    elif out_of_questions:
        placeholder = "Question limit reached for this session"
    else:
        placeholder = "Ask about travel, limits, claims or approvals"
    question = st.chat_input(placeholder, disabled=running or out_of_questions)

    run_again = st.session_state.pop(RUN_AGAIN_KEY, None)
    if not question and run_again is not None and run_again < len(turns):
        question = turns[run_again].question
    else:
        run_again = None

    limit_notice = None
    if question and not running:
        limit_notice = check_question_allowed(
            used, settings.max_questions_per_session, daily_quota(settings.max_questions_per_day)
        )
        if limit_notice is None:
            st.session_state[QUESTIONS_USED_KEY] = used + 1
            if run_again is not None:
                turns.pop(run_again)
            start_run(question)
            # Redraw with the new question shown and the chat input disabled.
            st.rerun()

    for number, turn in enumerate(turns):
        with st.chat_message("user"):
            show_markdown(turn.question)
        with st.chat_message("assistant"):
            render_reply(turn, number, running)

    if running:
        with st.chat_message("user"):
            show_markdown(st.session_state[ACTIVE_KEY].question)
        with st.chat_message("assistant"):
            render_active_turn()

    if limit_notice:
        st.info(limit_notice)
    elif out_of_questions and not running:
        st.info(
            "This session has used all its questions. Earlier answers and the policies stay "
            "available."
        )

    render_policy_dialog()


if __name__ == "__main__":
    main()
