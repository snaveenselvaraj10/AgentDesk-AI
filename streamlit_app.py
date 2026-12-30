"""Run with python -m streamlit run streamlit_app.py."""
import re
from concurrent.futures import wait

import streamlit as st

from ui_backend import DeskSession, DeskWorker, model_configured

st.set_page_config(page_title="AgentDesk AI", page_icon=":material/support_agent:", layout="wide")


@st.cache_resource(on_release=lambda worker: worker.close(), show_spinner=False)
def get_worker():
    return DeskWorker()


def wait_for_job():
    job, message = st.session_state.job
    with st.spinner(message, show_time=True):
        detail = st.empty()
        previous = ""
        try:
            while not wait([job], timeout=0.35).done:
                progress = st.session_state.desk.progress
                if progress and progress != previous:
                    detail.caption(progress)
                    previous = progress
            job.result()
        except Exception:
            st.error("The local operation failed. Check ticket status before retrying.")
        finally:
            detail.empty()
            if job.done():
                del st.session_state.job


if "desk" not in st.session_state:
    st.session_state.desk = DeskSession()
if "job" in st.session_state:
    wait_for_job()
desk = st.session_state.desk
revision = desk.revision


def submit(action, value=None, *, model=False):
    message = {
        "chat": "Processing request…",
        "refresh": "Loading local tickets…",
        "reset": "Clearing conversation…",
        "review": "Preparing ticket review…",
    }.get(action, "Processing ticket decision…")
    desk.progress = ""
    try:
        future = get_worker().submit(desk.apply, revision, action, value, model)
    except RuntimeError:
        st.error("The local worker is stopping. No request was queued. Reload the page to retry.")
        st.stop()
    st.session_state.job = (future, message)
    st.rerun()


def workflow_graph(events):
    """Map observed completions onto the ADK sequence, including its parallel stage."""
    stages = []
    branches = []
    for _, label in events:
        if label.startswith("Intent router ->") or label == "Intent router complete":
            stages.append([("Intent router", "#EAF1FF")])
        elif label == "Coordinator complete":
            stages.append([("Coordinator", "#EAF1FF")])
        elif label in {"Knowledge complete", "Diagnostic complete"}:
            if not branches:
                stages.append(branches)
            branches.append((label.removesuffix(" complete"), "#DBF4F1"))
        elif match := re.fullmatch(r"Resolution iteration (\d+)", label):
            stages.append([(f"Resolution {match[1]}", "#EAF1FF")])
        elif match := re.fullmatch(r"Validation: (APPROVED|REJECTED|UNKNOWN) \(iteration (\d+)\)", label):
            color = "#D8F5E5" if match[1] == "APPROVED" else "#FFEACA"
            stages.append([(f"Validation {match[2]} · {match[1]}", color)])
        elif label == "Request failed":
            stages.append([("Request failed", "#FFE1E1")])
    if len(stages) < 2:
        return None
    # Only fixed names and numeric iteration IDs go into DOT.
    lines = [
        'digraph { graph [bgcolor="transparent", ranksep=0.26, nodesep=0.20]',
        'node [shape=box, style="rounded,filled", color="#CEDBEA", fontcolor="#172D49", '
        'fontname="Arial", fontsize=12, width=1.35, height=0.38]',
        'edge [color="#6F8AA7", arrowsize=0.65]',
    ]
    parents = []
    for i, stage in enumerate(stages):
        children = []
        for j, (title, color) in enumerate(stage):
            node = f"n{i}_{j}"
            lines.append(f'{node} [label="{title}", fillcolor="{color}"]')
            lines.extend(f"{parent} -> {node}" for parent in parents)
            children.append(node)
        parents = children
    return "\n".join(lines + ["}"])


def event_style(label):
    if label.startswith("Validation: APPROVED"):
        return "green", "verified"
    if label.startswith("Validation:"):
        return "orange", "warning"
    if "failed" in label or "failure" in label or "timeout" in label:
        return "red", "error"
    if label.startswith("MCP ·"):
        return "violet", "build"
    if label.startswith("Intent router"):
        return "blue", "alt_route"
    if " -> " in label:
        return "blue", "play_arrow"
    if label.startswith("Resolution iteration"):
        return "blue", "edit_note"
    return "green", "check_circle"


def event_list(events):
    for elapsed, label in events:
        color, icon = event_style(label)
        # Markdown wraps on small screens, unlike a badge or table cell.
        st.markdown(
            f":{color}[:material/{icon}:]  :gray[+{elapsed:.2f}s]  {label}",
            width="stretch", wrap=True,
        )


def evidence(articles):
    st.caption("Lower cosine distance means a closer match. Results may include uncited articles.")
    for article in articles:
        meta = article["metadata"]
        with st.expander(f"{meta['kb_id']}  ·  Distance {article['distance']:.3f}",
                         icon=":material/article:"):
            if meta.get("source"):
                st.text(meta["source"])
            st.text(article["content"])


def timeline(turn):
    graph = workflow_graph(turn.events)
    if not turn.events and not turn.articles:
        st.caption("No agent or tool events for this turn.")
        return
    if not graph and not turn.articles:
        event_list(turn.events)
        return
    names = ["Timeline"]
    if graph:
        names.append("Workflow")
    if turn.articles:
        names.append("Evidence")
    tabs = dict(zip(names, st.tabs(names)))
    with tabs["Timeline"]:
        event_list(turn.events)
    if graph:
        with tabs["Workflow"]:
            st.graphviz_chart(graph, width="stretch", alt="Recorded agent stages for this request")
            st.caption("Only observed agent stages are shown. Side-by-side agents run in parallel.")
    if turn.articles:
        with tabs["Evidence"]:
            evidence(turn.articles)


def approval():
    pending = desk.pending
    if not pending:
        return
    with st.container(border=True):
        if pending["phase"] != "awaiting_confirmation":
            st.info("Continue the ticket conversation in Support chat or cancel it here.")
            if st.button("Cancel ticket request", key=f"cancel-{revision}"):
                submit("chat", "cancel")
            return
        st.badge("Awaiting your approval", color="orange")
        st.subheader("Create ticket" if pending["action"] == "create" else "Update ticket")
        for field in ("ticket_id", "summary", "description", "status", "priority"):
            if pending.get(field):
                st.text(f"{field.replace('_', ' ').title()}: {pending[field]}")
        with st.container(horizontal=True):
            if st.button("Approve", type="primary", key=f"approve-{revision}", icon=":material/check:"):
                submit("approve")
            if st.button("Reject", key=f"reject-{revision}", icon=":material/close:"):
                submit("reject")


def support():
    st.title("Support chat")
    st.caption("Ask about IT procedures, check a service or paste a ticket ID.")
    chat, activity = st.columns([6, 5], gap="medium")
    with chat:
        if not desk.history:
            with st.container(border=True):
                st.subheader("How can we help?")
                st.write("Try a simulated check or browse the shared ticket queue.")
                with st.container(horizontal=True):
                    for prompt, icon in (("Check VPN status", "vpn_key"), ("Show my tickets", "confirmation_number")):
                        if st.button(prompt, icon=f":material/{icon}:", disabled=bool(desk.pending)):
                            submit("chat", prompt)
        if desk.history:
            with st.container(height=380, border=False, autoscroll=True):
                for turn in desk.history:
                    with st.chat_message("user", avatar=":material/person:"):
                        st.text(turn.question)
                    with st.chat_message("assistant", avatar=":material/support_agent:"):
                        # Keep HTML disabled and avoid loading remote Markdown images.
                        st.markdown(turn.answer.replace("![", r"\!["), anchors=False, wrap=True)
        approval()
        awaiting = desk.pending and desk.pending["phase"] == "awaiting_confirmation"
        prompt = st.chat_input(
            "Describe an issue or ask about a ticket", key=f"message-{revision}",
            disabled=bool(awaiting), max_chars=2000,
        )
        if prompt and prompt.strip():
            if prompt.strip().lower() == "reset":
                submit("reset")
            submit("chat", prompt, model=enabled)
    with activity, st.container(border=True):
        st.subheader(":material/account_tree: Execution trace")
        if desk.history:
            index = st.selectbox(
                "Request", range(len(desk.history)), index=len(desk.history) - 1,
                format_func=lambda n: f"Request {n+1} of {len(desk.history)}",
                label_visibility="collapsed",
                key=f"trace-{revision}",
            )
            st.text(desk.history[index].question)
            timeline(desk.history[index])
        else:
            st.caption("Agent events, tool timings and validation appear here after a request.")


def dashboard():
    st.title("Ticket dashboard")
    st.caption("Shared simulation · up to 100 most recent tickets")
    if desk.tickets is None and desk.dashboard_trace is None:
        submit("refresh")
    if st.button("Refresh tickets", icon=":material/refresh:"):
        submit("refresh")
    if desk.dashboard_trace:
        event_list(desk.dashboard_trace.events)
    if desk.pending:
        approval()
    elif desk.history and desk.history[-1].question.startswith(("Approve ticket", "Reject ticket")):
        st.text(desk.history[-1].answer)
    tickets = desk.tickets or []
    if desk.tickets is None:
        st.warning("Tickets could not be loaded. Try refreshing.")
    else:
        active = [t for t in tickets if t["status"] not in ("closed", "resolved")]
        cards = st.columns(3)
        cards[0].metric("Active", len(active), border=True)
        cards[1].metric("Critical active", sum(t["priority"] == "critical" for t in active), border=True)
        cards[2].metric("Resolved or closed", len(tickets) - len(active), border=True)

    queue, editor = st.columns([3, 2], gap="medium")
    with queue:
        st.subheader("Recent tickets")
        if tickets:
            st.dataframe(
                [{k: t[k] for k in ("summary", "status", "priority", "ticket_id")} for t in tickets],
                hide_index=True, width="stretch",
            )
        else:
            st.caption("No tickets to display.")
    if desk.pending:
        return
    priorities = ["low", "medium", "high", "critical"]
    statuses = ["open", "in_progress", "pending", "resolved", "closed"]
    with editor, st.container(border=True):
        mode = st.radio("Ticket action", ["Create", "Update"], horizontal=True)
        if mode == "Create":
            with st.form(f"create-{revision}"):
                summary = st.text_input("Summary", max_chars=120).strip()
                description = st.text_area("Description", max_chars=2000).strip()
                priority = st.selectbox("Priority", priorities, index=1)
                if st.form_submit_button("Review creation", type="primary"):
                    if summary and description:
                        submit("review", dict(action="create", summary=summary,
                                              description=description, priority=priority))
                    else:
                        st.warning("Enter a summary and description.")
        elif tickets:
            by_id = {t["ticket_id"]: t for t in tickets}
            ticket_id = st.selectbox("Ticket", list(by_id),
                format_func=lambda key: f"{by_id[key]['summary']} · {key[-8:]}")
            ticket = by_id[ticket_id]
            st.text(ticket_id)
            st.text(ticket["description"])
            with st.form(f"update-{ticket_id}-{revision}"):
                changes = {}
                for field, choices in (("status", statuses), ("priority", priorities)):
                    selected = st.selectbox(field.title(), choices, index=choices.index(ticket[field]))
                    if selected != ticket[field]:
                        changes[field] = selected
                if st.form_submit_button("Review update", type="primary"):
                    if changes:
                        submit("review", dict(action="update", ticket_id=ticket_id, **changes))
                    else:
                        st.info("Change the status or priority first.")
        else:
            st.caption("Create a ticket to start.")


with st.sidebar:
    st.header(":material/support_agent: AgentDesk AI")
    st.caption("Simulated IT service desk")
    pages = {"Support chat": ":material/forum: Support chat", "Tickets": ":material/confirmation_number: Tickets"}
    page = st.radio("Workspace", list(pages), format_func=pages.get, width="stretch")
    if desk.pending:
        st.badge("Ticket review pending", color="orange", icon=":material/pending_actions:")
    st.space("small")
    enabled = st.toggle("Enable Gemini", disabled=not model_configured(),
                        help="Confirm free-tier access and available quota before enabling.")
    if enabled:
        st.badge("Gemini enabled", color="blue", icon=":material/cloud:")
    else:
        st.badge("Local mode", color="green", icon=":material/computer:")
        st.caption("Tickets and simulated checks are available.")
    if not model_configured():
        st.caption("Gemini requires server configuration.")
    st.divider()
    if st.button("Reset conversation", key=f"reset-{revision}", icon=":material/restart_alt:",
                 width="stretch", help="Clear chat and pending approvals. Keep tickets and the last ticket reference."):
        submit("reset")
    st.caption(":material/lock: Use fictional data. Never share passwords, OTPs or confidential information.")

if page == "Support chat":
    support()
else:
    dashboard()
