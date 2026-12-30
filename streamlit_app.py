"""Run with python -m streamlit run streamlit_app.py."""
import re
from collections import Counter
from concurrent.futures import wait

import streamlit as st

from ui_backend import DeskSession, DeskWorker, model_configured

st.set_page_config(page_title="AgentDesk AI", page_icon=":material/support_agent:", layout="wide")

# Only style native widgets. No messages, ticket fields or tool output enter CSS.
st.html("""
<style>
.st-key-navigation label:has(input[type="radio"]) {
    padding: .72rem 1rem; border-radius: .65rem; margin: .15rem 0; width: 100%;
}
.st-key-navigation label:hover {background: #203458}
.st-key-navigation label:has(input:checked) {background: #254B8D; box-shadow: inset 3px 0 #44DBF2}
.st-key-navigation label:focus-within {outline: 2px solid #44DBF2}
.st-key-brand h2, h1 {letter-spacing: -.035em}
.st-key-brand [data-testid="stIconMaterial"] {color: #56E7FA}
.st-key-activity, .st-key-review, .st-key-editor, .st-key-queue, .st-key-status,
.st-key-priority, .st-key-actions {background: #ffffff0e; box-shadow: 0 4px 14px #10245509}
.st-key-metrics [data-testid="stHorizontalBlock"] {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
}
.st-key-metrics [data-testid="stHorizontalBlock"] > * {width: 100%; min-width: 0}
@media (max-width: 1150px) {
    .st-key-metrics [data-testid="stHorizontalBlock"] {grid-template-columns: repeat(2, minmax(0, 1fr))}
    .st-key-metrics [class*="st-key-kpi-"] {padding: .8rem}
}
.st-key-welcome, [class*="st-key-kpi-"] {
    border-radius: 1rem; color: white; padding: 1.15rem; overflow: hidden;
    background: radial-gradient(circle at 98% 0%, #ffffff18 0 23%, transparent 23.5% 32%, #ffffff10 32.5% 42%, transparent 42.5%),
                linear-gradient(118deg, var(--start,#122958), var(--end,#4348BD));
}
.st-key-welcome {padding: 1.65rem}
.st-key-welcome :is(h3,p), [class*="st-key-kpi-"] [data-testid="stMetric"] * {color: white}
.st-key-kpi-blue {--start:#194CBE; --end:#3472F2}
.st-key-kpi-purple {--start:#5834B6; --end:#8450DD}
.st-key-kpi-cyan {--start:#07597D; --end:#0089A4}
.st-key-kpi-green {--start:#065F57; --end:#038461}
[class*="st-key-kpi-"] [data-testid="stMetricValue"] {font-weight: 700}
.st-key-review [class*="st-key-approve-"] button {background:#087859; border-color:#087859; color:white}
.st-key-review [class*="st-key-reject-"] button {background:#B52B4D; border-color:#B52B4D; color:white}
.st-key-review button:hover {filter:brightness(1.12)}
[data-testid="stChatMessage"] {border-radius: 1rem; padding: 1.1rem}
[data-testid="stChatMessageAvatarUser"] {background:#295DD9; color:white}
[data-testid="stChatMessageAvatarAssistant"] {background:#7445CF; color:white}
</style>
""")

AGENT_COLORS = {
    "Intent router": "#233A72", "Coordinator": "#275FDB",
    "Knowledge": "#7541C5", "Diagnostic": "#007D9B", "Resolution": "#504AC5",
    "APPROVED": "#07805D", "REJECTED": "#BD3154", "UNKNOWN": "#9F5A14",
}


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
            stages.append([("Intent router", AGENT_COLORS["Intent router"])])
        elif label == "Coordinator complete":
            stages.append([("Coordinator", AGENT_COLORS["Coordinator"])])
        elif label in {"Knowledge complete", "Diagnostic complete"}:
            if not branches:
                stages.append(branches)
            agent = label.removesuffix(" complete")
            branches.append((agent, AGENT_COLORS[agent]))
        elif match := re.fullmatch(r"Resolution iteration (\d+)", label):
            stages.append([(f"Resolution {match[1]}", AGENT_COLORS["Resolution"])])
        elif match := re.fullmatch(r"Validation: (APPROVED|REJECTED|UNKNOWN) \(iteration (\d+)\)", label):
            stages.append([(f"Validation {match[2]} · {match[1]}", AGENT_COLORS[match[1]])])
        elif label == "Request failed":
            stages.append([("Request failed", "#BD3154")])
    if len(stages) < 2:
        return None
    # Only fixed names and numeric iteration IDs go into DOT.
    lines = [
        'digraph { graph [bgcolor="transparent", ranksep=0.26, nodesep=0.20]',
        'node [shape=box, style="rounded,filled", color="transparent", fontcolor="white", '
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
    if label.startswith("Validation: REJECTED"):
        return "red", "cancel"
    if label.startswith("Validation:"):
        return "orange", "warning"
    if "failed" in label or "failure" in label or "timeout" in label:
        return "red", "error"
    if label.startswith("MCP ·"):
        if label.endswith(" · empty"):
            return "orange", "search_off"
        if "simulated" in label:
            return "blue", "science"
        return "green", "build"
    if label == "Knowledge complete":
        return "violet", "menu_book"
    if label == "Diagnostic complete":
        return "blue", "biotech"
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
        highlight = label.startswith(("MCP ·", "Validation:"))
        text = f":{color}[{label}]" if highlight else label
        st.markdown(f":{color}[:material/{icon}:]  :gray[+{elapsed:.2f}s]  {text}",
                    width="stretch", wrap=True)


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
    with st.container(border=True, key="review"):
        if pending["phase"] != "awaiting_confirmation":
            st.info("Continue the ticket conversation in Support chat or cancel it here.")
            if st.button("Cancel ticket request", key=f"cancel-{revision}"):
                submit("chat", "cancel")
            return
        st.badge("Awaiting your approval", color="orange", icon=":material/pending_actions:")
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
            with st.container(key="welcome"):
                st.markdown(":material/support_agent: **IT SUPPORT**")
                st.subheader("How can we help?", anchor=False)
                st.write("Describe an issue or manage a ticket. Keep passwords and personal details out of chat.")
            with st.container(border=True, key="actions"):
                st.markdown("**Quick actions**")
                with st.container(horizontal=True):
                    for prompt, icon in (("Check VPN status", "vpn_key"), ("Show my tickets", "confirmation_number"),
                                         ("Create a ticket", "add_circle")):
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
    with activity, st.container(border=True, key="activity"):
        st.subheader(":violet[:material/account_tree:] Execution trace", anchor=False)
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
            st.caption("Your next request will appear here.")
            st.markdown(":blue[:material/route:] **Workflow**  \nAgent stages and review passes")
            st.markdown(":violet[:material/build:] **Tools**  \nMCP results and execution times")
            st.markdown(":green[:material/menu_book:] **Evidence**  \nRetrieved knowledge base articles")


def ticket_overview(tickets):
    """Summarize only the shared ticket snapshot returned by MCP."""
    statuses = Counter(t["status"] for t in tickets)
    active = [t for t in tickets if t["status"] not in {"resolved", "closed"}]
    metrics = [
        ("blue", "confirmation_number", "Total tickets", len(tickets)),
        ("purple", "pending_actions", "Active", len(active)),
        ("cyan", "priority_high", "Critical active", sum(t["priority"] == "critical" for t in active)),
        ("green", "task_alt", "Finished", len(tickets) - len(active)),
    ]
    with st.container(key="metrics"):
        for column, (color, icon, title, value) in zip(st.columns(4), metrics):
            with column, st.container(key=f"kpi-{color}"):
                st.metric(title, value, icon=f":material/{icon}:")
    if not tickets:
        return

    left, right = st.columns([6, 5])
    with left, st.container(border=True, key="status"):
        st.subheader(":blue[:material/bar_chart:] Ticket status", anchor=False)
        palette = {"open": "#3874F3", "in_progress": "#8052DE", "pending": "#06A8C2",
                   "resolved": "#0BA67A", "closed": "#7186AC"}
        rows = [{"Status": f"{key.replace('_', ' ').capitalize()}  ·  {statuses[key]}",
                 "Count": statuses[key], "Color": color}
                for key, color in palette.items()]
        st.vega_lite_chart(spec={
            "data": {"values": rows},
            "encoding": {
                "y": {"field": "Status", "type": "nominal", "sort": None,
                      "axis": {"title": None, "domain": False, "ticks": False, "labelPadding": 10}},
                "x": {"field": "Count", "type": "quantitative", "axis": None,
                      "scale": {"domain": [0, max(statuses.values())]}},
                "color": {"field": "Color", "type": "nominal", "scale": None},
                "tooltip": [{"field": "Status"}, {"field": "Count"}],
            },
            "mark": {"type": "bar", "cornerRadiusEnd": 6, "size": 15},
        }, width="stretch", height=178, alt="Ticket counts by status")

    with right, st.container(border=True, key="priority"):
        st.subheader(":violet[:material/donut_large:] Priority mix", anchor=False)
        priorities = Counter(t["priority"] for t in tickets)
        rows = [{"Priority": f"{key.title()}  ·  {priorities[key]}", "Count": priorities[key]}
                for key in ("critical", "high", "medium", "low")]
        st.vega_lite_chart(spec={
            "data": {"values": rows},
            "mark": {"type": "arc", "innerRadius": {"expr": "min(width, height) * 0.31"},
                     "padAngle": 0.02, "cornerRadius": 3},
            "encoding": {
                "theta": {"field": "Count", "type": "quantitative"},
                "color": {"field": "Priority", "type": "nominal", "sort": None,
                          "scale": {"range": ["#EC5475", "#8756E4", "#3874F3", "#0BAAB9"]},
                          "legend": {"title": None, "symbolType": "circle", "rowPadding": 9}},
                "tooltip": [{"field": "Priority"}],
            },
        }, width="stretch", height=178, alt="Ticket counts by priority")


def dashboard():
    if desk.tickets is None and desk.dashboard_trace is None:
        submit("refresh")
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.title("Ticket dashboard", width="content")
        if st.button("Refresh tickets", icon=":material/refresh:"):
            submit("refresh")
    st.caption("Shared simulation · counts reflect the latest snapshot of up to 100 tickets.")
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
        ticket_overview(tickets)

    queue, editor = st.columns([6, 5])
    with queue, st.container(border=True, key="queue"):
        st.subheader(":blue[:material/list_alt:] Recent tickets", anchor=False)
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
    with editor, st.container(border=True, key="editor"):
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
    with st.container(key="brand", gap=None):
        st.header(":material/support_agent: AgentDesk AI", anchor=False)
        st.caption("Simulated IT service desk")
    st.space("small")
    pages = {"Support chat": ":material/forum: Support chat", "Tickets": ":material/confirmation_number: Tickets"}
    with st.container(key="navigation"):
        st.caption("WORKSPACE")
        page = st.radio("Workspace", list(pages), format_func=pages.get, width="stretch",
                        label_visibility="collapsed")
    if desk.pending:
        st.badge("Ticket review pending", color="orange", icon=":material/pending_actions:")
    st.space("small")
    st.caption("ASSISTANT MODE")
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
    st.caption(":material/contrast: Change theme in Settings from the top-right menu.")

if page == "Support chat":
    support()
else:
    dashboard()

st.divider()
st.caption(
    "**AgentDesk AI** · © 2026 Naveen. All Rights Reserved for Naveen’s original contributions. "
    "Third-party materials retain their own licenses."
)
