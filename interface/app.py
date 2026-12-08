"""Streamlit chat interface 

Run from the repository root:

    streamlit run interface/app.py
    or
    python -m streamlit run interface/app.py

"""
from __future__ import annotations

import base64
import html
import sys
import uuid
from pathlib import Path

# Make the repository root importable (Streamlit only adds interface/ to the path).
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from agent.graph import run_agent  # noqa: E402
from agent.state import MAX_ITERATIONS  # noqa: E402
from utils.logging import configure_logging, log_turn  # noqa: E402

st.set_page_config(
    page_title="PeopleThrive",
    page_icon=":material/eco:",
    layout="centered",
    initial_sidebar_state="expanded",
)

# =============================================================================
# Icons (inline SVG, no emojis)
# =============================================================================

# Agent mark
_AGENT_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#2E8B73"/><stop offset="1" stop-color="#14503F"/></linearGradient></defs>
<rect width="48" height="48" rx="14" fill="url(#g)"/>
<path d="M24 23.5C15.5 22.5 14.5 13 24 6.5C33.5 13 32.5 22.5 24 23.5Z" fill="#F6F4EF"/>
<path d="M24 22V12" stroke="#1F6F5C" stroke-width="1.6" stroke-linecap="round"/>
<path d="M11 40C11 32.5 16.5 28.5 24 28.5C31.5 28.5 37 32.5 37 40" fill="none"
 stroke="#F6F4EF" stroke-width="3" stroke-linecap="round"/>
</svg>"""


def _svg_img(svg: str, size: int, alt: str = "") -> str:
    data = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return (
        f'<img src="data:image/svg+xml;base64,{data}" width="{size}" height="{size}" '
        f'alt="{alt}" style="display:block;border-radius:{size // 3}px;">'
    )


AGENT_ICON_SMALL = _svg_img(_AGENT_SVG, 36, "PeopleThrive")
AGENT_ICON_LARGE = _svg_img(_AGENT_SVG, 68, "PeopleThrive")


# Style


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Manrope:wght@400;500;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stChatInput textarea, button {
    font-family: 'Manrope', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }

.block-container { max-width: 780px; padding-top: 2.2rem; padding-bottom: 7rem; }

/* ---- hero ---- */
.hero { text-align: center; margin: 3.2rem 0 2rem 0; }
.hero img { margin: 0 auto 1.1rem auto; box-shadow: 0 10px 28px rgba(20, 80, 63, .22); }
.hero h1 {
    font-family: 'Fraunces', Georgia, serif; font-weight: 600; font-size: 2.5rem;
    letter-spacing: -0.02em; margin: 0 0 .5rem 0; color: #17352D;
}
.hero p { color: #5B6760; font-size: 1.02rem; max-width: 30rem; margin: 0 auto; line-height: 1.55; }

.caps { display: grid; grid-template-columns: repeat(3, 1fr); gap: .8rem; margin-top: 2.2rem; }
.cap {
    border: 1px solid #DAD5C8; border-radius: 14px; padding: .95rem 1rem; background: #FBFAF6;
    text-align: left;
}
.cap b { display: block; font-size: .92rem; color: #17352D; margin-bottom: .25rem; }
.cap span { font-size: .82rem; color: #6A746D; line-height: 1.45; }
@media (max-width: 640px) { .caps { grid-template-columns: 1fr; } }

/* ---- chat ---- */
.user-row { display: flex; justify-content: flex-end; margin: 1.1rem 0 .4rem 0; }
.user-bubble {
    max-width: 82%; background: #DDE9E3; border: 1px solid #C7DAD0; color: #17352D;
    padding: .7rem 1rem; border-radius: 18px 18px 4px 18px; line-height: 1.55; font-size: .96rem;
}
.agent-name { font-weight: 600; font-size: .86rem; color: #17352D; margin: .15rem 0 .25rem 0; }
.agent-tag {
    display: inline-block; margin-left: .5rem; padding: .05rem .5rem; border-radius: 999px;
    font-size: .7rem; font-weight: 600; color: #8A5A12; background: #F6E9CE; vertical-align: middle;
}
.meta { color: #8A928C; font-size: .78rem; margin-top: -.3rem; }

/* ---- sidebar ---- */
[data-testid="stSidebar"] { border-right: 1px solid #DAD5C8; }
[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
.brand { display: flex; align-items: center; gap: .7rem; margin-bottom: 1.2rem; }
.brand .name { font-family: 'Fraunces', Georgia, serif; font-weight: 600; font-size: 1.25rem; color: #17352D; line-height: 1.1; }
.brand .sub { font-size: .74rem; color: #6A746D; }
.side-label {
    font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
    color: #7A837C; margin: 1.3rem 0 .45rem 0;
}
[data-testid="stSidebar"] .stButton > button {
    width: 100%; justify-content: flex-start; text-align: left; border-radius: 10px;
    border: 1px solid #D5D0C3; background: #F6F4EF; color: #24332D; font-size: .86rem;
    padding: .5rem .75rem; min-height: 0;
}
[data-testid="stSidebar"] .stButton > button:hover { border-color: #1F6F5C; color: #1F6F5C; background: #FFFFFF; }
.safety {
    border-left: 3px solid #C9A24A; background: #F3EBD6; border-radius: 4px 10px 10px 4px;
    padding: .7rem .85rem; font-size: .78rem; color: #5B4A1E; line-height: 1.5; margin-top: 1.3rem;
}

/* ---- input ---- */
[data-testid="stChatInput"] { border-radius: 16px; border: 1px solid #CFC9BA; background: #FFFFFF; }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# State and helpers

EXAMPLES = {
    "HR policy on overtime": "What does our policy say about reducing overtime?",
    "Department of a role": "Which department does a Sales Executive belong to?",
    "Support a lab technician": (
        "A Laboratory Technician in Research & Development, job level 1, monthly income 2400, "
        "works overtime, job satisfaction 2, no stock options, 2 years at the company, "
        "travels frequently. How can we support them?"
    ),
}

FALLBACK_ERROR = "Sorry, something went wrong. Please try again."


@st.cache_resource
def _setup_logging() -> bool:
    try:
        from helpers.settings import get_settings

        configure_logging(get_settings().LOG_LEVEL)
    except Exception:
        configure_logging("INFO")
    return True


_setup_logging()


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("thread_id", None)
    st.session_state.setdefault("waiting", False)
    st.session_state.setdefault("queued", None)


def _new_conversation() -> None:
    st.session_state.messages = []
    st.session_state.thread_id = None
    st.session_state.waiting = False
    st.session_state.queued = None


def _queue_example(text: str) -> None:
    """Sidebar example: start a fresh conversation with this question."""
    st.session_state.messages = []
    st.session_state.thread_id = None
    st.session_state.waiting = False
    st.session_state.queued = text


def _escape_math(text: str) -> str:
    """Streamlit renders $...$ as LaTeX; salaries like $2400 must stay plain text."""
    return text.replace("$", "\\$")


def render_message(msg: dict) -> None:
    if msg["role"] == "user":
        safe = html.escape(msg["content"]).replace("\n", "<br>")
        st.markdown(
            f'<div class="user-row"><div class="user-bubble">{safe}</div></div>',
            unsafe_allow_html=True,
        )
        return

    icon_col, body_col = st.columns([1, 11], gap="small")
    with icon_col:
        st.markdown(AGENT_ICON_SMALL, unsafe_allow_html=True)
    with body_col:
        tag = '<span class="agent-tag">needs your reply</span>' if msg.get("waiting") else ""
        st.markdown(f'<div class="agent-name">PeopleThrive{tag}</div>', unsafe_allow_html=True)
        st.markdown(_escape_math(msg["content"]))
        meta = msg.get("meta")
        if meta:
            st.markdown(f'<div class="meta">{html.escape(meta)}</div>', unsafe_allow_html=True)


def _meta_text(result: dict) -> str:
    if result.get("status") != "finished":
        return ""
    parts = []
    iterations = result.get("iterations")
    if isinstance(iterations, int) and iterations > 0:
        parts.append(f"iterations used: {iterations} of {MAX_ITERATIONS}")
    if result.get("limit_reached"):
        parts.append("iteration limit reached, so this answer may be incomplete")
    return " · ".join(parts)


def handle_turn(user_text: str) -> None:
    state = st.session_state
    user_msg = {"role": "user", "content": user_text}
    state.messages.append(user_msg)
    render_message(user_msg)

    if state.waiting and state.thread_id:
        is_reply = True
    else:
        state.thread_id = uuid.uuid4().hex
        is_reply = False

    with st.spinner("Working on it..."):
        try:
            result = run_agent(user_text=user_text, thread_id=state.thread_id, is_reply=is_reply)
        except Exception:
            result = {"status": "finished", "message": FALLBACK_ERROR, "iterations": 0, "limit_reached": False}

    if not isinstance(result, dict):
        result = {}
    status = result.get("status")
    message = result.get("message") or "I could not complete this request. Please try again."

    agent_msg = {
        "role": "agent",
        "content": message,
        "waiting": status == "waiting_for_user",
        "meta": _meta_text(result),
    }
    state.messages.append(agent_msg)
    render_message(agent_msg)

    try:
        log_turn(state.thread_id, user_text, result)
    except Exception:
        pass

    state.waiting = status == "waiting_for_user"


# =============================================================================
# Page
# =============================================================================

_init_state()

with st.sidebar:
    st.markdown(
        f'<div class="brand">{AGENT_ICON_SMALL}<div><div class="name">PeopleThrive</div>'
        f'<div class="sub">Attrition HR Assistant</div></div></div>',
        unsafe_allow_html=True,
    )
    st.button("New conversation", on_click=_new_conversation, key="new_chat")

    st.markdown('<div class="side-label">Try asking</div>', unsafe_allow_html=True)
    for label, text in EXAMPLES.items():
        st.button(label, on_click=_queue_example, args=(text,), key=f"ex_{label}")

    st.markdown(
        '<div class="safety"><b>Decision support only.</b> Risk estimates come from a model and '
        "must never be used for hiring, firing, promotion, pay or discipline decisions.</div>",
        unsafe_allow_html=True,
    )

typed = st.chat_input("Describe an employee situation or ask an HR question...")
prompt = st.session_state.queued or typed
st.session_state.queued = None

if not st.session_state.messages and not prompt:
    st.markdown(
        f"""
        <div class="hero">
          {AGENT_ICON_LARGE}
          <h1>PeopleThrive</h1>
          <p>Understand why people leave and what could help them stay. Ask in plain language;
             the assistant combines a prediction model, your HR documents and a knowledge graph.</p>
          <div class="caps">
            <div class="cap"><b>Risk estimates</b><span>Attrition risk, what-if scenarios and ranked retention levers.</span></div>
            <div class="cap"><b>HR documents</b><span>Policies and guidelines, answered with their sources.</span></div>
            <div class="cap"><b>HR knowledge graph</b><span>Roles, departments and the resources linked to each retention factor.</span></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

for message in st.session_state.messages:
    render_message(message)

if prompt:
    handle_turn(prompt.strip())