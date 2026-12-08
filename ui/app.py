from __future__ import annotations

import os
import time
import html
import base64
from typing import Any
from uuid import uuid4

import streamlit as st
import streamlit.components.v1 as components

from api_client import APIError, RAGNexusAPI

BOT_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
  <defs>
    <radialGradient id="head" cx="35%" cy="25%" r="85%">
      <stop offset="0" stop-color="#A5B4FC"/>
      <stop offset=".55" stop-color="#6366F1"/>
      <stop offset="1" stop-color="#3730A3"/>
    </radialGradient>
    <radialGradient id="ear" cx="35%" cy="30%" r="80%">
      <stop offset="0" stop-color="#818CF8"/>
      <stop offset="1" stop-color="#312E81"/>
    </radialGradient>
    <linearGradient id="visor" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#1E1B4B"/>
      <stop offset="1" stop-color="#0B0A24"/>
    </linearGradient>
    <radialGradient id="eye" cx="50%" cy="40%" r="60%">
      <stop offset="0" stop-color="#ECFEFF"/>
      <stop offset="1" stop-color="#22D3EE"/>
    </radialGradient>
    <radialGradient id="ball" cx="35%" cy="30%" r="70%">
      <stop offset="0" stop-color="#FDE68A"/>
      <stop offset="1" stop-color="#F59E0B"/>
    </radialGradient>
  </defs>

  <!-- ground shadow -->
  <ellipse cx="64" cy="119" rx="34" ry="6" fill="#000" opacity=".25"/>

  <!-- antenna -->
  <rect x="61" y="16" width="6" height="18" rx="3" fill="#4338CA"/>
  <circle cx="64" cy="12" r="7" fill="url(#ball)"/>
  <circle cx="61.5" cy="9.5" r="2" fill="#fff" opacity=".8"/>

  <!-- ears -->
  <rect x="6" y="58" width="16" height="30" rx="8" fill="url(#ear)"/>
  <rect x="106" y="58" width="16" height="30" rx="8" fill="url(#ear)"/>

  <!-- head -->
  <rect x="18" y="30" width="92" height="82" rx="28" fill="url(#head)"/>
  <ellipse cx="48" cy="42" rx="26" ry="7" fill="#fff" opacity=".28"
           transform="rotate(-12 48 42)"/>

  <!-- visor -->
  <rect x="29" y="52" width="70" height="42" rx="19" fill="url(#visor)"/>

  <!-- eyes -->
  <circle cx="50" cy="71" r="8.5" fill="url(#eye)"/>
  <circle cx="78" cy="71" r="8.5" fill="url(#eye)"/>
  <circle cx="47.5" cy="68.5" r="2.2" fill="#fff"/>
  <circle cx="75.5" cy="68.5" r="2.2" fill="#fff"/>

  <!-- smile -->
  <path d="M55 84 Q64 91 73 84" fill="none" stroke="#22D3EE"
        stroke-width="3" stroke-linecap="round"/>
</svg>
""".strip()

LOGO_SRC = "data:image/svg+xml;base64," + base64.b64encode(BOT_SVG.encode()).decode()

# ---------------------------------------------------------------------
# Page configuration and dark visual system
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="RAGNexus | Knowledge Assistant",
    page_icon=LOGO_SRC,
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
    }

    .stApp {
        background:
            radial-gradient(circle at 50% -15%, rgba(76, 110, 245, .16), transparent 38%),
            #0b0f19;
        color: #e8edf7;
    }

    /* Keep app content below Streamlit's own header/Deploy toolbar. */
    [data-testid="stHeader"] {
        background: rgba(11, 15, 25, .96);
        min-height: 3.25rem;
        z-index: 1000;
    }

    [data-testid="stToolbar"] {
        z-index: 1001;
    }

    .block-container,
    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 1480px;
        /* Streamlit Cloud can overlay the top-right area with its Deploy control. */
        padding-top: 5.25rem !important;
        padding-bottom: 2.5rem;
    }

    @media (max-width: 768px) {
        .block-container,
        [data-testid="stAppViewContainer"] .main .block-container {
            padding-top: 4.25rem !important;
            padding-left: 1rem;
            padding-right: 1rem;
        }
    }

    [data-testid="stSidebar"] {
        background: #0e1422;
        border-right: 1px solid rgba(148, 163, 184, .14);
    }

    [data-testid="stSidebar"] .block-container {
        padding-top: 1.4rem;
    }

    .rn-brand {
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -.04em;
        color: #f8fafc;
    }

    .rn-muted {
        color: #94a3b8;
        font-size: .9rem;
    }

    [data-testid="stVerticalBlockBorderWrapper"]:has(.rn-auth-marker) {
        max-width: 540px;
        margin: 5vh auto 0 auto;
        padding: 1.8rem 2rem 1.5rem 2rem;
        background: linear-gradient(145deg, rgba(23, 32, 52, .98), rgba(15, 22, 37, .98));
        border: 1px solid rgba(148, 163, 184, .20);
        border-radius: 24px;
        box-shadow: 0 24px 80px rgba(0, 0, 0, .38);
    }

    .rn-auth-marker { display: none; }

    .rn-auth-logo {
        width: 58px;
        height: 58px;
        display: flex;
        align-items: center;
        justify-content: center;
        margin: 0 auto 1rem auto;
        border-radius: 18px;
        background: linear-gradient(135deg, #6366f1, #06b6d4);
        font-size: 1.8rem;
        box-shadow: 0 10px 30px rgba(79, 70, 229, .28);
    }

    .rn-auth-title {
        text-align: center;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -.045em;
        color: #f8fafc;
        margin-bottom: .2rem;
    }

    .rn-auth-subtitle {
        text-align: center;
        color: #9caec5;
        margin-bottom: 1.5rem;
    }

    .rn-section-title {
        font-size: 1.35rem;
        font-weight: 750;
        letter-spacing: -.025em;
        color: #f1f5f9;
    }

    .rn-chat-welcome {
        text-align: center;
        padding: 12vh 1rem 5vh 1rem;
    }

    .rn-chat-welcome h1 {
        font-size: clamp(2rem, 4vw, 3.2rem);
        letter-spacing: -.055em;
        font-weight: 800;
        color: #f8fafc;
    }

    .rn-chat-welcome p {
        color: #94a3b8;
        font-size: 1.05rem;
    }

    .rn-panel {
        background: rgba(20, 29, 47, .72);
        border: 1px solid rgba(148, 163, 184, .16);
        border-radius: 16px;
        padding: 1rem 1.15rem;
    }

    .rn-doc-row {
        padding: .85rem 1rem;
        border: 1px solid rgba(148, 163, 184, .14);
        border-radius: 12px;
        background: rgba(15, 23, 42, .58);
        margin-bottom: .55rem;
    }

    div[data-testid="stChatMessage"] {
        background: rgba(20, 29, 47, .55);
        border: 1px solid rgba(148, 163, 184, .13);
        border-radius: 16px;
        padding: .9rem 1rem;
    }

    .stButton > button {
        border-radius: 10px;
        min-height: 2.65rem;
        font-weight: 650;
    }

    .stTextInput input, .stTextArea textarea {
        border-radius: 10px;
    }

    [data-testid="stMetric"] {
        background: rgba(20, 29, 47, .72);
        border: 1px solid rgba(148, 163, 184, .14);
        border-radius: 13px;
        padding: .8rem 1rem;
    }

    .rn-pipeline-badge {
        display: inline-flex;
        align-items: center;
        border-radius: 999px;
        padding: 2px 8px;
        margin: 2px 0 5px 0;
        font-size: 10px;
        font-weight: 750;
        letter-spacing: .06em;
        color: #dbeafe;
        background: rgba(59, 130, 246, .18);
        border: 1px solid rgba(96, 165, 250, .35);
    }
    .rn-pipeline-badge.agentic {
        color: #ede9fe;
        background: rgba(139, 92, 246, .18);
        border-color: rgba(167, 139, 250, .35);
    }
    .rn-metrics-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 7px;
        margin: 5px 0 8px 0;
    }
    .rn-metric-tile {
        min-width: 0;
        padding: 7px 9px;
        border: 1px solid rgba(148, 163, 184, .14);
        border-radius: 9px;
        background: rgba(20, 29, 47, .58);
    }
    .rn-metric-label {
        color: #94a3b8;
        font-size: 10px;
        line-height: 1.25;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .rn-metric-value {
        color: #e8edf7;
        font-size: 14px;
        line-height: 1.35;
        font-weight: 700;
        overflow-wrap: anywhere;
    }
    .rn-metric-meta {
        color: #94a3b8;
        font-size: 10px;
        line-height: 1.4;
        margin-top: 5px;
    }
    [data-testid="stChatInput"] {
        z-index: 1002;
    }
    [data-testid="stChatInput"] textarea {
        border-radius: 14px;
        line-height: 1.45;
    }
    @media (max-width: 700px) {
        .rn-metrics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }

    /* Streamlit dims the previous page while a rerun is in flight, which made the
       login card (and the previous page) linger as a translucent ghost. Keep
       stale elements fully opaque and instantly replaceable instead. */
    [data-stale="true"],
    [data-testid="stAppViewContainer"] [data-stale="true"] {
        opacity: 1 !important;
        transition: none !important;
    }
    div[data-testid="stChatMessage"] { animation: rn-fade-in .18s ease-out; }
    @keyframes rn-fade-in { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }
    .rn-signing-in { text-align: center; padding: 28vh 1rem 0 1rem; color: #94a3b8; font-size: 1.05rem; }

    #MainMenu, footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Session state and API client
# ---------------------------------------------------------------------
def init_state() -> None:
    defaults = {
        "api_base": os.getenv("RAGNEXUS_API_URL", "http://127.0.0.1:8000/api/v1"),
        "token": None,
        "user": None,
        "workspaces": [],
        "workspace_id": None,
        "documents": [],
        "session_id": None,
        "messages": [],
        "last_chat_meta": None,
        "page": "Chat",
        "auth_mode": "Login",
        "chat_visibility": "private",
        "document_scope": "workspace",
        "selected_document_ids": [],
        "history_search": "",
        "profile_loaded": False,
        "pending_chat_request_id": None,
        "pending_chat_query": None,
        "inflight_request": None,
        "auth_notice": None,
        "auth_prefill_email": "",
        "history_cache": None,
        "show_all_messages": False,
        "scroll_to_bottom": False,
        "documents_fetched_at": 0.0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


def chat_request_timeout() -> int:
    try:
        configured = int(os.getenv("RAGNEXUS_CHAT_TIMEOUT_SECONDS", "600"))
    except (TypeError, ValueError):
        configured = 600
    return max(120, min(configured, 1800))


def api() -> RAGNexusAPI:
    client = st.session_state.get("_api_client")
    if client is None or client.base_url != st.session_state.api_base.rstrip("/"):
        client = RAGNexusAPI(st.session_state.api_base, st.session_state.token)
        st.session_state._api_client = client
    else:
        client.set_token(st.session_state.token)
    return client


def reset_chat() -> None:
    st.session_state.session_id = None
    st.session_state.messages = []
    st.session_state.last_chat_meta = None
    st.session_state.pending_chat_request_id = None
    st.session_state.pending_chat_query = None
    st.session_state.inflight_request = None
    st.session_state.show_all_messages = False


def clear_auth() -> None:
    st.session_state.token = None
    st.session_state.user = None
    st.session_state.workspaces = []
    st.session_state.workspace_id = None
    st.session_state.documents = []
    st.session_state.history_cache = None
    reset_chat()


def show_api_error(exc: APIError) -> None:
    if exc.status_code == 401:
        clear_auth()
        st.error("Your session has expired. Please sign in again.")
        st.rerun()
    st.error(
        f"Request failed{f' ({exc.status_code})' if exc.status_code else ''}: {exc}"
    )


def refresh_documents() -> None:
    workspace_id = st.session_state.workspace_id
    st.session_state.documents = (
        api().documents(workspace_id) if workspace_id else []
    ) or []
    st.session_state.documents_fetched_at = time.time()


HISTORY_TTL_SECONDS = 30
SIDEBAR_HISTORY_LIMIT = 20


def invalidate_history_cache() -> None:
    st.session_state.history_cache = None


def cached_chat_sessions(workspace_id: str, search: str) -> list[dict[str, Any]]:
    """Sidebar conversation list, cached so ordinary reruns do not hit the API.

    The list was previously fetched on every Streamlit rerun (each click or
    keystroke), which was a major source of UI lag. It is now refreshed after
    chat/rename/delete actions or when the short TTL expires.
    """
    cache = st.session_state.get("history_cache")
    key = (str(workspace_id), (search or "").strip())
    if (
        cache
        and cache.get("key") == key
        and time.time() - cache.get("at", 0) < HISTORY_TTL_SECONDS
    ):
        return cache["rows"]
    rows = api().chat_sessions(workspace_id, search or "", limit=SIDEBAR_HISTORY_LIMIT) or []
    st.session_state.history_cache = {"key": key, "rows": rows, "at": time.time()}
    return rows


def scroll_chat_to_bottom() -> None:
    """Bring the newest message into view (ChatGPT-style)."""
    try:
        components.html(
            """
            <script>
            const doc = window.parent.document;
            const main = doc.querySelector('[data-testid="stMain"]')
                || doc.querySelector('section.main')
                || doc.querySelector('[data-testid="stAppViewContainer"]');
            if (main) { main.scrollTo({ top: main.scrollHeight, behavior: "smooth" }); }
            </script>
            """,
            height=0,
        )
    except Exception:
        # Scrolling is cosmetic and must never break the chat.
        pass


def refresh_workspaces() -> None:
    st.session_state.workspaces = api().workspaces() or []
    valid_ids = {str(w["id"]) for w in st.session_state.workspaces}
    if st.session_state.workspace_id not in valid_ids:
        st.session_state.workspace_id = (
            str(st.session_state.workspaces[0]["id"])
            if st.session_state.workspaces else None
        )
    refresh_documents()


# ---------------------------------------------------------------------
# Authentication: centered in the MAIN page, never in the sidebar
# ---------------------------------------------------------------------
def render_auth_page() -> None:
    # Deferred widget-state changes must be applied BEFORE the widgets are
    # created. This is what actually flips the radio back to "Login" and
    # pre-fills the email after a successful registration (previously the
    # radio kept its own state, so the user stayed on a blank Register form).
    if st.session_state.pop("_switch_to_login", False):
        st.session_state.auth_mode_selector = "Login"
        st.session_state.auth_email = st.session_state.get("auth_prefill_email", "")
        st.session_state.auth_password = ""
        st.session_state.auth_confirm = ""

    # Everything lives in one placeholder so it can be removed instantly after
    # login instead of lingering as a translucent "ghost" during the rerun.
    slot = st.empty()
    with slot.container():
        _, center, _ = st.columns([1, 1.2, 1])
        with center:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <span class="rn-auth-marker"></span>
                    <div style="text-align:center; margin:0 auto 1rem auto;">
                        <img src="{LOGO_SRC}" width="88" height="88"
                            style="display:inline-block; background:none; border:none; box-shadow:none;
                                    filter: drop-shadow(0 10px 18px rgba(79,70,229,.35));" />
                    </div>
                    <div class="rn-auth-title">RAGNexus</div>
                    <div class="rn-auth-subtitle">
                        Your private knowledge assistant
                        <br/>Sign in to access your documents and conversations.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.session_state.auth_mode = st.radio(
                    "Account",
                    ["Login", "Register"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="auth_mode_selector",
                )

                notice = st.session_state.get("auth_notice")
                if notice and st.session_state.auth_mode == "Login":
                    st.success(notice, icon="✅")

                with st.form("main_auth_form", clear_on_submit=False):
                    email = st.text_input(
                        "Email address", placeholder="you@example.com", key="auth_email"
                    )
                    password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Enter your password",
                        key="auth_password",
                    )
                    confirm_password = None
                    if st.session_state.auth_mode == "Register":
                        confirm_password = st.text_input(
                            "Confirm password", type="password",
                            placeholder="Re-enter your password", key="auth_confirm",
                        )
                        st.caption("Use a strong password of at least 12 characters.")
                    submitted = st.form_submit_button(
                        "Sign in" if st.session_state.auth_mode == "Login"
                        else "Create account",
                        type="primary",
                        use_container_width=True,
                    )

                if not submitted:
                    return

                # A new attempt replaces any earlier notice.
                st.session_state.auth_notice = None
                email = email.strip()
                if not email or not password:
                    st.error("Enter both email address and password.")
                    return
                if st.session_state.auth_mode == "Register" and len(password) < 12:
                    st.error("Use a password with at least 12 characters.")
                    return
                if st.session_state.auth_mode == "Register" and password != confirm_password:
                    st.error("Password and confirmation do not match.")
                    return

                is_register = st.session_state.auth_mode == "Register"
                try:
                    with st.spinner("Creating your account..." if is_register else "Signing in..."):
                        if is_register:
                            api().register(email, password)
                        else:
                            result = api().login(email, password)
                except APIError as exc:
                    st.error(str(exc))
                    return

    if is_register:
        # Confirm the account was created, then land on the Login tab with the
        # email already filled in. The notice survives the rerun because it is
        # kept in session state (a bare st.success() before st.rerun() was
        # wiped immediately, which is why the page looked blank).
        st.session_state.auth_notice = (
            f"Account created for {email}. Enter your password to sign in."
        )
        st.session_state.auth_prefill_email = email
        st.session_state["_switch_to_login"] = True
        st.rerun()

    st.session_state.token = result["access_token"]
    st.session_state.user = result.get("user") or {"email": email}
    # Remove the login card right away, then load the workspace behind a clean
    # loading screen so the two pages never overlap.
    slot.empty()
    loading = st.empty()
    loading.markdown(
        '<div class="rn-signing-in">Signing you in and loading your workspace…</div>',
        unsafe_allow_html=True,
    )
    try:
        refresh_workspaces()
    except APIError:
        # The main flow retries and reports workspace errors after login.
        st.session_state.workspaces = []
    st.session_state.page = "Chat"
    st.rerun()


# Do not render the sidebar or any backend/health-check control before login.
if not st.session_state.token:
    render_auth_page()
    st.stop()


# ---------------------------------------------------------------------
# Authenticated sidebar: navigation + profile
# ---------------------------------------------------------------------
try:
    if not st.session_state.workspaces:
        refresh_workspaces()
except APIError as exc:
    show_api_error(exc)

with st.sidebar:
    st.markdown(
    f'<div class="rn-brand">'
    f'<img src="{LOGO_SRC}" style="height:30px; vertical-align:middle; margin-right:8px;" />'
    f'RAGNexus</div>',
    unsafe_allow_html=True,)
    st.caption("Knowledge workspace")
    st.divider()

    if st.button("＋  New chat", type="primary", use_container_width=True):
        reset_chat()
        st.session_state.page = "Chat"
        st.rerun()

    st.session_state.page = st.radio(
        "Navigation",
        ["Chat", "Documents", "Profile"],
        index={"Chat": 0, "Documents": 1, "Profile": 2}.get(st.session_state.page, 0),
        label_visibility="collapsed",
    )

    st.divider()
    if st.session_state.page == "Chat" and st.session_state.workspace_id:
        st.caption("RECENT CONVERSATIONS")
        history_query = st.text_input("Search chats", key="history_search", placeholder="Search conversations")
        try:
            history_rows = cached_chat_sessions(st.session_state.workspace_id, history_query)
            active_chat_id = st.session_state.session_id
            active_chat_title = ""
            for chat in history_rows:
                chat_id = str(chat["id"])
                chat_title = chat.get("title") or "New conversation"
                is_active = chat_id == active_chat_id
                if is_active:
                    active_chat_title = chat_title
                label = ("● " if is_active else "") + chat_title[:32]
                if st.button(label, key=f"open_chat_{chat_id}", use_container_width=True):
                    if not is_active:
                        st.session_state.session_id = chat_id
                        st.session_state.messages = []
                        st.session_state.last_chat_meta = None
                        st.session_state.pending_chat_request_id = None
                        st.session_state.pending_chat_query = None
                        st.session_state.inflight_request = None
                        st.session_state.show_all_messages = False
                    st.session_state.page = "Chat"
                    st.rerun()
            # One shared rename/delete control for the open chat. This replaces
            # a popover (with a text box and two buttons) per conversation,
            # which multiplied the number of widgets rebuilt on every rerun.
            if active_chat_id:
                with st.popover("⋯  Manage this chat", use_container_width=True):
                    new_title = st.text_input(
                        "Rename", value=active_chat_title, key=f"rename_title_{active_chat_id}"
                    )
                    if st.button("Save title", key=f"rename_{active_chat_id}", use_container_width=True):
                        if new_title.strip():
                            api().rename_chat_session(active_chat_id, new_title.strip())
                            invalidate_history_cache()
                            st.rerun()
                    if st.button("Delete chat", key=f"delete_chat_{active_chat_id}", use_container_width=True):
                        api().delete_chat_session(active_chat_id)
                        invalidate_history_cache()
                        reset_chat()
                        st.rerun()
        except APIError as exc:
            st.caption(f"History unavailable: {exc}")

    st.divider()
    workspaces = st.session_state.workspaces or []
    if workspaces:
        workspace_labels = {
            str(w["id"]): f"{w.get('name', 'Workspace')} · {w.get('role', 'member')}"
            for w in workspaces
        }
        workspace_ids = list(workspace_labels)
        current_id = (
            st.session_state.workspace_id
            if st.session_state.workspace_id in workspace_ids
            else workspace_ids[0]
        )
        chosen_id = st.selectbox(
            "Workspace",
            workspace_ids,
            index=workspace_ids.index(current_id),
            format_func=lambda value: workspace_labels[value],
        )
        if chosen_id != st.session_state.workspace_id:
            st.session_state.workspace_id = chosen_id
            st.session_state.selected_document_ids = []
            reset_chat()
            try:
                refresh_documents()
            except APIError as exc:
                show_api_error(exc)
            st.rerun()
    else:
        st.warning("No workspace is available for this account.")

    with st.expander("＋ Create team workspace"):
        team_name = st.text_input("Workspace name", key="new_team_workspace_name")
        if st.button("Create workspace", use_container_width=True):
            if not team_name.strip():
                st.warning("Enter a workspace name.")
            else:
                try:
                    api().create_workspace(team_name.strip())
                    refresh_workspaces()
                    st.success("Workspace created.")
                    st.rerun()
                except APIError as exc:
                    show_api_error(exc)

    st.divider()
    user = st.session_state.user or {}
    email = user.get("email") or "Signed-in user"
    st.caption("PROFILE")
    st.markdown(f"**{email}**")
    if st.button("👤  Profile", key="sidebar_profile_nav", use_container_width=True):
        st.session_state.page = "Profile"
        st.rerun()
    if st.button("Sign out", use_container_width=True):
        clear_auth()
        st.rerun()


# ---------------------------------------------------------------------
# Workspace context
# ---------------------------------------------------------------------
workspace_id = st.session_state.workspace_id
if not workspace_id:
    st.title("RAGNexus")
    st.warning("No workspace is available. Check the account's workspace provisioning.")
    st.stop()

workspace = next(
    (w for w in st.session_state.workspaces if str(w["id"]) == str(workspace_id)),
    {},
)
documents = st.session_state.documents or []
indexed_docs = [
    d for d in documents
    if d.get("status") in ("indexed", "completed") and d.get("is_current", True)
]


# ---------------------------------------------------------------------
# Documents page
# ---------------------------------------------------------------------
ACTIVE_DOC_STATUSES = ("pending", "processing", "running", "queued")
DOC_POLL_SECONDS = 3
DOC_STALE_AFTER_SECONDS = 15


def _doc_is_active(item: dict[str, Any]) -> bool:
    return str(item.get("status", "")).lower() in ACTIVE_DOC_STATUSES


def render_documents_live_panel(polling: bool) -> None:
    """Metrics + document list.

    Rendered as a Streamlit fragment. While any document is still being
    ingested the fragment re-runs itself every few seconds, so a document moves
    from Pending to Processing to Indexed on screen without a manual refresh.
    Once nothing is active any more it triggers one full rerun so the rest of
    the app (chat document counts, sidebar) picks up the new state too.
    """
    if polling and time.time() - st.session_state.get("documents_fetched_at", 0.0) >= 1.5:
        try:
            refresh_documents()
        except APIError as exc:
            if exc.status_code == 401:
                show_api_error(exc)
            # Transient network errors are ignored; the next tick retries.

    docs = st.session_state.documents or []
    current_indexed = [
        d for d in docs
        if d.get("status") in ("indexed", "completed") and d.get("is_current", True)
    ]
    total = len(docs)
    indexed = len(current_indexed)
    failed = sum(1 for d in docs if d.get("status") == "failed")
    processing = sum(1 for d in docs if _doc_is_active(d))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total documents", total)
    m2.metric("Indexed", indexed)
    m3.metric("Processing", processing)
    m4.metric("Failed", failed)

    header_left, header_right = st.columns([4, 1])
    with header_left:
        st.markdown("### Workspace documents")
        if processing:
            st.caption(f"⏳ {processing} document(s) being processed · updating automatically")
    with header_right:
        if st.button("↻ Refresh", use_container_width=True, key="docs_manual_refresh"):
            try:
                refresh_documents()
            except APIError as exc:
                show_api_error(exc)
            st.rerun()

    if not docs:
        st.info("No documents yet. Upload a file to start building this workspace's knowledge base.")
        return

    for item in docs:
        status = str(item.get("status", "unknown")).lower()
        if status in ("indexed", "completed"):
            status_label = "🟢 Indexed"
        elif status == "failed":
            status_label = "🔴 Failed"
        elif status in ("processing", "running"):
            status_label = "🔵 Processing"
        else:
            status_label = f"🟡 {status.title()}"

        with st.container(border=True):
            top_l, top_r = st.columns([4, 1])
            with top_l:
                st.markdown(f"**📄 {item.get('filename', 'Unnamed document')}**")
                st.caption(
                    f"{status_label} · Version {item.get('version_number', 1)}"
                )
            with top_r:
                if status == "indexed":
                    st.caption(f"{int(item.get('indexed_chunk_count') or 0):,} chunks")
                else:
                    st.caption("Chunks pending")
            if status == "indexed":
                embedding_model = item.get("embedding_model") or "Embedding model unavailable"
                embedding_dimension = item.get("embedding_dimension")
                dimension_label = f" · {int(embedding_dimension)} dimensions" if embedding_dimension else ""
                st.caption(f"Embedding · {embedding_model}{dimension_label}")
            error_message = item.get("error_message") or item.get("failure_reason")
            if status == "failed" and error_message:
                st.error(str(error_message))
            if status != "deleted":
                with st.popover("Document actions"):
                    st.warning("Deleting removes this document from retrieval and removes its stored file.")
                    confirm = st.checkbox("I understand this action cannot be undone", key=f"confirm_delete_doc_{item['id']}")
                    if st.button("Delete document", key=f"delete_doc_{item['id']}", type="primary", disabled=not confirm):
                        try:
                            api().delete_document(st.session_state.workspace_id, str(item["id"]))
                            refresh_documents()
                            st.success("Document deleted.")
                            st.rerun()
                        except APIError as exc:
                            show_api_error(exc)

    if polling and processing == 0:
        # Ingestion finished: stop polling and refresh the whole app once.
        st.rerun()


def render_documents_page() -> None:
    st.markdown('<div class="rn-section-title">Document library</div>', unsafe_allow_html=True)
    st.caption(
        f"{workspace.get('name', 'Workspace')} · Manage files and monitor ingestion"
    )

    # Opening the page should show current statuses, but avoid an API call on
    # every rerun: only refresh when the cached list is older than a few seconds.
    if time.time() - st.session_state.get("documents_fetched_at", 0.0) > DOC_STALE_AFTER_SECONDS:
        try:
            refresh_documents()
        except APIError as exc:
            show_api_error(exc)

    st.markdown("### Add documents")
    st.caption("Supported formats: PDF, TXT, CSV, DOCX and HTML.")
    uploaded_files = st.file_uploader(
        "Drop documents here or browse (select multiple files)",
        type=["pdf", "txt", "csv", "docx", "html", "htm"],
        accept_multiple_files=True,
        key=f"document_upload_{workspace_id}",
    )

    if uploaded_files and st.button("Upload and ingest", type="primary"):
        try:
            payload = [(item.name, item.getvalue(), item.type) for item in uploaded_files]
            with st.spinner(f"Submitting {len(payload)} document(s)..."):
                batch = api().upload_many(workspace_id, payload)
            for item in batch.get("results", []):
                filename = item.get("filename") or "Document"
                if item.get("duplicate"):
                    st.info(f"{filename}: document already exists in this workspace; skipped duplicate ingestion.")
                elif item.get("status") == "rejected":
                    st.error(f"{filename}: {item.get('error', 'Upload rejected')}")
                elif item.get("status") == "dispatch_failed":
                    st.error(f"{filename}: saved, but queue dispatch failed. Check Redis/Celery.")
                else:
                    st.success(f"{filename}: accepted ({item.get('status', 'pending')}).")
            refresh_documents()
            st.rerun()
        except APIError as exc:
            show_api_error(exc)

    st.divider()

    # Poll only while something is still being ingested.
    polling = any(_doc_is_active(d) for d in (st.session_state.documents or []))
    live_panel = st.fragment(run_every=DOC_POLL_SECONDS if polling else None)(
        render_documents_live_panel
    )
    live_panel(polling)


# ---------------------------------------------------------------------
# Chat page
# ---------------------------------------------------------------------
def create_session_if_needed() -> str:
    if st.session_state.session_id:
        return str(st.session_state.session_id)

    scope = st.session_state.document_scope
    selected_ids = st.session_state.selected_document_ids if scope == "selected" else []

    created = api().create_chat_session(
        workspace_id=workspace_id,
        visibility=st.session_state.chat_visibility,
        document_scope=scope,
        document_ids=selected_ids,
    )
    st.session_state.session_id = str(created["id"])
    return st.session_state.session_id


def load_chat_history(*, force: bool = False) -> None:
    if st.session_state.session_id and (force or not st.session_state.messages):
        history = api().chat_messages(st.session_state.session_id) or []
        st.session_state.messages = [
            {
                "role": message["role"],
                "content": message["content"],
                "metadata": message.get("message_metadata") or {},
            }
            for message in history
            if message.get("role") in ("user", "assistant")
        ]
        pending_id = st.session_state.get("pending_chat_request_id")
        if pending_id and any(
            message["role"] == "assistant"
            and (message.get("metadata") or {}).get("client_request_id") == pending_id
            for message in st.session_state.messages
        ):
            st.session_state.pending_chat_request_id = None
            st.session_state.pending_chat_query = None
        elif st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
            # Also recover the pending state after a browser refresh, when
            # Streamlit's in-memory request ID may no longer be available.
            last_user_meta = st.session_state.messages[-1].get("metadata") or {}
            recovered_id = last_user_meta.get("client_request_id")
            if recovered_id:
                st.session_state.pending_chat_request_id = recovered_id
                st.session_state.pending_chat_query = st.session_state.messages[-1]["content"]


MAX_VISIBLE_CITATIONS = 3


def render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    citations = citations[:MAX_VISIBLE_CITATIONS]
    with st.expander(f"Sources · {len(citations)}"):
        for cite in citations:
            source_no = cite.get("source_number", "?")
            if cite.get("source_type") == "web":
                title = cite.get("title") or "Web source"
                url = cite.get("url") or ""
                st.markdown(f"**[{source_no}] [{title}]({url})**")
                st.caption("External web source · Verify the source before relying on it.")
            else:
                filename = cite.get("filename") or "Document"
                st.markdown(f"**[{source_no}] {filename}**")
                st.caption(f"Document: {cite.get('document_id', 'N/A')} · Chunk: {cite.get('chunk_id', 'N/A')}")
                supporting_chunks = cite.get("supporting_chunk_ids") or []
                if len(supporting_chunks) > 1:
                    st.caption("Additional supporting chunks: " + ", ".join(supporting_chunks[1:]))

def render_message_diagnostics(metadata: dict[str, Any]) -> None:
    """Render compact, per-message pipeline diagnostics with seconds as the display unit."""
    diagnostics = metadata.get("diagnostics") or {}
    if not diagnostics and not metadata.get("model"):
        return

    def seconds(value: Any) -> str:
        if value is None:
            return "N/A"
        try:
            return f"{float(value) / 1000.0:.2f} s"
        except (TypeError, ValueError):
            return "N/A"

    def tile(label: str, value: Any) -> str:
        return (
            '<div class="rn-metric-tile">'
            f'<div class="rn-metric-label">{html.escape(str(label))}</div>'
            f'<div class="rn-metric-value">{html.escape(str(value))}</div>'
            '</div>'
        )

    pipeline = str(metadata.get("pipeline_mode") or diagnostics.get("pipeline_mode") or "unknown").lower()
    pipeline_label = "AGENTIC" if pipeline == "agentic" else "STANDARD" if pipeline == "standard" else pipeline.upper()
    intent = diagnostics.get("intent") or metadata.get("intent")
    total_latency = metadata.get("latency_ms", diagnostics.get("total_latency_ms"))
    retrieval_latency = diagnostics.get("retrieval_latency_ms")
    generation_latency = diagnostics.get("generation_latency_ms")
    model = metadata.get("model") or "N/A"
    retrieved = metadata.get("retrieved_count", 0)
    citations = diagnostics.get("citation_count", len(metadata.get("citations") or []))
    reranking = (
        "Cached" if diagnostics.get("answer_cache_hit")
        else "Applied" if diagnostics.get("reranking_applied")
        else "Not applied"
    )

    with st.expander("Answer details", expanded=False):
        badge_class = "agentic" if pipeline == "agentic" else "standard"
        st.markdown(
            f'<span class="rn-pipeline-badge {badge_class}">{html.escape(pipeline_label)} PIPELINE</span>',
            unsafe_allow_html=True,
        )
        summary_tiles = "".join([
            tile("Total", seconds(total_latency)),
            tile("Retrieval", seconds(retrieval_latency)),
            tile("Generation", seconds(generation_latency)),
            tile("Model", model),
            tile("Retrieved chunks", retrieved),
            tile("Citations", citations),
            tile("Reranking", reranking),
            tile("Intent", intent or "knowledge"),
        ])
        st.markdown(f'<div class="rn-metrics-grid">{summary_tiles}</div>', unsafe_allow_html=True)

        stage_timings = diagnostics.get("stage_timings_ms") or {}
        if stage_timings:
            stage_values = [
                ("Routing", stage_timings.get("routing")),
                ("Retrieval", stage_timings.get("retrieval")),
                ("Grading", stage_timings.get("grading")),
                ("Rewrite", stage_timings.get("corrective_rewrite")),
                ("Web search", stage_timings.get("web_search")),
                ("Generation", stage_timings.get("generation")),
                ("Verification", stage_timings.get("verification")),
            ]
            stage_tiles = "".join(tile(label, seconds(value)) for label, value in stage_values if value is not None)
            if stage_tiles:
                st.markdown("**Agentic stage timings**")
                st.markdown(f'<div class="rn-metrics-grid">{stage_tiles}</div>', unsafe_allow_html=True)
        elif not diagnostics.get("answer_cache_hit"):
            stage_values = [
                ("Dense search", diagnostics.get("dense_latency_ms")),
                ("BM25 search", diagnostics.get("bm25_latency_ms")),
                ("RRF fusion", diagnostics.get("fusion_latency_ms")),
                ("Reranking", diagnostics.get("rerank_latency_ms")),
            ]
            st.markdown("**Retrieval stages**")
            st.markdown(
                f'<div class="rn-metrics-grid">{"".join(tile(label, seconds(value)) for label, value in stage_values)}</div>',
                unsafe_allow_html=True,
            )

        usage = (
            f"Answer-generation prompt tokens: {metadata.get('prompt_tokens') if metadata.get('prompt_tokens') is not None else 'N/A'}"
            f" · Completion: {metadata.get('completion_tokens') if metadata.get('completion_tokens') is not None else 'N/A'}"
        )
        st.caption(usage)
        cache_labels = []
        if diagnostics.get("conversation_cache_hit") is not None:
            cache_labels.append(f"Conversation cache: {'hit' if diagnostics.get('conversation_cache_hit') else 'miss'}")
        if diagnostics.get("retrieval_cache_hit") is not None:
            cache_labels.append(f"Retrieval cache: {'hit' if diagnostics.get('retrieval_cache_hit') else 'miss'}")
        if diagnostics.get("answer_cache_hit") is not None:
            cache_labels.append(f"Answer cache: {'hit' if diagnostics.get('answer_cache_hit') else 'miss'}")
        web_diag = diagnostics.get("web_search_diagnostics") or {}
        if diagnostics.get("web_search_attempted"):
            cache_labels.append(f"Tavily: {diagnostics.get('web_search_status') or web_diag.get('status') or 'attempted'}")
            if diagnostics.get("web_cache_hit") or web_diag.get("cache_hit"):
                cache_labels.append("Web cache: hit")
        if cache_labels:
            st.caption(" · ".join(cache_labels))
        if diagnostics.get("web_search_attempted"):
            web_count = diagnostics.get("web_result_count", web_diag.get("result_count", 0))
            web_latency = web_diag.get("latency_ms", diagnostics.get("web_search_latency_ms"))
            web_latency_text = seconds(web_latency) if web_latency is not None else "N/A"
            st.caption(f"Tavily results: {web_count} · Search latency: {web_latency_text}")
        elif diagnostics.get("web_search_requested"):
            route_reason = diagnostics.get("web_search_reason") or "source router selected documents"
            st.caption(f"Tavily not called · {route_reason}")

        st.caption(
            f"Scope: {diagnostics.get('document_scope', 'unknown')} · "
            f"Visibility: {diagnostics.get('visibility', 'unknown')} · "
            f"Reranker: {diagnostics.get('reranker_model') or 'not reported'} · "
            f"Candidate K: {diagnostics.get('candidate_k', 'N/A')} · "
            f"Final K: {diagnostics.get('final_k', 'N/A')}"
        )
        if diagnostics.get("web_error"):
            st.warning(f"Web search: {diagnostics.get('web_error')}")
        if diagnostics.get("historical_sources_removed"):
            st.info(
                "Some source chunks were deleted or superseded. Their citations and "
                "evidence previews are hidden; the historical answer is retained."
            )

        chunks = diagnostics.get("retrieved_chunks") or []
        chunks = sorted(
            chunks, 
            key=lambda c: (
                c.get("rerank_score") is None,
                -(c.get("rerank_score") or 0),
                -(c.get("rrf_score") or 0),
            ),
        )[:3]
        if chunks:
            if diagnostics.get("route") == "web" or diagnostics.get("document_evidence_used") is False:
                evidence_label = "Retrieved document chunks · not used to generate this web-only answer"
            else:
                evidence_label = "Retrieved document evidence"
            st.markdown(f"**{evidence_label} · {len(chunks)} chunks**")
            for index, chunk in enumerate(chunks, start=1):
                filename = chunk.get("filename") or "Document"
                chunk_id = chunk.get("chunk_id") or "unknown"
                st.markdown(f"{index}. **{filename}** · chunk `{chunk.get('chunk_index', 'N/A')}`")
                st.caption(
                    f"Chunk ID: {chunk_id} · Dense: {chunk.get('dense_score') if chunk.get('dense_score') is not None else 'N/A'} · "
                    f"BM25: {chunk.get('bm25_score') if chunk.get('bm25_score') is not None else 'N/A'} · "
                    f"RRF: {chunk.get('rrf_score') if chunk.get('rrf_score') is not None else 'N/A'} · "
                    f"Rerank: {chunk.get('rerank_score') if chunk.get('rerank_score') is not None else 'N/A'}"
                )
                if chunk.get("preview"):
                    st.text(chunk["preview"])


def render_chat_page() -> None:
    title_col, context_col = st.columns([3, 2])
    with title_col:
        st.markdown('<div class="rn-section-title">Knowledge Assistant</div>', unsafe_allow_html=True)
        st.caption(f"Workspace · {workspace.get('name', 'Unknown')}")
    with context_col:
        latest_meta = next((m.get("metadata", {}) for m in reversed(st.session_state.messages) if m.get("role") == "assistant"), {})
        active_model = latest_meta.get("model") or (st.session_state.last_chat_meta or {}).get("model") or "Model selected by provider"
        st.markdown(f"<div style='text-align:right;color:#a5b4fc;font-size:.82rem'>◈ {active_model}</div>", unsafe_allow_html=True)
        st.caption(f"{len(indexed_docs)} indexed document(s) available")

    with st.expander("Conversation settings", expanded=not bool(st.session_state.session_id)):
        setting_a, setting_b = st.columns(2)
        with setting_a:
            st.session_state.chat_visibility = st.selectbox(
                "Conversation visibility",
                ["private", "workspace"],
                index=0 if st.session_state.chat_visibility == "private" else 1,
                disabled=bool(st.session_state.session_id),
            )
        with setting_b:
            st.session_state.document_scope = st.selectbox(
                "Knowledge scope",
                ["workspace", "selected"],
                index=0 if st.session_state.document_scope == "workspace" else 1,
                disabled=bool(st.session_state.session_id),
                help="Workspace searches all eligible indexed documents. Selected searches only the documents you choose.",
            )

        st.session_state.pipeline_mode = st.selectbox(
            "RAG pipeline", ["standard", "agentic"],
            index=1 if st.session_state.get("pipeline_mode", "standard") == "agentic" else 0,
            format_func=lambda value: "Agentic RAG (LangGraph)" if value == "agentic" else "Standard RAG",
            help="Standard runs the direct retrieval pipeline. Agentic runs the LangGraph routing, grading, corrective retrieval and verification workflow.",
        )
        st.session_state.enable_web_search = st.checkbox(
            "Allow web search (Agentic RAG only)", value=bool(st.session_state.get("enable_web_search", False)),
            help="External search is opt-in and requires TAVILY_API_KEY.",
        )

        if st.session_state.document_scope == "selected":
            options = [str(d["id"]) for d in indexed_docs]
            labels = {
                str(d["id"]): d.get("filename", str(d["id"]))
                for d in indexed_docs
            }
            st.session_state.selected_document_ids = st.multiselect(
                "Select indexed documents",
                options=options,
                default=[
                    value for value in st.session_state.selected_document_ids
                    if value in options
                ],
                format_func=lambda value: labels.get(value, value),
                disabled=bool(st.session_state.session_id),
            )
            if not indexed_docs:
                st.warning("There are no indexed documents yet. Upload and index documents first.")
        else:
            st.caption("The conversation can retrieve from eligible indexed documents in this workspace.")

    if not indexed_docs:
        st.warning(
            "No indexed documents are available yet. You can explore the chat interface, "
            "but document-grounded answers require successful ingestion."
        )

    inflight = st.session_state.get("inflight_request")
    result: dict[str, Any] | None = None
    try:
        # While our own request is in flight the local list is authoritative;
        # reloading from the backend could drop the question we just typed.
        load_chat_history(
            force=bool(st.session_state.get("pending_chat_request_id")) and not inflight
        )
    except APIError as exc:
        show_api_error(exc)

    if not st.session_state.messages and not inflight:
        st.markdown(
            """
            <div class="rn-chat-welcome">
                <h1>What would you like to know?</h1>
                <p>Ask questions across your documents. RAGNexus will retrieve relevant evidence and cite its sources.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        suggestion_cols = st.columns(3)
        suggestions = [
            "Summarize the key points in my documents",
            "What are the most important facts?",
            "Compare the information across my files",
        ]
        for col, suggestion in zip(suggestion_cols, suggestions):
            with col:
                st.markdown(
                    f'<div class="rn-panel"><span class="rn-muted">{suggestion}</span></div>',
                    unsafe_allow_html=True,
                )
        st.write("")

    history_area = st.container()
    with history_area:
        all_messages = st.session_state.messages
        visible_limit = 30
        hidden_count = 0 if st.session_state.show_all_messages else max(0, len(all_messages) - visible_limit)
        if hidden_count:
            if st.button(f"↑ Show {hidden_count} earlier message(s)", key="show_earlier_messages"):
                st.session_state.show_all_messages = True
                st.rerun()
        for message in all_messages[hidden_count:]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant":
                    message_meta = message.get("metadata") or {}
                    render_citations(message_meta.get("citations") or [])
                    diagnostics_meta = message_meta.get("diagnostics") or {}
                    if message_meta.get("abstained") and message_meta.get("intent", "knowledge") == "knowledge":
                        st.info("I couldn't find sufficient supporting evidence in the selected documents.")
                    elif diagnostics_meta.get("citation_validation_status") == "no_supporting_source":
                        st.warning("The answer was generated, but no retrieved source could be confidently attached as a citation.")
                    render_message_diagnostics(message_meta)

        # The pending answer is rendered directly under the question that was
        # just asked, below all earlier turns (ChatGPT-style).
        if inflight:
            with st.chat_message("assistant"):
                if inflight.get("pipeline_mode") == "agentic":
                    wait_label = (
                        "Searching your documents and the web, then verifying the answer..."
                        if inflight.get("enable_web_search")
                        else "Retrieving evidence, grading it and verifying the answer..."
                    )
                else:
                    wait_label = "Searching your documents and preparing an answer..."
                error: APIError | None = None
                with st.spinner(wait_label):
                    try:
                        result = api().send_message(
                            inflight["session_id"], inflight["query"],
                            pipeline_mode=inflight["pipeline_mode"],
                            enable_web_search=bool(inflight.get("enable_web_search")),
                            request_id=inflight["request_id"],
                            timeout=chat_request_timeout(),
                        )
                    except APIError as exc:
                        error = exc

                if error is not None:
                    request_id = inflight["request_id"]
                    # Whatever happens next, this request must not be re-sent
                    # automatically on the following rerun.
                    st.session_state.inflight_request = None
                    if error.timed_out:
                        try:
                            load_chat_history(force=True)
                            matching_messages = [
                                message for message in st.session_state.messages
                                if (message.get("metadata") or {}).get("client_request_id") == request_id
                            ]
                            recovered = any(message["role"] == "assistant" for message in matching_messages)
                            request_was_persisted = bool(matching_messages)
                            if recovered:
                                st.session_state.pending_chat_request_id = None
                                st.session_state.pending_chat_query = None
                                st.session_state.scroll_to_bottom = True
                                st.rerun()
                            if not request_was_persisted:
                                st.session_state.pending_chat_request_id = None
                                st.session_state.pending_chat_query = None
                                st.error(
                                    "The request was not recorded by the backend. You can submit the question again."
                                )
                            else:
                                st.warning(
                                    "The UI stopped waiting, but the backend may still be processing your request. "
                                    "Your request ID is retained; refresh this conversation later to load the saved answer. "
                                    "Do not submit the same question again."
                                )
                        except APIError:
                            st.warning(
                                "The chat request timed out and the history check also failed. "
                                "Your request ID is retained so the same request is not submitted twice."
                            )
                    else:
                        # A definite failure: unblock the input so the user can retry.
                        st.session_state.pending_chat_request_id = None
                        st.session_state.pending_chat_query = None
                        show_api_error(error)

    if inflight and result is not None:
        diagnostics_payload = result.get("diagnostics") or {}
        st.session_state.messages.append({
            "role": "assistant",
            "content": result.get("answer") or "The API returned an empty answer.",
            "metadata": {
                "citations": (result.get("citations") or [])[:MAX_VISIBLE_CITATIONS],
                "retrieved_count": result.get("retrieved_count", 0),
                "latency_ms": result.get("latency_ms", 0),
                "model": result.get("model"),
                "prompt_tokens": result.get("prompt_tokens"),
                "completion_tokens": result.get("completion_tokens"),
                "retry_count": result.get("retry_count", 0),
                "diagnostics": diagnostics_payload,
                "abstained": bool(result.get("abstained")),
                "intent": diagnostics_payload.get("intent") or "knowledge",
                "pipeline_mode": diagnostics_payload.get("pipeline_mode") or inflight["pipeline_mode"],
                "client_request_id": inflight["request_id"],
            },
        })
        st.session_state.last_chat_meta = result
        st.session_state.pending_chat_request_id = None
        st.session_state.pending_chat_query = None
        st.session_state.inflight_request = None
        st.session_state.scroll_to_bottom = True
        invalidate_history_cache()  # a new conversation / new ordering in the sidebar
        st.rerun()

    pending_request_id = st.session_state.get("pending_chat_request_id")
    if pending_request_id and not st.session_state.get("inflight_request"):
        banner_col, stop_col = st.columns([5, 1])
        with banner_col:
            st.info(
                "A previous request is still pending. RAGNexus is checking the saved conversation "
                "for its response. Please do not submit the same question again."
            )
        with stop_col:
            if st.button("Stop waiting", key="stop_waiting_pending", use_container_width=True):
                st.session_state.pending_chat_request_id = None
                st.session_state.pending_chat_query = None
                st.rerun()

    query = st.chat_input(
        "Message RAGNexus...",
        disabled=bool(pending_request_id),
    )
    if query and not pending_request_id:
        request_id = str(uuid4())
        try:
            session_id = create_session_if_needed()
        except APIError as exc:
            show_api_error(exc)
        else:
            # Phase 1: record the question and rerun immediately so it appears
            # under the previous messages at once (welcome screen gone, input
            # disabled). Phase 2 (above) then shows the spinner right below it.
            st.session_state.pending_chat_request_id = request_id
            st.session_state.pending_chat_query = query
            st.session_state.messages.append(
                {"role": "user", "content": query, "metadata": {"client_request_id": request_id}}
            )
            st.session_state.inflight_request = {
                "request_id": request_id,
                "session_id": session_id,
                "query": query,
                "pipeline_mode": st.session_state.get("pipeline_mode", "standard"),
                "enable_web_search": bool(st.session_state.get("enable_web_search", False)),
            }
            st.session_state.scroll_to_bottom = True
            st.rerun()

    if st.session_state.get("scroll_to_bottom") or st.session_state.get("inflight_request"):
        st.session_state.scroll_to_bottom = False
        scroll_chat_to_bottom()



def render_profile_page() -> None:
    st.markdown('<div class="rn-section-title">Your profile</div>', unsafe_allow_html=True)
    user = st.session_state.user or {}
    email = user.get("email", "Signed-in user")
    st.markdown(f"<div class='rn-panel'><div style='font-size:1.15rem;font-weight:750'>{email}</div><div class='rn-muted'>RAGNexus account</div></div>", unsafe_allow_html=True)
    st.write("")
    current = next((w for w in st.session_state.workspaces if str(w.get("id")) == str(st.session_state.workspace_id)), {})
    a, b, c = st.columns(3)
    a.metric("Workspaces", len(st.session_state.workspaces))
    b.metric("Documents in current workspace", len(documents))
    c.metric("Indexed documents", len(indexed_docs))
    st.markdown("### Current workspace")
    st.info(f"{current.get('name', 'No workspace selected')} · {current.get('role', 'member')}")
    st.markdown("### Preferences")
    st.caption("Conversation visibility and knowledge scope are selected per new conversation. Existing conversations retain their original settings.")
    st.markdown("### Security")
    st.caption("Your access token is used for authenticated API requests. Sign out to end this browser session. Password changes and session revocation are not exposed by the current backend.")
    if st.button("Sign out", type="primary"):
        clear_auth()
        st.rerun()


# ---------------------------------------------------------------------
# Route the authenticated UI
# ---------------------------------------------------------------------
if st.session_state.page == "Documents":
    render_documents_page()
elif st.session_state.page == "Profile":
    render_profile_page()
else:
    render_chat_page()
