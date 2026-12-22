# /home/hanna/company-chatbot/ui/ui_streamlit.py
import os
import time
import re
import requests
import streamlit as st
from urllib.parse import quote

# ---------- Config ----------
API_URL = os.getenv("API_URL", "http://api:8000").rstrip("/")

ZNUNY_TICKET_URL_RAW = os.getenv("ZNUNY_TICKET_URL", "").strip()
MEDIAWIKI39_VIEW_URL = os.getenv("MEDIAWIKI39_VIEW_URL", "").rstrip("/")
MEDIAWIKI2_VIEW_URL = os.getenv("MEDIAWIKI2_VIEW_URL", "").rstrip("/")

import logging
logger = logging.getLogger("ui.log")


FAVICON_BYTES = None
try:
    here = os.path.dirname(__file__)
    icon_path = os.path.join(here, "favicon.ico")
    with open(icon_path, "rb") as f:
        FAVICON_BYTES = f.read()
except FileNotFoundError:
    pass


def _normalize_znuny_base(url: str) -> str:
    """Make sure Znuny base ends cleanly so we can just append the ID."""
    u = (url or "").strip()
    u = re.sub(r"/\d+\s*TicketID=", "TicketID=", u)
    u = re.sub(r"(TicketID=)/*$", r"\1", u)
    return u.rstrip("/")


ZNUNY_TICKET_URL = _normalize_znuny_base(ZNUNY_TICKET_URL_RAW)


# ---- Page ----
st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon=FAVICON_BYTES,
    layout="centered",
)

st.title("Enterprise Knowledge Assistant")
st.caption("Answers are grounded in indexed internal docs; sources are shown below each answer.")

# ---- Session state ----
st.session_state.setdefault("session_id", None)
st.session_state.setdefault("history", [])
st.session_state.setdefault("scope", "mixed")

# Async request state
st.session_state.setdefault("active_request_id", None)
st.session_state.setdefault("active_prompt", None)
st.session_state.setdefault("active_started_at", None)



# ---- Helpers ----
def md_escape(s: str) -> str:
    return re.sub(r"([\[\]\(\)_*`])", r"\\\1", s or "")


def _strip_trailing_source_list(text: str) -> str:
    if not text:
        return text
    return re.sub(
        r"(?:\n(?:\s*\[\d+\][^\n]*)){2,}\s*\Z",
        "",
        text,
        flags=re.MULTILINE,
    )


def _is_http(u: str) -> bool:
    return bool(u) and (u.startswith("http://") or u.startswith("https://"))


def _as_digits(x) -> str | None:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return str(int(x))
    x = str(x).strip()
    if x.isdigit():
        return x
    m = re.search(r"\d+", x)
    return m.group(0) if m else None


def build_source_line(s: dict, label: int) -> str:
    title = (s.get("title") or "(untitled)").strip()
    src = (s.get("source") or "doc").strip().lower()

    dense_score = s.get("dense_score")
    effective_score = s.get("score")
    meta = s.get("meta") or {}

    raw_url = (
        s.get("url")
        or s.get("link")
        or meta.get("url")
        or meta.get("link")
        or ""
    ).strip()

    raw_link = (
        s.get("link")
        or s.get("url")
        or meta.get("link")
        or meta.get("url")
        or ""
    ).strip()

    url = raw_url if _is_http(raw_url) else (raw_link if _is_http(raw_link) else None)

    if not url and src.startswith("znuny"):
        tid = _as_digits(s.get("ticket_id"))
        if tid and ZNUNY_TICKET_URL:
            url = f"{ZNUNY_TICKET_URL}{tid}"

    if not url and src.startswith("mediawiki"):
        if src.startswith("mediawiki39"):
            base = MEDIAWIKI39_VIEW_URL
        elif src.startswith("mediawiki2"):
            base = MEDIAWIKI2_VIEW_URL
        else:
            base = ""

        slug = raw_link or title
        if base and slug:
            enc = quote(slug.replace(" ", "_"), safe=":_/-.()")
            url = f"{base}/{enc}"

    left = f"- [{label}] **{md_escape(title)}** ({src})"

    parts = []
    if isinstance(dense_score, (int, float)):
        parts.append(f"dense: {dense_score:.3f}")
    if isinstance(effective_score, (int, float)):
        parts.append(f"rank: {effective_score:.3f}")

    if parts:
        left += " — " + " | ".join(parts)

    if url:
        left += f"  ➜ [open]({url})"

    return left


def render_sources(sources: list, latency: float | None = None, key_suffix: str = "global"):
    sorted_sources = sorted(sources or [], key=lambda s: float(s.get("score") or 0.0), reverse=True)

    with st.expander("Sources & details", expanded=True):
        if latency is not None:
            st.caption(f"Latency: {latency:.1f}s (CPU)")
        if not sorted_sources:
            st.caption("No sources returned.")
        else:
            for i, s in enumerate(sorted_sources, 1):
                label = s.get("n", i)
                st.markdown(build_source_line(s, label))

    if sorted_sources and st.checkbox("Show raw source JSON", value=False, key=f"debug_{key_suffix}"):
        st.json(sorted_sources)


def _append_assistant_message(answer: str, sources: list, latency: float | None):
    st.session_state.history.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources or [],
            "latency": latency,
        }
    )


def _append_user_message(prompt: str):
    st.session_state.history.append(
        {
            "role": "user",
            "content": prompt,
            "sources": [],
            "latency": None,
        }
    )


def _cancel_active_request(reason: str = "unknown", silent: bool = False) -> bool:
    rid = st.session_state.get("active_request_id")
    if not rid:
        return False

    logger.warning("UI cancelling request_id=%s reason=%s", rid, reason)

    try:
        requests.post(f"{API_URL}/chat/cancel/{rid}", timeout=(5, 60))
        if not silent:
            logger.warning("Cancelled active request_id=%s reason=%s", rid, reason)
    except Exception as e:
        logger.warning("Cancel request failed for request_id=%s reason=%s err=%s", rid, reason, e)

    if not silent:
        _append_assistant_message(
            "⚠️ Stop requested. The current job will stop at the next safe checkpoint.",
            [],
            None,
        )

    st.session_state.active_request_id = None
    st.session_state.active_prompt = None
    st.session_state.active_started_at = None
    return True

def _start_request(prompt: str):
    payload = {"q": prompt, "scope": st.session_state.scope}
    if st.session_state.session_id:
        payload["session_id"] = st.session_state.session_id

    logger.warning("POST %s payload=%s", f"{API_URL}/chat/start", payload)

    r = requests.post(f"{API_URL}/chat/start", json=payload, timeout=(5, 30))
    r.raise_for_status()
    start_data = r.json()

    rid = start_data["request_id"]
    st.session_state.active_request_id = rid
    st.session_state.active_prompt = prompt
    st.session_state.active_started_at = time.time()

    _append_user_message(prompt)

def _poll_active_request_once():
    rid = st.session_state.get("active_request_id")
    if not rid:
        return

    try:
        rr = requests.get(f"{API_URL}/chat/result/{rid}", timeout=(5, 60))
        rr.raise_for_status()
        res = rr.json()
    except requests.exceptions.ReadTimeout:
        logger.warning("Poll request_id=%s still waiting (poll timeout)", rid)
        return
    except requests.exceptions.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            logger.warning("Poll request_id=%s no longer exists (stale, likely from a server restart)", rid)
            st.session_state.active_request_id = None
            st.session_state.active_prompt = None
            st.session_state.active_started_at = None
            st.rerun()
            return
        logger.exception("Polling failed for request_id=%s", rid)
        _append_assistant_message(f"⚠️ Request failed: {e}", [], None)
        st.session_state.active_request_id = None
        st.session_state.active_prompt = None
        st.session_state.active_started_at = None
        st.rerun()
        return
    except Exception as e:
        logger.exception("Polling failed for request_id=%s", rid)
        _append_assistant_message(f"⚠️ Request failed: {e}", [], None)
        st.session_state.active_request_id = None
        st.session_state.active_prompt = None
        st.session_state.active_started_at = None
        st.rerun()
        return

    status = res.get("status")
    result = res.get("result") or {}
    error = res.get("error")

    last_key = f"last_status_{rid}"
    prev_status = st.session_state.get(last_key)
    if prev_status != status:
        logger.warning("Poll request_id=%s status=%s", rid, status)
        st.session_state[last_key] = status

    if status in {"queued", "running"}:
        return

    if status == "done":
        answer = _strip_trailing_source_list(result.get("answer", "(no answer)"))
        sources = result.get("sources", []) or []
        latency = None
        timing = result.get("timing") or {}
        if isinstance(timing.get("ms_total"), (int, float)):
            latency = float(timing["ms_total"]) / 1000.0

        sid = result.get("session_id") or st.session_state.session_id
        if sid:
            st.session_state.session_id = sid

        _append_assistant_message(answer, sources, latency)

    elif status == "cancelled":
        _append_assistant_message("⚠️ Stop requested. The current job will stop at the next safe checkpoint.", [], None)

    else:
        detail = (result.get("detail") if isinstance(result, dict) else None) or error or "unknown error"
        _append_assistant_message(f"⚠️ Request failed: {detail}", [], None)

    st.session_state.pop(last_key, None)
    st.session_state.active_request_id = None
    st.session_state.active_prompt = None
    st.session_state.active_started_at = None
    st.rerun()

    
@st.fragment(run_every="2s")
def auto_poll_fragment():
    if st.session_state.get("active_request_id"):
        _poll_active_request_once()

auto_poll_fragment()


# ---- Sidebar controls ----

with st.sidebar:
    scope_map = {
        "Mixed (Wiki + Znuny)": "mixed",
        "Wiki only": "wiki",
        "Znuny only": "znuny",
    }

    prev_scope = st.session_state.get("scope", "mixed")

    scope_label = st.selectbox(
        "Answer from:",
        ["Mixed (Wiki + Znuny)", "Wiki only", "Znuny only"],
        index={"mixed": 0, "wiki": 1, "znuny": 2}.get(prev_scope, 0),
        key="scope_select",
    )

    st.session_state.scope = scope_map[scope_label]
    # st.caption(f"Active scope: **{st.session_state.scope}**")

    if st.session_state.scope != prev_scope:
        _cancel_active_request(reason="scope_change", silent=True)
        st.session_state.history = []
        st.session_state.session_id = None
        st.rerun()

    active_rid = st.session_state.get("active_request_id")
    if active_rid:
        # st.caption(f"Active request: `{active_rid}`")
        # st.caption("Request controls")
        

        if st.button("⛔ Stop current request", use_container_width=True):
            _cancel_active_request(reason="stop_button")
            st.rerun()
        st.caption("⛔ Stop current request: cancels the running request.")

        # if st.button("🔄 Refresh current request", use_container_width=True):
        #     _poll_active_request_once()
        #     st.rerun()
        # st.caption("🔄 Refresh current request: checks whether the request is finished.")

    # st.caption("Chat controls")


    if st.button("🆕 New chat", use_container_width=True):
        _cancel_active_request(reason="new_chat", silent=True)
        st.session_state.session_id = None
        st.session_state.history = []
        st.rerun()
    st.caption("🆕 New chat: starts a fresh conversation and clears the current chat history.")

    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()
    st.caption("🧹 Clear chat: removes the visible chat messages.")





# ---- Render chat history ----
for idx, m in enumerate(st.session_state.history):
    with st.chat_message(m["role"]):
        content = _strip_trailing_source_list(m["content"]) if m["role"] == "assistant" else m["content"]
        st.markdown(content)
        if m["role"] == "assistant":
            render_sources(m.get("sources", []), m.get("latency"), key_suffix=f"hist_{idx}")


# ---- Active request banner ----
if st.session_state.get("active_request_id"):
    rid = st.session_state["active_request_id"]
    started_at = st.session_state.get("active_started_at")

    with st.chat_message("assistant"):
        st.info(
            f"Working on your request…\n\n"
            f"- request_id: `{rid}`\n"
            # f"- elapsed: {elapsed:.1f}s"
        )


# ---- Input & start new request ----
prompt = st.chat_input("Chiedi qualcosa… / Ask a question… (Shift+Enter for newline)")

if prompt:
    try:
        # Cancel previous active request before starting a new one
        if st.session_state.get("active_request_id"):
           _cancel_active_request(reason="new_prompt")

        _start_request(prompt)
        st.rerun()

    except Exception as e:
        logger.exception("UI request start failed")
        _append_assistant_message(f"⚠️ Failed to start request: {e}", [], None)
        st.rerun()
