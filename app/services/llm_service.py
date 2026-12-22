# app/services/llm_service.py
# ✅✅
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import requests

from core.settings import (
    OLLAMA_URL,
    OLLAMA_OPTIONS,
    LLM_MODEL,
    GEN_NUM_CTX,
    OLLAMA_TIMEOUT_GENERATE,
    OLLAMA_TIMEOUT_CHAT,
)

_SESSION = requests.Session()                                           # Reuses HTTP connections to Ollama; reduces overhead and avoids repeated TCP setup.


def usage_zero() -> Dict[str, int]:                                     # Returns an empty usage structure when the LLM call fails or times out.
    return {
        "prompt_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "num_ctx": GEN_NUM_CTX,
    }


def _usage_from_ollama_json(data: Dict[str, Any]) -> Dict[str, int]:  # Converts Ollama token-count fields into your internal usage format.
    pt = int(data.get("prompt_eval_count") or 0)
    ot = int(data.get("eval_count") or 0)
    return {
        "prompt_tokens": pt,
        "output_tokens": ot,
        "total_tokens": pt + ot,
        "num_ctx": GEN_NUM_CTX,
    }


def _timeout_tuple(read_timeout_s: int, connect_timeout_s: int = 5) -> Tuple[int, int]:  # requests uses timeout=(connect, read).
    return (connect_timeout_s, read_timeout_s)


def ollama_generate(
    prompt: str,
    *,
    model: Optional[str] = None,
    options: Optional[Dict[str, Any]] = None,
    timeout: Optional[int] = None,
) -> Dict[str, Any]:
    mdl = model or LLM_MODEL                                                            # Use explicit model if provided, else default configured model.
    opts = options or OLLAMA_OPTIONS                                                    # Use explicit generation options if provided, else defaults from settings.
    read_timeout = int(timeout if timeout is not None else OLLAMA_TIMEOUT_GENERATE)     # Read timeout for /api/generate.

    try:
        r = _SESSION.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": mdl,
                "prompt": prompt,
                "stream": False,
                "options": opts,
                "keep_alive": "24h",
            },
            timeout=_timeout_tuple(read_timeout),
        )
        r.raise_for_status()
        data = r.json()
        text = (data.get("response") or "").strip()
        return {
            "text": text,
            "usage": _usage_from_ollama_json(data),
            "raw": data,
        }
    except requests.exceptions.Timeout as e:
        return {
            "text": "",
            "usage": usage_zero(),
            "raw": {"error": "timeout", "detail": str(e)},
        }
    except requests.exceptions.RequestException as e:
        return {
            "text": "",
            "usage": usage_zero(),
            "raw": {"error": "request_error", "detail": str(e)},
        }


def ollama_chat(
    messages: List[Dict[str, str]],
    *,
    model: Optional[str] = None,
    options: Optional[Dict[str, Any]] = None,
    timeout: Optional[int] = None,
) -> Dict[str, Any]:
    mdl = model or LLM_MODEL                                                        # Use explicit model if provided, else default configured model.
    opts = options or OLLAMA_OPTIONS                                                # Use explicit generation options if provided, else defaults from settings.
    read_timeout = int(timeout if timeout is not None else OLLAMA_TIMEOUT_CHAT)     # Read timeout for /api/chat.

    try:
        r = _SESSION.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": mdl,
                "messages": messages,
                "stream": False,
                "options": opts,
                "keep_alive": "24h",
            },
            timeout=_timeout_tuple(read_timeout),
        )
        r.raise_for_status()
        data = r.json()
        text = ((data.get("message") or {}).get("content") or data.get("response") or "").strip()
        return {
            "text": text,
            "usage": _usage_from_ollama_json(data),
            "raw": data,
        }
    except requests.exceptions.Timeout as e:
        return {
            "text": "",
            "usage": usage_zero(),
            "raw": {"error": "timeout", "detail": str(e)},
        }
    except requests.exceptions.RequestException as e:
        return {
            "text": "",
            "usage": usage_zero(),
            "raw": {"error": "request_error", "detail": str(e)},
        }