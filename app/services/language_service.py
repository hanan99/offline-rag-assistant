# app/services/language_service.py
# ✅✅
from __future__ import annotations

import re
from functools import lru_cache
from typing import Optional

from lingua import Language, LanguageDetectorBuilder

_LANG_KEYWORDS = {
    "it": ("italian","italiano","in italiano","lingua italiana","in italian"),
    "en": ("english","inglese","in english","in eng","english please","rispondi in inglese"),
}  # Explicit language request phrases that override auto-detection.


@lru_cache(maxsize=1)
def _get_lingua_detector():
    return LanguageDetectorBuilder.from_languages(
        Language.ITALIAN,
        Language.ENGLISH,
    ).build()



def _lingua_lang(text: str) -> Optional[str]:
    if not text or not text.strip():
        return None

    try:
        lang = _get_lingua_detector().detect_language_of(text)

        if lang == Language.ITALIAN:
            return "it"

        if lang == Language.ENGLISH:
            return "en"

        return None

    except Exception:
        return None



def _explicit_lang_from_query(q: str) -> Optional[str]:  # Detects if the user explicitly asked for a language in the text itself.
    ql = " " + (q or "").lower() + " "
    verbs = r"(answer|reply|respond|write|explain|please|kindly|rispondi|scrivi|spiega)"
    for code, variants in _LANG_KEYWORDS.items():
        for v in variants:
            if re.search(rf"\b{re.escape(v)}\b", ql) or re.search(rf"\b{verbs}.*\b{re.escape(v)}\b", ql):
                return code
    return None


def decide_lang(
    user_text: str,
    req_lang: Optional[str],
    hdr_lang_hint: Optional[str],
) -> str:
    # 1. Explicit UI/API selection.
    if req_lang in ("it", "en"):
        return req_lang

    # 2. Explicit instruction in the current message.
    explicit = _explicit_lang_from_query(user_text)
    if explicit in ("it", "en"):
        return explicit

    # 3. Mirror the language actually written by the user.
    detected = _lingua_lang(user_text)
    if detected in ("it", "en"):
        return detected

    # 4. Use browser/header language only when detection is inconclusive.
    if hdr_lang_hint in ("it", "en"):
        return hdr_lang_hint

    # 5. Stable final fallback.
    return "en"