# app/services/name_validation_service.py
# ✅✅
from __future__ import annotations

import json
import re
from typing import Dict, List

from services.llm_service import ollama_generate

_JSON_RE = re.compile(r"\{.*\}", re.S)  # Extracts the main JSON object from the model output.
_CACHE: Dict[str, Dict] = {}  # In-memory cache keyed by normalized candidate text to avoid repeated LLM calls.



def classify_names_llm(
    candidates: List[str],
    *,
    lang_hint: str = "en",
    timeout_s: int = 20,
) -> List[Dict]:
    """
    Returns a list of dicts with:
      {text, is_person, confidence, reason}

    Used to validate whether extracted candidate strings are real person names.
    """
    items = [c.strip() for c in candidates if (c or "").strip()]
    if not items:
        return []

    cached_results: Dict[str, Dict] = {}
    to_check: List[str] = []

    role_like_re = re.compile(
        r"\b(responsabile|manager|referente|team|supporto|sistemi|systems|"
        r"office|ufficio|department|departments|reparto|servizio|helpdesk|"
        r"contact|contatto|email|mail|telefono|phone|server|hostname|host|ticket)\b",
        re.I,
    )

    for x in items:
        key = x.lower().strip()

        if key in _CACHE:
            cached_results[key] = _CACHE[key]
            continue

        # hard local negatives before calling the LLM
        if (
            "@" in x
            or re.search(r"\d", x)
            or role_like_re.search(x)
            or len(x.split()) > 4
            or len(x.strip()) < 3
        ):
            one = {
                "text": x,
                "is_person": False,
                "confidence": 0.0,
                "reason": "local_non_person_rule",
            }
            _CACHE[key] = one
            cached_results[key] = one
            continue

        to_check.append(x)

    llm_results: List[Dict] = []

    if to_check:
        prompt = (
            "You are a strict classifier.\n"
            "Task: Decide if each item is a real PERSON NAME or not.\n"
            "Rules:\n"
            "- Output ONLY valid JSON (no markdown).\n"
            "- For each item return: text, is_person (true/false), confidence (0-1), reason (short).\n"
            "- A PERSON NAME must refer to an actual human being.\n"
            "- If the item is a company, role, department, office, team, location, city, region, email, hostname, ticket id, or generic phrase -> is_person=false.\n"
            "- Examples of NOT person names: 'Responsabile Sistemi', 'IT Manager', 'Castelfranco Veneto', 'Padova', 'Support Team'.\n"
            "- If unsure, set is_person=false and confidence<=0.6.\n\n"
            f"LANG_HINT: {lang_hint}\n"
            "ITEMS:\n" + "\n".join(f"- {x}" for x in to_check) + "\n"
            "\nReturn JSON with this shape:\n"
            '{"results":[{"text":"...","is_person":true,"confidence":0.9,"reason":"..."}]}\n'
        )

        rr = ollama_generate(prompt, timeout=timeout_s)
        raw = (rr.get("text") or "").strip()

        m = _JSON_RE.search(raw)
        if m:
            try:
                obj = json.loads(m.group(0))
                for r in (obj.get("results") or []):
                    one = {
                        "text": str(r.get("text", "")).strip(),
                        "is_person": bool(r.get("is_person", False)),
                        "confidence": float(r.get("confidence", 0.0) or 0.0),
                        "reason": str(r.get("reason", "")).strip()[:120],
                    }

                    # extra hardening: if the LLM says true for something role-like, force false
                    txt = one["text"]
                    if role_like_re.search(txt):
                        one["is_person"] = False
                        one["confidence"] = 0.0
                        one["reason"] = "postcheck_role_like"

                    llm_results.append(one)

                    k = one["text"].lower().strip()
                    if k:
                        _CACHE[k] = one
            except Exception:
                llm_results = [
                    {"text": x, "is_person": False, "confidence": 0.0, "reason": "LLM_json_parse_error"}
                    for x in to_check
                ]
                for one in llm_results:
                    k = one["text"].lower().strip()
                    if k:
                        _CACHE[k] = one
        else:
            llm_results = [
                {"text": x, "is_person": False, "confidence": 0.0, "reason": "LLM_output_not_json"}
                for x in to_check
            ]
            for one in llm_results:
                k = one["text"].lower().strip()
                if k:
                    _CACHE[k] = one

    llm_map = {(r["text"] or "").lower().strip(): r for r in llm_results}

    final: List[Dict] = []
    for x in items:
        k = x.lower().strip()
        if k in cached_results:
            final.append(cached_results[k])
        else:
            final.append(
                llm_map.get(k)
                or {"text": x, "is_person": False, "confidence": 0.0, "reason": "missing"}
            )

    return final