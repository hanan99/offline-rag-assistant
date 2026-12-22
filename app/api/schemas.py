# app/api/schemas.py
# ✅✅
from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field, AliasChoices


class ChatRequest(BaseModel):                                                       # Used by: @router.post("/chat") def chat(req: ChatRequest, ...)
    q: str = Field(validation_alias=AliasChoices("q", "message", "query"))          # User question text; accepts q, message, or query.
    session_id: Optional[str] = None                                                # Lets the client continue/use a specific DB-backed chat session.
    lang: Optional[str] = None                                                      # Optional explicit language override, usually "it" or "en".
    scope: Optional[str] = None                                                     # Which corpus to search: "mixed" | "wiki" | "znuny".


class SearchReq(BaseModel):                                                         # Used by: @router.post("/search") def search(req: SearchReq)
    q: str = Field(validation_alias=AliasChoices("q", "query", "message"))          # Query text for retrieval preview.
    k: Optional[int] = None                                                         # Number of results requested.
    min_score: Optional[float] = None                                               # Optional override for similarity threshold.
    source_filter: Optional[str] = None                                             # Optional source filter to narrow results.
    parent_filter: Optional[str] = None                                             # Optional parent_id filter to narrow results.
    scope: Optional[str] = None                                                     # Which corpus to search: "mixed" | "wiki" | "znuny".
    full_text: bool = False                                                         # If true, return full text; otherwise return a truncated snippet.
    for_chat: bool = False                                                          # If true, retrieval may use the chat-oriented path (hybrid/rerank/trimming depending on retriever logic).


class Turn(BaseModel):                                                              # Used by: in-memory conversation store (CONV) for /chat/continue.
    role: str                                                                       # Message role, usually "user" or "assistant".
    content: str                                                                    # Message text content.
    ts: float                                                                       # Unix timestamp for ordering/history tracking.


class ChatContinueIn(BaseModel):                                                    # Used by: @router.post("/chat/continue")
    q: str = Field(validation_alias=AliasChoices("q", "message", "query"))          # User question text; accepts q, message, or query.
    conversation_id: Optional[str] = None                                           # If provided, continue that RAM-backed thread; if missing, create a new UUID.
    scope: Optional[str] = None                                                     # Which corpus to search: "mixed" | "wiki" | "znuny".