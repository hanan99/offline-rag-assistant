# app/api/main.py
# ✅✅
from fastapi import FastAPI
from core.logging import setup_logging
from storage.chat_store import init_db
from api.routes.health import router as health_router
from api.routes.diag import router as diag_router
from api.routes.search import router as search_router
from api.routes.chat import router as chat_router

logger = setup_logging()                                        # Initializes application logging once at import/startup.

def create_app() -> FastAPI:                                    # Creates and configures the FastAPI application instance.
    app = FastAPI(title="Company Chatbot API")                  # Main API object exposed to Uvicorn/Gunicorn.
    init_db()                                                   # Ensures the chat history database/tables exist before requests start.
    app.include_router(health_router)                           # Registers /health endpoint.
    app.include_router(diag_router)                             # Registers /diag/retriever endpoint.
    app.include_router(search_router)                           # Registers /search endpoint.
    app.include_router(chat_router)                             # Registers /chat and /chat/continue endpoints.
    return app

app = create_app()                                              # Actual ASGI app instance imported by the server.