"""
FastAPI proxy gateway.

Flow per request:
    1. Receive user message
    2. Run PiiPipeline.mask()  → masked_text + session_id
    3. Forward masked_text to LLM
    4. De-mask LLM response (placeholder → original)
    5. Return clean response to caller

Streaming flow:
    Same, but LLM tokens are buffered and de-masked on-the-fly.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from src.pipeline.pipeline import PiiPipeline
from src.proxy.session import BaseSessionCache, build_session_cache
from src.rules.regex_detector import RegexDetector
from src.utils.logging import configure_logging


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: str
    content: str


class ProxyRequest(BaseModel):
    messages: list[ChatMessage]
    model: str = "gpt-4o-mini"
    stream: bool = False
    session_id: str | None = Field(default=None, description="Re-use existing session")
    extra: dict[str, Any] = Field(default_factory=dict)


class ProxyResponse(BaseModel):
    session_id: str
    masked_messages: list[ChatMessage]
    llm_response: str
    demasked_response: str


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------


class AppState:
    pipeline: PiiPipeline
    cache: BaseSessionCache
    llm_base_url: str
    llm_api_key: str


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    state: AppState = app.state  # type: ignore[assignment]

    state.pipeline = PiiPipeline(detectors=[RegexDetector()])
    state.cache = build_session_cache("memory")
    state.llm_base_url = "https://api.openai.com/v1"
    state.llm_api_key = ""

    logger.info("PDN Masker proxy gateway started")
    yield
    logger.info("PDN Masker proxy gateway shutting down")


def create_app() -> FastAPI:
    app = FastAPI(
        title="PDN Masker Proxy",
        version="0.1.0",
        description="PII masking proxy gateway for LLM requests",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat", response_model=ProxyResponse)
    async def chat(req: ProxyRequest, request: Request) -> Any:
        state: AppState = request.app.state  # type: ignore[assignment]

        # Mask last user message (extend to all messages if needed)
        last_user = next(
            (m for m in reversed(req.messages) if m.role == "user"), None
        )
        if last_user is None:
            raise HTTPException(status_code=400, detail="No user message found.")

        masking_result = state.pipeline.mask(last_user.content)

        session_id = req.session_id or state.cache.new_id()
        state.cache.save(session_id, masking_result)

        masked_messages = [
            ChatMessage(
                role=m.role,
                content=masking_result.masked_text if m is last_user else m.content,
            )
            for m in req.messages
        ]

        llm_payload = {
            "model": req.model,
            "messages": [m.model_dump() for m in masked_messages],
            **req.extra,
        }

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{state.llm_base_url}/chat/completions",
                json=llm_payload,
                headers={"Authorization": f"Bearer {state.llm_api_key}"},
            )
        resp.raise_for_status()
        llm_text: str = resp.json()["choices"][0]["message"]["content"]
        demasked = masking_result.demask(llm_text)

        return ProxyResponse(
            session_id=session_id,
            masked_messages=masked_messages,
            llm_response=llm_text,
            demasked_response=demasked,
        )

    return app


app = create_app()
