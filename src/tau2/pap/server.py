"""Expose the transport-independent conversation store through FastAPI."""

from typing import Callable, Optional

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from tau2.agent.base_agent import HalfDuplexAgent
from tau2.agent.llm_agent import LLMAgent
from tau2.domains.airline.data_model import FlightDB
from tau2.domains.airline.environment import get_environment
from tau2.environment.environment import Environment
from tau2.pap.conversations import (
    ConversationError,
    ConversationStore,
    SessionIdentity,
    SessionValidator,
    UnverifiedSessionValidator,
)
from tau2.pap.runner import HalfDuplexTurnRunner


def create_app(store: ConversationStore, validator: SessionValidator) -> FastAPI:
    """Create a Poppy 1.0 conversation application."""
    app = FastAPI()

    def identity(request: Request) -> SessionIdentity:
        if request.headers.get("Poppy-Version") != "1.0":
            raise ConversationError(400, "version_unsupported")
        header = request.headers.get("Poppy-Session")
        if not header:
            raise ConversationError(400, "invalid_session")
        return validator.validate(header)

    def wait(value: Optional[str]) -> Optional[int]:
        if value is None:
            return None
        try:
            seconds = int(value)
        except ValueError:
            raise ConversationError(400, "invalid_request") from None
        if seconds < 0 or seconds > 30:
            raise ConversationError(400, "invalid_request")
        return seconds

    @app.post("/poppy/conversations")
    async def start(request: Request) -> JSONResponse:
        try:
            result = await run_in_threadpool(
                store.start,
                identity(request),
                await request.json(),
                wait(request.query_params.get("wait")),
                request.query_params.get("cursor"),
            )
            return JSONResponse(result.body, status_code=result.status)
        except ConversationError as error:
            return JSONResponse({"error": error.code}, status_code=error.status)

    @app.post("/poppy/conversations/{conversation_id}/messages")
    async def send(conversation_id: str, request: Request) -> JSONResponse:
        try:
            result = await run_in_threadpool(
                store.send,
                identity(request),
                conversation_id,
                await request.json(),
                wait(request.query_params.get("wait")),
                request.query_params.get("cursor"),
            )
            return JSONResponse(result.body, status_code=result.status)
        except ConversationError as error:
            return JSONResponse({"error": error.code}, status_code=error.status)

    @app.get("/poppy/conversations/{conversation_id}/events")
    async def events(conversation_id: str, request: Request) -> JSONResponse:
        try:
            result = await run_in_threadpool(
                store.events,
                identity(request),
                conversation_id,
                request.query_params.get("cursor"),
                wait(request.query_params.get("wait")),
            )
            return JSONResponse(result.body, status_code=result.status)
        except ConversationError as error:
            return JSONResponse({"error": error.code}, status_code=error.status)

    @app.post("/poppy/conversations/{conversation_id}/close")
    async def close(conversation_id: str, request: Request) -> JSONResponse:
        try:
            result = await run_in_threadpool(
                store.close, identity(request), conversation_id, await request.json()
            )
            return JSONResponse(result.body, status_code=result.status)
        except ConversationError as error:
            return JSONResponse({"error": error.code}, status_code=error.status)

    return app


def create_airline_app(
    llm: str,
    llm_args: Optional[dict] = None,
    db: Optional[FlightDB] = None,
    validator: Optional[SessionValidator] = None,
    agent_factory: Optional[Callable[[Environment], HalfDuplexAgent]] = None,
) -> FastAPI:
    """Expose fresh airline agents through one shared original environment."""
    environment = get_environment(db)

    def runner_factory() -> HalfDuplexTurnRunner:
        if agent_factory is None:
            agent = LLMAgent(
                tools=environment.get_tools(),
                domain_policy=environment.get_policy(),
                llm=llm,
                llm_args=llm_args,
            )
        else:
            agent = agent_factory(environment)
        return HalfDuplexTurnRunner(agent, environment)

    return create_app(
        ConversationStore(runner_factory),
        validator or UnverifiedSessionValidator(),
    )
