"""Dependencies that read the services `main.lifespan` places on `app.state`."""

from typing import TYPE_CHECKING

import asyncpg
from fastapi import Request

from app.config import Settings
from app.gateway.types import Gateway
from app.rag.types import Retriever

if TYPE_CHECKING:
    from app.agent.service import AgentService
    from app.gateway.providers.mock import FailureStore
    from app.rag.ingestion import IngestionService


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_pool(request: Request) -> asyncpg.Pool:
    return request.app.state.pool


def get_gateway(request: Request) -> Gateway:
    return request.app.state.gateway


def get_failures(request: Request) -> "FailureStore":
    return request.app.state.failures


def get_retriever(request: Request) -> Retriever:
    return request.app.state.retriever


def get_ingestion(request: Request) -> "IngestionService":
    return request.app.state.ingestion


def get_agent(request: Request) -> "AgentService":
    return request.app.state.agent
