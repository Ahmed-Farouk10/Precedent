from __future__ import annotations

import logging

from fastapi import APIRouter, Request

from src.agents.context_agent import ContextAwareAgent
from src.agents.curation_agent import CurationAgent
from src.agents.verification_agent import VerificationAgent
from src.models import (
    ContextAwareRequest,
    ContextAwareResponse,
    CurateRequest,
    CurateResponse,
    ErrorResponse,
    VerificationRequest,
    VerificationResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _get_client(request: Request):
    return request.app.state.openai_client


def _get_model(request: Request) -> str:
    return getattr(request.app.state, "model", "deepseek-v4-pro")


def _get_graph(request: Request):
    from src.graph.builder import KnowledgeGraphBuilder
    if not hasattr(request.app.state, "graph") or request.app.state.graph is None:
        builder = KnowledgeGraphBuilder()
        graph, _, _ = builder.build()
        request.app.state.graph = graph
    return request.app.state.graph


_curation_agent: CurationAgent | None = None


def _get_curation_agent(request: Request) -> CurationAgent:
    global _curation_agent
    if _curation_agent is None:
        graph = _get_graph(request)
        _curation_agent = CurationAgent(_get_client(request), graph, _get_model(request))
    _curation_agent.graph = _get_graph(request)
    return _curation_agent


@router.post(
    "/query/context-aware",
    response_model=ContextAwareResponse,
    responses={500: {"model": ErrorResponse}},
)
async def context_aware_query(request: Request, body: ContextAwareRequest) -> ContextAwareResponse:
    """
    Submit a legal research question with user context (jurisdiction, practice area, client type).
    The answer is tailored to the attorney's profile, focusing on relevant jurisdiction
    and matching the appropriate expertise level.
    """
    client = _get_client(request)
    graph = _get_graph(request)
    model = _get_model(request)

    agent = ContextAwareAgent(client, graph, model)
    result = await agent.query(
        question=body.question,
        user_context=body.context,
        strategy_override=body.strategy.value if body.strategy else None,
    )

    curation = _get_curation_agent(request)
    curation.log_query(body.question)

    return result


@router.post(
    "/query/verification",
    response_model=VerificationResponse,
    responses={500: {"model": ErrorResponse}},
)
async def verification_query(request: Request, body: VerificationRequest) -> VerificationResponse:
    """
    Cross-verify a legal research answer across multiple sources.
    Cross-references knowledge graph, vector search, and Shepardized citation data
    to identify conflicting authority and determine the most reliable answer.
    """
    client = _get_client(request)
    graph = _get_graph(request)
    model = _get_model(request)

    agent = VerificationAgent(client, graph, model)
    result = await agent.verify(
        question=body.question,
        include_raw_search=body.include_raw_search,
    )

    curation = _get_curation_agent(request)
    curation.log_query(body.question)

    return result


@router.post(
    "/knowledge/curate",
    response_model=CurateResponse,
    responses={500: {"model": ErrorResponse}},
)
async def curate_knowledge(request: Request, body: CurateRequest) -> CurateResponse:
    """
    Curate the legal knowledge graph by analyzing recent queries.
    Identifies gaps in coverage (jurisdictions not covered, overruled cases, missing statutes),
    and updates confidence scores on legal facts based on Shepardized citation analysis.
    """
    graph = _get_graph(request)

    curation = _get_curation_agent(request)

    result = await curation.curate(
        recent_queries=body.recent_queries,
        max_gaps=body.max_gaps,
        update_confidence=body.update_confidence,
    )

    request.app.state.graph = graph

    return result
