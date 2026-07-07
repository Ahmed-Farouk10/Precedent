from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import cast

import networkx as nx
from fastapi import APIRouter, Request

from src.agents.answer import AnswerAgent
from src.agents.retriever import RetrieverAgent
from src.agents.router import RouterAgent
from src.graph.builder import KnowledgeGraphBuilder
from src.graph.querier import GraphQuerier
from src.models import (
    ErrorResponse,
    GraphStats,
    QueryRequest,
    QueryResponse,
    RebuildResponse,
    RetrievedDocument,
    UploadResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def get_openai_client(request: Request):
    return request.app.state.openai_client


def get_graph(request: Request) -> nx.DiGraph:
    if not hasattr(request.app.state, "graph") or request.app.state.graph is None:
        builder = KnowledgeGraphBuilder()
        graph, _, _ = builder.build()
        request.app.state.graph = graph
    return cast(nx.DiGraph, request.app.state.graph)


@router.post("/query", response_model=QueryResponse, responses={500: {"model": ErrorResponse}})
async def query_endpoint(request: Request, body: QueryRequest) -> QueryResponse:
    """
    Submit a legal research question and receive an answer with citations from the knowledge graph.
    The router agent classifies the query (case_finding, statutory_interpretation, precedent_analysis, compliance_check)
    and selects the optimal retrieval strategy.
    """
    client = get_openai_client(request)
    graph = get_graph(request)
    question = body.question.strip()

    graph_path: list[str] = []

    if body.strategy is not None:
        strategy = body.strategy.value
    else:
        router_agent = RouterAgent(client)
        router_result = await router_agent.route(question)
        strategy = router_result.strategy.value

    retriever = RetrieverAgent(graph)
    documents = await retriever.retrieve(question, [], strategy)
    graph_path = [doc.node_id for doc in documents]

    answer_agent = AnswerAgent(client)
    answer_result = await answer_agent.generate(question, documents)

    return QueryResponse(
        answer=answer_result.answer,
        citations=answer_result.citations,
        graph_path=graph_path,
        strategy_used=strategy,
    )


@router.post("/upload", response_model=UploadResponse, responses={500: {"model": ErrorResponse}})
async def upload_endpoint(request: Request) -> UploadResponse:
    """
    Rebuild the legal knowledge graph from the corpus directory.
    Extracts legal entities: cases, statutes, parties, courts, judges, citations.
    """
    graph = get_graph(request)
    request_id = str(uuid.uuid4())[:8]
    builder = KnowledgeGraphBuilder()
    new_graph, files, graphify = builder.build()
    graph.clear()
    graph.add_nodes_from(new_graph.nodes(data=True))
    graph.add_edges_from(new_graph.edges(data=True))
    request.app.state.graph = graph
    return UploadResponse(
        status="success",
        message=f"Legal knowledge graph rebuilt: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges",
        file_name=f"rebuild_{request_id}",
        node_count=graph.number_of_nodes(),
    )


@router.post("/rebuild", response_model=RebuildResponse, responses={500: {"model": ErrorResponse}})
async def rebuild_endpoint(request: Request) -> RebuildResponse:
    """
    Full rebuild of the legal knowledge graph. Processes all corpus files and extracts
    case law, statutory, and regulatory entities with their citation relationships.
    """
    builder = KnowledgeGraphBuilder()
    graph, files_processed, graphify_loaded = builder.build()
    request.app.state.graph = graph
    return RebuildResponse(
        status="success",
        message=f"Legal knowledge graph rebuilt with {graph.number_of_nodes()} nodes and {graph.number_of_edges()} edges",
        node_count=graph.number_of_nodes(),
        edge_count=graph.number_of_edges(),
        files_processed=files_processed,
        graphify_files_loaded=graphify_loaded,
    )


@router.get("/graph/stats", response_model=GraphStats)
async def graph_stats_endpoint(request: Request) -> GraphStats:
    """Get statistics about the legal knowledge graph including community counts."""
    graph = get_graph(request)
    querier = GraphQuerier(graph)
    return querier.get_stats()


@router.get("/graph/path", response_model=dict)
async def graph_path_endpoint(request: Request, source: str, target: str) -> dict:
    """Find the shortest path between two legal entities (cases, statutes, parties) in the knowledge graph."""
    graph = get_graph(request)
    querier = GraphQuerier(graph)
    path = querier.shortest_path(source, target)
    return {"path": path, "length": len(path) - 1 if path else 0}


@router.get("/graph/citation-chain", response_model=dict)
async def citation_chain_endpoint(request: Request, case: str, max_depth: int = 5) -> dict:
    """
    Traverse the citation chain from a given case. Shows which cases cite this case
    and the chain of citing references (like KeyCite or Shepard's).
    """
    graph = get_graph(request)
    querier = GraphQuerier(graph)
    chain = querier.citation_chain(case, max_depth=max_depth)
    return {"case": case, "chain": chain, "depth": max_depth, "count": len(chain)}


@router.get("/graph/precedent-tree", response_model=dict)
async def precedent_tree_endpoint(
    request: Request,
    case: str,
    upstream: bool = True,
    downstream: bool = True,
) -> dict:
    """
    Show the precedent tree for a case: upstream (cases that cite or apply this case)
    and downstream (cases cited by or applied by this case).
    """
    graph = get_graph(request)
    querier = GraphQuerier(graph)
    tree = querier.precedent_tree(case, upstream=upstream, downstream=downstream)
    return tree


@router.get("/graph/neighbors", response_model=dict)
async def graph_neighbors_endpoint(request: Request, entity: str, hops: int = 2) -> dict:
    """Get the N-hop neighborhood of a legal entity (case, statute, party, court, judge)."""
    graph = get_graph(request)
    querier = GraphQuerier(graph)
    nodes = querier.n_hop_neighborhood(entity, n=hops)
    return {"entity": entity, "hops": hops, "neighbors": nodes, "count": len(nodes)}


@router.get("/graph/central", response_model=dict)
async def graph_central_endpoint(request: Request, top_k: int = 10) -> dict:
    """
    Find the most central legal entities (landmark cases, frequently cited statutes)
    in the knowledge graph by degree centrality.
    """
    graph = get_graph(request)
    querier = GraphQuerier(graph)
    entities = querier.find_central_entities(top_k=top_k)
    return {"central_entities": entities}


@router.get("/graph/search", response_model=dict)
async def graph_search_endpoint(request: Request, q: str, limit: int = 20) -> dict:
    """Search legal entities in the knowledge graph by keyword (case name, statute, party, court)."""
    graph = get_graph(request)
    querier = GraphQuerier(graph)
    nodes = querier.search_nodes(q, limit=limit)
    return {"query": q, "results": nodes, "count": len(nodes)}
