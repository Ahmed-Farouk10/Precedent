from __future__ import annotations

import logging
import re
from typing import Any

import networkx as nx

from src.graph.querier import GraphQuerier
from src.models import RetrievedDocument

logger = logging.getLogger(__name__)


class RetrieverAgent:
    def __init__(self, graph: nx.DiGraph) -> None:
        self.querier = GraphQuerier(graph)
        self.graph = graph

    async def retrieve(
        self, question: str, entities: list[str], strategy: str, top_k: int = 8
    ) -> list[RetrievedDocument]:
        keyword = self._extract_keywords(question, entities)
        logger.info("Retrieving legal documents with strategy=%s, keyword=%s", strategy, keyword)

        if strategy == "graph":
            return await self._graph_retrieve(keyword, entities, top_k)
        elif strategy == "vector":
            return await self._vector_retrieve(keyword, top_k)
        else:
            graph_docs = await self._graph_retrieve(keyword, entities, top_k // 2)
            vector_docs = await self._vector_retrieve(keyword, top_k // 2)
            return self._deduplicate(graph_docs + vector_docs)[:top_k]

    async def _graph_retrieve(self, keyword: str, entities: list[str], top_k: int) -> list[RetrievedDocument]:
        results: list[RetrievedDocument] = []
        seen: set[str] = set()

        for entity in entities[:5]:
            neighborhood = self.querier.n_hop_neighborhood(entity, n=2)
            for node in neighborhood:
                nid = node["node_id"]
                if nid not in seen:
                    seen.add(nid)
                    results.append(RetrievedDocument(
                        node_id=nid,
                        label=node["label"],
                        source_file=node["source_file"],
                        source_location=node.get("source_location", ""),
                        content=self._node_context(nid),
                        score=0.8,
                        retrieval_method="graph",
                    ))

        search_results = self.querier.search_nodes(keyword, limit=top_k)
        for node in search_results:
            nid = node["node_id"]
            if nid not in seen:
                seen.add(nid)
                results.append(RetrievedDocument(
                    node_id=nid,
                    label=node["label"],
                    source_file=node["source_file"],
                    source_location=node.get("source_location", ""),
                    content=self._node_context(nid),
                    score=0.6,
                    retrieval_method="graph",
                ))

        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    async def _vector_retrieve(self, keyword: str, top_k: int) -> list[RetrievedDocument]:
        results: list[RetrievedDocument] = []
        keyword_parts = keyword.lower().split()
        for nid, ndata in self.graph.nodes(data=True):
            label = str(ndata.get("label", "")).lower()
            source = str(ndata.get("source_file", "")).lower()
            text = f"{label} {source}"
            score = self._keyword_score(text, keyword_parts)
            if score > 0:
                results.append(RetrievedDocument(
                    node_id=nid,
                    label=ndata.get("label", nid),
                    source_file=ndata.get("source_file", ""),
                    source_location=ndata.get("source_location", ""),
                    content=self._node_context(nid),
                    score=score,
                    retrieval_method="vector",
                ))
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    def _keyword_score(self, text: str, keywords: list[str]) -> float:
        score = 0.0
        for kw in keywords:
            if len(kw) < 2:
                continue
            if kw == text or kw in text.split():
                score += 1.0
            elif kw in text:
                score += 0.5
        return min(score / max(len(keywords), 1), 1.0)

    def _node_context(self, node_id: str) -> str:
        ndata = self.graph.nodes[node_id]
        label = ndata.get("label", node_id)
        source_file = ndata.get("source_file", "")
        source_loc = ndata.get("source_location", "")
        node_type = ndata.get("file_type", "case_law")
        neighbors: list[str] = []
        for _, tgt, edata in self.graph.out_edges(node_id, data=True):
            tgt_label = self.graph.nodes[tgt].get("label", tgt)
            rel = edata.get("relation", "related_to")
            neighbors.append(f"{rel} -> {tgt_label}")
        for src, _, edata in self.graph.in_edges(node_id, data=True):
            src_label = self.graph.nodes[src].get("label", src)
            rel = edata.get("relation", "related_to")
            neighbors.append(f"{src_label} -[{rel}]-> node")
        ctx = f"Legal Entity: {label}\nType: {node_type}\nSource: {source_file} ({source_loc})\n"
        if neighbors:
            ctx += "Citation Relations:\n  " + "\n  ".join(neighbors[:10])
        return ctx

    def _extract_keywords(self, question: str, entities: list[str]) -> str:
        combined = question
        if entities:
            combined += " " + " ".join(entities)
        words = re.findall(r"[a-zA-Z_]\w*", combined.lower())
        stopwords = {"what", "is", "the", "a", "an", "in", "of", "to", "and", "for", "how", "does", "do", "are", "can", "i", "you", "it", "on", "that", "with", "this", "from", "as", "be", "or", "by", "not", "but", "at", "we", "they", "has", "have", "was", "if", "all", "will", "no", "find", "about", "case", "law", "legal", "which", "there", "their", "under", "would", "should"}
        keywords = [w for w in words if w not in stopwords and len(w) > 1]
        return " ".join(keywords[:10])

    @staticmethod
    def _deduplicate(docs: list[RetrievedDocument]) -> list[RetrievedDocument]:
        seen: set[str] = set()
        result: list[RetrievedDocument] = []
        for doc in docs:
            if doc.node_id not in seen:
                seen.add(doc.node_id)
                result.append(doc)
        return result
