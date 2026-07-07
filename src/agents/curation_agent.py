from __future__ import annotations

import json
import logging
from collections import Counter

import networkx as nx
from openai import OpenAI

from src.graph.querier import GraphQuerier
from src.models import CurateResponse, FactConfidenceUpdate, KnowledgeGap

logger = logging.getLogger(__name__)

GAP_ANALYSIS_PROMPT = """You are a legal knowledge base curator. Analyze recent legal research queries to identify gaps in case law and statutory coverage.

Recent queries:
{recent_queries}

Legal knowledge graph summary:
- Total nodes: {node_count}
- Total edges: {edge_count}
- Top entities: {top_entities}

Identify up to {max_gaps} knowledge gaps:
1. Jurisdictions not covered (e.g., no cases from a specific circuit or state)
2. Overruled cases still marked as good law in the graph
3. Practice areas or legal topics that queries ask about but the graph has little/no coverage for
4. Missing controlling authority (e.g., Supreme Court precedent for a frequently queried issue)
5. Citation chains that are incomplete (missing intermediate appellate decisions)

For each gap provide:
- "topic": the topic name (jurisdiction, practice area, or legal issue)
- "reason": why this is a gap (e.g., "No cases from Ninth Circuit on this issue", "Smith v. Jones was overruled by later authority")
- "suggested_documents": list of document types to add (e.g., "Federal Reporter 3d volumes 300-350", "California Labor Code sections")
- "estimated_impact": float 0.0-1.0

Return a JSON object with a "gaps" array of gap objects. No other text."""

CONFIDENCE_UPDATE_PROMPT = """You are a legal knowledge graph confidence evaluator. Review the following legal facts in light of recent query patterns and Shepardized citation checks.

Recent queries:
{recent_queries}

Facts to evaluate:
{facts}

Determine if any facts should have their confidence updated:
- "SHEPARDIZED" — confirmed as good law by citation analysis
- "OVERRULED" — subsequent authority has overruled or abrogated this precedent
- "DISTINGUISHED" — authority is valid but limited to its specific facts
- "INFERRED" — suggested by context but not directly confirmed
- "DEPRECATED" — queries suggest this legal authority may be outdated
- "EXTRACTED" — keep current confidence

Return a JSON object with an "updates" array of objects with:
- "node_id": string
- "label": string
- "old_confidence": string
- "new_confidence": string
- "reason": string

No other text."""


class CurationAgent:

    def __init__(self, client: OpenAI, graph: nx.DiGraph, model: str = "deepseek-v4-pro") -> None:
        self.client = client
        self.graph = graph
        self.model = model
        self.query_log: list[str] = []

    def log_query(self, question: str) -> None:
        self.query_log.append(question)
        if len(self.query_log) > 1000:
            self.query_log = self.query_log[-500:]

    async def curate(
        self,
        recent_queries: list[str],
        max_gaps: int = 5,
        update_confidence: bool = True,
    ) -> CurateResponse:
        queries_to_analyze = recent_queries if recent_queries else self.query_log[-50:]
        logger.info("Curating legal knowledge base with %d queries", len(queries_to_analyze))

        gaps = await self._identify_gaps(queries_to_analyze, max_gaps)
        confidence_updates: list[FactConfidenceUpdate] = []

        if update_confidence:
            confidence_updates = await self._update_confidence_scores(queries_to_analyze, gaps)

        summary = self._build_summary(gaps, confidence_updates, len(queries_to_analyze))

        return CurateResponse(
            gaps_identified=gaps,
            confidence_updates=confidence_updates,
            summary=summary,
            query_count_analyzed=len(queries_to_analyze),
        )

    async def _identify_gaps(
        self,
        queries: list[str],
        max_gaps: int,
    ) -> list[KnowledgeGap]:
        querier = GraphQuerier(self.graph)
        graph_stats = querier.get_stats()
        central_entities = querier.find_central_entities(top_k=10)
        top_entity_names = [e["label"] for e in central_entities]

        queries_text = "\n".join(f"- {q}" for q in queries[-30:])
        entities_text = "\n".join(f"- {e}" for e in top_entity_names[:10])

        prompt = GAP_ANALYSIS_PROMPT.format(
            recent_queries=queries_text,
            node_count=graph_stats.node_count,
            edge_count=graph_stats.edge_count,
            top_entities=entities_text,
            max_gaps=max_gaps,
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=1024,
        )

        raw = response.choices[0].message.content or "{}"
        raw = raw.strip()
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:-1]) if len(lines) > 2 else raw

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Gap analysis JSON parse failed. Raw: %s", raw[:200])
            return self._fallback_gap_analysis(queries, max_gaps)

        gaps = data.get("gaps", [])
        if not isinstance(gaps, list):
            gaps = []

        return [
            KnowledgeGap(
                topic=g.get("topic", ""),
                reason=g.get("reason", ""),
                suggested_documents=g.get("suggested_documents", []),
                estimated_impact=float(g.get("estimated_impact", 0.5)),
            )
            for g in gaps[:max_gaps]
        ]

    async def _update_confidence_scores(
        self,
        queries: list[str],
        gaps: list[KnowledgeGap],
    ) -> list[FactConfidenceUpdate]:
        if self.graph.number_of_nodes() == 0:
            return []

        facts: list[str] = []
        node_list: list[str] = []
        for nid in list(self.graph.nodes())[:20]:
            ndata = self.graph.nodes[nid]
            label = ndata.get("label", nid)
            confidence = "EXTRACTED"
            for _, _, edata in self.graph.out_edges(nid, data=True):
                confidence = edata.get("confidence", "EXTRACTED")
                break
            facts.append(f"Node: {nid} ({label}), current_confidence: {confidence}")
            node_list.append(nid)

        queries_text = "\n".join(f"- {q}" for q in queries[-15:])
        facts_text = "\n".join(facts[:15])

        prompt = CONFIDENCE_UPDATE_PROMPT.format(
            recent_queries=queries_text,
            facts=facts_text,
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=512,
        )

        raw = response.choices[0].message.content or "{}"
        raw = raw.strip()
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:-1]) if len(lines) > 2 else raw

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Confidence update JSON parse failed. Raw: %s", raw[:200])
            return []

        updates = data.get("updates", [])
        if not isinstance(updates, list):
            return []

        results: list[FactConfidenceUpdate] = []
        valid_confidences = {"SHEPARDIZED", "OVERRULED", "DISTINGUISHED", "INFERRED", "DEPRECATED", "EXTRACTED"}

        for u in updates[:10]:
            new_conf = u.get("new_confidence", "EXTRACTED")
            if new_conf not in valid_confidences:
                new_conf = "EXTRACTED"

            nid = u.get("node_id", "")
            if nid and self.graph.has_node(nid):
                old_conf = "EXTRACTED"
                for _, _, edata in self.graph.edges(nid, data=True):
                    old_conf = edata.get("confidence", "EXTRACTED")
                    break

                if old_conf != new_conf:
                    for _, tgt in self.graph.out_edges(nid):
                        self.graph[nid][tgt]["confidence"] = new_conf
                    for src, _ in self.graph.in_edges(nid):
                        self.graph[src][nid]["confidence"] = new_conf

            results.append(FactConfidenceUpdate(
                node_id=nid,
                label=u.get("label", ""),
                old_confidence=old_conf if nid else u.get("old_confidence", "EXTRACTED"),
                new_confidence=new_conf,
                reason=u.get("reason", ""),
            ))

        return results

    def _fallback_gap_analysis(
        self,
        queries: list[str],
        max_gaps: int,
    ) -> list[KnowledgeGap]:
        querier = GraphQuerier(self.graph)

        query_terms: Counter = Counter()
        for q in queries:
            for word in q.lower().split():
                if len(word) > 3:
                    query_terms[word] += 1

        gap_topics = [term for term, count in query_terms.most_common(max_gaps * 2)]
        gaps: list[KnowledgeGap] = []

        for topic in gap_topics:
            search_results = querier.search_nodes(topic, limit=3)
            if len(search_results) < 2:
                gaps.append(KnowledgeGap(
                    topic=topic,
                    reason=f"Few or no graph nodes found for '{topic}' despite being queried — possible gap in case law or statutory coverage",
                    suggested_documents=[f"Case reporters covering {topic}", f"Statutory materials for {topic}"],
                    estimated_impact=0.7,
                ))
            if len(gaps) >= max_gaps:
                break

        return gaps

    def _build_summary(
        self,
        gaps: list[KnowledgeGap],
        updates: list[FactConfidenceUpdate],
        query_count: int,
    ) -> str:
        parts: list[str] = []
        parts.append(f"Analyzed {query_count} recent legal queries.")

        if gaps:
            parts.append(f"Identified {len(gaps)} legal knowledge gaps:")
            for g in gaps:
                parts.append(f"  - {g.topic}: {g.reason}")
        else:
            parts.append("No significant legal knowledge gaps identified.")

        if updates:
            parts.append(f"Updated confidence on {len(updates)} legal facts.")
            for u in updates[:5]:
                parts.append(f"  - {u.label or u.node_id}: {u.old_confidence} -> {u.new_confidence}")
        else:
            parts.append("No confidence updates needed.")

        return "\n".join(parts)
