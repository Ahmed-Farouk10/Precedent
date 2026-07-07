from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path

import networkx as nx
from openai import OpenAI

from src.agents.answer import AnswerAgent
from src.agents.retriever import RetrieverAgent
from src.graph.querier import GraphQuerier
from src.models import (
    AnswerResult,
    ConflictingFact,
    RetrievedDocument,
    SourceEvidence,
    VerificationResponse,
)

logger = logging.getLogger(__name__)

VERIFICATION_SYNTHESIS_PROMPT = """You are a multi-source legal verification agent. You have received legal research answers from multiple retrieval sources for the same question. Your job is to cross-verify them, similar to Shepardizing citations.

Sources and their answers:
{sources_text}

Cross-verify the above legal answers and produce:
1. A consensus answer based on agreement across sources, noting controlling authority where applicable
2. Any conflicting facts (disagreements between sources — e.g., one source cites a case as good law, another shows it was overruled)
3. An agreement level: "full" (all sources consistent), "partial" (some agreement, some tension), or "none" (contradictory authority)
4. A confidence score between 0.0 and 1.0 based on source agreement and authority hierarchy (Supreme Court > Circuit > District)
5. A brief verification summary identifying the most reliable authority

Return a JSON object with keys:
- "consensus_answer": string
- "conflicting_facts": list of objects with "fact", "source_a", "claim_a", "source_b", "claim_b", "resolution"
- "agreement_level": "full", "partial", or "none"
- "confidence_score": float
- "verification_summary": string

No other text outside the JSON object."""


class VerificationAgent:

    def __init__(self, client: OpenAI, graph: nx.DiGraph, model: str = "deepseek-v4-pro") -> None:
        self.client = client
        self.graph = graph
        self.model = model

    async def verify(
        self,
        question: str,
        include_raw_search: bool = True,
    ) -> VerificationResponse:
        logger.info("Multi-source legal verification for: %s", question[:100])

        sources_used: list[SourceEvidence] = []

        graph_task = self._verify_from_graph(question)
        vector_task = self._verify_from_vector(question)

        tasks = [graph_task, vector_task]
        if include_raw_search:
            raw_task = self._verify_from_shepardized(question)
            tasks.append(raw_task)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, SourceEvidence):
                sources_used.append(result)
            elif isinstance(result, Exception):
                logger.warning("Verification source failed: %s", result)

        if len(sources_used) == 0:
            return VerificationResponse(
                consensus_answer="Unable to retrieve legal authority from any source.",
                conflicting_facts=[],
                sources_used=[],
                agreement_level="none",
                confidence_score=0.0,
                verification_summary="All retrieval sources failed.",
            )

        consensus = await self._synthesize_consensus(question, sources_used)

        return VerificationResponse(
            consensus_answer=consensus.get("consensus_answer", ""),
            conflicting_facts=[
                ConflictingFact(
                    fact=cf.get("fact", ""),
                    source_a=cf.get("source_a", ""),
                    claim_a=cf.get("claim_a", ""),
                    source_b=cf.get("source_b", ""),
                    claim_b=cf.get("claim_b", ""),
                    resolution=cf.get("resolution", ""),
                )
                for cf in consensus.get("conflicting_facts", [])
            ],
            sources_used=sources_used,
            agreement_level=consensus.get("agreement_level", "partial"),
            confidence_score=float(consensus.get("confidence_score", 0.5)),
            verification_summary=consensus.get("verification_summary", ""),
        )

    async def _verify_from_graph(self, question: str) -> SourceEvidence:
        retriever = RetrieverAgent(self.graph)
        answer_agent = AnswerAgent(self.client, self.model)
        documents = await retriever.retrieve(question, [], "graph")
        result = await answer_agent.generate(question, documents)
        return SourceEvidence(
            source_name="legal_knowledge_graph",
            answer=result.answer,
            citations=result.citations,
            confidence=result.confidence,
        )

    async def _verify_from_vector(self, question: str) -> SourceEvidence:
        retriever = RetrieverAgent(self.graph)
        answer_agent = AnswerAgent(self.client, self.model)
        documents = await retriever.retrieve(question, [], "vector")
        result = await answer_agent.generate(question, documents)
        return SourceEvidence(
            source_name="vector_search",
            answer=result.answer,
            citations=result.citations,
            confidence=result.confidence,
        )

    async def _verify_from_shepardized(self, question: str) -> SourceEvidence:
        raw_docs = self._shepardized_scan(question)
        if not raw_docs:
            return SourceEvidence(
                source_name="shepardized_citations",
                answer="No Shepardized citation data found. Consider expanding the corpus with citator data.",
                citations=[],
                confidence=0.0,
            )

        answer_agent = AnswerAgent(self.client, self.model)
        result = await answer_agent.generate(question, raw_docs)
        return SourceEvidence(
            source_name="shepardized_citations",
            answer=result.answer,
            citations=result.citations,
            confidence=result.confidence,
        )

    def _shepardized_scan(self, question: str) -> list[RetrievedDocument]:
        querier = GraphQuerier(self.graph)
        keywords = question.lower().split()
        keywords = [kw for kw in keywords if len(kw) > 2]

        results: list[RetrievedDocument] = []
        seen: set[str] = set()

        for nid, ndata in self.graph.nodes(data=True):
            label = str(ndata.get("label", "")).lower()
            source_file = str(ndata.get("source_file", "")).lower()
            combined = f"{label} {source_file}"
            score = 0.0
            for kw in keywords:
                if kw in label:
                    score += 1.0
                elif kw in combined:
                    score += 0.5
            if score > 0 and nid not in seen:
                seen.add(nid)
                source_loc = ndata.get("source_location", "")
                confidence = ndata.get("confidence", "EXTRACTED")
                treatment = ""
                for _, _, edata in self.graph.out_edges(nid, data=True):
                    treatment = edata.get("citation_treatment", "")
                    break
                content = (
                    f"Node: {ndata.get('label', nid)}\n"
                    f"Source: {source_file} ({source_loc})\n"
                    f"Shepard's Signal: {confidence}"
                    f"{' | Treatment: ' + treatment if treatment else ''}"
                )
                results.append(RetrievedDocument(
                    node_id=nid,
                    label=ndata.get("label", nid),
                    source_file=ndata.get("source_file", ""),
                    source_location=source_loc,
                    content=content,
                    score=min(score / max(len(keywords), 1), 1.0),
                    retrieval_method="shepardized",
                ))

        results.sort(key=lambda x: x.score, reverse=True)
        return results[:5]

    async def _synthesize_consensus(
        self,
        question: str,
        sources: list[SourceEvidence],
    ) -> dict:
        parts: list[str] = []
        for i, src in enumerate(sources, start=1):
            parts.append(
                f"[Source {i}: {src.source_name}]\n"
                f"Answer: {src.answer[:800]}\n"
                f"Confidence: {src.confidence:.2f}"
            )
        sources_text = "\n\n".join(parts)

        prompt = VERIFICATION_SYNTHESIS_PROMPT.format(sources_text=sources_text)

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
        if raw.startswith("```"):
            raw = raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Verification synthesis JSON parse failed. Raw: %s", raw[:200])
            return {
                "consensus_answer": raw,
                "conflicting_facts": [],
                "agreement_level": "partial",
                "confidence_score": 0.5,
                "verification_summary": "Could not synthesize consensus from legal sources.",
            }
