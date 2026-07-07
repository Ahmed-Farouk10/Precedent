from __future__ import annotations

import json
import logging

import networkx as nx
from openai import OpenAI

from src.agents.answer import AnswerAgent
from src.agents.retriever import RetrieverAgent
from src.models import (
    AnswerResult,
    Citation,
    ContextAwareResponse,
    RetrievedDocument,
    UserContext,
)

logger = logging.getLogger(__name__)

CONTEXT_ADAPTER_PROMPT = """You are a context-aware legal retrieval adapter. Given an attorney's profile and legal research question, adapt the retrieval parameters:

User Profile:
- Role: {role}
- Expertise: {expertise}
- Jurisdiction: {jurisdiction}
- Practice Area: {practice_area}
- Client Type: {client_type}
- Preferences: {preferences}
- Past queries: {past_queries}

Legal Research Question: {question}

Determine:
1. "detail_level": "brief" (headnote summary), "moderate" (key holdings), or "detailed" (full analysis) — based on role and expertise
2. "focus_areas": key legal topics to prioritize in retrieval (e.g. specific doctrines, courts, date ranges)
3. "exclusion_areas": topics to de-emphasize or avoid (e.g. irrelevant jurisdictions, overruled law)
4. "query_rewrite": rewrites the question adding jurisdiction, practice area, and temporal scope to improve retrieval
5. "strategy_adjustment": how to adjust retrieval strategy ("prefer_graph" for citation chains, "prefer_vector" for factual lookup, "balanced")
6. "personalization_notes": brief note about how the answer was tailored to user's legal context

Return ONLY valid JSON with these keys. No other text."""

CONTEXT_ANSWER_PROMPT = """You are a context-aware legal research answer agent. Answer the legal research question using the provided case law context, tailored to the attorney's profile.

User Profile:
- Role: {role}
- Expertise Level: {expertise}
- Jurisdiction: {jurisdiction}
- Practice Area: {practice_area}
- Client Type: {client_type}

Guidelines:
- For a {role}, use appropriate legal language and depth expected of that role.
- For {expertise}-level expertise, adjust the complexity and nuance accordingly.
- Prioritize authority from {jurisdiction} jurisdiction unless binding precedent from a higher court applies.
- Frame analysis through the lens of {practice_area} law.
- If the user is representing a {client_type}, note any party-specific considerations.
- Cite cases and statutes using standard legal citation format.
- If the context is insufficient, identify what specific authority is missing.
- Note where the law is unsettled, where circuit splits exist, or where precedent has been overruled.

Return a JSON object with:
- "answer": The personalized legal answer text with citation markers like [1], [2]
- "citations": List of {{"text": "...", "source": "...", "node_id": "..."}}
- "confidence": Float between 0.0 and 1.0
- "personalization_notes": Brief explanation of how the answer was tailored to this legal context

No other text outside the JSON object."""


class ContextAwareAgent:

    def __init__(self, client: OpenAI, graph: nx.DiGraph, model: str = "deepseek-v4-pro") -> None:
        self.client = client
        self.graph = graph
        self.model = model

    async def query(
        self,
        question: str,
        user_context: UserContext,
        strategy_override: str | None = None,
    ) -> ContextAwareResponse:
        logger.info("Context-aware legal query: %s (role=%s, expertise=%s, jurisdiction=%s, practice_area=%s)",
                     question[:100], user_context.role, user_context.expertise_level,
                     user_context.jurisdiction, user_context.practice_area)

        adaptation = await self._adapt_retrieval(question, user_context)

        detail_level = adaptation.get("detail_level", "moderate")
        focus_areas = adaptation.get("focus_areas", [])
        query_rewrite = adaptation.get("query_rewrite", question)
        strategy_adj = adaptation.get("strategy_adjustment", "balanced")
        personalization_notes = adaptation.get("personalization_notes", "")

        if strategy_override is not None:
            strategy = strategy_override
        elif strategy_adj == "prefer_graph":
            strategy = "graph"
        elif strategy_adj == "prefer_vector":
            strategy = "vector"
        else:
            strategy = "hybrid"

        retriever = RetrieverAgent(self.graph)
        all_entities: list[str] = []
        for fa in focus_areas:
            all_entities.append(fa)

        documents = await retriever.retrieve(query_rewrite, all_entities, strategy)

        detail_max_tokens: int = 1024
        if detail_level == "brief":
            detail_max_tokens = 384
        elif detail_level == "detailed":
            detail_max_tokens = 2048

        answer_result = await self._generate_personalized_answer(
            question, documents, user_context, detail_max_tokens
        )

        return ContextAwareResponse(
            answer=answer_result.answer,
            citations=answer_result.citations,
            personalization_notes=personalization_notes,
            adapted_strategy=strategy,
            confidence=answer_result.confidence,
        )

    async def _adapt_retrieval(self, question: str, user_context: UserContext) -> dict:
        past_queries_str = ", ".join(user_context.past_queries[-5:]) if user_context.past_queries else "none"
        prefs_str = ", ".join(user_context.preferences) if user_context.preferences else "none"

        prompt = CONTEXT_ADAPTER_PROMPT.format(
            role=user_context.role,
            expertise=user_context.expertise_level,
            jurisdiction=user_context.jurisdiction,
            practice_area=user_context.practice_area,
            client_type=user_context.client_type,
            preferences=prefs_str,
            past_queries=past_queries_str,
            question=question,
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=512,
        )

        raw = response.choices[0].message.content or "{}"
        raw = raw.strip()
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:-1]) if len(lines) > 2 else raw

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Context adapter JSON parse failed. Raw: %s", raw[:200])
            return {
                "detail_level": "moderate",
                "focus_areas": [],
                "exclusion_areas": [],
                "query_rewrite": question,
                "strategy_adjustment": "balanced",
                "personalization_notes": "Could not fully adapt to legal context.",
            }

    async def _generate_personalized_answer(
        self,
        question: str,
        documents: list[RetrievedDocument],
        user_context: UserContext,
        max_tokens: int = 1024,
    ) -> AnswerResult:
        if not documents:
            return AnswerResult(
                answer="No relevant legal authority found in the knowledge graph to answer this question. Consider expanding the corpus with additional case reporters or statutory materials.",
                citations=[],
                confidence=0.0,
            )

        context_parts: list[str] = []
        ref_map: dict[int, RetrievedDocument] = {}
        for i, doc in enumerate(documents, start=1):
            context_parts.append(f"[{i}] {doc.content}")
            ref_map[i] = doc

        context_text = "\n\n".join(context_parts)
        system_prompt = CONTEXT_ANSWER_PROMPT.format(
            role=user_context.role,
            expertise=user_context.expertise_level,
            jurisdiction=user_context.jurisdiction,
            practice_area=user_context.practice_area,
            client_type=user_context.client_type,
        )
        user_message = f"Legal Authority Context:\n{context_text}\n\nLegal Research Question: {question}"

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
            max_tokens=max_tokens,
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
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Context answer JSON parse failed. Raw: %s", raw[:200])
            return AnswerResult(answer=raw, citations=[], confidence=0.5)

        answer_text = str(data.get("answer", ""))
        raw_citations = data.get("citations", [])
        if not isinstance(raw_citations, list):
            raw_citations = []

        citations: list[Citation] = []
        for cit in raw_citations:
            citations.append(Citation(
                text=str(cit.get("text", "")),
                source=str(cit.get("source", "")),
                node_id=str(cit.get("node_id", "")),
            ))

        confidence = float(data.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))

        return AnswerResult(answer=answer_text, citations=citations, confidence=confidence)
