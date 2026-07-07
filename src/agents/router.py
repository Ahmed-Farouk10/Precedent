from __future__ import annotations

import json
import logging

from openai import OpenAI

from src.models import RetrievalStrategy, RouterResult

logger = logging.getLogger(__name__)

ROUTER_SYSTEM_PROMPT = """You are a legal query router for a case law knowledge graph RAG system. Analyze the legal research question and determine:

1. **strategy**: Best retrieval approach:
   - "graph" — Question is about relationships between cases, precedent chains, statutory hierarchy, or citation networks (e.g., "How has Brown v. Board been cited in subsequent decisions?", "What statutes did this case overrule?")
   - "vector" — Question is factual/definitional legal lookup or keyword search (e.g., "What is the standard for summary judgment?", "Define respondeat superior")
   - "hybrid" — Complex legal question that benefits from both structural and semantic search (e.g., "Find wrongful termination precedents in California and explain the public policy exception")

2. **entities**: Key legal entities mentioned (case names, parties, statutes, regulations, courts, legal doctrines)
3. **query_type**: One of:
   - "case_finding" — Searching for cases/precedents on a legal issue
   - "statutory_interpretation" — Interpreting or analyzing statutes
   - "precedent_analysis" — Analyzing how precedent has evolved through citation chains
   - "compliance_check" — Checking regulatory compliance requirements

Return a JSON object with keys: strategy, entities, query_type. No other text."""


class RouterAgent:
    def __init__(self, client: OpenAI, model: str = "deepseek-v4-pro") -> None:
        self.client = client
        self.model = model

    async def route(self, question: str) -> RouterResult:
        logger.info("Routing legal question: %s", question[:100])
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {question}"},
            ],
            temperature=0.1,
            max_tokens=256,
        )
        raw = response.choices[0].message.content or "{}"
        raw = raw.strip()
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:-1]) if len(lines) > 2 else raw
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Router JSON parse failed, using defaults. Raw: %s", raw)
            data = {}

        strategy = RetrievalStrategy(data.get("strategy", "hybrid"))
        if strategy not in RetrievalStrategy:
            strategy = RetrievalStrategy.HYBRID
        entities = data.get("entities", [])
        if not isinstance(entities, list):
            entities = []
        query_type = str(data.get("query_type", "general"))

        return RouterResult(strategy=strategy, entities=entities, query_type=query_type)
