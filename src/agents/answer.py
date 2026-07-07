from __future__ import annotations

import json
import logging

from openai import OpenAI

from src.models import AnswerResult, Citation, RetrievedDocument

logger = logging.getLogger(__name__)

ANSWER_SYSTEM_PROMPT = """You are a legal research answer agent powered by a case law knowledge graph. Answer the legal research question using ONLY the provided context. Follow these rules:

1. Base your answer strictly on the legal context below — do not fabricate case law or statutory authority.
2. When referencing case law, use standard legal citation format (e.g., Brown v. Board of Education, 347 U.S. 483 (1954)).
3. When referencing statutes, include the title and section (e.g., 42 U.S.C. § 1983).
4. Cite each reference using the format [N] where N is the reference number from the context.
5. Be thorough but concise. Note splits in authority, circuit splits, or overruled precedent when applicable.
6. If the context does not contain enough legal authority to answer fully, state what is missing.
7. Return your response as a JSON object with keys:
   - "answer": The legal research answer text with citation markers like [1], [2]
   - "citations": A list of objects, each with "text" (cited passage), "source" (case name / statute title), "node_id"
   - "confidence": A float between 0.0 and 1.0 indicating your confidence in the authority

No other text outside the JSON object."""


class AnswerAgent:
    def __init__(self, client: OpenAI, model: str = "deepseek-v4-pro") -> None:
        self.client = client
        self.model = model

    async def generate(
        self, question: str, documents: list[RetrievedDocument]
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
        user_message = f"Legal Authority Context:\n{context_text}\n\nLegal Research Question: {question}"

        logger.info("Generating legal answer for: %s (context: %d docs)", question[:100], len(documents))

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.3,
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
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Answer JSON parse failed. Raw: %s", raw[:200])
            return AnswerResult(
                answer=raw,
                citations=[],
                confidence=0.5,
            )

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
