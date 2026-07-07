from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RetrievalStrategy(str, Enum):
    GRAPH = "graph"
    VECTOR = "vector"
    HYBRID = "hybrid"


class LegalQueryType(str, Enum):
    CASE_FINDING = "case_finding"
    STATUTORY_INTERPRETATION = "statutory_interpretation"
    PRECEDENT_ANALYSIS = "precedent_analysis"
    COMPLIANCE_CHECK = "compliance_check"


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Legal research question to answer")
    strategy: RetrievalStrategy | None = Field(default=None, description="Override strategy; if None, router decides")


class Citation(BaseModel):
    text: str = Field(..., description="Cited passage from case law, statute, or regulation")
    source: str = Field(..., description="Source document (case name, statute title, regulation code)")
    node_id: str = Field(..., description="Node identifier in the legal knowledge graph")


class QueryResponse(BaseModel):
    answer: str = Field(..., description="Generated legal research answer with citations")
    citations: list[Citation] = Field(default_factory=list)
    graph_path: list[str] = Field(default_factory=list, description="Traversed node IDs in the knowledge graph")
    strategy_used: RetrievalStrategy = Field(..., description="Actual retrieval strategy used")


class GraphStats(BaseModel):
    node_count: int
    edge_count: int
    community_count: int
    communities: list[dict[str, Any]] = Field(default_factory=list, description="Top communities with sizes")
    is_loaded: bool


class RebuildResponse(BaseModel):
    status: str
    message: str
    node_count: int
    edge_count: int
    files_processed: int
    graphify_files_loaded: int


class UploadResponse(BaseModel):
    status: str
    message: str
    file_name: str
    node_count: int


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None


class RouterResult(BaseModel):
    strategy: RetrievalStrategy
    entities: list[str] = Field(default_factory=list, description="Legal entities mentioned in the question (cases, parties, statutes)")
    query_type: str = Field(default="general", description="e.g. case_finding, statutory_interpretation, precedent_analysis, compliance_check")


class GraphNode(BaseModel):
    id: str
    label: str
    node_type: str = Field(default="case_law", description="Entity type: case_law, statute, regulation, party, court, judge, citation")
    source_file: str = ""
    source_location: str = ""
    community: int = -1


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str
    weight: float = 1.0
    confidence: str = "EXTRACTED"


class RetrievedDocument(BaseModel):
    node_id: str
    label: str
    source_file: str
    source_location: str
    content: str = ""
    score: float = 0.0
    retrieval_method: str = "graph"


class AnswerResult(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float


class UserContext(BaseModel):
    role: str = Field(default="attorney", description="e.g. attorney, paralegal, judge, law_student, compliance_officer")
    expertise_level: str = Field(default="intermediate", description="beginner, intermediate, advanced, expert")
    jurisdiction: str = Field(default="federal", description="Preferred jurisdiction: federal, california, new_york, delaware, etc.")
    practice_area: str = Field(default="general", description="e.g. employment_law, ip_law, corporate_law, criminal_law, environmental_law")
    client_type: str = Field(default="individual", description="e.g. individual, small_business, corporation, government, non_profit")
    preferences: list[str] = Field(default_factory=list, description="Preferred detail level, citation format, etc.")
    past_queries: list[str] = Field(default_factory=list, description="Recent query history for context")


class ContextAwareRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Legal research question to answer")
    context: UserContext = Field(default_factory=UserContext)
    strategy: RetrievalStrategy | None = Field(default=None)


class ContextAwareResponse(BaseModel):
    answer: str
    citations: list[Citation]
    personalization_notes: str = Field(default="", description="How the answer was tailored to user context")
    adapted_strategy: str = Field(default="", description="How retrieval was adjusted for the user")
    confidence: float


class SourceEvidence(BaseModel):
    source_name: str = Field(..., description="Name of the source (knowledge_graph, vector_search, shepardized_citations)")
    answer: str = Field(..., description="Answer from this source")
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(default=0.0)


class ConflictingFact(BaseModel):
    fact: str = Field(..., description="The legal proposition in dispute")
    source_a: str = Field(..., description="First source (case name, statute)")
    claim_a: str = Field(..., description="What first source holds")
    source_b: str = Field(default="", description="Second source (case name, statute)")
    claim_b: str = Field(default="", description="What second source holds")
    resolution: str = Field(default="", description="Suggested resolution (e.g. controlling authority, overruled, distinguishing facts)")


class VerificationRequest(BaseModel):
    question: str = Field(..., min_length=1)
    include_raw_search: bool = Field(default=True, description="Include raw text search in verification")


class VerificationResponse(BaseModel):
    consensus_answer: str
    conflicting_facts: list[ConflictingFact] = Field(default_factory=list)
    sources_used: list[SourceEvidence] = Field(default_factory=list)
    agreement_level: str = Field(default="full", description="full, partial, none")
    confidence_score: float
    verification_summary: str = Field(default="", description="Summary of the verification process")


class KnowledgeGap(BaseModel):
    topic: str = Field(..., description="Legal topic or question with insufficient coverage")
    reason: str = Field(default="", description="Why this is a gap (e.g. jurisdiction not covered, overruled case)")
    suggested_documents: list[str] = Field(default_factory=list, description="Suggested documents to add (case reporters, statutes, regulations)")
    estimated_impact: float = Field(default=0.5, ge=0.0, le=1.0, description="Estimated impact of filling this gap")


class FactConfidenceUpdate(BaseModel):
    node_id: str = Field(..., description="Node in the legal knowledge graph")
    label: str = Field(default="")
    old_confidence: str = Field(default="EXTRACTED")
    new_confidence: str = Field(default="EXTRACTED")
    reason: str = Field(default="")


class CurateRequest(BaseModel):
    recent_queries: list[str] = Field(default_factory=list, description="Recent legal queries to analyze")
    max_gaps: int = Field(default=5, ge=1, le=20)
    update_confidence: bool = Field(default=True)


class CurateResponse(BaseModel):
    gaps_identified: list[KnowledgeGap] = Field(default_factory=list)
    confidence_updates: list[FactConfidenceUpdate] = Field(default_factory=list)
    summary: str = Field(default="")
    query_count_analyzed: int = 0
