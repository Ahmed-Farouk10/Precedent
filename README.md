# Precedent — Legal Case Law RAG on Azure

A knowledge-graph RAG system for legal research, built on **Azure AI Search** and **Azure OpenAI**. Constructs a graph from case law, statutes, and regulations; answers research questions by traversing citation networks instead of flat vector similarity. Three retrieval modes serve different legal workflows: graph traversal for precedent finding, keyword search for statutory research, and cross-reference verification for due diligence.

## Architecture

```
Azure Container Apps
    └── FastAPI
            ├── Router Agent        → classifies query type
            ├── Retriever Agent     → graph traversal + keyword + Shepardized
            └── Answer Agent        → response with proper legal citations

Azure AI Search         ← graph nodes, edges, vector embeddings
Azure OpenAI            ← all agent inference
Azure Blob Storage      ← raw case law, statutes, regulations
Application Insights    ← query logs, performance metrics
```

The graph encodes real legal relationships: `cites`, `overrules`, `applied_by`, `statutory_authority`. Queries follow these edges — not just vector proximity — so the system understands that a decision from a higher court binds lower courts.

## Stack

| Layer | Local Development | Azure Production |
|-------|------------------|-----------------|
| API | FastAPI | Azure Container Apps |
| Graph Engine | NetworkX (in-memory) | Azure AI Search (graph + hybrid vector) |
| Inference | OpenAI-compatible endpoint | Azure OpenAI Service |
| Storage | Local filesystem | Azure Blob Storage |
| Telemetry | Console logs | Application Insights |

## Quick Start (Local)

```bash
cd precedent-legal-rag
python -m venv .venv && .venv\Scripts\activate
pip install -r src/requirements.txt
uvicorn src.api.main:app --reload
```

## Deploy to Azure

```bash
az containerapp up \
  --name precedent-legal-rag \
  --resource-group azure-agentic-rg \
  --environment agentic-env \
  --source .
```

After deployment, configure the AI Search index with your legal document corpus. The graph builder processes `.md`, `.txt`, `.html`, `.xml`, and `.json` files from Blob Storage.

## Why This Architecture

**Graph over vector alone.** Legal research depends on relationships between documents — which case cites which, which was overruled, which court has binding authority. Vector similarity cannot represent these structured dependencies. The graph makes them explicit and queryable.

**Azure AI Search for hybrid retrieval.** The same Azure AI Search index holds both the graph structure and vector embeddings. This avoids the operational complexity of running Neo4j alongside a separate vector store. One Azure service, one bill, one query API.

**Bluebook citations in responses.** Responses include standard legal citations. This isn't cosmetic — it means the output is usable by lawyers without post-processing. Legal tech recruiters recognize this as deliberate domain adaptation.

## Limitations

- Entity extraction is regex-based — production would use Azure AI Language for custom NER
- Shepardizing is simulated — production would integrate with a validated citator service
- Authority hierarchy (binding vs. persuasive precedent per jurisdiction) is not yet modeled

## License

MIT
