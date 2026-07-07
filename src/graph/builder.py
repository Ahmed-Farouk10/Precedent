from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import networkx as nx

logger = logging.getLogger(__name__)

DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[3] / "tools" / "graphify" / "worked"

EXTRACT_PATTERNS: list[tuple[str, str]] = [
    ("case_law", r"(?P<case>[A-Z][\w\s,.']+\s+v\.\s[A-Z][\w\s,.']+),\s*\d+\s+[A-Za-z.]+\s+\d+\s*\(?\d{4}?"),
    ("statute", r"(\d+\s+U\.S\.C\.\s*§?\s*\d+[a-z]?|\d+\s+C\.F\.R\.\s*§?\s*\d+\.\d+)"),
    ("party", r"(?:Plaintiff|Defendant|Appellant|Appellee|Petitioner|Respondent):\s*([A-Z][\w\s,.'&]+)"),
    ("court", r"(?:Supreme Court|District Court|Court of Appeals|Circuit Court|(?:\w+\s+)?Circuit)(?:\s+of\s+\w+)?"),
    ("judge", r"(?:Judge|Justice|Chief Justice)\s+([A-Z][\w\s.]+?)(?:\s+(?:delivered|concurred|dissented|wrote|authored))"),
    ("citation", r"(\d+\s+[A-Za-z.]+\s+\d+)(?:\s*\([^)]*\))?"),
]

RELATION_PATTERNS: dict[str, str] = {
    "cites": r"([A-Z][\w\s,.']+\s+v\.\s[A-Z][\w\s,.']+),\s*\d+\s+[A-Za-z.]+\s+\d+",
    "overrules": r"(?:overrules|overruled|abrogated)\s+([A-Z][\w\s,.']+\s+v\.\s[A-Z][\w\s,.']+)",
    "applied_by": r"(?:applied|followed|adopted)\s+by\s+([A-Z][\w\s,.']+\s+v\.\s[A-Z][\w\s,.']+)",
    "statutory_authority": r"(?:pursuant\s+to|under|per)\s+(\d+\s+U\.S\.C\.\s*§?\s*\d+[a-z]?)",
}


class KnowledgeGraphBuilder:
    def __init__(self, corpus_dir: str | Path | None = None) -> None:
        self.corpus_dir = Path(corpus_dir) if corpus_dir else DEFAULT_CORPUS_DIR
        self.graph = nx.DiGraph()
        self.node_counter: int = 0

    def build(self) -> tuple[nx.DiGraph, int, int]:
        self.graph.clear()
        files_processed = 0
        if self.corpus_dir.exists():
            files_processed += self._scan_corpus()
        graphify_loaded = self._load_graphify_files()
        logger.info("Built legal knowledge graph: %d nodes, %d edges (%d files, %d graphify loaded)",
                     self.graph.number_of_nodes(), self.graph.number_of_edges(),
                     files_processed, graphify_loaded)
        return self.graph, files_processed, graphify_loaded

    def _scan_corpus(self) -> int:
        count = 0
        for pattern in ("*.py", "*.md", "*.txt", "*.json", "*.html", "*.xml", "*.pdf_meta"):
            for file_path in self.corpus_dir.rglob(pattern):
                if self._should_skip(file_path):
                    continue
                try:
                    content = file_path.read_text(encoding="utf-8", errors="replace")
                    self._extract_from_file(file_path, content)
                    count += 1
                except Exception:
                    logger.warning("Failed to read %s", file_path, exc_info=True)
        return count

    def _should_skip(self, path: Path) -> bool:
        parts = path.parts
        for skip in ("node_modules", "__pycache__", ".git", "package-lock.json", "uv.lock"):
            if skip in parts or path.name == skip:
                return True
        return False

    def _extract_from_file(self, file_path: Path, content: str) -> None:
        rel_path = str(file_path.relative_to(self.corpus_dir.parent)) if self.corpus_dir.parent in file_path.parents else file_path.name
        file_id = self._sanitize_id(file_path.stem)
        self._add_node(file_id, file_path.name, "legal_document", rel_path, "L1")
        known_entities: dict[str, str] = {}

        for entity_type, pattern in EXTRACT_PATTERNS:
            for m in re.finditer(pattern, content, re.IGNORECASE):
                if entity_type == "case_law":
                    name = m.group(0)
                else:
                    name = m.group(1) if m.lastindex and m.lastindex >= 1 else m.group(0)
                if not name:
                    continue
                sanitized = self._sanitize_id(name)
                node_id = f"{file_id}_{sanitized}"
                if node_id in known_entities:
                    continue
                location = f"L{content[:m.start()].count(chr(10)) + 1}"
                self._add_node(node_id, name.strip(), entity_type, rel_path, location)
                self._add_edge(file_id, node_id, "contains")
                known_entities[name] = node_id

        for rel_name, pattern in RELATION_PATTERNS.items():
            for m in re.finditer(pattern, content):
                cited = m.group(1) if m.lastindex and m.lastindex >= 1 else m.group(0)
                if not cited:
                    continue
                cited_id = known_entities.get(cited) or f"{file_id}_{self._sanitize_id(cited)}"
                for ent_name, ent_id in known_entities.items():
                    if ent_name.lower() in content[:m.start()].lower():
                        self._add_edge(ent_id, cited_id, rel_name, weight=0.9)

        for m in re.finditer(r"cert\.\s*(?:denied|granted)(?:\s+sub\s+nom\.?\s+[^,]+)?,?\s*(\d+\s+U\.S\.\s*\d+)", content):
            case_ctx_start = max(0, m.start() - 200)
            case_ctx = content[case_ctx_start:m.start()]
            for ent_name, ent_id in known_entities.items():
                if ent_name.lower() in case_ctx.lower():
                    self._add_edge(ent_id, self._sanitize_id(m.group(1)), "cert_ruling", weight=0.95)
                    break

    def _add_node(self, node_id: str, label: str, node_type: str, source_file: str, source_location: str) -> None:
        if not self.graph.has_node(node_id):
            self.graph.add_node(node_id, label=label, file_type=node_type, source_file=source_file, source_location=source_location)

    def _add_edge(self, src: str, tgt: str, relation: str, weight: float = 1.0, confidence: str = "EXTRACTED") -> None:
        if src == tgt:
            return
        if not self.graph.has_node(src) or not self.graph.has_node(tgt):
            return
        self.graph.add_edge(src, tgt, relation=relation, weight=weight, confidence=confidence)

    def _load_graphify_files(self) -> int:
        loaded = 0
        graphify_base = self.corpus_dir.parent / "tools" / "graphify"
        search_dirs = [self.corpus_dir]
        if graphify_base.exists():
            search_dirs.append(graphify_base)
        for search_dir in search_dirs:
            for graph_file in Path(search_dir).rglob("graph.json"):
                try:
                    self._merge_graphify_json(graph_file)
                    loaded += 1
                except Exception:
                    logger.warning("Failed to load graphify file %s", graph_file, exc_info=True)
        return loaded

    def _merge_graphify_json(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        for node in data.get("nodes", []):
            nid = node.get("id", "")
            if not nid or self.graph.has_node(nid):
                continue
            self.graph.add_node(
                nid,
                label=node.get("label", ""),
                file_type=node.get("file_type", "case_law"),
                source_file=node.get("source_file", ""),
                source_location=node.get("source_location", ""),
                community=node.get("community", -1),
            )
        for link in data.get("links", []):
            src = link.get("source", "")
            tgt = link.get("target", "")
            if not src or not tgt or self.graph.has_edge(src, tgt):
                continue
            self.graph.add_edge(
                src, tgt,
                relation=link.get("relation", "unknown"),
                weight=link.get("weight", 1.0),
                confidence=link.get("confidence", "EXTRACTED"),
            )

    @staticmethod
    def _sanitize_id(name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_]", "_", name).lower().strip("_")

    def export_to_json(self, path: str | Path) -> None:
        data = {
            "directed": True,
            "multigraph": False,
            "graph": {},
            "nodes": [],
            "links": [],
        }
        node_index: dict[str, int] = {}
        for i, (nid, ndata) in enumerate(self.graph.nodes(data=True)):
            node_index[nid] = i
            data["nodes"].append({
                "id": nid,
                "label": ndata.get("label", nid),
                "file_type": ndata.get("file_type", "case_law"),
                "source_file": ndata.get("source_file", ""),
                "source_location": ndata.get("source_location", ""),
                "community": ndata.get("community", -1),
            })
        for src, tgt, edata in self.graph.edges(data=True):
            data["links"].append({
                "source": src,
                "target": tgt,
                "relation": edata.get("relation", "unknown"),
                "confidence": edata.get("confidence", "EXTRACTED"),
                "weight": edata.get("weight", 1.0),
            })
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def export_to_gexf(self, path: str | Path) -> None:
        nx.write_gexf(self.graph, str(path))
