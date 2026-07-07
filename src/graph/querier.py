from __future__ import annotations

import logging
from typing import Any

import networkx as nx
from networkx.algorithms import community as nx_comm

from src.models import GraphEdge, GraphNode, GraphStats

logger = logging.getLogger(__name__)


class GraphQuerier:
    def __init__(self, graph: nx.DiGraph) -> None:
        self.graph = graph

    def get_stats(self) -> GraphStats:
        communities = self._compute_communities()
        community_list = sorted(
            [{"community_id": cid, "size": len(members)} for cid, members in communities.items()],
            key=lambda x: x["size"],
            reverse=True,
        )[:10]
        return GraphStats(
            node_count=self.graph.number_of_nodes(),
            edge_count=self.graph.number_of_edges(),
            community_count=len(communities),
            communities=community_list,
            is_loaded=self.graph.number_of_nodes() > 0,
        )

    def shortest_path(self, source_label: str, target_label: str) -> list[str]:
        source_id = self._resolve_id(source_label)
        target_id = self._resolve_id(target_label)
        if not source_id or not target_id:
            return []
        if source_id == target_id:
            return [source_id]
        try:
            path = nx.shortest_path(self.graph.to_undirected(), source=source_id, target=target_id)
            return [str(p) for p in path]
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def citation_chain(self, case_label: str, max_depth: int = 5) -> list[dict[str, Any]]:
        node_id = self._resolve_id(case_label)
        if not node_id:
            return []
        results: list[dict[str, Any]] = []
        visited: set[str] = set()
        frontier: list[tuple[str, int]] = [(node_id, 0)]
        while frontier:
            current, depth = frontier.pop(0)
            if current in visited or depth > max_depth:
                continue
            visited.add(current)
            ndata = self.graph.nodes[current]
            results.append({
                "node_id": current,
                "label": ndata.get("label", current),
                "depth": depth,
                "type": ndata.get("file_type", "case_law"),
            })
            for _, tgt, edata in self.graph.out_edges(current, data=True):
                if edata.get("relation") in ("cites", "overrules", "applied_by"):
                    frontier.append((tgt, depth + 1))
        return results

    def precedent_tree(self, case_label: str, upstream: bool = True, downstream: bool = True) -> dict[str, Any]:
        node_id = self._resolve_id(case_label)
        if not node_id:
            return {"case": case_label, "upstream": [], "downstream": []}
        result: dict[str, Any] = {
            "case": case_label,
            "node_id": node_id,
            "upstream": [],
            "downstream": [],
        }
        if upstream:
            visited: set[str] = {node_id}
            frontier = [node_id]
            while frontier:
                current = frontier.pop(0)
                for src, _, edata in self.graph.in_edges(current, data=True):
                    if src not in visited and edata.get("relation") in ("cites", "applied_by"):
                        visited.add(src)
                        frontier.append(src)
                        sdata = self.graph.nodes[src]
                        result["upstream"].append({
                            "node_id": src,
                            "label": sdata.get("label", src),
                            "relation": edata.get("relation", "unknown"),
                        })
        if downstream:
            visited = {node_id}
            frontier = [node_id]
            while frontier:
                current = frontier.pop(0)
                for _, tgt, edata in self.graph.out_edges(current, data=True):
                    if tgt not in visited and edata.get("relation") in ("cites", "overrules", "applied_by"):
                        visited.add(tgt)
                        frontier.append(tgt)
                        tdata = self.graph.nodes[tgt]
                        result["downstream"].append({
                            "node_id": tgt,
                            "label": tdata.get("label", tgt),
                            "relation": edata.get("relation", "unknown"),
                        })
        return result

    def n_hop_neighborhood(self, entity_label: str, n: int = 2) -> list[dict[str, Any]]:
        node_id = self._resolve_id(entity_label)
        if not node_id:
            return []
        nodes_set: set[str] = {node_id}
        frontier = {node_id}
        for _ in range(n):
            next_frontier: set[str] = set()
            for f in frontier:
                for neighbor in nx.all_neighbors(self.graph.to_undirected(), f):
                    if neighbor not in nodes_set:
                        nodes_set.add(neighbor)
                        next_frontier.add(neighbor)
            frontier = next_frontier
            if not frontier:
                break
        results: list[dict[str, Any]] = []
        for nid in nodes_set:
            ndata = self.graph.nodes[nid]
            results.append({
                "node_id": nid,
                "label": ndata.get("label", nid),
                "source_file": ndata.get("source_file", ""),
                "source_location": ndata.get("source_location", ""),
                "file_type": ndata.get("file_type", "case_law"),
            })
        return results

    def find_central_entities(self, top_k: int = 10) -> list[dict[str, Any]]:
        undirected = self.graph.to_undirected()
        if undirected.number_of_nodes() == 0:
            return []
        centrality = nx.degree_centrality(undirected)
        sorted_nodes = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results: list[dict[str, Any]] = []
        for nid, score in sorted_nodes:
            ndata = self.graph.nodes[nid]
            results.append({
                "node_id": nid,
                "label": ndata.get("label", nid),
                "centrality": round(score, 4),
                "source_file": ndata.get("source_file", ""),
                "degree": self.graph.degree(nid),
                "type": ndata.get("file_type", "case_law"),
            })
        return results

    def search_nodes(self, keyword: str, limit: int = 20) -> list[dict[str, Any]]:
        kw = keyword.lower()
        results: list[dict[str, Any]] = []
        for nid, ndata in self.graph.nodes(data=True):
            label = str(ndata.get("label", "")).lower()
            source = str(ndata.get("source_file", "")).lower()
            if kw in label or kw in source or kw in nid.lower():
                results.append({
                    "node_id": nid,
                    "label": ndata.get("label", nid),
                    "source_file": ndata.get("source_file", ""),
                    "source_location": ndata.get("source_location", ""),
                    "file_type": ndata.get("file_type", "case_law"),
                    "community": ndata.get("community", -1),
                    "degree": self.graph.degree(nid),
                })
                if len(results) >= limit:
                    break
        return results

    def get_node_detail(self, node_id: str) -> dict[str, Any] | None:
        if not self.graph.has_node(node_id):
            return None
        ndata = self.graph.nodes[node_id]
        edges_out: list[GraphEdge] = []
        edges_in: list[GraphEdge] = []
        for src, tgt, edata in self.graph.edges(data=True):
            if src == node_id:
                edges_out.append(GraphEdge(
                    source=src, target=tgt,
                    relation=edata.get("relation", "unknown"),
                    weight=edata.get("weight", 1.0),
                    confidence=edata.get("confidence", "EXTRACTED"),
                ))
            if tgt == node_id:
                edges_in.append(GraphEdge(
                    source=src, target=tgt,
                    relation=edata.get("relation", "unknown"),
                    weight=edata.get("weight", 1.0),
                    confidence=edata.get("confidence", "EXTRACTED"),
                ))
        return {
            "node": GraphNode(
                id=node_id,
                label=ndata.get("label", node_id),
                node_type=ndata.get("file_type", "case_law"),
                source_file=ndata.get("source_file", ""),
                source_location=ndata.get("source_location", ""),
                community=ndata.get("community", -1),
            ),
            "edges_out": edges_out,
            "edges_in": edges_in,
        }

    def _compute_communities(self) -> dict[int, set[str]]:
        undirected = self.graph.to_undirected()
        if undirected.number_of_nodes() == 0:
            return {}
        try:
            communities = nx_comm.greedy_modularity_communities(undirected)
        except Exception:
            logger.warning("Community detection failed, falling back to single community")
            return {0: set(undirected.nodes())}
        result: dict[int, set[str]] = {}
        for i, comm in enumerate(communities):
            result[i] = comm
        return result

    def _resolve_id(self, label: str) -> str | None:
        label_lower = label.lower().strip()
        for nid, ndata in self.graph.nodes(data=True):
            nlbl = str(ndata.get("label", "")).lower()
            if nlbl == label_lower or label_lower in nlbl:
                return nid
        candidates = self.search_nodes(label, limit=1)
        return candidates[0]["node_id"] if candidates else None
