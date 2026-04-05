from __future__ import annotations

from typing import Any

from vp.core.node import ClientNode, Node, PeerNode, ServerNode


class FederatedGraph:
    """Manages the federated learning topology: nodes and edges."""

    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: list[tuple[str, str]] = []

    # ── Node management ──────────────────────────────────────────────

    def add_node(self, node: Node) -> None:
        if node.node_id in self.nodes:
            raise ValueError(f"Node '{node.node_id}' already exists in the graph")
        self.nodes[node.node_id] = node

    def remove_node(self, node_id: str) -> None:
        if node_id not in self.nodes:
            raise KeyError(f"Node '{node_id}' not found")
        del self.nodes[node_id]
        self.edges = [
            (s, t) for s, t in self.edges if s != node_id and t != node_id
        ]

    # ── Edge management ──────────────────────────────────────────────

    def add_edge(self, from_id: str, to_id: str) -> None:
        if from_id not in self.nodes:
            raise KeyError(f"Source node '{from_id}' not found")
        if to_id not in self.nodes:
            raise KeyError(f"Target node '{to_id}' not found")
        edge = (from_id, to_id)
        if edge not in self.edges:
            self.edges.append(edge)

    # ── Queries ──────────────────────────────────────────────────────

    def get_neighbors(self, node_id: str) -> list[Node]:
        """Return nodes connected to *node_id* (either direction)."""
        neighbor_ids: set[str] = set()
        for s, t in self.edges:
            if s == node_id:
                neighbor_ids.add(t)
            elif t == node_id:
                neighbor_ids.add(s)
        return [self.nodes[nid] for nid in neighbor_ids]

    def get_clients(self) -> list[ClientNode]:
        return [n for n in self.nodes.values() if isinstance(n, ClientNode) and not isinstance(n, PeerNode)]

    def get_server(self) -> ServerNode | None:
        for n in self.nodes.values():
            if isinstance(n, ServerNode):
                return n
        return None

    def get_peers(self) -> list[PeerNode]:
        return [n for n in self.nodes.values() if isinstance(n, PeerNode)]

    # ── Serialization ────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize graph topology to JSON-compatible dict (for visual platform)."""
        return {
            "nodes": [
                {
                    "node_id": n.node_id,
                    "role": n.role,
                    "config": n.config.to_dict(),
                }
                for n in self.nodes.values()
            ],
            "edges": [{"from": s, "to": t} for s, t in self.edges],
        }

    # ── Convenience constructors ─────────────────────────────────────

    @classmethod
    def star(
        cls, server: ServerNode, clients: list[ClientNode]
    ) -> FederatedGraph:
        """Create a star topology: server at center, clients connected to server."""
        graph = cls()
        graph.add_node(server)
        for client in clients:
            graph.add_node(client)
            graph.add_edge(server.node_id, client.node_id)
        return graph

    @classmethod
    def ring(cls, peers: list[PeerNode]) -> FederatedGraph:
        """Create a ring topology among peers."""
        graph = cls()
        for peer in peers:
            graph.add_node(peer)
        n = len(peers)
        for i in range(n):
            graph.add_edge(peers[i].node_id, peers[(i + 1) % n].node_id)
        return graph

    @classmethod
    def fully_connected(cls, peers: list[PeerNode]) -> FederatedGraph:
        """Create a fully-connected topology among peers."""
        graph = cls()
        for peer in peers:
            graph.add_node(peer)
        for i, p1 in enumerate(peers):
            for p2 in peers[i + 1 :]:
                graph.add_edge(p1.node_id, p2.node_id)
        return graph
