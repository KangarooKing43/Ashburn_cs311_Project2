
"""
Project 2: USI Pathfinder
"""

import heapq
from typing import Dict, List, Optional, Set, Tuple

Node = str
Edge = Tuple[Node, Node, float]


class Graph:
    """Weighted, undirected graph as an adjacency list."""

    def __init__(self) -> None:
        self.adjacency: Dict[Node, List[Tuple[Node, float]]] = {}

        # Store closed edges separately from the adjacency list.
        self.closed_edges: Set[frozenset] = set()

    def add_node(self, node: Node) -> None:
        """Add a node without removing its existing edges."""
        if node not in self.adjacency:
            self.adjacency[node] = []

    def add_edge(self, a: Node, b: Node, weight: float) -> None:
        """Add an undirected edge in both directions."""
        if weight < 0:
            raise ValueError("Edge weights must be nonnegative.")

        self.add_node(a)
        self.add_node(b)

        self.adjacency[a].append((b, weight))
        self.adjacency[b].append((a, weight))

    def close_edge(self, a: Node, b: Node) -> None:
        """Mark an edge as closed without removing it."""
        self.closed_edges.add(frozenset((a, b)))

    def reopen_edge(self, a: Node, b: Node) -> None:
        """Reopen the connection between a and b."""
        self.closed_edges.discard(frozenset((a, b)))

    def neighbors(self, node: Node) -> List[Tuple[Node, float]]:
        """Return only currently open connections."""
        return [
            (neighbor, weight)
            for neighbor, weight in self.adjacency.get(node, [])
            if frozenset((node, neighbor)) not in self.closed_edges
        ]


def dijkstra(
    graph: Graph,
    start: Node,
    end: Node
) -> Optional[Tuple[float, List[Node]]]:
    """
    Find the shortest route using Dijkstra's algorithm.

    Return (total_travel_time, ordered_path), or None
    if no route exists.
    """

    # Check that both nodes exist.
    if start not in graph.adjacency or end not in graph.adjacency:
        return None

    # Handle identical starting and ending nodes.
    if start == end:
        return (0, [start])

    # Store the shortest known distances.
    distances: Dict[Node, float] = {
        node: float("inf") for node in graph.adjacency
    }

    distances[start] = 0

    # Store predecessors for path reconstruction.
    parents: Dict[Node, Node] = {}

    # Min-heap containing (distance, node) pairs.
    priority_queue: List[Tuple[float, Node]] = [(0, start)]

    while priority_queue:

        current_distance, current_node = heapq.heappop(
            priority_queue
        )

        # Skip stale priority-queue entries.
        if current_distance != distances[current_node]:
            continue

        # The shortest route to the destination has been found.
        if current_node == end:
            path = [end]

            while path[-1] != start:
                path.append(parents[path[-1]])

            path.reverse()

            return (current_distance, path)

        # Examine only open connections.
        for neighbor, weight in graph.neighbors(current_node):

            new_distance = current_distance + weight

            # Update only when a strictly shorter route is found.
            if new_distance < distances[neighbor]:

                distances[neighbor] = new_distance
                parents[neighbor] = current_node

                heapq.heappush(
                    priority_queue,
                    (new_distance, neighbor)
                )

    # The destination cannot be reached.
    return None


def campus_route(
    map_graph: Graph,
    src: Node,
    dest: Node
) -> Optional[Tuple[float, List[Node]]]:
    """
    Return the shortest route using the graph's current
    connection and closure information.
    """
    return dijkstra(map_graph, src, dest)
