from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, MutableMapping, Sequence, Tuple

from hardware.architecture import HardwareArchitecture


@dataclass(frozen=True)
class TopologyGraph:
    # Directed edges. For physical transfer, we typically add bidirectional edges.
    adjacency: Mapping[str, Tuple[str, ...]]
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.adjacency:
            raise ValueError("TopologyGraph.adjacency must be non-empty")
        for node, neighbors in self.adjacency.items():
            if not node:
                raise ValueError("TopologyGraph node name must be non-empty")
            if any(not neighbor for neighbor in neighbors):
                raise ValueError(f"TopologyGraph node '{node}' has empty neighbor")

    @property
    def nodes(self) -> Tuple[str, ...]:
        return tuple(self.adjacency.keys())

    def has_node(self, node: str) -> bool:
        return node in self.adjacency

    def neighbors(self, node: str) -> Tuple[str, ...]:
        if node not in self.adjacency:
            raise KeyError(f"Unknown topology node '{node}'")
        return self.adjacency[node]

    def has_edge(self, src: str, dst: str) -> bool:
        return dst in self.adjacency.get(src, ())

    def find_path(
        self, src: str, dst: str, directed: bool = True
    ) -> Tuple[str, ...] | None:
        if src not in self.adjacency or dst not in self.adjacency:
            return None
        if src == dst:
            return (src,)

        if directed:
            graph = self.adjacency
        else:
            graph = _to_undirected(self.adjacency)

        parent: Dict[str, str | None] = {src: None}
        queue: deque[str] = deque([src])
        found = False

        while queue:
            node = queue.popleft()
            for nxt in graph.get(node, ()):
                if nxt in parent:
                    continue
                parent[nxt] = node
                if nxt == dst:
                    found = True
                    queue.clear()
                    break
                queue.append(nxt)

        if not found:
            return None

        path: List[str] = [dst]
        cur: str | None = dst
        while parent[cur] is not None:  # type: ignore[index]
            cur = parent[cur]  # type: ignore[index]
            path.append(cur)
        path.reverse()
        return tuple(path)

    def has_path(self, src: str, dst: str, directed: bool = True) -> bool:
        return self.find_path(src, dst, directed=directed) is not None

    def validate_against_architecture(self, arch: HardwareArchitecture) -> list[str]:
        errors: list[str] = []
        level_names = {level.name for level in arch.levels}
        missing = level_names - set(self.adjacency.keys())
        if missing:
            errors.append(
                f"Topology missing architecture levels: {sorted(missing)}"
            )

        for node, neighbors in self.adjacency.items():
            if node not in level_names:
                errors.append(f"Topology node '{node}' not in architecture levels")
            for neighbor in neighbors:
                if neighbor not in level_names:
                    errors.append(
                        f"Topology edge '{node}->{neighbor}' references unknown level"
                    )

        # Require at least an undirected path between all storage levels.
        storage_levels = [level.name for level in arch.storage_levels]
        for i in range(len(storage_levels)):
            for j in range(i + 1, len(storage_levels)):
                a, b = storage_levels[i], storage_levels[j]
                if not self.has_path(a, b, directed=False):
                    errors.append(f"No physical path between storage levels '{a}' and '{b}'")

        return errors

    def validate_storage_path(
        self,
        path: Sequence[str],
        arch: HardwareArchitecture,
        allow_direction_change: bool = False,
    ) -> list[str]:
        errors: list[str] = []
        if len(path) < 2:
            return errors

        for node in path:
            if not self.has_node(node):
                errors.append(f"Unknown topology node in path: '{node}'")

        if errors:
            return errors

        for i in range(len(path) - 1):
            src = path[i]
            dst = path[i + 1]
            if not self.has_edge(src, dst):
                errors.append(f"Illegal edge in path: '{src}->{dst}'")
                continue
            src_level = arch.get_level(src)
            dst_level = arch.get_level(dst)
            step = dst_level.level_id - src_level.level_id
            if abs(step) != 1:
                errors.append(
                    f"Path step '{src}->{dst}' skips hierarchy levels "
                    f"({src_level.level_id}->{dst_level.level_id})"
                )

        if allow_direction_change:
            return errors

        level_ids = [arch.get_level(node).level_id for node in path]
        diffs = [level_ids[i + 1] - level_ids[i] for i in range(len(level_ids) - 1)]
        non_zero_diffs = [d for d in diffs if d != 0]
        if non_zero_diffs:
            all_positive = all(d > 0 for d in non_zero_diffs)
            all_negative = all(d < 0 for d in non_zero_diffs)
            if not (all_positive or all_negative):
                errors.append(
                    "Path changes flow direction across hierarchy levels, "
                    "which is invalid for a single movement transaction"
                )
        return errors


def default_f1_topology() -> TopologyGraph:
    # Bidirectional edges to model read and write transactions on the same links.
    adjacency = {
        "hbm": ("noc",),
        "noc": ("hbm", "scratchpad"),
        "scratchpad": ("noc", "rf"),
        "rf": ("scratchpad",),
    }
    return TopologyGraph(
        adjacency=adjacency,
        metadata={"description": "Default F1 physical movement graph"},
    )


def _to_undirected(
    adjacency: Mapping[str, Tuple[str, ...]]
) -> Mapping[str, Tuple[str, ...]]:
    graph: MutableMapping[str, set[str]] = {node: set(nei) for node, nei in adjacency.items()}
    for src, neighbors in adjacency.items():
        for dst in neighbors:
            if dst not in graph:
                graph[dst] = set()
            graph[dst].add(src)
    return {node: tuple(sorted(nei)) for node, nei in graph.items()}
