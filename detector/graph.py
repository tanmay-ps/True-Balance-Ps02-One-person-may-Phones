"""Layer 3: Weighted application graph & anti-hairball clustering for PS-02.

Constructs an undirected application graph exclusively from the 4 canonical
Entity Resolution hard anchors (``res_device_id``, ``res_sim_id``,
``res_account_id``, ``res_person_id``). Soft context fields (``pin_code``,
``ifsc``, ``res_branch_id``, ``res_session_id``) never create edges.

Anti-hairball clustering preserves components of size 3..15 (keeping
high-diameter relay chains intact), iteratively snips weak Tarjan bridge edges
inside components of size > 15, and applies deterministic Leiden community
detection (with NetworkX Louvain fallback) to any component still > 15.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from typing import Any, Iterable, Mapping

import networkx as nx

logger = logging.getLogger(__name__)

# Map canonical ER column -> short anchor type label.
HARD_ANCHOR_SPEC: tuple[tuple[str, str], ...] = (
    ("res_device_id", "device"),
    ("res_sim_id", "sim"),
    ("res_account_id", "account"),
    ("res_person_id", "person"),
)

STRONG_ANCHORS: frozenset[str] = frozenset({"account", "person"})
DECAY_ANCHORS: frozenset[str] = frozenset({"device", "sim"})

_NULL_STRINGS: frozenset[str] = frozenset({"", "null", "none", "nan", "na"})
_SECONDS_PER_MIN = 60.0
_MINS_PER_DAY = 1440.0

try:
    import igraph as _ig  # type: ignore[import-not-found]
    import leidenalg as _leidenalg  # type: ignore[import-not-found]

    _HAS_LEIDEN = True
except Exception:  # pragma: no cover - optional dependency fallback
    _ig = None
    _leidenalg = None
    _HAS_LEIDEN = False


@dataclass
class GraphBuildResult:
    """Output bundle returned by Layer 3 graph construction & pruning."""

    pruned_graph: nx.Graph
    raw_graph: nx.Graph
    candidate_clusters: dict[str, str]
    clusters_by_id: dict[str, list[str]]
    pruned_edges_log: list[dict[str, Any]]
    pruned_hairball_nodes: set[str]
    hub_metadata: dict[str, dict[str, Any]]
    community_backend: str


def _clean_anchor(val: Any) -> str:
    if val is None:
        return ""
    s = val if type(val) is str else str(val)
    s = s.strip()
    if not s or (len(s) <= 4 and s.lower() in _NULL_STRINGS):
        return ""
    return s


def _parse_ts(val: Any) -> datetime:
    if isinstance(val, datetime):
        dt = val
    else:
        s = "" if val is None else str(val).strip()
        if not s:
            raise ValueError("Missing required timestamp 'ts'")
        dt = datetime.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def compute_edge_attributes(
    anchor_types: Iterable[str],
    dt_mins: float,
) -> dict[str, Any]:
    """Compute typed edge weight, reinforcement flag, and attributes."""
    types_sorted = tuple(sorted(set(anchor_types)))
    dt_mins_clean = float(max(0.0, dt_mins))
    dt_days = dt_mins_clean / _MINS_PER_DAY
    reinforced = len(types_sorted) >= 2

    per_type_weights: list[float] = []
    for kind in types_sorted:
        if kind in STRONG_ANCHORS:
            per_type_weights.append(1.0)
        elif kind in DECAY_ANCHORS:
            if dt_days <= 14.0:
                per_type_weights.append(0.9)
            elif dt_days >= 30.0:
                per_type_weights.append(0.4)
            else:
                w = 0.9 - 0.5 * ((dt_days - 14.0) / 16.0)
                per_type_weights.append(max(0.4, min(0.9, w)))

    max_w = max(per_type_weights) if per_type_weights else 0.0
    if reinforced:
        weight = max(0.9, max_w)
    else:
        weight = max_w

    return {
        "weight": round(float(weight), 6),
        "dt_mins": round(dt_mins_clean, 4),
        "anchor_types": types_sorted,
        "num_anchor_types": len(types_sorted),
        "reinforced": reinforced,
    }


def _find_bridges_iterative(graph: nx.Graph, nodes: list[str]) -> list[tuple[str, str]]:
    """Deterministic iterative Tarjan O(N+M) bridge-edge (cut-edge) finder.

    Avoids Python recursion limits on long relay chains and iterates nodes and
    neighbors in sorted order for exact determinism.
    """
    node_set = set(nodes)
    adj: dict[str, list[str]] = {
        u: sorted(v for v in graph.neighbors(u) if v in node_set)
        for u in sorted(nodes)
    }
    disc: dict[str, int] = {}
    low: dict[str, int] = {}
    parent: dict[str, str | None] = {}
    bridges: list[tuple[str, str]] = []
    timer = 0

    for root in sorted(nodes):
        if root in disc:
            continue
        disc[root] = low[root] = timer
        timer += 1
        parent[root] = None
        stack: list[tuple[str, int]] = [(root, 0)]

        while stack:
            u, idx = stack[-1]
            nbrs = adj[u]
            if idx < len(nbrs):
                v = nbrs[idx]
                stack[-1] = (u, idx + 1)
                if v not in disc:
                    parent[v] = u
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, 0))
                elif v != parent[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                p = parent[u]
                if p is not None:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p]:
                        edge = (p, u) if p < u else (u, p)
                        bridges.append(edge)

    bridges.sort()
    return bridges


def _is_weak_bridge(
    data: Mapping[str, Any],
    *,
    weak_bridge_weight: float,
    weak_bridge_days: float,
) -> bool:
    weight = float(data["weight"])
    if weight <= weak_bridge_weight:
        return True
    if not data["reinforced"]:
        types = data["anchor_types"]
        dt_days = float(data["dt_mins"]) / _MINS_PER_DAY
        if all(t in DECAY_ANCHORS for t in types) and dt_days > weak_bridge_days:
            return True
    return False


def _connected_components_sorted(graph: nx.Graph) -> list[list[str]]:
    visited: set[str] = set()
    components: list[list[str]] = []
    for node in sorted(graph.nodes()):
        if node in visited:
            continue
        comp: list[str] = []
        q: deque[str] = deque([node])
        visited.add(node)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in sorted(graph.neighbors(u)):
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        comp.sort()
        components.append(comp)
    components.sort(key=lambda c: c[0])
    return components


def _split_large_component_communities(
    graph: nx.Graph,
    comp_nodes: list[str],
    *,
    seed: int,
    leiden_resolution: float,
    leiden_min_modularity: float,
) -> tuple[list[list[str]] | None, str]:
    """Run deterministic Leiden (or Louvain fallback) on one component > max_size.

    Returns ``(communities, backend_name)`` if the split is accepted, or
    ``(None, backend_name)`` if the component should remain intact.
    """
    nodes = sorted(comp_nodes)
    node_set = set(nodes)
    edges_sorted: list[tuple[str, str, float]] = []
    for u in nodes:
        for v in sorted(graph.neighbors(u)):
            if v in node_set and u < v:
                edges_sorted.append((u, v, float(graph[u][v]["weight"])))

    if not edges_sorted:
        return None, "leiden" if _HAS_LEIDEN else "louvain_fallback"

    if _HAS_LEIDEN and _ig is not None and _leidenalg is not None:
        backend = "leiden"
        idx_map = {u: i for i, u in enumerate(nodes)}
        ig_edges = [(idx_map[u], idx_map[v]) for u, v, _ in edges_sorted]
        ig_weights = [w for _, _, w in edges_sorted]
        ig = _ig.Graph(n=len(nodes), edges=ig_edges, directed=False)
        ig.es["weight"] = ig_weights
        partition = _leidenalg.find_partition(
            ig,
            _leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=leiden_resolution,
            seed=seed,
        )
        membership = list(partition.membership)
        modularity = float(ig.modularity(membership, weights="weight"))
        buckets: dict[int, list[str]] = defaultdict(list)
        for i, cid in enumerate(membership):
            buckets[cid].append(nodes[i])
        communities = sorted(
            (sorted(c) for c in buckets.values()), key=lambda c: c[0]
        )
    else:  # pragma: no cover - fallback when leidenalg/igraph missing
        backend = "louvain_fallback"
        logger.warning(
            "igraph/leidenalg not available; falling back to deterministic "
            "NetworkX Louvain community detection."
        )
        sub = graph.subgraph(nodes).copy()
        raw_comms = nx.community.louvain_communities(
            sub, weight="weight", resolution=leiden_resolution, seed=seed
        )
        communities = sorted(
            (sorted(c) for c in raw_comms), key=lambda c: c[0]
        )
        modularity = float(
            nx.community.modularity(sub, communities, weight="weight")
        )

    if len(communities) < 2:
        return None, backend
    if modularity < leiden_min_modularity:
        return None, backend
    # Guard against shattering dense structures into only singletons/pairs.
    orig_count = len(nodes)
    kept_nodes = sum(len(c) for c in communities if len(c) >= 3)
    if kept_nodes == 0 or kept_nodes < 0.5 * orig_count:
        return None, backend

    return communities, backend


def build_application_graph(
    er_rows: Iterable[Mapping[str, Any]],
    *,
    max_component_size: int = 15,
    hub_threshold: int = 40,
    weak_bridge_weight: float = 0.45,
    weak_bridge_days: float = 30.0,
    enable_leiden: bool = True,
    leiden_resolution: float = 1.0,
    leiden_min_modularity: float = 0.15,
    seed: int = 42,
) -> GraphBuildResult:
    """Build the weighted ER application graph and run anti-hairball pruning."""
    rows_list = list(er_rows)
    ts_map: dict[str, datetime] = {}
    anchor_buckets: dict[tuple[str, str], list[tuple[datetime, str]]] = defaultdict(list)

    raw_graph = nx.Graph()
    for row in rows_list:
        app_id = _clean_anchor(row.get("application_id", ""))
        if not app_id:
            raise ValueError("Missing required 'application_id'")
        ts = _parse_ts(row.get("ts", ""))
        ts_map[app_id] = ts
        raw_graph.add_node(app_id)
        for col, kind in HARD_ANCHOR_SPEC:
            anchor_val = _clean_anchor(row.get(col, ""))
            if anchor_val:
                anchor_buckets[(kind, anchor_val)].append((ts, app_id))

    # Materialize deduplicated undirected edges with hub-explosion safeguard.
    pair_anchors: dict[tuple[str, str], set[str]] = defaultdict(set)
    hub_metadata: dict[str, dict[str, Any]] = {}

    for (kind, anchor_val) in sorted(anchor_buckets.keys()):
        bucket = anchor_buckets[(kind, anchor_val)]
        size = len(bucket)
        if size < 2:
            continue
        bucket.sort(key=lambda item: (item[0], item[1]))
        node_ids = [item[1] for item in bucket]

        if size <= hub_threshold:
            for i in range(size - 1):
                u = node_ids[i]
                for j in range(i + 1, size):
                    v = node_ids[j]
                    if u == v:
                        continue
                    pair = (u, v) if u < v else (v, u)
                    pair_anchors[pair].add(kind)
        else:
            hub_key = f"{kind}:{anchor_val}"
            hub_metadata[hub_key] = {
                "anchor_type": kind,
                "anchor_id": anchor_val,
                "bucket_size": size,
                "strategy": "chain_plus_first",
            }
            first_id = node_ids[0]
            for i in range(size - 1):
                u, v = node_ids[i], node_ids[i + 1]
                if u != v:
                    pair = (u, v) if u < v else (v, u)
                    pair_anchors[pair].add(kind)
                if i >= 1 and first_id != v:
                    pair_f = (first_id, v) if first_id < v else (v, first_id)
                    pair_anchors[pair_f].add(kind)

    for pair in sorted(pair_anchors.keys()):
        u, v = pair
        dt_mins = abs((ts_map[v] - ts_map[u]).total_seconds()) / _SECONDS_PER_MIN
        attrs = compute_edge_attributes(pair_anchors[pair], dt_mins)
        raw_graph.add_edge(u, v, **attrs)

    pruned_graph = raw_graph.copy()
    pruned_edges_log: list[dict[str, Any]] = []
    pruned_hairball_nodes: set[str] = set()
    community_backend = "leiden" if _HAS_LEIDEN else "louvain_fallback"

    # Anti-hairball Step A: iterative weak Tarjan bridge pruning for components > max_size.
    initial_comps = _connected_components_sorted(pruned_graph)
    work_queue: deque[list[str]] = deque(
        comp for comp in initial_comps if len(comp) > max_component_size
    )

    while work_queue:
        comp = work_queue.popleft()
        if len(comp) <= max_component_size:
            continue
        bridges = _find_bridges_iterative(pruned_graph, comp)
        weak_candidates: list[tuple[float, float, str, str]] = []
        for u, v in bridges:
            data = pruned_graph[u][v]
            if _is_weak_bridge(
                data,
                weak_bridge_weight=weak_bridge_weight,
                weak_bridge_days=weak_bridge_days,
            ):
                weak_candidates.append(
                    (float(data["weight"]), -float(data["dt_mins"]), u, v)
                )

        if not weak_candidates:
            continue

        # Snip the single weakest bridge, mark original component as pruned,
        # and re-queue any resulting side still exceeding max_component_size.
        weak_candidates.sort()
        _, _, u, v = weak_candidates[0]
        data = dict(pruned_graph[u][v])
        pruned_graph.remove_edge(u, v)
        pruned_hairball_nodes.update(comp)
        pruned_edges_log.append(
            {
                "u": u,
                "v": v,
                "weight": data["weight"],
                "dt_mins": data["dt_mins"],
                "anchor_types": list(data["anchor_types"]),
                "reinforced": data["reinforced"],
                "reason": "weak_bridge_cut",
            }
        )

        # Split comp into the two sides around the snipped bridge.
        side_u: list[str] = []
        q: deque[str] = deque([u])
        seen_u: set[str] = {u}
        while q:
            cur = q.popleft()
            side_u.append(cur)
            for nbr in sorted(pruned_graph.neighbors(cur)):
                if nbr not in seen_u:
                    seen_u.add(nbr)
                    q.append(nbr)
        side_u.sort()
        side_v = sorted(node for node in comp if node not in seen_u)
        if len(side_u) > max_component_size:
            work_queue.append(side_u)
        if len(side_v) > max_component_size:
            work_queue.append(side_v)

    # Anti-hairball Step B: Leiden community fallback for dense components still > max_size.
    if enable_leiden:
        post_bridge_comps = _connected_components_sorted(pruned_graph)
        for comp in post_bridge_comps:
            if len(comp) <= max_component_size:
                continue
            communities, backend = _split_large_component_communities(
                pruned_graph,
                comp,
                seed=seed,
                leiden_resolution=leiden_resolution,
                leiden_min_modularity=leiden_min_modularity,
            )
            community_backend = backend
            if communities is None:
                continue
            node_to_comm = {
                node: cid
                for cid, comm in enumerate(communities)
                for node in comm
            }
            comp_set = set(comp)
            edges_to_cut: list[tuple[str, str]] = []
            for u in sorted(comp):
                for v in sorted(pruned_graph.neighbors(u)):
                    if v in comp_set and u < v and node_to_comm[u] != node_to_comm[v]:
                        edges_to_cut.append((u, v))
            if edges_to_cut:
                pruned_hairball_nodes.update(comp)
                for u, v in edges_to_cut:
                    data = dict(pruned_graph[u][v])
                    pruned_graph.remove_edge(u, v)
                    pruned_edges_log.append(
                        {
                            "u": u,
                            "v": v,
                            "weight": data["weight"],
                            "dt_mins": data["dt_mins"],
                            "anchor_types": list(data["anchor_types"]),
                            "reinforced": data["reinforced"],
                            "reason": "leiden_community_split",
                        }
                    )

    # Build deterministic candidate cluster IDs for post-pruning components of size >= 3.
    final_comps = _connected_components_sorted(pruned_graph)
    candidate_clusters: dict[str, str] = {}
    clusters_by_id: dict[str, list[str]] = {}
    cid_idx = 1
    for comp in final_comps:
        if len(comp) >= 3:
            cid = f"C{cid_idx:04d}"
            cid_idx += 1
            clusters_by_id[cid] = comp
            for node in comp:
                candidate_clusters[node] = cid

    return GraphBuildResult(
        pruned_graph=pruned_graph,
        raw_graph=raw_graph,
        candidate_clusters=candidate_clusters,
        clusters_by_id=clusters_by_id,
        pruned_edges_log=pruned_edges_log,
        pruned_hairball_nodes=pruned_hairball_nodes,
        hub_metadata=hub_metadata,
        community_backend=community_backend,
    )
