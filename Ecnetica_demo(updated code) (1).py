import math
import random
import time
from collections import deque


class BKTNode:
    def __init__(self, p_init, p_t, p_s, p_g, node_id=None):
        params = {"p_init": p_init, "p_t": p_t, "p_s": p_s, "p_g": p_g}
        for name, val in params.items():
            if not isinstance(val, (int, float)) or not (0 <= val <= 1):
                raise ValueError(
                    f'BKTNode: parameter "{name}" must be a number in [0, 1], got {val}'
                )

        self.id = node_id
        self.p_init = p_init
        self.p_t = p_t
        self.p_s = p_s
        self.p_g = p_g
        self.m = p_init
        self.history = [{"event": "init", "m": self.m}]

    def observe(self, correct: bool) -> float:
        m = self.m
        p_s, p_g, p_t = self.p_s, self.p_g, self.p_t

        if correct:
            numerator = m * (1 - p_s)
            denominator = numerator + (1 - m) * p_g
        else:
            numerator = m * p_s
            denominator = numerator + (1 - m) * (1 - p_g)
        m_obs = numerator / denominator
        m_next = m_obs + (1 - m_obs) * p_t

        self.m = m_next
        self.history.append(
            {"event": "correct" if correct else "wrong", "m_obs": m_obs, "m": m_next}
        )
        return m_next

    def reset(self):
        self.m = self.p_init
        self.history = [{"event": "reset", "m": self.m}]


class ConceptGraph:
    def __init__(self):
        self.nodes = {}
        self.edges = {}
        self._out_adj = {}
        self._in_adj = {}

    def add_node(self, node_id, payload=None):
        self.nodes[node_id] = payload
        self._out_adj.setdefault(node_id, [])
        self._in_adj.setdefault(node_id, [])

    def add_edge(self, u, v, weight=1.0):
        if u not in self.nodes or v not in self.nodes:
            raise KeyError(f"Both nodes must exist before adding edge {u}->{v}")
        if u == v:
            raise ValueError(f"Self-loop not allowed: {u}->{u}")
        self.edges[(u, v)] = weight
        self._out_adj[u].append(v)
        self._in_adj[v].append(u)

    def remove_edge(self, u, v):
        if (u, v) in self.edges:
            del self.edges[(u, v)]
            self._out_adj[u].remove(v)
            self._in_adj[v].remove(u)

    def _has_path(self, start, target, exclude_edge=None):
        if start == target:
            return True
        visited = set()
        stack = [start]
        while stack:
            node = stack.pop()
            if node == target:
                return True
            if node in visited:
                continue
            visited.add(node)
            for v in self._out_adj.get(node, []):
                if exclude_edge is not None and (node, v) == exclude_edge:
                    continue
                if v not in visited:
                    stack.append(v)
        return False

    def transitive_reduction(self, log_callback=None, on_prune_callback=None):
        redundant = []
        total_edges = len(self.edges)
        for idx, (u, v) in enumerate(list(self.edges.keys())):
            if self._has_path(u, v, exclude_edge=(u, v)):
                redundant.append((u, v))
                if log_callback:
                    log_callback(f"[Transitivity Check] Edge {u} -> {v} is REDUNDANT. Pruning...")
                if on_prune_callback:
                    on_prune_callback(len(redundant))
            elif log_callback and idx % 300 == 0:
                log_callback(f"[Transitivity Check] Verified edge {idx+1}/{total_edges}: {u} -> {v} is essential.")

        for u, v in redundant:
            self.remove_edge(u, v)

        return redundant

    def kahn_topological_order(self, log_callback=None):
        in_degree = {node_id: len(self._in_adj.get(node_id, [])) for node_id in self.nodes}
        queue = deque([node_id for node_id, deg in in_degree.items() if deg == 0])
        order = []

        if log_callback:
            log_callback(f"[Acyclic Check] Initialized Kahn's algorithm. Entry points: {len(queue)}")

        step = 0
        while queue:
            node_id = queue.popleft()
            order.append(node_id)
            step += 1
            for child in self._out_adj.get(node_id, []):
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
            if log_callback and step % 300 == 0:
                log_callback(f"[Acyclic Check] Topologically sorted {step}/{len(self.nodes)} nodes...")

        return order

    def is_valid_dag(self, log_callback=None):
        order = self.kahn_topological_order(log_callback)
        is_dag = len(order) == len(self.nodes)
        if log_callback:
            if is_dag:
                log_callback(f"[Acyclic Check] SUCCESS: Graph is a valid DAG ({len(order)} nodes verified).")
            else:
                log_callback(f"[Acyclic Check] ERROR: Cycle detected! Sorted {len(order)} / {len(self.nodes)} nodes.")
        return is_dag


def build_11_node_demo_graph():
    """Builds the classic 11-node demonstration graph."""
    g = ConceptGraph()
    nodes_11 = [
        "algebra_basics", "linear_eq", "quadratics", "functions",
        "polynomials", "trig_basics", "unit_circle", "trig_identities",
        "limits", "derivatives", "integrals"
    ]
    for n_id in nodes_11:
        g.add_node(n_id, payload=BKTNode(0.25, 0.15, 0.1, 0.2, node_id=n_id))

    edges_11 = [
        ("algebra_basics", "linear_eq"),
        ("algebra_basics", "quadratics"),
        ("linear_eq", "functions"),
        ("quadratics", "functions"),
        ("quadratics", "polynomials"),
        ("trig_basics", "unit_circle"),
        ("unit_circle", "trig_identities"),
        ("functions", "limits"),
        ("limits", "derivatives"),
        ("derivatives", "integrals"),
        ("trig_identities", "derivatives")
    ]
    for u, v in edges_11:
        g.add_edge(u, v)

    return g


def build_1200_node_graph(synthetic_n=1200, seed=42, log_callback=print):
    """Builds the 1,200-node concept graph network."""
    rng = random.Random(seed)
    g = build_11_node_demo_graph()

    if log_callback:
        log_callback(f"[Graph Gen] Generating {synthetic_n} additional concept nodes...")

    graph_node_ids = [f"concept_{i:04d}" for i in range(synthetic_n)]
    for node_id in graph_node_ids:
        g.add_node(node_id, payload=BKTNode(0.2, 0.15, 0.1, 0.2, node_id=node_id))

    # Link root nodes outward into the graph mesh
    for leaf in ["integrals", "trig_identities", "polynomials"]:
        targets = rng.sample(graph_node_ids[:40], k=3)
        for target in targets:
            g.add_edge(leaf, target, weight=round(rng.uniform(0.4, 0.9), 2))

    # Build graph edge connections
    for i, u in enumerate(graph_node_ids):
        num_edges = rng.randint(1, 3)
        max_reach = min(synthetic_n, i + 60)
        if i + 1 < max_reach:
            targets = rng.sample(range(i + 1, max_reach), min(num_edges, max_reach - (i + 1)))
            for t_idx in targets:
                v = graph_node_ids[t_idx]
                if (u, v) not in g.edges:
                    g.add_edge(u, v, weight=round(rng.uniform(0.3, 1.0), 2))

    if log_callback:
        log_callback(f"[Graph Gen] Graph constructed: {len(g.nodes)} total nodes, {len(g.edges)} edges.")

    return g