"""Laminar instances: leaves (users), nested resources, feasibility domain (2.3) and projection (2.4)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from fractions import Fraction

from .pwl import as_q

Q = Fraction


@dataclass(frozen=True)
class Node:
    """Internal resource node: children are ("leaf", i) or ("node", j); idx is I_v; C is C_v or None."""
    children: tuple
    idx: frozenset
    C: Fraction | None


@dataclass
class LaminarInstance:
    """Data of (2.1): l*d_i <= x_i <= U_i and sum_{i in I_v} x_i <= C_v; weights w = omega of (2.2).

    `nodes` is a postorder list of internal nodes (children before parents), root last.
    """
    d: tuple
    U: tuple
    p: tuple
    w: tuple
    nodes: tuple
    name: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.d = tuple(as_q(v) for v in self.d)
        self.U = tuple(as_q(v) for v in self.U)
        self.p = tuple(as_q(v) for v in self.p)
        self.w = tuple(as_q(v) for v in self.w)
        self.nodes = tuple(self.nodes)
        self.validate()
        self._anc = None

    # ------------------------------------------------------------------ structure
    @property
    def n(self):
        return len(self.d)

    @property
    def m(self):
        return len(self.nodes)

    @property
    def root(self):
        return len(self.nodes) - 1

    def validate(self):
        n = len(self.d)
        if n == 0:
            raise ValueError("at least one leaf is required")
        if not (len(self.U) == len(self.p) == len(self.w) == n):
            raise ValueError("d, U, p, w must have the same length")
        for i in range(n):
            if self.d[i] < 0 or self.U[i] < 0 or self.p[i] < 0:
                raise ValueError(f"negative data at leaf {i}")
            if self.w[i] <= 0:
                raise ValueError(f"weights must be positive (leaf {i})")
        if not self.nodes:
            raise ValueError("at least the root resource node is required")
        seen_leaf = [0] * n
        seen_node = [0] * len(self.nodes)
        for j, v in enumerate(self.nodes):
            if not v.children:
                raise ValueError(f"node {j} has no children")
            if v.C is not None and as_q(v.C) < 0:
                raise ValueError(f"negative capacity at node {j}")
            idx = set()
            for kind, c in v.children:
                if kind == "leaf":
                    if not 0 <= c < n:
                        raise ValueError(f"bad leaf {c}")
                    seen_leaf[c] += 1
                    idx.add(c)
                elif kind == "node":
                    if not 0 <= c < j:
                        raise ValueError("nodes must be in postorder (child before parent)")
                    seen_node[c] += 1
                    idx |= self.nodes[c].idx
                else:
                    raise ValueError(f"bad child kind {kind}")
            if idx != set(v.idx):
                raise ValueError(f"idx of node {j} is inconsistent with its children")
        if any(c != 1 for c in seen_leaf):
            raise ValueError("every leaf must be a direct child of exactly one node")
        if any(c != 1 for c in seen_node[:-1]) or seen_node[-1] != 0:
            raise ValueError("every non-root node must have exactly one parent")
        if set(self.nodes[-1].idx) != set(range(n)):
            raise ValueError("the root must contain every leaf")

    def ancestors(self):
        """For each leaf, the list of node ids containing it (bottom-up)."""
        if self._anc is None:
            parent_leaf = [None] * self.n
            parent_node = [None] * self.m
            for j, v in enumerate(self.nodes):
                for kind, c in v.children:
                    if kind == "leaf":
                        parent_leaf[c] = j
                    else:
                        parent_node[c] = j
            anc = []
            for i in range(self.n):
                chain, v = [], parent_leaf[i]
                while v is not None:
                    chain.append(v)
                    v = parent_node[v]
                anc.append(chain)
            self._anc = (anc, parent_leaf, parent_node)
        return self._anc[0]

    def parent_maps(self):
        self.ancestors()
        return self._anc[1], self._anc[2]

    def distinct_weights(self):
        return sorted(set(self.w), reverse=True)

    def r_per_node(self):
        """r_v: number of distinct weights among the leaves under v."""
        return [len({self.w[i] for i in v.idx}) for v in self.nodes]

    def depth(self):
        return max(len(a) for a in self.ancestors())

    # ------------------------------------------------------------------ (2.3), (2.4)
    def lmax(self):
        """Feasible target domain end of Lemma 2.1, (2.3)."""
        lm = Q(1)
        for i in range(self.n):
            if self.d[i] > 0:
                lm = min(lm, self.U[i] / self.d[i])
        for v in self.nodes:
            Dv = sum((self.d[i] for i in v.idx), Q(0))
            if v.C is not None and Dv > 0:
                lm = min(lm, as_q(v.C) / Dv)
        return lm

    def L(self, ell):
        ell = as_q(ell)
        return tuple(ell * di for di in self.d)

    def y(self, ell):
        """Individual projection (2.4): y_i = min(U_i, max(p_i, l d_i))."""
        ell = as_q(ell)
        return tuple(min(self.U[i], max(self.p[i], ell * self.d[i])) for i in range(self.n))

    # ------------------------------------------------------------------ io
    def to_json(self):
        return {
            "name": self.name,
            "d": [str(v) for v in self.d],
            "U": [str(v) for v in self.U],
            "p": [str(v) for v in self.p],
            "w": [str(v) for v in self.w],
            "nodes": [{"children": [[k, c] for k, c in v.children],
                       "C": None if v.C is None else str(v.C)} for v in self.nodes],
            "meta": self.meta,
        }

    @staticmethod
    def from_json(obj):
        nodes = []
        for v in obj["nodes"]:
            children = tuple((k, int(c)) for k, c in v["children"])
            idx = set()
            for k, c in children:
                idx |= {c} if k == "leaf" else set(nodes[c].idx)
            nodes.append(Node(children, frozenset(idx), None if v["C"] is None else Q(v["C"])))
        return LaminarInstance(obj["d"], obj["U"], obj["p"], obj["w"], nodes,
                               name=obj.get("name", ""), meta=obj.get("meta", {}))

    def fingerprint(self):
        blob = json.dumps(self.to_json(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


# ---------------------------------------------------------------------- builders
def build_from_nested(tree, d, U, p, w, name="", meta=None):
    """Nested dict {"children": [...], "cap": C} with int leaves (nested-dict format)."""
    nodes = []

    def visit(node):
        if isinstance(node, int):
            return ("leaf", node), {node}
        kids = [visit(c) for c in node["children"]]
        idx = set().union(*[s for _, s in kids])
        cap = node.get("cap")
        nodes.append(Node(tuple(k for k, _ in kids), frozenset(idx), None if cap is None else as_q(cap)))
        return ("node", len(nodes) - 1), idx

    visit(tree)
    return LaminarInstance(d, U, p, w, nodes, name=name, meta=meta or {})


def build_from_family(n, family, d, U, p, w, root_cap=None, name="", meta=None):
    """Build the resource tree from a laminar family [(set, C), ...]; a root is added if absent.

    Repeated sets are allowed (they become a chain of nodes); the order of equal
    sets in `family` decides which is the outer one (later = outer).
    """
    fam = [(frozenset(s), as_q(c) if c is not None else None, k) for k, (s, c) in enumerate(family)]
    for s, _, _ in fam:
        if not s or not s <= set(range(n)):
            raise ValueError("family sets must be nonempty subsets of the leaves")
    if not any(s == frozenset(range(n)) for s, _, _ in fam):
        fam.append((frozenset(range(n)), None if root_cap is None else as_q(root_cap), len(fam)))
    for a in range(len(fam)):
        for b in range(a + 1, len(fam)):
            sa, sb = fam[a][0], fam[b][0]
            inter = sa & sb
            if inter and inter != sa and inter != sb:
                raise ValueError("family is not laminar")
    # sort by size, then by position (inner first)
    order = sorted(range(len(fam)), key=lambda k: (len(fam[k][0]), fam[k][2]))
    parent = {}
    for pos, a in enumerate(order):
        for b in order[pos + 1:]:
            if fam[a][0] <= fam[b][0]:
                parent[a] = b
                break
    if sum(1 for a in order if a not in parent) != 1:
        raise ValueError("family must have a unique maximal set")
    kids = {a: [] for a in order}
    for a, b in parent.items():
        kids[b].append(a)
    leaf_parent = {}
    for i in range(n):
        for a in order:
            if i in fam[a][0]:
                leaf_parent[i] = a
                break
    nodes, newid = [], {}

    def visit(a):
        ch = []
        for c in sorted(kids[a], key=lambda k: (min(fam[k][0]), fam[k][2])):
            visit(c)
            ch.append(("node", newid[c]))
        ch += [("leaf", i) for i in sorted(fam[a][0]) if leaf_parent[i] == a]
        ch.sort(key=lambda t: min(nodes[t[1]].idx) if t[0] == "node" else t[1])
        nodes.append(Node(tuple(ch), fam[a][0], fam[a][1]))
        newid[a] = len(nodes) - 1

    visit(order[-1])
    return LaminarInstance(d, U, p, w, nodes, name=name, meta=meta or {})
