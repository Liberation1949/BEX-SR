"""Exact fixed-unit-flow checks on finite positive weighted simple digraphs.

A compatibility arc i -> j represents one physical node segment. Indices
are in the topological order of vertices with throughput one. No candidate
encoding is used to construct this graph. Parallel arcs would require keyed
edge identities and are excluded by the public data schema.
"""
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from math import comb

from ledger import require


def cost(p, q):
    return len(set(pairwise(p)) ^ set(pairwise(q)))


def drop(p, W):
    return p[:1] + tuple(v for v in p[1:-1] if v not in W) + p[-1:]


@dataclass(frozen=True, slots=True)
class Stats:
    size: int
    shortest: tuple
    tied: int                         # number of shortest lists
    seen: frozenset
    bad: frozenset                    # some *attainable* triple fails
    optional: frozenset


EMPTY = Stats(0, (), 0, frozenset(), frozenset(), frozenset())


@lru_cache(maxsize=512)
def complete_edges(n):
    return tuple(tuple(range(i+1, n)) for i in range(n))


@lru_cache(maxsize=512)
def count_complete(n, K):
    return sum(comb(n-2, r) for r in range(min(n-2, K-1)+1))


@dataclass(frozen=True, slots=True)
class ClassDAG:
    nodes: tuple
    adj: tuple
    K: int

    @classmethod
    def default(cls, mandatory, K):
        return cls(tuple(mandatory), complete_edges(len(mandatory)), K)

    def count(self, W=frozenset()):
        n = len(self.nodes)
        if self.adj == complete_edges(n):
            return count_complete(n - sum(x in W for x in self.nodes[1:-1]), self.K)
        layer = [1] + [0]*(n-1)
        total = 0
        for _ in range(min(n-1, self.K)):
            nxt = [0]*n
            for i,value in enumerate(layer):
                if value:
                    for j in self.adj[i]:
                        if self.nodes[j] not in W:
                            nxt[j] += value
            total += nxt[-1]
            if not any(nxt[:-1]):
                break
            layer = nxt
        return total

    def stats(self):
        m, adj, k = self.nodes, self.adj, self.K
        n = len(m)
        if adj == complete_edges(n):
            opt = frozenset(m[1:-1]) if k >= 2 else frozenset()
            return Stats(count_complete(n,k), (m[0],m[-1]), 1, opt, frozenset(), opt)
        # No unreachable prefix/suffix is allowed to certify a triple.
        inf = k+n+1
        left = [0]+[inf]*(n-1)
        right = [inf]*(n-1)+[0]
        ways = [0]*(n-1)+[1]
        lex = [None]*(n-1)+[(m[-1],)]
        for i, row in enumerate(adj):
            for j in row:
                if left[i]+1 < left[j]:
                    left[j] = left[i]+1
        if left[-1] > k:
            return EMPTY
        for i in range(n-2,-1,-1):
            cand = [j for j in adj[i] if right[j] < inf]
            if cand:
                right[i] = 1 + min(right[j] for j in cand)
                best = [j for j in cand if right[j]+1 == right[i]]
                ways[i] = sum(ways[j] for j in best)
                lex[i] = (m[i],)+min(lex[j] for j in best)
        seen = frozenset(m[i] for i in range(1,n-1) if left[i]+right[i]<=k)
        fail, skips = set(), set()
        for i, row in enumerate(adj):
            direct = set(row)
            for j in row:
                if left[i]+1+right[j] <= k:
                    skips.update(m[i+1:j])
                    # On such a pair of consecutive arcs, direct compatibility
                    # is equivalent to all shortest i->v paths traversing j.
                    if any(left[i]+2+right[v] <= k and v not in direct for v in adj[j]):
                        fail.add(m[j])
        return Stats(self.count(),lex[0],ways[0],seen,frozenset(fail),seen & skips)

    def lists(self, W=frozenset()):
        """Only for exhaustive independent cross-checks and small references."""
        def visit(i, p):
            if i == len(self.nodes)-1:
                yield p
            elif len(p) <= self.K:
                for j in self.adj[i]:
                    if self.nodes[j] not in W:
                        yield from visit(j,p+(self.nodes[j],))
        return visit(0, self.nodes[:1])


def from_flow(s, t, flow, K, tight):
    """flow[(u,v)] exact positive unit flow. tight(u,b) all shortest next nodes."""
    require(s!=t and K>=1 and all(q>0 for q in flow.values()), 'unit flow contract')
    out = defaultdict(dict)
    amount = defaultdict(int, {s:1})
    deg = defaultdict(int)
    for (u,v),q in flow.items():
        out[u][v] = q
        amount[v] += q
        deg[v] += 1
    require(not deg[s] and not out[t] and amount[t]==1, 'endpoints')
    queue = deque([s])
    order = []
    while queue:
        u = queue.popleft()
        order.append(u)
        require(amount[u] == sum(out[u].values())+(u==t), 'balance')
        for v in out[u]:
            deg[v] -= 1
            if not deg[v]:
                queue.append(v)
    require(len(order)==len(set(out)|set(amount)) and order[-1]==t, 'non-DAG support')
    positions = [r for r,u in enumerate(order) if amount[u]==1]
    nodes = tuple(order[r] for r in positions)
    uniform = {u:len(set(out[u].values()))==1 for u in order[:-1]}
    adj = [[] for _ in nodes]
    # For fixed b, scan earlier vertices backwards. Any mismatch remains
    # in the interval of every earlier candidate. Off-support arcs matter.
    for j in range(1,len(nodes)):
        b = nodes[j]
        for i in range(j-1,-1,-1):
            if not all(uniform[x] and out[x].keys()==set(tight(x,b))
                       for x in order[positions[i]:positions[i+1]]):
                break
            adj[i].append(j)
    return ClassDAG(nodes, tuple(map(tuple,adj)), K)


def common(stats):
    """Maximum uniform deletion, restricted to *occurring* nodes. Per demand."""
    require(stats and all(x.size for x in stats), 'nonempty full horizon required')
    seen = frozenset().union(*(x.seen for x in stats))
    bad = frozenset().union(*(x.bad for x in stats))
    optional = frozenset().union(*(x.optional for x in stats))
    return seen-bad, not bool(optional & bad)
