"""Memory-safe exact ECMP engine with Numba-accelerated backward-DP pricing & sparse flow caching."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from fractions import Fraction as Q
import heapq
import time

from numba import njit
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from instances import Instance
from ledger import CONFIG, require

_FLOAT_INT_LIMIT = 1 << 52


@njit(cache=False, nogil=True)
def _backward_dp_int_dist(
    n: int,
    indptr: np.ndarray,
    to_node: np.ndarray,
    arc_id: np.ndarray,
    w_int: np.ndarray,
    dist_t: np.ndarray,
    order_t: np.ndarray,
    arc_weights: np.ndarray,
) -> np.ndarray:
    """Exact W[u, v] = sum_a arc_weights[a] * r(u, v, a, t) in O(|V|*|A|)."""
    W = np.full((n, n), np.inf, dtype=np.float64)
    for v in range(n):
        W[v, v] = 0.0
        for idx in range(1, n):
            u = int(order_t[v, idx])
            duv = dist_t[u, v]
            if duv < 0:
                continue
            deg = 0
            acc = 0.0
            start = indptr[u]
            end = indptr[u + 1]
            for e in range(start, end):
                x = int(to_node[e])
                dxv = dist_t[x, v]
                if dxv >= 0 and w_int[e] + dxv == duv:
                    deg += 1
                    acc += arc_weights[arc_id[e]] + W[x, v]
            if deg > 0:
                W[u, v] = acc / deg
    return W


@njit(cache=False, nogil=True)
def _backward_dp_exact_tight(
    n: int,
    tight_indptr: np.ndarray,
    tight_to: np.ndarray,
    tight_arc: np.ndarray,
    order_t: np.ndarray,
    arc_weights: np.ndarray,
) -> np.ndarray:
    """Exact W[u, v] using precomputed arbitrary-precision tight-arc CSR (e.g., setA-05 67-bit metrics)."""
    W = np.full((n, n), np.inf, dtype=np.float64)
    for v in range(n):
        W[v, v] = 0.0
        base = v * n
        for idx in range(1, n):
            u = int(order_t[v, idx])
            pos = base + u
            s = tight_indptr[pos]
            e = tight_indptr[pos + 1]
            deg = e - s
            if deg > 0:
                acc = 0.0
                for k in range(s, e):
                    x = int(tight_to[k])
                    acc += arc_weights[tight_arc[k]] + W[x, v]
                W[u, v] = acc / deg
    return W


@njit(cache=False, nogil=True)
def _single_arc_sens_int_dist(
    n: int,
    indptr: np.ndarray,
    to_node: np.ndarray,
    arc_id: np.ndarray,
    w_int: np.ndarray,
    dist_t: np.ndarray,
    order_t: np.ndarray,
    target_arc: int,
    target_u: int,
    target_v: int,
    target_w: int,
) -> np.ndarray:
    """Compute exact R[u, v] = r(u, v, target_arc, t) across all (u, v)."""
    R = np.zeros((n, n), dtype=np.float64)
    for v in range(n):
        dv0 = dist_t[target_v, v]
        du0 = dist_t[target_u, v]
        if dv0 < 0 or du0 < 0 or target_w + dv0 != du0:
            continue
        for idx in range(1, n):
            u = int(order_t[v, idx])
            duv = dist_t[u, v]
            if duv < du0:
                continue
            deg = 0
            acc = 0.0
            start = indptr[u]
            end = indptr[u + 1]
            for e in range(start, end):
                x = int(to_node[e])
                dxv = dist_t[x, v]
                if dxv >= 0 and w_int[e] + dxv == duv:
                    deg += 1
                    if arc_id[e] == target_arc:
                        acc += 1.0
                    else:
                        acc += R[x, v]
            if deg > 0 and acc > 0.0:
                R[u, v] = acc / deg
    return R


@njit(cache=False, nogil=True)
def _single_arc_sens_exact_tight(
    n: int,
    tight_indptr: np.ndarray,
    tight_to: np.ndarray,
    tight_arc: np.ndarray,
    order_t: np.ndarray,
    target_arc: int,
) -> np.ndarray:
    R = np.zeros((n, n), dtype=np.float64)
    for v in range(n):
        base = v * n
        for idx in range(1, n):
            u = int(order_t[v, idx])
            pos = base + u
            s = tight_indptr[pos]
            e = tight_indptr[pos + 1]
            deg = e - s
            if deg > 0:
                acc = 0.0
                for k in range(s, e):
                    if tight_arc[k] == target_arc:
                        acc += 1.0
                    else:
                        acc += R[tight_to[k], v]
                if acc > 0.0:
                    R[u, v] = acc / deg
    return R


@njit(cache=False, nogil=True)
def _segment_flow_int_dist(
    n: int,
    indptr: np.ndarray,
    to_node: np.ndarray,
    arc_id: np.ndarray,
    w_int: np.ndarray,
    dist_t: np.ndarray,
    src: int,
    dst: int,
    order_dst: np.ndarray,
    pos_in_order: np.ndarray,
):
    """Exact forward ECMP flow of segment (src, dst) on period t -> (arc_ids, fracs)."""
    if src == dst or dist_t[src, dst] < 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
    mass = np.zeros(n, dtype=np.float64)
    mass[src] = 1.0
    # Upper bound on active arcs is len(to_node), allocate dynamically via two small arrays
    max_e = len(to_node)
    out_a = np.empty(max_e, dtype=np.int32)
    out_f = np.empty(max_e, dtype=np.float64)
    cnt = 0
    # Traverse nodes from src down to dst in strictly decreasing dist_t[:, dst]
    p_src = int(pos_in_order[src])
    for idx in range(p_src, 0, -1):
        u = int(order_dst[idx])
        mu = mass[u]
        if mu == 0.0:
            continue
        duv = dist_t[u, dst]
        if duv < 0:
            continue
        deg = 0
        s = indptr[u]
        e = indptr[u + 1]
        for k in range(s, e):
            x = int(to_node[k])
            dxv = dist_t[x, dst]
            if dxv >= 0 and w_int[k] + dxv == duv:
                deg += 1
        if deg == 0:
            continue
        share = mu / deg
        for k in range(s, e):
            x = int(to_node[k])
            dxv = dist_t[x, dst]
            if dxv >= 0 and w_int[k] + dxv == duv:
                out_a[cnt] = arc_id[k]
                out_f[cnt] = share
                cnt += 1
                mass[x] += share
    return out_a[:cnt].copy(), out_f[:cnt].copy()


@njit(cache=False, nogil=True)
def _segment_flow_exact_tight(
    n: int,
    tight_indptr: np.ndarray,
    tight_to: np.ndarray,
    tight_arc: np.ndarray,
    src: int,
    dst: int,
    order_dst: np.ndarray,
    pos_in_order: np.ndarray,
):
    if src == dst:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
    mass = np.zeros(n, dtype=np.float64)
    mass[src] = 1.0
    max_e = len(tight_arc)
    out_a = np.empty(max_e, dtype=np.int32)
    out_f = np.empty(max_e, dtype=np.float64)
    cnt = 0
    base = dst * n
    p_src = int(pos_in_order[src])
    for idx in range(p_src, 0, -1):
        u = int(order_dst[idx])
        mu = mass[u]
        if mu == 0.0:
            continue
        pos = base + u
        s = tight_indptr[pos]
        e = tight_indptr[pos + 1]
        deg = e - s
        if deg == 0:
            continue
        share = mu / deg
        for k in range(s, e):
            out_a[cnt] = tight_arc[k]
            out_f[cnt] = share
            cnt += 1
            mass[tight_to[k]] += share
    return out_a[:cnt].copy(), out_f[:cnt].copy()


def _python_exact_apsp(n: int, adj_py: list[list[tuple[int, int, int]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Arbitrary-precision Python integer Dijkstra for instances with V*max_w >= 2^52 (setA-05)."""
    # adj_py[u] holds (v, w_int, arc_id)
    dists: list[list[int | None]] = []
    for s in range(n):
        row: list[int | None] = [None] * n
        row[s] = 0
        pq = [(0, s)]
        while pq:
            cost, u = heapq.heappop(pq)
            if cost != row[u]:
                continue
            for v, w, _ in adj_py[u]:
                nc = cost + w
                rv = row[v]
                if rv is None or nc < rv:
                    row[v] = nc
                    heapq.heappush(pq, (nc, v))
        dists.append(row)

    # Order nodes u by increasing distance to v (unreachable placed last)
    order_t = np.zeros((n, n), dtype=np.int32)
    pos_t = np.zeros((n, n), dtype=np.int32)
    tight_indptr = np.zeros(n * n + 1, dtype=np.int32)
    t_to_list: list[int] = []
    t_arc_list: list[int] = []
    reach_mat = np.zeros((n, n), dtype=np.int8)

    for v in range(n):
        # Nodes reachable to v sorted by (dist(u, v), u)
        items = []
        unreach = []
        for u in range(n):
            duv = dists[u][v]
            if duv is None:
                unreach.append(u)
            else:
                items.append((duv, u))
                reach_mat[u, v] = 1
        items.sort()
        seq = [u for _, u in items] + unreach
        for idx, u in enumerate(seq):
            order_t[v, idx] = u
            pos_t[v, u] = idx
        base = v * n
        for u in range(n):
            tight_indptr[base + u] = len(t_arc_list)
            duv = dists[u][v]
            if duv is not None and u != v:
                for x, w, aid in adj_py[u]:
                    dxv = dists[x][v]
                    if dxv is not None and w + dxv == duv:
                        t_to_list.append(x)
                        t_arc_list.append(aid)
    tight_indptr[n * n] = len(t_arc_list)
    return (
        order_t,
        pos_t,
        reach_mat,
        tight_indptr,
        np.array(t_to_list, dtype=np.int32),
        np.array(t_arc_list, dtype=np.int32),
    )


class PeriodGraph:
    __slots__ = (
        "t",
        "n",
        "m",
        "indptr",
        "to_node",
        "arc_id",
        "w_int",
        "dist",
        "order",
        "pos_in_order",
        "reach",
        "exact_tight",
        "tight_indptr",
        "tight_to",
        "tight_arc",
        "live_mask",
        "live_arcs",
        "adj_py",
        "dists_py",
    )

    def __init__(self, inst: Instance, t: int):
        self.t = t
        self.n = inst.n
        self.m = inst.m
        live = inst.live_arcs[t]
        self.live_arcs = np.array(live, dtype=np.int32)
        self.live_mask = np.zeros(inst.m, dtype=np.bool_)
        self.live_mask[self.live_arcs] = True

        adj_py: list[list[tuple[int, int, int]]] = [[] for _ in range(inst.n)]
        for a in live:
            u, v = inst.ends[a]
            adj_py[u].append((v, inst.w_int[a], a))
        for row in adj_py:
            row.sort()
        self.adj_py = adj_py

        indptr = np.zeros(inst.n + 1, dtype=np.int32)
        to_list: list[int] = []
        aid_list: list[int] = []
        w_list: list[int] = []
        for u in range(inst.n):
            indptr[u] = len(to_list)
            for v, w, a in adj_py[u]:
                to_list.append(v)
                aid_list.append(a)
                w_list.append(w)
        indptr[inst.n] = len(to_list)
        self.indptr = indptr
        self.to_node = np.array(to_list, dtype=np.int32)
        self.arc_id = np.array(aid_list, dtype=np.int32)
        self.w_int = np.array(w_list, dtype=np.int64)

        max_w = max((inst.w_int[a] for a in live), default=0)
        if inst.n * max_w < _FLOAT_INT_LIMIT:
            self.exact_tight = False
            u_arr = np.array([inst.ends[a][0] for a in live], dtype=np.int32)
            v_arr = np.array([inst.ends[a][1] for a in live], dtype=np.int32)
            w_flt = np.array([inst.w_int[a] for a in live], dtype=np.float64)
            mat = csr_matrix((w_flt, (u_arr, v_arr)), shape=(inst.n, inst.n))
            d_flt = dijkstra(mat, directed=True)
            reach = np.isfinite(d_flt)
            d_int = np.full((inst.n, inst.n), -1, dtype=np.int64)
            d_int[reach] = d_flt[reach].astype(np.int64)
            self.dist = d_int
            self.reach = reach.astype(np.int8)
            # Sort each destination column v by increasing dist(u, v), unreachable last
            sort_key = d_flt.copy()
            sort_key[~reach] = np.inf
            order = np.argsort(sort_key, axis=0, kind="mergesort").T.astype(np.int32)
            order = np.ascontiguousarray(order)
            pos = np.empty_like(order)
            cols = np.arange(inst.n, dtype=np.int32)
            for v in range(inst.n):
                pos[v, order[v]] = cols
            self.order = order
            self.pos_in_order = pos
            self.tight_indptr = np.empty(0, dtype=np.int32)
            self.tight_to = np.empty(0, dtype=np.int32)
            self.tight_arc = np.empty(0, dtype=np.int32)
            self.dists_py = None
        else:
            self.exact_tight = True
            self.dist = np.empty((0, 0), dtype=np.int64)
            (
                self.order,
                self.pos_in_order,
                self.reach,
                self.tight_indptr,
                self.tight_to,
                self.tight_arc,
            ) = _python_exact_apsp(inst.n, adj_py)
            self.dists_py = None

    def is_reachable(self, u: int, v: int) -> bool:
        return bool(self.reach[u, v])

    def tight_arcs_exact_py(self, u: int, v: int) -> list[int]:
        """Exact tight outgoing arc IDs from u toward v (used by exact rational D(w) probe)."""
        if u == v or not self.reach[u, v]:
            return []
        if not self.exact_tight:
            duv = int(self.dist[u, v])
            return [aid for x, w, aid in self.adj_py[u] if self.reach[x, v] and w + int(self.dist[x, v]) == duv]
        pos = v * self.n + u
        return self.tight_arc[self.tight_indptr[pos] : self.tight_indptr[pos + 1]].tolist()


class ECMPModel:
    """Memory-safe exact ECMP representation across all periods of an Instance."""

    def __init__(self, inst: Instance, cache_max: int | None = None):
        t0 = time.perf_counter()
        self.inst = inst
        self.n = inst.n
        self.m = inst.m
        self.horizon = inst.horizon
        self.cache_max = int(CONFIG["ecmp_flow_cache_max"] if cache_max is None else cache_max)
        self.periods: list[PeriodGraph] = [PeriodGraph(inst, t) for t in range(inst.horizon)]
        self._flow_cache: OrderedDict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._sens_cache: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._sens_cache_max = 16 * max(1, inst.horizon)
        self._exact_flow_cache: OrderedDict[tuple[int, int, int], dict[int, Q]] = OrderedDict()
        self._exact_tight_cache: dict[tuple[int, int, int], tuple[int, ...]] = {}
        self.preprocess_s = time.perf_counter() - t0
        self.dense_ecmp_ram_gb = (
            inst.horizon * inst.n * inst.n * inst.m * 8.0 / (1024.0 ** 3)
        )
        self.used_exact_bigint = any(pg.exact_tight for pg in self.periods)

    def is_reachable(self, t: int, u: int, v: int) -> bool:
        return self.periods[t].is_reachable(u, v)

    def compute_segment_weight_matrix(self, t: int, arc_weights: np.ndarray) -> np.ndarray:
        """Return V x V float64 matrix W[u, v] = sum_{a live} arc_weights[a] * r(u, v, a, t)."""
        pg = self.periods[t]
        aw = np.ascontiguousarray(arc_weights, dtype=np.float64)
        if pg.exact_tight:
            return _backward_dp_exact_tight(
                pg.n, pg.tight_indptr, pg.tight_to, pg.tight_arc, pg.order, aw
            )
        return _backward_dp_int_dist(
            pg.n, pg.indptr, pg.to_node, pg.arc_id, pg.w_int, pg.dist, pg.order, aw
        )

    def get_arc_sensitivity_matrix(self, t: int, arc: int) -> np.ndarray:
        """Return cached V x V float64 matrix R[u, v] = r(u, v, arc, t)."""
        key = (t, arc)
        hit = self._sens_cache.get(key)
        if hit is not None:
            self._sens_cache.move_to_end(key)
            return hit
        pg = self.periods[t]
        if not pg.live_mask[arc]:
            mat = np.zeros((pg.n, pg.n), dtype=np.float64)
        elif pg.exact_tight:
            mat = _single_arc_sens_exact_tight(
                pg.n, pg.tight_indptr, pg.tight_to, pg.tight_arc, pg.order, arc
            )
        else:
            tu, tv = self.inst.ends[arc]
            tw = self.inst.w_int[arc]
            mat = _single_arc_sens_int_dist(
                pg.n, pg.indptr, pg.to_node, pg.arc_id, pg.w_int, pg.dist, pg.order, arc, tu, tv, tw
            )
        self._sens_cache[key] = mat
        if len(self._sens_cache) > self._sens_cache_max:
            self._sens_cache.popitem(last=False)
        return mat

    def get_segment_flow(self, t: int, u: int, v: int) -> tuple[np.ndarray, np.ndarray]:
        """Return cached sparse (arc_ids int32, fracs float64) for ECMP segment (u, v) at period t."""
        key = (t, u, v)
        hit = self._flow_cache.get(key)
        if hit is not None:
            self._flow_cache.move_to_end(key)
            return hit
        pg = self.periods[t]
        if pg.exact_tight:
            res = _segment_flow_exact_tight(
                pg.n, pg.tight_indptr, pg.tight_to, pg.tight_arc, u, v, pg.order[v], pg.pos_in_order[v]
            )
        else:
            res = _segment_flow_int_dist(
                pg.n, pg.indptr, pg.to_node, pg.arc_id, pg.w_int, pg.dist, u, v, pg.order[v], pg.pos_in_order[v]
            )
        if self.cache_max > 0:
            self._flow_cache[key] = res
            if len(self._flow_cache) > self.cache_max:
                self._flow_cache.popitem(last=False)
        return res

    def get_path_flow_dict(self, t: int, path: tuple[int, ...]) -> dict[int, float]:
        """Aggregate sparse float64 arc flow dict for a full segment path in period t."""
        flow: dict[int, float] = {}
        for i in range(len(path) - 1):
            aids, fracs = self.get_segment_flow(t, path[i], path[i + 1])
            for k in range(len(aids)):
                a = int(aids[k])
                flow[a] = flow.get(a, 0.0) + float(fracs[k])
        return flow

    def tight_next_nodes_exact(self, t: int, u: int, v: int) -> tuple[int, ...]:
        key = (t, u, v)
        hit = self._exact_tight_cache.get(key)
        if hit is not None:
            return hit
        arcs = self.periods[t].tight_arcs_exact_py(u, v)
        nodes = tuple(self.inst.ends[a][1] for a in arcs)
        if len(self._exact_tight_cache) < 200000:
            self._exact_tight_cache[key] = nodes
        return nodes

    def get_segment_flow_exact(self, t: int, u: int, v: int) -> dict[int, Q]:
        """Exact rational Fraction unit flow for segment (u, v) at period t (for D(w) & unit tests)."""
        key = (t, u, v)
        hit = self._exact_flow_cache.get(key)
        if hit is not None:
            self._exact_flow_cache.move_to_end(key)
            return hit
        pg = self.periods[t]
        require(pg.is_reachable(u, v), f"unreachable segment ({u},{v}) at t={t}")
        if u == v:
            return {}
        todo = [u]
        seen = {u}
        while todo:
            x = todo.pop()
            if x == v:
                continue
            for aid in pg.tight_arcs_exact_py(x, v):
                y = self.inst.ends[aid][1]
                if y not in seen:
                    seen.add(y)
                    todo.append(y)
        order_nodes = sorted(seen - {v}, key=lambda x: int(pg.pos_in_order[v, x]), reverse=True)
        mass: dict[int, Q] = defaultdict(lambda: Q(0))
        mass[u] = Q(1)
        f: dict[int, Q] = {}
        for x in order_nodes:
            active = pg.tight_arcs_exact_py(x, v)
            share = mass[x] / len(active)
            for aid in active:
                f[aid] = share
                mass[self.inst.ends[aid][1]] += share
        require(mass[v] == Q(1), f"exact ECMP conservation failed on ({u},{v}) t={t}")
        self._exact_flow_cache[key] = f
        if len(self._exact_flow_cache) > 100000:
            self._exact_flow_cache.popitem(last=False)
        return f

    def clear_caches(self) -> None:
        self._flow_cache.clear()
        self._sens_cache.clear()
        self._exact_flow_cache.clear()
        self._exact_tight_cache.clear()


def warmup_numba() -> float:
    """Compile Numba ECMP kernels on a tiny 3-node graph BEFORE any benchmark timer starts."""
    t0 = time.perf_counter()
    indptr = np.array([0, 2, 3, 3], dtype=np.int32)
    to_node = np.array([1, 2, 2], dtype=np.int32)
    arc_id = np.array([0, 1, 2], dtype=np.int32)
    w_int = np.array([1, 2, 1], dtype=np.int64)
    dist_t = np.array([[0, 1, 2], [-1, 0, 1], [-1, -1, 0]], dtype=np.int64)
    order_t = np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0]], dtype=np.int32)
    pos_t = np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0]], dtype=np.int32)
    aw = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    _backward_dp_int_dist(3, indptr, to_node, arc_id, w_int, dist_t, order_t, aw)
    _single_arc_sens_int_dist(3, indptr, to_node, arc_id, w_int, dist_t, order_t, 0, 0, 1, 1)
    _segment_flow_int_dist(3, indptr, to_node, arc_id, w_int, dist_t, 0, 2, order_t[2], pos_t[2])
    ti = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int32)
    tt = np.array([1, 2], dtype=np.int32)
    ta = np.array([0, 2], dtype=np.int32)
    _backward_dp_exact_tight(3, ti, tt, ta, order_t, aw)
    _single_arc_sens_exact_tight(3, ti, tt, ta, order_t, 0)
    _segment_flow_exact_tight(3, ti, tt, ta, 0, 2, order_t[2], pos_t[2])
    return time.perf_counter() - t0
