// Stage 3 read-only causal placebo & instrumentation probe binary.
// Strictly #includes UNMODIFIED headers from stage2_method/implementation/native/.
// ZERO edits to stage2_method/.
#include "method.hpp"
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <sys/resource.h>

using namespace sr;

namespace probe {

struct ExtStats {
    Int src_dijkstra = 0;
    Int src_2seg = 0;
    Int src_local_ins = 0;
    Int src_local_del = 0;
    Int src_local_rep = 0;
    Int bypass_rescue_hits = 0;
    Int bypass_rescue_accepted = 0;
    Int focus_floor_skips = 0;
    Int extend_floor_skips = 0;
    Int independent_second = 0;
    Int rand_partner_fallback = 0;
    Int nonblock_arc_fallback = 0;
    Int second_calls_with_cand = 0;
    Int nonblock_hot_picks = 0;
    Int nonblock_partner_on_blocked = 0;
    Int rand_same_t_fallback = 0;
    Int rand_same_t_zero_peak = 0;
};

struct InstProposer {
    Search& r; State& s; Network& z;
    ExtStats& es;
    bool use_floor_heur;
    vector<Int> old;
    vector<int> touched;
    vector<Label> best;
    vector<Path> pred;
    vector<Offer> choices;
    vector<int> seen, settled;
    int serial = 0;
    // Track whether each chosen path came from bypass rescue
    vector<Path> last_rescued;

    InstProposer(Search& rr, ExtStats& e, bool fh)
        : r(rr), s(r.s), z(r.z), es(e), use_floor_heur(fh),
          old(z.N), best(z.n), pred(z.n), seen(z.n), settled(z.n) {}

    vector<Path> make(const Job& job, int pass, const vector<Int>* first = nullptr) {
        const auto start = ns();
        int d = job.d, t = job.t; const auto& dem = z.dem[d];
        int src = dem.s, dst = dem.b;
        Int h = dem.h[t];
        const auto& orig = s.plan[d][t];
        for (int e : touched) old[e] = 0;
        touched.clear(); choices.clear(); last_rescued.clear(); serial++;
        auto subtract = [&](int tt) {
            z.flow(tt, s.plan[d][tt], dem.h[tt], [&](int e, Int x) {
                int i = tt * z.m + e;
                if (!old[i]) touched.push_back(i);
                old[i] += x;
            });
        };
        subtract(t);
        auto extend = [&](Label a, int u, int v) {
            a.hops++;
            auto visit = [&](int tt) {
                if (!dem.h[tt]) return;
                if (!z.reachable(tt, u, v)) { a.push(numeric_limits<Int>::max()); return; }
                auto price = [&](int e, Int x) {
                    int i = tt * z.m + e;
                    Int now = z.tick(i, s.load[i] + (first ? (*first)[i] : 0) - old[i] + x);
                    if (s.fixed[i] && now > z.floor[i]) a.push(numeric_limits<Int>::max());
                    else if (use_floor_heur) {
                        if (now > z.floor[i]) a.push(now);
                        else if (!s.fixed[i] && z.floor[i] > 0) es.extend_floor_skips++;
                    } else {
                        a.push(now);
                    }
                };
                z.forward(&z.g[tt].next[v * z.n], u, v, dem.h[tt] * z.g[tt].unit, price);
            };
            visit(t);
            return a;
        };
        auto consider = [&](const Path& p, int kind) {
            if (p == orig || !z.legal(d, t, p)) return;
            Label a{};
            for (int j = 0; j < p.k; j++) a = extend(a, p[j], p[j + 1]);
            choices.push_back({a, p});
            if (kind == 1) es.src_local_ins++;
            else if (kind == 2) es.src_local_del++;
            else if (kind == 3) es.src_local_rep++;
        };
        struct Open {
            Label l; int v;
            bool operator<(const Open& a) const {
                if (a.l < l) return true;
                if (l < a.l) return false;
                return v > a.v;
            }
        };
        priority_queue<Open> q;
        pred[src] = {0, {src}}; best[src] = {}; seen[src] = serial;
        q.push({{}, src});
        int expanded = 0;
        while (!q.empty()) {
            int u = q.top().v; q.pop();
            if (settled[u] == serial) continue;
            settled[u] = serial;
            Path p = pred[u]; Label l = best[u];
            if (z.reachable(t, u, dst)) {
                Path a = p; a[++a.k] = dst;
                if (!(a == orig)) { choices.push_back({extend(l, u, dst), a}); es.src_dijkstra++; }
            }
            if (p.k + 1 >= z.K) continue;
            if (++expanded > r.breadth && !choices.empty()) break;
            auto relax = [&](int v) {
                if (v == dst || settled[v] == serial || !z.reachable(t, u, v)) return;
                auto a = extend(l, u, v);
                if (seen[v] != serial || a < best[v]) {
                    best[v] = a; seen[v] = serial; pred[v] = p; pred[v][++pred[v].k] = v;
                    q.push({a, v});
                }
            };
            for (int e : z.adj[u]) relax(z.arc[e].v);
        }
        int count = min(z.n, r.breadth);
        int begin = (pass * count) % z.n;
        for (int i = 0; i < count; i++) {
            int v = (begin + i) % z.n;
            if (v != src && v != dst && z.reachable(t, src, v) && z.reachable(t, v, dst)) {
                Path a{2, {src, v, dst}};
                if (!(a == orig)) { choices.push_back({extend(extend({}, src, v), v, dst), a}); es.src_2seg++; }
            }
        }
        if (pass > 0 || 2 * z.n <= r.breadth) {
            for (int k = 0; k < orig.k; k++) {
                bool hot = false;
                auto hit = [&](int e, Int) { if (e == job.e) hot = true; };
                z.forward(&z.g[t].next[orig[k + 1] * z.n], orig[k], orig[k + 1], h * z.g[t].unit, hit);
                if (!hot) continue;
                if (orig.k < z.K) {
                    for (int i = 0; i < count; i++) {
                        int v = (begin + i) % z.n;
                        Path a = orig;
                        for (int j = orig.k; j > k; j--) a[j + 1] = a[j];
                        a[k + 1] = v; a.k++;
                        if (a.k > 2) consider(a, 1);
                    }
                }
                for (int pos = max(1, k); pos <= min(k + 1, orig.k - 1); pos++) {
                    Path b = orig;
                    for (int j = pos; j < orig.k; j++) b[j] = b[j + 1];
                    b.k--; consider(b, 2);
                    if (orig.k > 2) for (int i = 0; i < count; i++) {
                        b = orig; b[pos] = (begin + i) % z.n; consider(b, 3);
                    }
                }
                break;
            }
        }
        r.stats.offers += choices.size();
        auto cmp = [](const Offer& a, const Offer& b) {
            if (a.key < b.key) return true;
            if (b.key < a.key) return false;
            return a.p.node < b.p.node;
        };
        int keep = min<int>(choices.size(), r.width * 3);
        partial_sort(choices.begin(), choices.begin() + keep, choices.end(), cmp);
        vector<Path> out;
        auto add = [&](const Path& p) {
            if (find(out.begin(), out.end(), p) == out.end()) out.push_back(p);
        };
        for (int i = 0; i < keep && int(out.size()) < r.width; i++) add(choices[i].p);
        if (!first) {
            const Offer* avoid = nullptr;
            Int prior = old[t * z.m + job.e];
            auto relief = [&](const Path& p) {
                Int mass = 0;
                z.flow(t, p, h, [&](int e, Int x) { if (e == job.e) mass += x; });
                return mass < prior;
            };
            if (!any_of(out.begin(), out.end(), relief)) {
                for (auto& cand : choices)
                    if ((!avoid || cmp(cand, *avoid)) && relief(cand.p)) avoid = &cand;
                if (avoid) {
                    es.bypass_rescue_hits++;
                    last_rescued.push_back(avoid->p);
                    if (int(out.size()) == r.width) out.pop_back();
                    add(avoid->p);
                }
            }
        }
        add(dem.direct());
        for (int j = 0; j < z.T; j++) add(s.plan[d][j]);
        r.stats.propose_ns += ns() - start;
        return out;
    }
};

inline Job focus_mode(const Search& r, int d, bool use_floor_heur, ExtStats& es) {
    auto& z = r.z; auto& s = r.s;
    Job key{}; key.d = d;
    for (int t = 0; t < z.T; t++) {
        auto& p = s.plan[d][t];
        z.flow(t, p, z.dem[d].h[t], [&](int e, Int x) {
            int i = t * z.m + e;
            if (s.fixed[i]) return;
            if (use_floor_heur) {
                if (s.q[i] <= z.floor[i]) {
                    if (z.floor[i] > 0) es.focus_floor_skips++;
                    return;
                }
            } else {
                if (s.q[i] == 0) return;
            }
            if (s.q[i] < key.peak) return;
            if (s.q[i] > key.peak || x > key.amount) key = {s.q[i], x, d, t, e};
        });
    }
    return key;
}

inline Job focus_in_period(const Search& r, int d, int t, bool use_floor_heur) {
    auto& z = r.z; auto& s = r.s;
    Job best_above{}; best_above.d = d;
    Job best_any{}; best_any.d = d;
    auto& p = s.plan[d][t];
    z.flow(t, p, z.dem[d].h[t], [&](int e, Int x) {
        int i = t * z.m + e;
        if (s.fixed[i]) return;
        if (s.q[i] > 0 && (s.q[i] > best_any.peak || (s.q[i] == best_any.peak && x > best_any.amount))) {
            best_any = {s.q[i], x, d, t, e};
        }
        if (use_floor_heur) {
            if (s.q[i] <= z.floor[i]) return;
        } else {
            if (s.q[i] == 0) return;
        }
        if (s.q[i] > best_above.peak || (s.q[i] == best_above.peak && x > best_above.amount)) {
            best_above = {s.q[i], x, d, t, e};
        }
    });
    return best_above.peak > 0 ? best_above : best_any;
}

inline vector<Job> queue_jobs_mode(Search& r, bool use_floor_heur, ExtStats& es) {
    vector<Job> jobs;
    for (int d = 0; d < r.z.D; d++) {
        Job j = focus_mode(r, d, use_floor_heur, es);
        if (j.peak > 0) jobs.push_back(j);
    }
    sort(jobs.begin(), jobs.end());
    return jobs;
}

enum class Mode {
    BEX_ORIG,
    BEX_1ST,
    BEX_NOCERT,
    PLACEBO_RAND_PARTNER,
    PLACEBO_NONBLOCK_ARC,
    PLACEBO_NO_COND_DIFF,
    BEX_NO_FLOOR_HEUR,
    RAND_CONTRIB_ON_BLOCKED,
    PURE_NONBLOCK_ARC,
    PURE_RAND_PARTNER_SAME_T,
};

inline void run_mode(Search& r, Mode mode, mt19937_64& rng, ExtStats& es) {
    bool use_floor_heur = (mode != Mode::BEX_NO_FLOOR_HEUR);
    bool use_cond_diff = (mode != Mode::PLACEBO_NO_COND_DIFF);
    InstProposer generate(r, es, use_floor_heur);
    auto& s = r.s; auto& z = r.z;

    for (int pass = 0; pass < r.sweeps && ns() < r.deadline; pass++) {
        bool diagonal = r.same || (pass < r.initial_passes && ns() < r.initial_end);
        r.diagonal_pass = diagonal;
        auto jobs = queue_jobs_mode(r, use_floor_heur, es);
        Int before = r.stats.accepted; int visited = 0;
        r.stats.passes++;
        for (auto j : jobs) {
            if (ns() >= r.deadline) break;
            if (diagonal && !r.same && ns() >= r.initial_end) break;
            Job key = focus_mode(r, j.d, use_floor_heur, es);
            if (key.peak == 0) continue;
            bool try_pair = (pass > 0 && visited < r.breadth && r.coupled);
            int d = key.d;
            r.stats.first_searches++;
            auto pool = generate.make(key, pass);
            auto rescued_snap = generate.last_rescued;
            auto begin = ns();
            r.stats.responses++;
            r.stats.diagonal_calls += diagonal;
            bex::Choice best, block;
            Path best_first_path{};
            int hot = key.t * z.m + key.e, blocked = -1;
            for (const auto& p : pool) bex::intervals(r, key, p, diagonal, [&](const Row& row) {
                array<int, H> c;
                if (!r.feasible(d, row, -1, nullptr, c)) return;
                auto& dx = r.delta; dx.clear(); dx.row(d, row); r.stats.moves++;
                if (!dx.test()) { r.stats.filtered++; return; }
                if (dx.hist.improves()) {
                    if (!best.found || dx.hist < best.gain) {
                        best.found = true; best.gain = dx.hist; best.row = row; best_first_path = p;
                    }
                } else if (!best.found && try_pair && dx.diff[hot] < 0 && (!block.found || dx.hist < block.gain)) {
                    int i = -1; Int maxq = 0;
                    for (int a : dx.keys) if (dx.diff[a] > 0) {
                        Int q = z.tick(a, s.load[a] + dx.diff[a]);
                        if (q > maxq && q > s.q[a]) { i = a; maxq = q; }
                    }
                    if (i >= 0) { block.found = true; block.gain = dx.hist; block.row = row; blocked = i; }
                }
            });
            r.stats.operator_ns += ns() - begin;
            if (!best.found && block.found && r.coupled) {
                r.stats.blocked++;
                auto second = ns();
                int t = blocked / z.m, e = blocked % z.m;
                vector<pair<Int, int>> others;
                vector<int> target_arc;

                if (mode == Mode::BEX_ORIG || mode == Mode::BEX_NOCERT ||
                    mode == Mode::PLACEBO_NO_COND_DIFF || mode == Mode::BEX_NO_FLOOR_HEUR) {
                    for (int b = 0; b < z.D; b++) if (b != d && z.dem[b].h[t]) {
                        Int x = 0;
                        z.flow(t, s.plan[b][t], z.dem[b].h[t], [&](int a, Int y) { if (a == e) x += y; });
                        if (x) others.emplace_back(-x, b);
                    }
                    sort(others.begin(), others.end());
                } else if (mode == Mode::RAND_CONTRIB_ON_BLOCKED) {
                    for (int b = 0; b < z.D; b++) if (b != d && z.dem[b].h[t]) {
                        Int x = 0;
                        z.flow(t, s.plan[b][t], z.dem[b].h[t], [&](int a, Int y) { if (a == e) x += y; });
                        if (x) others.emplace_back(-x, b);
                    }
                    int want = min<int>(r.fanout, others.size());
                    for (int k = 0; k < want; k++) {
                        uniform_int_distribution<int> dist(k, int(others.size()) - 1);
                        swap(others[k], others[dist(rng)]);
                    }
                    others.resize(want);
                } else if (mode == Mode::PURE_NONBLOCK_ARC) {
                    r.delta.clear(); r.delta.row(d, block.row);
                    vector<int> cand_arcs;
                    int base_i = t * z.m;
                    for (int a = 0; a < z.m; a++) {
                        int idx = base_i + a;
                        if (a != e && idx != hot && s.load[idx] > 0 && r.delta.diff[idx] <= 0) cand_arcs.push_back(a);
                    }
                    int K_try = min<int>(cand_arcs.size(), 16);
                    for (int j = 0; j < K_try; j++) {
                        uniform_int_distribution<int> dist(j, int(cand_arcs.size()) - 1);
                        swap(cand_arcs[j], cand_arcs[dist(rng)]);
                        if (base_i + cand_arcs[j] == hot) es.nonblock_hot_picks++;
                    }
                    vector<int> arc_rank(z.m, -1);
                    for (int j = 0; j < K_try; j++) arc_rank[cand_arcs[j]] = j;
                    vector<vector<pair<Int, int>>> buckets(K_try);
                    vector<char> on_blocked(z.D, 0);
                    int blocked_cnt = 0;
                    for (int b = 0; b < z.D; b++) if (b != d && z.dem[b].h[t]) {
                        Int xb = 0;
                        int best_rk = K_try;
                        Int best_xa = 0;
                        z.flow(t, s.plan[b][t], z.dem[b].h[t], [&](int a, Int y) {
                            if (a == e) xb += y;
                            int rk = arc_rank[a];
                            if (rk >= 0) {
                                if (rk < best_rk) { best_rk = rk; best_xa = y; }
                                else if (rk == best_rk) { best_xa += y; }
                            }
                        });
                        if (xb > 0) { blocked_cnt++; on_blocked[b] = 1; }
                        if (best_rk < K_try) buckets[best_rk].emplace_back(-best_xa, b);
                    }
                    int want = min<int>(r.fanout, blocked_cnt);
                    for (int rk = 0; rk < K_try && int(others.size()) < want; rk++) {
                        sort(buckets[rk].begin(), buckets[rk].end());
                        for (auto& pr : buckets[rk]) {
                            if (int(others.size()) >= want) break;
                            others.push_back(pr);
                            target_arc.push_back(cand_arcs[rk]);
                            if (on_blocked[pr.second]) es.nonblock_partner_on_blocked++;
                        }
                    }
                    es.nonblock_arc_fallback += others.empty() ? 0 : 1;
                } else if (mode == Mode::PURE_RAND_PARTNER_SAME_T) {
                    vector<int> blocked_b, nonblocked_b;
                    nonblocked_b.reserve(z.D);
                    for (int b = 0; b < z.D; b++) if (b != d && z.dem[b].h[t]) {
                        Int xb = 0;
                        z.flow(t, s.plan[b][t], z.dem[b].h[t], [&](int a, Int y) { if (a == e) xb += y; });
                        if (xb > 0) blocked_b.push_back(b);
                        else nonblocked_b.push_back(b);
                    }
                    int want = min<int>(r.fanout, blocked_b.size());
                    int n1 = min<int>(want, nonblocked_b.size());
                    for (int k = 0; k < n1; k++) {
                        uniform_int_distribution<int> dist(k, int(nonblocked_b.size()) - 1);
                        swap(nonblocked_b[k], nonblocked_b[dist(rng)]);
                        others.emplace_back(-1, nonblocked_b[k]);
                    }
                    int rem = want - n1;
                    if (rem > 0) {
                        for (int k = 0; k < rem; k++) {
                            uniform_int_distribution<int> dist(k, int(blocked_b.size()) - 1);
                            swap(blocked_b[k], blocked_b[dist(rng)]);
                            others.emplace_back(-1, blocked_b[k]);
                        }
                        es.rand_same_t_fallback += rem;
                    }
                } else if (mode == Mode::PLACEBO_RAND_PARTNER) {
                    vector<int> pool_b;
                    pool_b.reserve(z.D);
                    for (int b = 0; b < z.D; b++) if (b != d && z.dem[b].h[t]) pool_b.push_back(b);
                    int want = min<int>(r.fanout, pool_b.size());
                    // Partial Fisher-Yates (O(fanout), fast even for D=15000!)
                    for (int k = 0; k < want; k++) {
                        uniform_int_distribution<int> dist(k, int(pool_b.size()) - 1);
                        swap(pool_b[k], pool_b[dist(rng)]);
                        others.emplace_back(-1, pool_b[k]);
                    }
                    es.rand_partner_fallback += want;
                } else if (mode == Mode::PLACEBO_NONBLOCK_ARC) {
                    // Pick an active arc (t, e2) with e2 != e and dx.diff[t*m+e2] <= 0 (non-blocking)
                    r.delta.clear(); r.delta.row(d, block.row);
                    vector<int> cand_arcs;
                    int base_i = t * z.m;
                    for (int a = 0; a < z.m; a++) {
                        int idx = base_i + a;
                        if (a != e && s.load[idx] > 0 && r.delta.diff[idx] <= 0) cand_arcs.push_back(a);
                    }
                    int e_pick = -1;
                    if (!cand_arcs.empty()) {
                        uniform_int_distribution<int> dist(0, int(cand_arcs.size()) - 1);
                        e_pick = cand_arcs[dist(rng)];
                    }
                    if (e_pick >= 0) {
                        for (int b = 0; b < z.D; b++) if (b != d && z.dem[b].h[t]) {
                            Int x = 0;
                            z.flow(t, s.plan[b][t], z.dem[b].h[t], [&](int a, Int y) { if (a == e_pick) x += y; });
                            if (x) others.emplace_back(-x, b);
                        }
                        sort(others.begin(), others.end());
                        e = e_pick;
                    }
                    es.nonblock_arc_fallback += others.empty() ? 0 : 1;
                }

                if (!others.empty()) es.second_calls_with_cand++;
                for (int k = 0; k < min<int>(r.fanout, others.size()) && ns() < r.deadline; k++) {
                    int b = others[k].second;
                    Job other{};
                    if (mode == Mode::PLACEBO_RAND_PARTNER) {
                        other = focus_mode(r, b, use_floor_heur, es);
                        if (other.peak == 0) continue;
                    } else if (mode == Mode::PURE_RAND_PARTNER_SAME_T) {
                        other = focus_in_period(r, b, t, use_floor_heur);
                        if (other.peak == 0) { es.rand_same_t_zero_peak++; continue; }
                    } else {
                        int ae = target_arc.empty() ? e : target_arc[k];
                        other = {s.q[t * z.m + ae], -others[k].first, b, t, ae};
                    }
                    r.delta.clear(); r.delta.row(d, block.row);
                    auto base_ns = r.stats.propose_ns;
                    r.stats.second_searches++;
                    auto alts = generate.make(other, pass, use_cond_diff ? &r.delta.diff : nullptr);
                    r.stats.second_propose_ns += r.stats.propose_ns - base_ns;
                    for (const auto& p : alts) bex::intervals(r, other, p, diagonal, [&](const Row& row) {
                        r.stats.paired++;
                        if (r.transaction(d, block.row, b, &row) && (!best.found || r.delta.hist < best.gain)) {
                            best.found = true; best.gain = r.delta.hist; best.row = block.row;
                            best.other = b; best.alt = row;
                        }
                    });
                }
                if (best.found) {
                    if (!r.transaction(best.other, best.alt)) r.stats.both_stuck++;
                    else es.independent_second++;
                }
                r.stats.second_ns += ns() - second;
            }
            if (best.found) {
                if (best.other < 0 && find(rescued_snap.begin(), rescued_snap.end(), best_first_path) != rescued_snap.end()) {
                    es.bypass_rescue_accepted++;
                }
                check(r.transaction(d, best.row, best.other, best.other < 0 ? nullptr : &best.alt, true), "commit mismatch");
                check(best.gain.h == r.delta.hist.h, "delta mismatch");
            }
            visited++;
        }
        if (r.cut) r.relock();
        if (!pass) r.stats.initial_ns = ns() - r.start;
        if (before == r.stats.accepted && pass > 0 && (pass + 1) * r.breadth >= r.z.n && (!diagonal || r.same)) break;
    }
}

} // namespace probe

static probe::Mode parse_mode(const string& m) {
    if (m == "BEX_ORIG" || m == "BEX_EXACT_REF") return probe::Mode::BEX_ORIG;
    if (m == "BEX_1ST") return probe::Mode::BEX_1ST;
    if (m == "BEX_NOCERT") return probe::Mode::BEX_NOCERT;
    if (m == "PLACEBO_RAND_PARTNER") return probe::Mode::PLACEBO_RAND_PARTNER;
    if (m == "PLACEBO_NONBLOCK_ARC") return probe::Mode::PLACEBO_NONBLOCK_ARC;
    if (m == "PLACEBO_NO_COND_DIFF") return probe::Mode::PLACEBO_NO_COND_DIFF;
    if (m == "BEX_NO_FLOOR_HEUR") return probe::Mode::BEX_NO_FLOOR_HEUR;
    if (m == "RAND_CONTRIB_ON_BLOCKED") return probe::Mode::RAND_CONTRIB_ON_BLOCKED;
    if (m == "PURE_NONBLOCK_ARC") return probe::Mode::PURE_NONBLOCK_ARC;
    if (m == "PURE_RAND_PARTNER_SAME_T") return probe::Mode::PURE_RAND_PARTNER_SAME_T;
    throw runtime_error("unknown mode: " + m);
}

int main(int argc, char** argv) {
    string pkt_path, mode_s, out_path;
    Int budget_ns = 10000000000LL;
    int seed = 0, use_reserve = 0;
    int width = 16, fanout = 4, sweeps = 4, breadth = 256, initial_permille = 500, initial_passes = 2;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--packet" && i + 1 < argc) pkt_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode_s = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--budget_ns" && i + 1 < argc) budget_ns = stoll(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = stoi(argv[++i]);
        else if (a == "--use_reserve" && i + 1 < argc) use_reserve = stoi(argv[++i]);
        else if (a == "--width" && i + 1 < argc) width = stoi(argv[++i]);
        else if (a == "--fanout" && i + 1 < argc) fanout = stoi(argv[++i]);
        else if (a == "--sweeps" && i + 1 < argc) sweeps = stoi(argv[++i]);
        else if (a == "--breadth" && i + 1 < argc) breadth = stoi(argv[++i]);
    }
    ifstream fin(pkt_path, ios::binary);
    check(bool(fin), "cannot open packet");
    fin.seekg(0, ios::end);
    size_t sz = size_t(fin.tellg());
    fin.seekg(0, ios::beg);
    vector<Int> pkt(sz / sizeof(Int));
    fin.read(reinterpret_cast<char*>(pkt.data()), sz);

    Int t_start = ns();
    probe::Mode mode = parse_mode(mode_s);
    Network net(pkt.data());
    net.init();
    bool cert = (mode != probe::Mode::BEX_NOCERT);
    bool coupled = (mode != probe::Mode::BEX_1ST);
    if (cert) net.certify();
    State st(net);
    Int solve_budget = budget_ns;
    if (use_reserve) {
        Int reserve = 200000000LL + min<Int>(1000000000LL, Int(net.T) * Int(net.D) * 4600LL);
        Int elapsed = ns() - t_start;
        solve_budget = max<Int>(1000000LL, budget_ns - reserve - elapsed);
    }
    Int settings[14] = {solve_budget, 0, cert ? 1 : 0, coupled ? 1 : 0, 0,
                        width, fanout, sweeps, breadth, seed, 1, initial_permille, 0, initial_passes};
    Search srch(st, settings);
    mt19937_64 rng(uint64_t(seed) * 0x9e3779b97f4a7c15ULL + 0x123456789abcdefULL);
    probe::ExtStats es;
    if (mode_s == "BEX_EXACT_REF") {
        bex::solve(srch);
    } else {
        probe::run_mode(srch, mode, rng, es);
    }
    if (srch.cut) srch.relock();
    st.audit(srch.guard);
    Int wall_ns = ns() - t_start;
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    double cpu_s = (ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) + (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) * 1e-6;
    Int peak_rss_bytes = Int(ru.ru_maxrss) * 1024LL;

    // Emit compact JSON with stats, ext_stats, used, and sparse plan
    ofstream fout(out_path);
    check(bool(fout), "cannot open output");
    fout << "{\n";
    fout << "  \"mode\": \"" << mode_s << "\",\n";
    fout << "  \"seed\": " << seed << ",\n";
    fout << "  \"wall_ns\": " << wall_ns << ",\n";
    fout << fixed << setprecision(6) << "  \"cpu_s\": " << cpu_s << ",\n" << defaultfloat;
    fout << "  \"peak_rss_bytes\": " << peak_rss_bytes << ",\n";
    fout << "  \"pins\": " << st.pins << ",\n";
    fout << "  \"zero\": " << st.zero << ",\n";
    fout << "  \"perm\": " << st.perm << ",\n";
    fout << "  \"used\": [";
    for (int t = 1; t < net.T; t++) { if (t > 1) fout << ","; fout << st.used[t]; }
    fout << "],\n";
    fout << "  \"stats\": {"
         << "\"offers\":" << srch.stats.offers
         << ",\"moves\":" << srch.stats.moves
         << ",\"accepted\":" << srch.stats.accepted
         << ",\"changing\":" << srch.stats.changing
         << ",\"joint\":" << srch.stats.joint
         << ",\"blocked\":" << srch.stats.blocked
         << ",\"paired\":" << srch.stats.paired
         << ",\"both_stuck\":" << srch.stats.both_stuck
         << ",\"passes\":" << srch.stats.passes
         << ",\"filtered\":" << srch.stats.filtered
         << ",\"first_searches\":" << srch.stats.first_searches
         << ",\"second_searches\":" << srch.stats.second_searches
         << ",\"propose_ns\":" << srch.stats.propose_ns
         << ",\"operator_ns\":" << srch.stats.operator_ns
         << ",\"second_ns\":" << srch.stats.second_ns
         << ",\"locks_ns\":" << srch.stats.locks_ns
         << "},\n";
    fout << "  \"ext\": {"
         << "\"src_dijkstra\":" << es.src_dijkstra
         << ",\"src_2seg\":" << es.src_2seg
         << ",\"src_local_ins\":" << es.src_local_ins
         << ",\"src_local_del\":" << es.src_local_del
         << ",\"src_local_rep\":" << es.src_local_rep
         << ",\"bypass_rescue_hits\":" << es.bypass_rescue_hits
         << ",\"bypass_rescue_accepted\":" << es.bypass_rescue_accepted
         << ",\"focus_floor_skips\":" << es.focus_floor_skips
         << ",\"extend_floor_skips\":" << es.extend_floor_skips
         << ",\"independent_second\":" << es.independent_second
         << ",\"second_calls_with_cand\":" << es.second_calls_with_cand
         << ",\"nonblock_hot_picks\":" << es.nonblock_hot_picks
         << ",\"nonblock_partner_on_blocked\":" << es.nonblock_partner_on_blocked
         << ",\"rand_same_t_fallback\":" << es.rand_same_t_fallback
         << ",\"rand_same_t_zero_peak\":" << es.rand_same_t_zero_peak
         << "},\n";
    fout << "  \"sparse\": [";
    bool first_s = true;
    for (int d = 0; d < net.D; d++) for (int t = 0; t < net.T; t++) {
        const auto& p = st.plan[d][t];
        if (p.k == 1) continue;
        if (!first_s) fout << ",";
        first_s = false;
        fout << "{\"d\":" << d << ",\"t\":" << t << ",\"w\":[";
        for (int j = 1; j < p.k; j++) { if (j > 1) fout << ","; fout << p[j]; }
        fout << "]}";
    }
    fout << "]\n}\n";
    return 0;
}
