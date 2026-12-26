"""One anonymous Instance per native context. No data reader or scoring references."""
from array import array
import ctypes as ct
from fractions import Fraction
import math
from pathlib import Path

DLL = Path(__file__).resolve().parent / "native" / "engine.dll"
lib = ct.CDLL(str(DLL))
lib.message.restype = ct.c_char_p
lib.copy_state.restype = lib.price.restype = lib.graph.restype = None
STATS = ("offers moves diagonal_accepts responses accepted changing joint blocked paired both_stuck "
         "propose_ns operator_ns second_ns passes exact_checks second_propose_ns diagonal_calls initial_ns "
         "locks_ns filtered sampled renewals restarts first_searches second_searches").split()
EVENT = "dt kind demand partner peak top_changed edits pins first_rank new_tick diagonal_phase".split()


def ptr(a):
    if not a:
        return None
    address = ct.c_void_p(a.buffer_info()[0])
    address.owner = a  # hold temporary array through the entire native call
    return address


def ok(code):
    if code < 0:
        raise ValueError(lib.message().decode("utf8"))
    return code


def pack(z):
    # Traffic scale excludes capacities. c_e * scale = p_e / q_e.
    scale = math.lcm(*(v.denominator for d in z.demands for v in d.volume))
    data = array('q', [z.n, len(z.arcs), len(z.demands), z.T, z.K])
    for e, w in zip(z.arcs, z.weights, strict=True):
        cap = e.capacity * scale
        if cap.numerator.bit_length() > 120:
            raise OverflowError("native capacity")
        hi, lo = divmod(cap.numerator, 1 << 60)
        data.extend((e.tail, e.head, w, lo, hi, cap.denominator))
    for outages in z.off:
        data.append(len(outages))
        data.extend(sorted(outages))
    data.extend(2*z.K*len(z.demands) if x is None else min(x, 2*z.K*len(z.demands))
                for x in z.limits)
    for d in z.demands:
        data.extend((d.src, d.dst))
        data.extend(v.numerator * (scale // v.denominator) for v in d.volume)
    return scale, data


def matrix(seq, t, m):
    return [seq[i*m:(i+1)*m] for i in range(t)]


class Engine:
    def __init__(self, z):
        self.z = z
        self.T, self.m, self.D = z.T, len(z.arcs), len(z.demands)
        self.N = self.T*self.m
        self.scale, packet = pack(z)
        result = array('q', [0])*(self.T+2)
        ok(lib.make_net(ptr(packet), ptr(result)))
        self.units = result[:self.T].tolist()
        self.reused, self.built = result[-2:]
        self.bound = None
        self.pinned = 0

    def certify(self):
        raw, ticks = self.blank(), self.blank()
        ok(lib.floors(ptr(raw), ptr(ticks)))
        self.bound, self.floor_ticks = raw, ticks

    def blank(self):
        return array('q', [0])*self.N

    def lock(self):
        self.pins = array('b', [0])*self.N
        self.pinned = ok(lib.lock_state(ptr(self.pins)))
        return self.pinned

    def state(self):
        raw, ticks, info = self.blank(), self.blank(), array('q', [0])*(self.T+2)
        lib.copy_state(ptr(raw), ptr(ticks), ptr(info))
        return raw, ticks, info.tolist()

    def ratios(self, quantities):
        return tuple(tuple(Fraction(v, self.scale*u)/a.capacity
                           for v, a in zip(row, self.z.arcs, strict=True))
                     for row, u in zip(matrix(quantities, self.T, self.m), self.units, strict=True))

    def set(self, paths):
        buf = array('i')
        if len(paths) != self.D or any(len(row) != self.T for row in paths):
            raise ValueError("path dimensions")
        count = 0
        for d, row in enumerate(paths):
            a = self.z.demands[d]
            for t, p in enumerate(row):
                if len(p) == 2 and p[0] == a.src and p[1] == a.dst:
                    continue
                buf.extend((d,t,len(p)-1))
                buf.extend(p)
                count += 1
        ok(lib.update_state(ptr(buf), count))

    def sparse(self):
        buf = array('i', [0])*(12*self.D*self.T)
        count = ok(lib.snapshot(ptr(buf)))
        out = []
        j = 0
        for _ in range(count):
            d, t, k = buf[j:j+3]
            out.append(dict(d=d, t=t, w=buf[j+4:j+k+3].tolist()))
            j += 4+k
        return out

    def improve(self, d, lo, hi, path, guard=True, commit=True):
        p = array('i', path)
        return ok(lib.improve(int(d), int(lo), int(hi), len(p)-1, ptr(p), int(guard), int(commit)))

    def solve(self, method, budget_ns, config, *, seed=0, same=False, cert=True,
              coupled=True, audit=False, guard=True):
        p = array('q', [budget_ns, same, cert, coupled, audit, config["width"],
                        config["fanout"], config["sweeps"], config["breadth"], seed,
                        guard, config["initial_permille"],0,
                        config.get("initial_passes",1)])
        if config.get("period_offer","interval")!="interval":
            raise ValueError("unregistered proposer")
        stats = array('q', [0])*(len(STATS)+1)
        ok(lib.optimize({"BEX": 2, "SL3-Cpp":3}[method], ptr(p), ptr(stats)))
        n=len(EVENT)
        events = array('q', [0])*(n*stats[-1])
        lib.progress.restype = None
        lib.progress(ptr(events))
        return dict(zip(STATS, stats[:-1], strict=True)), [events[i:i+n].tolist()
                                                           for i in range(0,len(events),n)]

    def trace(self):
        n=len(EVENT)
        count=ok(lib.event_count())
        if not count:
            return []
        data=array("q",[0])*(count*n)
        lib.progress.restype=None
        lib.progress(ptr(data))
        return [data[i:i+n].tolist() for i in range(0,len(data),n)]


def solve_bex(instance, search_ns, *, replicate=0):
    """In-memory entry. The cold protocol worker additionally charges input, build and output."""
    import json
    if type(search_ns) is not int or not 0 < search_ns < 2**62:
        raise ValueError("positive search time in ns required")
    if type(replicate) is not int or replicate not in (0, 1, 2):
        raise ValueError("protocol replicate")
    engine=Engine(instance)
    engine.certify()
    config=json.loads((Path(__file__).resolve().parent/"config.json").read_bytes())
    stats,events=engine.solve("BEX",search_ns,config,seed=replicate)
    return engine.sparse(), stats, events
