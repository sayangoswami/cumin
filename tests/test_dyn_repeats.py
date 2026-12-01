"""
Repeat-aware depth counters (DynamicIndex(repeat_aware=True)).

1. False flags: noisy reads from a repeat-free genome at depth ~15; a true
   overlap must never be called a repeat match.
2. A 3 kb repeat at two loci X and Y. Copy X gets depth ~12 from random
   reads, copy Y one read with unique flanks on both sides. Prefixes from
   inside either copy should report repeat_pairs > 0 (their counters come
   from the other locus too) and depth_repeat_min near Y's depth, the
   smaller copy; prefixes from unique flanks should not. With both copies
   deep, depth_repeat_min should stay near the depth.

    python3 tests/test_dyn_repeats.py [path/to/build]
"""
import sys, random, statistics as st
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "build")
import _core as C

rng = random.Random(7)
COMP = str.maketrans("ACGT", "TGCA"); rc = lambda s: s.translate(COMP)[::-1]
rand = lambda n: "".join(rng.choice("ACGT") for _ in range(n))

def mutate(s, err):
    out = []
    for ch in s:
        r = rng.random()
        if r < err / 3: out.append(rng.choice("ACGT"))
        elif r < 2 * err / 3: out.append(ch); out.append(rng.choice("ACGT"))
        elif r < err: continue
        else: out.append(ch)
    return "".join(out)

def read(G, lo, L, err):
    s = G[max(0, lo):lo + L]
    return mutate(s if rng.random() < .5 else rc(s), err)

def index(**kw):
    return C.DynamicIndex(k=15, s=8, downsample=2, skip_mapped=False, counters=True, count_tau=0.35,
                          buffer=200_000, **kw)

# ---- 1. no repeats: false repeat matches ----
G = rand(300_000)
ix = index(repeat_aware=True)
n = 0
for i in range(600):
    L = int(min(40_000, max(1000, rng.lognormvariate(8.78, 0.92))))   # median ~6.5 kb
    lo = rng.randrange(0, len(G) - 1000)
    ix.add_record(f"r{i}", read(G, lo, L, 0.02)); n += 1
print(f"[no repeats] {n} reads, {ix.n_windows} windows: repeat matches {ix.n_repeat_matches}")
assert ix.n_repeat_matches == 0, "true overlaps called repeats"

# ---- 2. two copies of a 3 kb repeat ----
RL, X, Y = 3000, 60_000, 200_000
R = rand(RL)
G = rand(300_000)
G = G[:X] + R + G[X + RL:Y] + R + G[Y + RL:]

def run(repeat_aware, y_reads, x_first=True):
    ix = index(repeat_aware=repeat_aware)
    xs = [("x", rng.randrange(X - 9000, X + 2000), 10_000) for _ in range(11)]  # depth ~12 over the copy
    xs.insert(rng.randrange(12), ("x", X - 3000, 9000))   # one X read with unique flanks on both sides
    ys = [("y", Y - 3000, 9000)]             # copy Y: unique flanks on both sides
    ys += [("y", rng.randrange(Y - 9000, Y + 2000), 10_000) for _ in range(y_reads - 1)]
    ys = ys[:y_reads]
    for i, (t, lo, L) in enumerate(xs + ys if x_first else ys + xs):
        ix.add_record(f"{t}{i}", read(G, lo, L, 0.02))
    out = {}
    for name, lo in (("in Y", Y + 200), ("in X", X + 200), ("X flank", X - 4500), ("Y flank", Y + 3500)):
        dm, rp, dr = [], [], []
        for _ in range(40):
            q = read(G, lo + rng.randrange(0, 1500), 500, 0.09)
            c = ix.coverage(q, 0.08)
            dm.append(c.depth_max); rp.append(c.repeat_pairs > 0); dr.append(c.depth_repeat_min)
        out[name] = (st.median(dm), sum(rp) / len(rp), st.median(dr))
    return ix, out

for ra, yr, xf in ((False, 1, True), (True, 0, True), (True, 1, True), (True, 1, False), (True, 12, True)):
    ix, out = run(ra, yr, xf)
    cells = "  ".join(f"{k}: max {a:.0f} rep {b:.0%} min {d:.0f}" for k, (a, b, d) in out.items())
    print(f"[repeat_aware={ra!s:5} Y reads={yr} {'X first' if xf else 'Y first'}] pairs {ix.n_repeat_matches}  {cells}")
    if ra and yr == 1:
        assert out["in Y"][2] <= 3 and out["in X"][2] <= 3, "copy Y's depth not used"
    if ra and yr == 12:
        assert out["in Y"][2] >= 8 and out["in X"][2] >= 8, "both copies deep but estimate low"
        assert out["in Y"][1] >= 0.5
    if ra and yr:
        assert ix.n_repeat_matches >= 1
        assert yr > 1 or out["in Y"][1] >= 0.9, "copy Y not recognised as a repeat"
        assert out["X flank"][1] <= 0.05 and out["Y flank"][1] <= 0.05, "unique flank called a repeat"
print("ok")
