"""
Depth counters vs the implicit count. Inserts noisy reads (in random order) into
a random genome with counters on (snapshot mode), queries noisy prefixes, and
compares both depth estimates with the true number of reads covering >= 90% of
the prefix:
  implicit = Coverage.n_records (distinct covering records found)
  counter  = Coverage.depth_max (largest depth counter among covering records)
count_tau should sit near half the score of a fully overlapping 2 kb piece:
~0.35 for 2%-error indexed reads, ~0.08 for 9% with k=13 / density 1/8.
Reports mean estimate per true depth and the accept/reject confusion for c=10.

    python3 tests/test_dyn_counters.py [path/to/build]
"""
import sys, random, time
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "build")
import _core as C

rng = random.Random(3)
G = 400_000
A = "".join(rng.choice("ACGT") for _ in range(G))
COMP = str.maketrans("ACGT", "TGCA"); rc = lambda s: s.translate(COMP)[::-1]

def mutate(s, err):
    out = []
    for ch in s:
        r = rng.random()
        if r < err / 3: out.append(rng.choice("ACGT"))
        elif r < 2 * err / 3: out.append(ch); out.append(rng.choice("ACGT"))
        elif r < err: continue
        else: out.append(ch)
    return "".join(out)

def piece(lo, L, err):
    s = A[lo:lo + L]
    return mutate(s if rng.random() < .5 else rc(s), err)

def run(idx_err, q_err, tau, count_tau, k=15, s=8, ds=2, n_reads=1000, L=8000, qlen=360, c=10):
    ix = C.DynamicIndex(k=k, s=s, downsample=ds, skip_mapped=False, counters=True, count_tau=count_tau,
                        buffer=200_000)
    reads = []
    t0 = time.time()
    for i in range(n_reads):
        lo = rng.randrange(0, G - L)
        ix.add_record(f"r{i}", piece(lo, L, idx_err), False)
        reads.append((lo, lo + L))
    t_ins = time.time() - t0
    qs, truth = [], []
    for _ in range(1500):
        lo = rng.randrange(0, G - qlen)
        qs.append(piece(lo, qlen, q_err))
        truth.append(sum(1 for a, b in reads if min(b, lo + qlen) - max(a, lo) >= 0.9 * qlen))
    cov = ix.coverage_batch(qs, tau)
    buckets = {}
    conf = {"implicit": [0, 0, 0, 0], "counter": [0, 0, 0, 0]}  # [true<c kept, true<c rejected, true>=c kept, true>=c rejected]
    for cv, t in zip(cov, truth):
        b = buckets.setdefault(min(t // 4 * 4, 32), [0, 0, 0])
        b[0] += 1; b[1] += cv.n_records; b[2] += cv.depth_max
        for name, est in (("implicit", cv.n_records), ("counter", cv.depth_max)):
            conf[name][(2 if t >= c else 0) + (1 if est >= c else 0)] += 1
    print(f"index err {idx_err:.2f}, prefix err {q_err:.2f}, k={k} density 1/{(k - s + 1) * ds}, tau {tau}, "
          f"count_tau {count_tau}: insert {1e3 * t_ins / n_reads:.1f} ms/read")
    print("   true depth  n   mean implicit   mean counter")
    for k_ in sorted(buckets):
        n, si, sc = buckets[k_]
        print(f"   {k_:3d}-{k_ + 3:<3d}   {n:4d}   {si / n:8.1f}       {sc / n:8.1f}")
    for name, (a, b, cc, d) in conf.items():
        print(f"   {name:8s}: true < {c}: wrongly rejected {b / max(1, a + b):.3f}; true >= {c}: wrongly kept {cc / max(1, cc + d):.3f}")

run(0.02, 0.06, tau=0.10, count_tau=0.35)
run(0.02, 0.09, tau=0.08, count_tau=0.35)
run(0.09, 0.09, tau=0.05, count_tau=0.05)
run(0.09, 0.09, tau=0.05, count_tau=0.08, k=13, s=6, ds=1)
