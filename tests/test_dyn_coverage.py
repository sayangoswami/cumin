"""
Coverage-count check for DynamicIndex.coverage(): inserts noisy reads at
known positions of a random genome, queries noisy 400-base prefixes, and
compares the distinct covering records with the reads that truly overlap
the prefix (>= 360 bp). Also checks that coverage()'s best window matches
query(). Small buffer, so flushes and merges are exercised.

    python3 tests/test_dyn_coverage.py [path/to/build]   # dir holding _core*.so, default: build
"""
import sys, random, time
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "build")
import _core as C

rng = random.Random(5)
G = 300_000
genome = "".join(rng.choice("ACGT") for _ in range(G))
COMP = str.maketrans("ACGT", "TGCA")
rc = lambda s: s.translate(COMP)[::-1]

def mutate(s, err):
    # substitutions, insertions and deletions in equal parts
    out = []
    for ch in s:
        r = rng.random()
        if r < err / 3: out.append(rng.choice("ACGT"))            # substitution
        elif r < 2 * err / 3: out.append(ch); out.append(rng.choice("ACGT"))  # insertion
        elif r < err: continue                                       # deletion
        else: out.append(ch)
    return "".join(out)

def read_at(start, length, strand, err):
    s = genome[start:start + length]
    if strand == "-": s = rc(s)
    return mutate(s, err)

def run(ix_err, q_err, n_reads=300, L=8000, tau=0.15, buffer=20000):
    ix = C.DynamicIndex(buffer=buffer, ratio=2, skip_mapped=False, threshold=tau)
    reads = []  # (lo, hi) genome interval of each indexed read
    for i in range(n_reads):
        lo = rng.randrange(0, G - L); st = rng.choice("+-")
        assert ix.add_record(f"r{i}", read_at(lo, L, st, ix_err), False)
        reads.append((lo, lo + L))
    # queries: 400-base prefixes; truth = reads overlapping >= 360 bp of the prefix's span
    Q = 2000; qlen = 400
    qs, truth = [], []
    for _ in range(Q):
        lo = rng.randrange(0, G - qlen); st = rng.choice("+-")
        qs.append(read_at(lo, qlen, st, q_err))
        hi = lo + qlen
        truth.append({i for i, (a, b) in enumerate(reads) if min(b, hi) - max(a, lo) >= 360})
    t0 = time.time()
    cov = ix.coverage_batch(qs, tau)
    dt = time.time() - t0
    exact = under = over = 0; false_recs = missed = total_true = 0
    for c, t in zip(cov, truth):
        got = set(c.records)
        total_true += len(t); missed += len(t - got); false_recs += len(got - t)
        if len(got) == len(t): exact += 1
        elif len(got) < len(t): under += 1
        else: over += 1
    # consistency with query(): same best window/score
    agree = sum(1 for q, c in zip(qs[:200], cov[:200])
                if abs(ix.query(q).score - c.best_score) < 1e-6 and ix.query(q).window == c.best_window)
    print(f"index err {ix_err:.2f}, query err {q_err:.2f}, tau {tau}: runs {ix.n_runs} sizes {list(ix.run_sizes)} buffer {ix.buffer_size}")
    print(f"  per-read detection {1 - missed / max(total_true, 1):.3f}, records/query overlapping < 360 bp {false_recs / Q:.3f}; "
          f"count exact {exact / Q:.2f}, under {under / Q:.2f}, over {over / Q:.2f}; "
          f"query() agrees {agree}/200; {dt / Q * 1e6:.0f} us/query")
    return ix

run(0.00, 0.00)
run(0.01, 0.05)
run(0.02, 0.07)
run(0.05, 0.07)
run(0.05, 0.07, tau=0.08)
