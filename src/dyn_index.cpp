//
// Created by Sayan Goswami on 01.10.2026.
//

#include "dyn_index.h"
#include "parlay/primitives.h"
#include <chrono>

// ----------------------------- buffers ---------------------------------

/**
 * Sorted vector buffer for the `lsm` variant. A sorted vector cannot take
 * a cheap insert, so it is two sorted segments: new batches merge into a
 * small `tail`, and the tail merges into `main` once it reaches 1/8 of it.
 * Each insert then moves O(tail) entries rather than O(buffer).
 */
class sorted_buffer_t final : public buffer_t {
    std::vector<entry_t> main, tail;

    static void lookup_in(const std::vector<entry_t> &v, u8 key, std::vector<u4> &out, size_t &n) {
        auto it = std::lower_bound(v.begin(), v.end(), entry_t{key, 0});
        for (; it != v.end() && it->key == key; ++it, ++n) out.push_back(it->win);
    }

public:
    void insert(const parlay::sequence<entry_t> &sorted) override {
        size_t mid = tail.size();
        tail.insert(tail.end(), sorted.begin(), sorted.end());
        std::inplace_merge(tail.begin(), tail.begin() + (std::ptrdiff_t)mid, tail.end());
        if (tail.size() > MAX((size_t)4096, main.size() / 8)) {
            mid = main.size();
            main.insert(main.end(), tail.begin(), tail.end());
            std::inplace_merge(main.begin(), main.begin() + (std::ptrdiff_t)mid, main.end());
            tail.clear();
        }
    }

    [[nodiscard]] size_t size() const override { return main.size() + tail.size(); }

    size_t lookup(u8 key, std::vector<u4> &out) const override {
        size_t n = 0;
        lookup_in(main, key, out, n);
        lookup_in(tail, key, out, n);
        return n;
    }

    parlay::sequence<entry_t> drain() override {
        parlay::sequence<entry_t> out(main.size() + tail.size());
        std::merge(main.begin(), main.end(), tail.begin(), tail.end(), out.begin());
        main.clear();
        tail.clear();
        return out;
    }

    [[nodiscard]] u8 nbytes() const override { return (main.capacity() + tail.capacity()) * sizeof(entry_t); }
};

/** Tiered-vector buffer for the `tiered` and `lsm-tiered` variants: one sorted insert per entry. */
class tiered_buffer_t final : public buffer_t {
    tiered_vec_t tv;

public:
    void insert(const parlay::sequence<entry_t> &sorted) override {
        for (auto &e: sorted) tv.insert_sorted(e);
    }

    [[nodiscard]] size_t size() const override { return tv.size(); }

    size_t lookup(u8 key, std::vector<u4> &out) const override {
        size_t n = 0;
        for (size_t i = tv.lower_bound(key); i < tv.size() && tv[i].key == key; ++i, ++n) out.push_back(tv[i].win);
        return n;
    }

    parlay::sequence<entry_t> drain() override {
        auto out = parlay::tabulate(tv.size(), [&](size_t i) { return tv[i]; });
        tv.clear();
        return out;
    }

    [[nodiscard]] u8 nbytes() const override { return tv.size() * sizeof(entry_t); }
};

dyn_variant_t parse_dyn_variant(const std::string &s) {
    if (s == "lsm") return dyn_variant_t::lsm;
    if (s == "tiered") return dyn_variant_t::tiered;
    if (s == "lsm-tiered") return dyn_variant_t::lsm_tiered;
    log_error("unknown dynamic index variant '%s' (expected lsm, tiered or lsm-tiered)", s.c_str());
}

const char *dyn_variant_name(dyn_variant_t v) {
    switch (v) {
        case dyn_variant_t::lsm: return "lsm";
        case dyn_variant_t::tiered: return "tiered";
        case dyn_variant_t::lsm_tiered: return "lsm-tiered";
    }
    return "?";
}

// ------------------------------ index ----------------------------------

dyn_index_t::dyn_index_t(params_t params, dyn_params_t dparams):
    p(params), dp(dparams), wt(params.overlap, params.step()) {
    if (dp.ratio < 2) log_error("ratio must be >= 2");
    if (dp.buffer < 1) log_error("buffer must be >= 1");
    if (dp.variant == dyn_variant_t::lsm) buf = std::make_unique<sorted_buffer_t>();
    else buf = std::make_unique<tiered_buffer_t>();
}

dyn_index_t::~dyn_index_t() = default;

void dyn_index_t::init_scratch() {
    if (!scratch) scratch.reset(new scratch_t[parlay::num_workers()]);
}

u8 dyn_index_t::weighted(const u4 *ids, size_t n) const {
    u8 c = 0;
    for (size_t i = 0; i < n; ++i) c += wt.weight[ids[i]];
    return c;
}

bool dyn_index_t::add_record(const std::string &name, const std::string &seq, bool skip_mapped) {
    if (skip_mapped) {
        init_scratch();
        auto prefix = seq.substr(0, dp.check_bp);
        if (is_mapped(query_scalar(prefix, scratch[(size_t)parlay::worker_id()]))) return false;
    }

    u8 base = wt.alloc(name, seq.size());
    if (dp.counters) update_counters(seq, base);
    std::vector<parlay::sequence<entry_t>> parts;
    record_anchors(seq, p, p.step(), dp.chunk, base, [&](parlay::sequence<u8> &&feat, parlay::sequence<u4> &&win) {
        parts.push_back(parlay::tabulate(feat.size(), [&](size_t i) { return entry_t{feat[i], win[i]}; }));
    });
    if (!parts.empty()) buf->insert(parlay::sort(parlay::flatten(std::move(parts))));
    if (has_runs() && buf->size() >= dp.buffer) flush();
    return true;
}

// Query the new record's pieces (one window step each) against what is
// already indexed. Windows of earlier records covered by any piece are
// incremented once; the new record's window base+i gets 1 + the number of
// distinct earlier records covering piece i.
void dyn_index_t::update_counters(const std::string &seq, u8 base) {
    auto t0 = std::chrono::steady_clock::now();
    init_scratch();
    const u8 step = wt.step, L = seq.size();
    const u8 npieces = MAX((u8)1, (L + step - 1) / step);
    const bool rep_on = dp.repeat_aware && dp.count_mode == 1;
    const float strong = dp.count_tau;
    const float weak = rep_on ? (dp.repeat_tau > 0 ? dp.repeat_tau : dp.count_tau / 3) : dp.count_tau;
    std::vector<coverage_t> cov(npieces);
    parlay::parallel_for(0, npieces, [&](size_t i) {
        u8 lo = i * step, n = MIN(step, L - lo);
        if (n < p.k + 5) return;
        coverage_scalar(seq.substr(lo, n), MIN(weak, strong), scratch[(size_t)parlay::worker_id()], cov[i]);
    });
    win_count.resize(wt.n_windows, 0);
    const u8 T = p.overlap;
    // Repeat matches (see "Repeat-aware counters" in dyn_index.h). A last piece
    // under a quarter step detects poorly, so the piece before it also counts
    // as an end.
    std::vector<u4> rep_records, counted;   // repeat matches; overlaps (counted), ascending
    u8 Pmin = ~0ull, Pmax = 0;          // pieces of the new read inside the repeat (union over repeat matches)
    if (rep_on) {
        partners.resize(wt.names.size());
        same.resize(wt.names.size());
        const u8 last_len = L - (npieces - 1) * step;
        const u8 lastp = (npieces >= 2 && 4 * last_len < step) ? npieces - 2 : npieces - 1;
        // per record: extent of its weak matches, and of its strong ones
        struct span_t { u8 pmin, pmax, wmin, wmax, spmin, spmax; };
        std::vector<std::pair<u4, span_t>> sp;
        for (u8 i = 0; i < npieces; ++i)
            for (size_t k = 0; k < cov[i].all_windows.size(); ++k) {
                u8 w = cov[i].all_windows[k];
                bool st = cov[i].all_scores[k] > strong;
                sp.push_back({wt.record_of(w), span_t{i, i, w, w, st ? i : ~0ull, st ? i : 0}});
            }
        std::sort(sp.begin(), sp.end(), [](auto &a, auto &b) { return a.first < b.first; });
        std::vector<std::pair<u4, span_t>> overlaps;   // strong, not a repeat match
        for (size_t a = 0; a < sp.size();) {
            size_t b = a;
            span_t x = sp[a].second;
            for (; b < sp.size() && sp[b].first == sp[a].first; ++b) {
                auto &y = sp[b].second;
                x.pmin = MIN(x.pmin, y.pmin); x.pmax = MAX(x.pmax, y.pmax);
                x.wmin = MIN(x.wmin, y.wmin); x.wmax = MAX(x.wmax, y.wmax);
                x.spmin = MIN(x.spmin, y.spmin); x.spmax = MAX(x.spmax, y.spmax);
            }
            const u4 r = sp[a].first;
            a = b;
            if (x.spmin == ~0ull) continue;                     // no strong match
            const u8 rf = wt.first[r] + T - 1;   // first real window of r (lower ones are padding)
            const u8 rl = (r + 1 < wt.first.size() ? wt.first[r + 1] : wt.n_windows) - 1;
            // which ends of each read the match reaches (weak extents)
            const bool n_lo = x.pmin == 0, n_hi = x.pmax >= lastp;
            const bool r_short = rl < rf + T;                   // r too short to have an inside
            const bool r_lo = r_short || x.wmin < rf, r_hi = r_short || x.wmax + T > rl;
            if ((n_lo && n_hi) || (r_lo && r_hi) || ((n_lo || n_hi) && (r_lo || r_hi))) {
                overlaps.push_back({r, x});                     // containment or dovetail: same locus
                continue;
            }
            // inside one read but past only one end of the other: the read's end lies in a shared
            // stretch, so its locus is unknown; neither linked nor counted
            if (n_lo || n_hi || r_lo || r_hi || lastp < 2) continue;
            rep_records.push_back(r);
            Pmin = MIN(Pmin, x.pmin); Pmax = MAX(Pmax, x.pmax);
            ++n_repeat_matches;
        }
        const u4 me = (u4)wt.names.size() - 1;
        partners[me] = rep_records;                          // ascending (sp was sorted by record)
        for (u4 r: rep_records) partners[r].push_back(me);  // me is the largest id: stays ascending
        // same-locus links: overlaps, except reads matching only inside the repeat (either copy)
        for (auto &[r, x]: overlaps) {
            counted.push_back(r);
            if (!rep_records.empty() && x.spmin >= Pmin && x.spmax <= Pmax) continue;
            same[me].push_back(r);
            same[r].push_back(me);
        }
    }
    // earlier records covering a piece: score > count_tau; with repeat_aware only overlaps (no repeat
    // matches, no reads of unknown locus). Pieces inside the repeat take the smaller count of the
    // unique pieces flanking it: the depth at this locus.
    auto raw_count = [&](const coverage_t &c) -> u4 {
        if (!rep_on) return c.n_records;
        u4 n = 0;
        for (size_t k = 0; k < c.records.size(); ++k)
            n += c.scores[k] > strong && std::binary_search(counted.begin(), counted.end(), c.records[k]);
        return n;
    };
    auto piece_count = [&](u8 i) -> u4 {
        if (!rep_records.empty() && i >= Pmin && i <= Pmax)
            return MIN(raw_count(cov[Pmin - 1]), raw_count(cov[Pmax + 1]));
        return raw_count(cov[i]);
    };
    std::vector<u4> hit;
    for (u8 i = 0; i < npieces; ++i)  // every earlier-record window a piece covers, not just one per record
        hit.insert(hit.end(), cov[i].all_windows.begin(), cov[i].all_windows.end());
    for (u8 jj = 0; base + jj < wt.n_windows; ++jj) {
        if (dp.count_mode == 1) {
            // window base+jj starts with piece jj (the last window, past the end, takes the last piece)
            win_count[base + jj] = 1 + piece_count(MIN(jj, npieces - 1));
        } else {
            // window base+jj spans pieces jj-T+1 .. jj: the largest piece count among them
            u4 best = 1;
            for (u8 i = (jj + 1 >= T ? jj + 1 - T : 0); i <= jj && i < npieces; ++i) best = MAX(best, 1 + cov[i].n_records);
            win_count[base + jj] = best;
        }
    }
    if (dp.count_mode == 0) {
        std::sort(hit.begin(), hit.end());
        hit.erase(std::unique(hit.begin(), hit.end()), hit.end());
        for (u4 w: hit) if (w < base) ++win_count[w];
    }
    count_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Seal the buffer into a run on level 0, then carry: a level holding
// `ratio` runs merges them into one run on the next level.
void dyn_index_t::flush() {
    auto t0 = std::chrono::steady_clock::now();
    auto entries = buf->drain();
    if (levels.empty()) levels.emplace_back();
    levels[0].push_back(seal(entries));
    ++n_flushes;
    entries_written += entries.size();

    for (size_t i = 0; i < levels.size() && levels[i].size() >= dp.ratio; ++i) {
        run_t merged = std::move(levels[i][0]);
        for (size_t j = 1; j < levels[i].size(); ++j) {
            merged = merge(merged, levels[i][j]);
            ++n_merges;
            entries_written += merged.n_entries();
        }
        levels[i].clear();
        if (i + 1 == levels.size()) levels.emplace_back();
        levels[i + 1].push_back(std::move(merged));
    }

    last_flush_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    worst_flush_s = MAX(worst_flush_s, last_flush_s);
}

// Sorted entries -> run. A key whose weighted count already exceeds the
// cutoff within these entries is kept blocked: empty postings.
run_t dyn_index_t::seal(const parlay::sequence<entry_t> &e) {
    size_t n = e.size();
    if (n == 0) return {};
    auto starts = parlay::pack_index(parlay::tabulate(n, [&](size_t i) {
        return i == 0 || e[i].key != e[i - 1].key;
    }));
    size_t m = starts.size();
    const u8 T = p.overlap;
    auto counts = parlay::tabulate(m, [&](size_t i) {
        size_t s = starts[i], z = (i + 1 < m) ? starts[i + 1] : n;
        u8 c = z - s;
        if (T * c > dp.max_occ) {
            u8 w = 0;
            for (size_t j = s; j < z; ++j) w += wt.weight[e[j].win];
            if (w > dp.max_occ) c = 0;
        }
        return (u4)c;
    });
    auto scanned = parlay::scan(parlay::map(counts, [](u4 c) { return (u8)c; }));
    const auto &offs = scanned.first;
    parlay::sequence<u4> ws(scanned.second);
    parlay::parallel_for(0, m, [&](size_t i) {
        for (u4 j = 0; j < counts[i]; ++j) ws[offs[i] + j] = e[starts[i] + j].win;
    });
    auto keys = parlay::map(starts, [&](size_t s) { return e[s].key; });
    return run_t::assemble(std::move(keys), counts, ws, win_bits());
}

// Linear merge of two runs on their keys, in parallel over key ranges. A
// key in both runs gets both postings lists, unless either run has it
// blocked or the combined weighted count exceeds the cutoff -- then it is
// blocked in the result. A key in only one run is copied as is.
run_t dyn_index_t::merge(const run_t &a, const run_t &b) {
    const run_t &big = a.n_keys() >= b.n_keys() ? a : b;
    size_t nparts = (a.n_keys() + b.n_keys() > (1 << 16)) ? 4 * parlay::num_workers() : 1;
    nparts = MAX((size_t)1, MIN(nparts, big.n_keys()));

    // Part p covers keys in [split[p], split[p+1]), taken from the bigger run.
    auto split_at = [&](const run_t &r, size_t p_) -> size_t {
        if (p_ == 0) return 0;
        if (p_ == nparts) return r.n_keys();
        u8 key = big.ufeat[p_ * big.n_keys() / nparts];
        return (size_t)(std::lower_bound(r.ufeat.begin(), r.ufeat.end(), key) - r.ufeat.begin());
    };

    struct part_t {
        std::vector<u8> keys;
        std::vector<u4> counts, ws;
    };
    std::vector<part_t> parts(nparts);
    const u8 T = p.overlap;

    parlay::parallel_for(0, nparts, [&](size_t pi) {
        auto &out = parts[pi];
        size_t i = split_at(a, pi), ie = split_at(a, pi + 1);
        size_t j = split_at(b, pi), je = split_at(b, pi + 1);
        auto append = [&](const run_t &r, size_t k) {
            for (u8 x = r.offsets[k], z = r.offsets[k + 1]; x < z; ++x) out.ws.push_back(r.windows.get(x));
        };
        auto blocked = [](const run_t &r, size_t k) { return r.offsets[k] == r.offsets[k + 1]; };
        auto copy_key = [&](const run_t &r, size_t k) {
            size_t before = out.ws.size();
            append(r, k);
            out.keys.push_back(r.ufeat[k]);
            out.counts.push_back((u4)(out.ws.size() - before));
        };
        while (i < ie || j < je) {
            if (j == je || (i < ie && a.ufeat[i] < b.ufeat[j])) { copy_key(a, i++); continue; }
            if (i == ie || b.ufeat[j] < a.ufeat[i]) { copy_key(b, j++); continue; }
            // same key in both
            size_t before = out.ws.size();
            if (!blocked(a, i) && !blocked(b, j)) {
                append(a, i);
                append(b, j);
                u8 c = out.ws.size() - before;
                if (T * c > dp.max_occ && weighted(out.ws.data() + before, c) > dp.max_occ) out.ws.resize(before);
            }
            out.keys.push_back(a.ufeat[i]);
            out.counts.push_back((u4)(out.ws.size() - before));
            ++i, ++j;
        }
    });

    auto keys = parlay::flatten(parlay::map(parts, [](part_t &x) { return parlay::to_sequence(x.keys); }));
    auto counts = parlay::flatten(parlay::map(parts, [](part_t &x) { return parlay::to_sequence(x.counts); }));
    auto ws = parlay::flatten(parlay::map(parts, [](part_t &x) { return parlay::to_sequence(x.ws); }));
    return run_t::assemble(std::move(keys), counts, ws, win_bits());
}

// ------------------------------ query ----------------------------------

// Same tally as index_t::vote_scalar, over the buffer and every live run.
u4 dyn_index_t::tally(std::vector<u8> &anchors, scratch_t &sc) const {
    sc.hh.reset();
    if (anchors.empty()) return 0;
    std::sort(anchors.begin(), anchors.end());
    auto &hh = sc.hh;
    auto &ids = sc.ids;
    const u8 T = p.overlap;

    u4 nq = 0;
    for (size_t i = 0; i < anchors.size(); ++i) {
        if (i > 0 && anchors[i] == anchors[i - 1]) continue;
        ++nq;
        const u8 key = anchors[i];

        // Occurrence count first, from the runs' offsets, so a filtered key
        // is dropped before any of its postings are gathered.
        sc.hits.clear();
        bool blocked = false;
        u8 occ = 0;
        for (auto &level: levels) {
            for (auto &r: level) {
                u8 from, to;
                if (!r.find(key, from, to)) continue;
                if (from == to) { blocked = true; break; }
                occ += to - from;
                sc.hits.push_back({&r, {from, to}});
            }
            if (blocked) break;
        }
        if (blocked) continue;
        ids.clear();
        occ += buf->lookup(key, ids);
        if (occ == 0 || occ > dp.max_occ) continue; // weights are >= 1, so weighted >= occ

        for (auto &[r, range]: sc.hits)
            for (u8 j = range.first; j < range.second; ++j) ids.push_back(r->windows.get(j));
        if (T * occ > dp.max_occ && weighted(ids.data(), ids.size()) > dp.max_occ) continue;

        std::sort(ids.begin(), ids.end());
        expand_windows(ids.data(), ids.size(), p.overlap, [&](u4 w) { hh.insert(w); });
    }
    return nq;
}

index_t::vote_result_t dyn_index_t::vote_scalar(std::vector<u8> &anchors, scratch_t &sc) const {
    u4 nq = tally(anchors, sc);
    if (sc.hh.top_key == (u4)-1) return {0.0f, -1, nq};
    return {(float)sc.hh.top_count / (float)nq, (i8)sc.hh.top_key, nq};
}

dyn_index_t::query_result_t dyn_index_t::query_scalar(const std::string &seq, scratch_t &sc) const {
    read_anchors_scalar(seq, p.k, p.s, p.t, p.downsample, sc.q);
    auto vf = vote_scalar(sc.q.fwd_hashes, sc);
    auto vr = vote_scalar(sc.q.rev_hashes, sc);
    if (vf.score >= vr.score) return {vf.score, vf.window, '+', vf.n_unique};
    return {vr.score, vr.window, '-', vr.n_unique};
}

// Both orientations: windows above tau are attributed to their records; a
// record's score is its best window over both strands. The best window
// overall is chosen exactly as query_scalar() chooses it.
void dyn_index_t::coverage_scalar(const std::string &seq, float tau, scratch_t &sc, coverage_t &out) const {
    out = coverage_t{};
    read_anchors_scalar(seq, p.k, p.s, p.t, p.downsample, sc.q);
    sc.cov.clear();
    index_t::vote_result_t best[2];
    std::vector<u8> *strands[2] = {&sc.q.fwd_hashes, &sc.q.rev_hashes};
    for (int st = 0; st < 2; ++st) {
        u4 nq = tally(*strands[st], sc);
        best[st] = {0.0f, -1, nq};
        if (nq == 0 || sc.hh.top_key == (u4)-1) continue;
        best[st] = {(float)sc.hh.top_count / (float)nq, (i8)sc.hh.top_key, nq};
        // score > tau  <=>  count > tau * nq; and at least min_votes anchors
        const double cut = (double)tau * nq;
        sc.hh.for_each([&](u4 w, u4 cnt) {
            if ((double)cnt > cut && cnt >= dp.min_votes)
                sc.cov.emplace_back(wt.record_of(w), (float)cnt / (float)nq, w);
        });
    }
    const auto &b = best[0].score >= best[1].score ? best[0] : best[1];
    out.best_score = b.score;
    out.best_window = b.window;
    out.strand = best[0].score >= best[1].score ? '+' : '-';
    out.n_anchors = b.n_unique;

    // windows above tau, any record (used by the insertion-time counter update)
    for (auto &x: sc.cov) out.all_windows.push_back(std::get<2>(x)), out.all_scores.push_back(std::get<1>(x));
    // per record keep the best-scoring window (ties: higher window id, as query() does)
    std::sort(sc.cov.begin(), sc.cov.end());
    float best_rec_score = -1.0f;
    for (size_t i = 0; i < sc.cov.size(); ++i) {
        if (i + 1 < sc.cov.size() && std::get<0>(sc.cov[i + 1]) == std::get<0>(sc.cov[i])) continue;
        // one record's entries are adjacent, ascending score: the last is its best window
        auto [r, s, w] = sc.cov[i];
        u4 cnt = w < win_count.size() ? win_count[w] : 0;
        out.records.push_back(r);
        out.scores.push_back(s);
        out.windows.push_back(w);
        out.counts.push_back(cnt);
        out.depth_max = MAX(out.depth_max, cnt);
        if (s > best_rec_score) best_rec_score = s, out.depth_best = cnt;
    }
    out.n_records = (u4)out.records.size();
    out.depth_repeat_min = out.depth_max;
    if (partners.empty()) return;
    // repeat pairs among the covering records
    const auto &R = out.records;
    auto idx = [&](u4 q) -> i8 {
        auto it = std::lower_bound(R.begin(), R.end(), q);
        return (it != R.end() && *it == q) ? (i8)(it - R.begin()) : -1;
    };
    std::vector<std::pair<u4, u4>> pairs;
    for (size_t a = 0; a < R.size(); ++a)
        if (R[a] < partners.size())
            for (u4 q: partners[R[a]]) {
                if (q <= R[a]) continue;
                i8 b = idx(q);
                if (b >= 0) pairs.push_back({(u4)a, (u4)b});
            }
    out.repeat_pairs = (u4)pairs.size();
    if (pairs.empty()) return;
    // group the covering records into loci by same-locus links; each locus that takes part in a
    // repeat pair is one copy. The query lies at one of them, so the smallest copy's largest
    // counter is the safe depth estimate.
    std::vector<u4> parent(R.size());
    for (size_t a = 0; a < R.size(); ++a) parent[a] = (u4)a;
    auto find = [&](u4 a) { while (parent[a] != a) a = parent[a] = parent[parent[a]]; return a; };
    for (size_t a = 0; a < R.size(); ++a)
        if (R[a] < same.size())
            for (u4 q: same[R[a]]) {
                i8 b = idx(q);
                if (b >= 0) parent[find((u4)a)] = find((u4)b);
            }
    std::vector<u4> cmax(R.size(), 0);
    std::vector<u1> copy(R.size(), 0);
    for (size_t a = 0; a < R.size(); ++a) cmax[find((u4)a)] = MAX(cmax[find((u4)a)], out.counts[a]);
    for (auto &[a, b]: pairs) copy[find(a)] = copy[find(b)] = 1;
    u4 m = std::numeric_limits<u4>::max();
    for (size_t a = 0; a < R.size(); ++a) if (copy[a]) m = MIN(m, cmax[a]);
    out.depth_repeat_min = m;
}

dyn_index_t::coverage_t dyn_index_t::coverage(const std::string &seq, float tau) {
    init_scratch();
    coverage_t out;
    coverage_scalar(seq, tau, scratch[(size_t)parlay::worker_id()], out);
    return out;
}

std::vector<dyn_index_t::coverage_t> dyn_index_t::coverage_batch(const std::vector<std::string> &seqs, float tau) {
    init_scratch();
    std::vector<coverage_t> out(seqs.size());
    parlay::parallel_for(0, seqs.size(), [&](size_t i) {
        coverage_scalar(seqs[i], tau, scratch[(size_t)parlay::worker_id()], out[i]);
    });
    return out;
}

std::vector<dyn_index_t::coverage_t> dyn_index_t::decide_coverage(const std::vector<std::string> &seqs, float tau) {
    init_scratch();
    std::vector<coverage_t> out(seqs.size());
    parlay::parallel_for(0, seqs.size(), [&](size_t i) {
        auto &sc = scratch[(size_t)parlay::worker_id()];
        if (seqs[i].size() > dp.check_bp) coverage_scalar(seqs[i].substr(0, dp.check_bp), tau, sc, out[i]);
        else coverage_scalar(seqs[i], tau, sc, out[i]);
    });
    return out;
}

dyn_index_t::query_result_t dyn_index_t::query(const std::string &seq) {
    init_scratch();
    return query_scalar(seq, scratch[(size_t)parlay::worker_id()]);
}

std::vector<dyn_index_t::query_result_t> dyn_index_t::query_batch(const std::vector<std::string> &seqs) {
    init_scratch();
    std::vector<query_result_t> out(seqs.size());
    parlay::parallel_for(0, seqs.size(), [&](size_t i) {
        out[i] = query_scalar(seqs[i], scratch[(size_t)parlay::worker_id()]);
    });
    return out;
}

std::vector<dyn_index_t::query_result_t> dyn_index_t::decide(const std::vector<std::string> &seqs) {
    init_scratch();
    std::vector<query_result_t> out(seqs.size());
    parlay::parallel_for(0, seqs.size(), [&](size_t i) {
        auto &sc = scratch[(size_t)parlay::worker_id()];
        out[i] = seqs[i].size() > dp.check_bp ? query_scalar(seqs[i].substr(0, dp.check_bp), sc)
                                               : query_scalar(seqs[i], sc);
    });
    return out;
}

// ------------------------------ stats ----------------------------------

u8 dyn_index_t::n_entries() const {
    u8 n = buf->size();
    for (auto &level: levels) for (auto &r: level) n += r.n_entries();
    return n;
}

size_t dyn_index_t::n_runs() const {
    size_t n = 0;
    for (auto &level: levels) n += level.size();
    return n;
}

std::vector<u8> dyn_index_t::run_sizes() const {
    std::vector<u8> out;
    for (size_t i = levels.size(); i-- > 0;)
        for (auto &r: levels[i]) out.push_back(r.n_entries());
    return out;
}

u8 dyn_index_t::n_blocked() const {
    u8 n = 0;
    for (auto &level: levels)
        for (auto &r: level)
            n += parlay::count_if(parlay::iota(r.n_keys()), [&](size_t i) { return r.offsets[i] == r.offsets[i + 1]; });
    return n;
}

u8 dyn_index_t::nbytes() const {
    u8 n = buf->nbytes() + wt.weight.size();
    for (auto &level: levels) for (auto &r: level) n += r.nbytes();
    return n;
}
