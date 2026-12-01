//
// Created by Sayan Goswami on 01.10.2026.
//

#ifndef CUMIN_DYN_INDEX_H
#define CUMIN_DYN_INDEX_H

#include "index.h"
#include "tiered_buffer.h"
#include <memory>
#include <tuple>

/**
 * Where newly inserted postings live until they are sealed into a run.
 * Always queryable: lookup() sees every entry inserted so far.
 */
class buffer_t {
public:
    virtual ~buffer_t() = default;
    /** Insert a batch of entries, sorted by the caller. */
    virtual void insert(const parlay::sequence<entry_t> &sorted) = 0;
    [[nodiscard]] virtual size_t size() const = 0;
    /** Append the window ids filed under `key` to `out`; returns how many. */
    virtual size_t lookup(u8 key, std::vector<u4> &out) const = 0;
    /** Every entry, sorted; leaves the buffer empty. */
    virtual parlay::sequence<entry_t> drain() = 0;
    [[nodiscard]] virtual u8 nbytes() const = 0;
};

enum class dyn_variant_t { lsm, tiered, lsm_tiered };

dyn_variant_t parse_dyn_variant(const std::string &s);
const char *dyn_variant_name(dyn_variant_t v);

struct dyn_params_t {
    dyn_variant_t variant = dyn_variant_t::lsm;
    size_t buffer = 1 << 20;      // entries buffered before sealing a run (lsm, lsm-tiered)
    u4 ratio = 2;                 // runs per level before they merge into the next level
    u4 max_occ = std::numeric_limits<u4>::max(); // repeat cutoff, weighted (same units as index_t::occ_cutoff)
    float threshold = 0.15f;      // score above which a sequence counts as mapped
    u4 check_bp = 360;            // prefix length queried to decide whether a sequence maps
    bool skip_mapped = true;      // add_record() skips sequences whose prefix already maps
    bool counters = false;        // maintain per-window depth counters on insertion (see dyn_index_t)
    float count_tau = 0.15f;      // window score above which an insertion piece counts as covering
    // 0 = increment: also increment earlier records' covered windows on every insertion
    // 1 = snapshot: only set the new record's own counters (depth at its insertion); never touch older ones
    u4 count_mode = 1;
    // a window counts as covering only with at least this many anchor votes (besides score > tau);
    // short noisy prefixes otherwise match related genomes and repeats on 2-3 shared anchors
    u4 min_votes = 0;
    // record repeat matches at insertion (snapshot counters only); see dyn_index_t, "Repeat-aware counters"
    bool repeat_aware = false;
    // weak window score that marks where a repeat-candidate match reaches (0 = count_tau / 3)
    float repeat_tau = 0.0f;
    size_t chunk = 32'000'000;    // max bp of one record processed at a time
};

/**
 * An index that grows while it is queried: the logarithmic method (an LSM
 * tree), a tiered vector, or both. See docs/Status-Sep29-2026.md, "The
 * dynamic index".
 *
 * New postings go into a buffer (buffer_t). For `lsm` and `lsm-tiered`, a
 * full buffer is sealed into an immutable run_t -- the static index layout --
 * and runs merge like a counter in base `ratio`: when a level holds `ratio`
 * runs they merge into one run on the next level. `tiered` never seals: the
 * tiered vector holds everything.
 *
 * Repeat filter: a key is dropped at query time when its weighted
 * occurrence count, summed over the buffer and every run, exceeds max_occ --
 * exactly the static index's filter given the same cutoff. Counts only
 * grow, so a run in which a key already exceeds the cutoff on its own keeps
 * the key with an empty postings range ("blocked") and drops its postings;
 * queries treat a blocked key as filtered.
 *
 * Depth counters (dp.counters): one counter per window id. When a record
 * is added, it is first queried against the index in pieces of one window
 * step (win/T bases), and its window for piece i (id base+i) is set to 1 +
 * the number of distinct earlier records covering piece i (score >
 * count_tau): the depth there at the moment it was inserted.
 *  - snapshot mode (count_mode 1, default): nothing else changes. The newest
 *    record covering a spot carries the most up-to-date count, so a query
 *    takes the largest counter among the covering records it finds
 *    (coverage_t::depth_max) and needs to find only a recent one, not all of
 *    them (coverage_t::n_records).
 *  - increment mode (count_mode 0): additionally every window of an earlier
 *    record that some piece covers is incremented once per insertion, so old
 *    counters stay current; but a window spans `win` bases, so it counts
 *    reads that overlap any of that span, which inflates the estimate.
 * Pieces carry far more anchors than a read prefix, so detection at
 * insertion is much more reliable than at decision time.
 *
 * Repeat-aware counters (dp.repeat_aware, snapshot mode): at insertion, an
 * earlier record r (with some piece scoring > count_tau) is a repeat match
 * if everywhere it matches even weakly (score > repeat_tau) lies strictly
 * inside both reads: not the new read's first or last piece, not r's
 * padding windows (its first step bases) and not its last T windows. The
 * shared stretch is then flanked by different sequence on both reads, which
 * a true overlap (containment or dovetail) never is: one read would reach
 * past the other's end and match there. The pair (new read, r) is stored
 * and r is left out of the new read's counts; the new read's pieces inside
 * the repeat take the smaller count of the unique pieces flanking it (the
 * depth at its own locus). Strong matches shaped like a true overlap
 * (containment or dovetail) are counted and stored as same-locus links
 * (except reads matching only inside the repeat); a match inside one read
 * but past only one end of the other (a read ending in a shared stretch)
 * is of unknown locus and neither counted nor linked.
 * A query that finds both reads of a stored pair lies in a repeat
 * (coverage_t::repeat_pairs > 0): its covering reads come from more than
 * one locus. They are grouped into loci by the same-locus links; each
 * locus holding a read of some pair is one copy, and depth_repeat_min is
 * the smallest copy's largest counter -- the query lies at one of the
 * copies, so it is the estimate that never overstates. Limits: a pair is
 * known only after a read spanning one copy with unique flanks is inserted
 * (and the copy lies far enough inside an earlier read of another copy);
 * repeats longer than reads are never caught.
 *
 * Single writer: add_record() must not run concurrently with queries.
 * Queries may run in parallel with each other (query_batch / decide).
 */
class dyn_index_t {
public:
    using query_result_t = index_t::query_result_t;

    params_t p;
    dyn_params_t dp;

    dyn_index_t(params_t params, dyn_params_t dparams);
    ~dyn_index_t();
    dyn_index_t(const dyn_index_t&) = delete;
    dyn_index_t& operator=(const dyn_index_t&) = delete;

    /**
     * Add one sequence. With skip_mapped, its first check_bp bases are
     * queried first and the whole sequence is skipped if they map (score >
     * threshold). Returns whether it was added.
     */
    bool add_record(const std::string &name, const std::string &seq, bool skip_mapped);
    bool add_record(const std::string &name, const std::string &seq) { return add_record(name, seq, dp.skip_mapped); }

    [[nodiscard]] query_result_t query(const std::string &seq);
    [[nodiscard]] std::vector<query_result_t> query_batch(const std::vector<std::string> &seqs);
    /** query_batch() over each sequence's first check_bp bases: the real-time accept/reject step. */
    [[nodiscard]] std::vector<query_result_t> decide(const std::vector<std::string> &seqs);
    [[nodiscard]] bool is_mapped(const query_result_t &r) const { return r.score > dp.threshold; }

    /**
     * Coverage of a query by indexed records (for uniform-depth sampling,
     * where records are accepted reads): every window scoring > tau, in
     * either orientation, is attributed to its record, and each record keeps
     * its best window score. n_records is the number of distinct records
     * covering the query -- the "implicit count" of depth. It undercounts when
     * a covering record's window falls at or below tau (prob. 1 - s^c of
     * missing at least one of c covering reads, s = per-read detection rate).
     * best_* match query() exactly (same tally, same tie-break).
     */
    struct coverage_t {
        u4 n_records = 0;
        float best_score = 0.0f;
        i8 best_window = -1;
        char strand = '+';
        u4 n_anchors = 0;           // unique anchors of the reported strand
        std::vector<u4> records;    // covering record ids, ascending
        std::vector<float> scores;  // each covering record's best window score
        std::vector<u4> windows;    // each covering record's best window id
        std::vector<u4> counts;     // depth counter of that window (0 without dp.counters)
        u4 depth_max = 0;           // max of counts: the counter estimate of depth
        u4 depth_best = 0;          // counter of the best-scoring covering record
        std::vector<u4> all_windows; // every window above tau (several per record possible)
        std::vector<float> all_scores; // score of each of all_windows
        u4 repeat_pairs = 0;        // stored repeat pairs with both reads among `records` (dp.repeat_aware)
        u4 depth_repeat_min = 0;    // with repeat_pairs: smallest per-copy counter (see dyn_index_t); else depth_max
    };
    [[nodiscard]] coverage_t coverage(const std::string &seq, float tau);
    [[nodiscard]] std::vector<coverage_t> coverage_batch(const std::vector<std::string> &seqs, float tau);
    /** coverage_batch() over each sequence's first check_bp bases. */
    [[nodiscard]] std::vector<coverage_t> decide_coverage(const std::vector<std::string> &seqs, float tau);
    [[nodiscard]] const std::string &record_name(u4 r) const { return wt.names[r]; }
    /** Depth counter of a window (0 if counters are off or the id is out of range). */
    [[nodiscard]] u4 window_count(u8 wid) const { return wid < win_count.size() ? win_count[wid] : 0; }
    double count_s = 0;          // time spent in insertion-time piece queries
    /** Records stored as repeat partners of record r (dp.repeat_aware). */
    [[nodiscard]] std::vector<u4> repeat_partners(u4 r) const {
        return r < partners.size() ? partners[r] : std::vector<u4>{};
    }
    u8 n_repeat_matches = 0;     // repeat pairs found at insertion (dp.repeat_aware)

    /** Window id -> (record name, window start bp). */
    [[nodiscard]] std::pair<std::string, u8> window_locus(u8 wid) const { return wt.locus(wid); }

    // ---- stats ----
    [[nodiscard]] u8 n_records() const { return wt.names.size(); }
    [[nodiscard]] u8 n_windows() const { return wt.n_windows; }
    [[nodiscard]] u8 n_entries() const;
    [[nodiscard]] size_t buffer_size() const { return buf->size(); }
    [[nodiscard]] size_t n_runs() const;
    /** Entries per live run, largest level first. */
    [[nodiscard]] std::vector<u8> run_sizes() const;
    [[nodiscard]] u8 nbytes() const;
    /** Keys blocked by the repeat filter, summed over live runs. */
    [[nodiscard]] u8 n_blocked() const;
    u8 n_flushes = 0, n_merges = 0;
    u8 entries_written = 0;      // postings written into runs, flushes and merges included
    double last_flush_s = 0, worst_flush_s = 0; // one flush including its cascade of merges

private:
    window_table_t wt;
    std::unique_ptr<buffer_t> buf;
    std::vector<std::vector<run_t>> levels;
    std::vector<u4> win_count;   // depth counter per window id (dp.counters)
    std::vector<std::vector<u4>> partners; // repeat partners per record, ascending (dp.repeat_aware)
    std::vector<std::vector<u4>> same;     // same-locus links per record (dp.repeat_aware)
    void update_counters(const std::string &seq, u8 base);

    struct scratch_t {
        query_scratch_t q;
        std::vector<u4> ids;
        std::vector<std::pair<const run_t*, std::pair<u8, u8>>> hits;
        heavyhitter_ht_t<u4> hh;
        std::vector<std::tuple<u4, float, u4>> cov; // (record, window score, window) above tau, both strands
    };
    std::unique_ptr<scratch_t[]> scratch;
    void init_scratch();

    [[nodiscard]] bool has_runs() const { return dp.variant != dyn_variant_t::tiered; }
    [[nodiscard]] u4 win_bits() const { return packed_array_t::bits_for(MAX(wt.n_windows, (u8)1) - 1); }
    [[nodiscard]] u8 weighted(const u4 *ids, size_t n) const;

    void flush();
    run_t seal(const parlay::sequence<entry_t> &sorted);
    run_t merge(const run_t &a, const run_t &b);

    /** Fill sc.hh with every window's votes for one orientation; returns the unique anchor count. */
    u4 tally(std::vector<u8> &anchors, scratch_t &sc) const;
    index_t::vote_result_t vote_scalar(std::vector<u8> &anchors, scratch_t &sc) const;
    query_result_t query_scalar(const std::string &seq, scratch_t &sc) const;
    void coverage_scalar(const std::string &seq, float tau, scratch_t &sc, coverage_t &out) const;
};

#endif //CUMIN_DYN_INDEX_H
