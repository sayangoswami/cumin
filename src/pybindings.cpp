//
// Created by Sayan Goswami on 22.09.2026.
//

#include "cumin.h"
#include "index.h"
#include "dyn_index.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

struct SyncmerAnchors {
    std::vector<u8> positions;
    std::vector<u8> hashes;

    SyncmerAnchors() = default;
    explicit SyncmerAnchors(anchors_t &a):
        positions(a.positions.begin(), a.positions.end()),
        hashes(a.hashes.begin(), a.hashes.end()) {}
};

struct ReadAnchors {
    std::vector<u8> fwd, rev;

    ReadAnchors() = default;
    explicit ReadAnchors(read_anchors_t &a):
        fwd(a.fwd.begin(), a.fwd.end()), rev(a.rev.begin(), a.rev.end()) {}
};

static SyncmerAnchors py_syncmer_anchors(std::string &seq, u4 k, u4 s, u4 t, u4 downsample) {
    auto codes = encode(seq);
    auto a = syncmer_anchors(codes, k, s, t, downsample);
    return SyncmerAnchors(a);
}

static ReadAnchors py_read_anchors(std::string &seq, u4 k, u4 s, u4 t, u4 downsample) {
    auto a = read_anchors(seq, k, s, t, downsample);
    return ReadAnchors(a);
}

struct QueryResult {
    float score = 0.0f;
    i8 window = -1;
    char strand = '+';
    u4 n_anchors = 0;

    QueryResult() = default;
    explicit QueryResult(const index_t::query_result_t &r):
        score(r.score), window(r.window), strand(r.strand), n_anchors(r.n_anchors) {}
};

struct QueryRequest {
    std::string id, seq;
    QueryRequest() = default;
    QueryRequest(std::string id, std::string seq): id(std::move(id)), seq(std::move(seq)) {}
};

struct QueryResponse {
    std::string id;
    QueryResult result;
    QueryResponse() = default;
    QueryResponse(std::string id, QueryResult result): id(std::move(id)), result(result) {}
};

/**
 * pybind can't yield lazily from a C++ generator, so (as in
 * collinearity/src/pybindings.cpp's ResponseGenerator) query_stream()
 * still computes the whole batch eagerly -- what this buys over plain
 * query_batch() is just the (id, seq) -> (id, result) bookkeeping, for
 * callers (see pycumin.Aligner.map_reads) that want results paired back up
 * with their own per-read ids rather than relying on input/output order.
 */
struct QueryResponseGenerator {
    std::vector<QueryResponse> responses;
    size_t i = 0;
    explicit QueryResponseGenerator(std::vector<QueryResponse> &&r): responses(std::move(r)) {}
    QueryResponse next() {
        if (i >= responses.size()) throw py::stop_iteration();
        return responses[i++];
    }
    QueryResponseGenerator &iter() { return *this; }
};

/**
 * Thin pybind wrapper around index_t, following pycollinearity.Index's
 * shape: a build-time constructor (anchor/build parameters), then either
 * add_record()+build() or load() from a saved index, then query().
 */
struct Index {
    index_t ix;

    explicit Index(u4 k = 15, u4 s = 8, u4 t = 0, u4 downsample = 2, u4 win = 4000,
                    float max_occ_pct = 99.9f, bool low_mem = true, std::string tmpdir = "/tmp",
                    size_t batch = 20'000'000, size_t chunk = 32'000'000, u4 overlap = 2):
        ix(params_t(k, s, t, downsample, win, max_occ_pct, low_mem, overlap), std::move(tmpdir), batch, chunk) {}

    u8 add_record(std::string &name, std::string &seq) { return ix.add_record(name, seq); }
    void build(int sample_buckets = 16) { ix.build(sample_buckets); }

    void save(const std::string &path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) log_error("could not open %s for writing", path.c_str());
        ix.save(f);
    }

    void load(const std::string &path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) log_error("could not open %s", path.c_str());
        ix.load(f);
    }

    [[nodiscard]] QueryResult query(std::string &seq) const { return QueryResult(ix.query(seq)); }

    // Batch-parallel scalar path (index_t::query_batch) -- see the design
    // note in index.cpp. Prefer these over calling query() in a Python-side
    // loop for anything more than a handful of reads.
    std::vector<QueryResult> query_batch(const py::list &seqs) {
        std::vector<std::string> v;
        v.reserve(seqs.size());
        for (auto &s: seqs) v.push_back(s.cast<std::string>());
        auto results = ix.query_batch(v);
        return {results.begin(), results.end()};
    }

    QueryResponseGenerator query_stream(const py::iterator &reads) {
        std::vector<std::string> ids, seqs;
        for (auto &item: reads) {
            auto req = item.cast<QueryRequest>();
            ids.push_back(std::move(req.id));
            seqs.push_back(std::move(req.seq));
        }
        auto results = ix.query_batch(seqs);
        std::vector<QueryResponse> responses;
        responses.reserve(results.size());
        for (size_t i = 0; i < results.size(); ++i)
            responses.emplace_back(std::move(ids[i]), QueryResult(results[i]));
        return QueryResponseGenerator(std::move(responses));
    }

    [[nodiscard]] std::pair<std::string, u8> window_locus(i8 wid) const { return ix.window_locus((u8)wid); }
    [[nodiscard]] u8 nbytes() const { return ix.nbytes(); }
    [[nodiscard]] u8 n_entries() const { return ix.n_entries; }
    [[nodiscard]] u8 n_dropped() const { return ix.n_dropped; }
    [[nodiscard]] u4 occ_cutoff() const { return ix.occ_cutoff; }
    [[nodiscard]] u8 n_keys() const { return ix.n_keys(); }
    [[nodiscard]] u8 n_windows() const { return ix.n_windows(); }
    [[nodiscard]] std::string params_str() const { return ix.p.to_string(); }
    [[nodiscard]] params_t params() const { return ix.p; }
};

/** dyn_index_t::coverage_t for Python. */
struct Coverage {
    u4 n_records = 0;
    float best_score = 0.0f;
    i8 best_window = -1;
    char strand = '+';
    u4 n_anchors = 0;
    std::vector<u4> records;
    std::vector<float> scores;
    std::vector<u4> windows;
    std::vector<u4> counts;
    u4 depth_max = 0;
    u4 depth_best = 0;
    u4 repeat_pairs = 0;
    u4 depth_repeat_min = 0;

    Coverage() = default;
    explicit Coverage(dyn_index_t::coverage_t &&c):
        n_records(c.n_records), best_score(c.best_score), best_window(c.best_window), strand(c.strand),
        n_anchors(c.n_anchors), records(std::move(c.records)), scores(std::move(c.scores)),
        windows(std::move(c.windows)), counts(std::move(c.counts)), depth_max(c.depth_max),
        depth_best(c.depth_best), repeat_pairs(c.repeat_pairs),
        depth_repeat_min(c.depth_repeat_min) {}
};

/**
 * Index that grows during a run (see dyn_index_t): `variant` is "lsm",
 * "tiered" or "lsm-tiered". By default add_record() first queries the
 * sequence's first check_bp bases and skips it if they already map.
 */
struct DynamicIndex {
    dyn_index_t ix;

    static dyn_params_t make_dparams(const std::string &variant, size_t buffer, u4 ratio, u4 max_occ, float threshold,
                                     u4 check_bp, bool skip_mapped, size_t chunk, bool counters, float count_tau,
                                     u4 count_mode, u4 min_votes, bool repeat_aware) {
        dyn_params_t dp;
        dp.variant = parse_dyn_variant(variant);
        dp.buffer = buffer;
        dp.ratio = ratio;
        dp.max_occ = max_occ > 0 ? max_occ : std::numeric_limits<u4>::max();
        dp.threshold = threshold;
        dp.check_bp = check_bp;
        dp.skip_mapped = skip_mapped;
        dp.chunk = chunk;
        dp.counters = counters;
        dp.count_tau = count_tau;
        dp.count_mode = count_mode;
        dp.min_votes = min_votes;
        dp.repeat_aware = repeat_aware;
        return dp;
    }

    DynamicIndex(u4 k, u4 s, u4 t, u4 downsample, u4 win, u4 overlap, const std::string &variant, size_t buffer,
                 u4 ratio, u4 max_occ, float threshold, u4 check_bp, bool skip_mapped, size_t chunk,
                 bool counters, float count_tau, u4 count_mode, u4 min_votes, bool repeat_aware):
        ix(params_t(k, s, t, downsample, win, 100.0f, true, overlap),
           make_dparams(variant, buffer, ratio, max_occ, threshold, check_bp, skip_mapped, chunk, counters,
                        count_tau, count_mode, min_votes, repeat_aware)) {}

    bool add_record(const std::string &name, const std::string &seq, py::object skip_mapped) {
        bool skip = skip_mapped.is_none() ? ix.dp.skip_mapped : skip_mapped.cast<bool>();
        py::gil_scoped_release release;
        return ix.add_record(name, seq, skip);
    }

    QueryResult query(const std::string &seq) { return QueryResult(ix.query(seq)); }

    static std::vector<std::string> to_strings(const py::list &seqs) {
        std::vector<std::string> v;
        v.reserve(seqs.size());
        for (auto &x: seqs) v.push_back(x.cast<std::string>());
        return v;
    }

    std::vector<QueryResult> query_batch(const py::list &seqs) {
        auto v = to_strings(seqs);
        py::gil_scoped_release release;
        auto results = ix.query_batch(v);
        return {results.begin(), results.end()};
    }

    std::vector<QueryResult> decide(const py::list &seqs) {
        auto v = to_strings(seqs);
        py::gil_scoped_release release;
        auto results = ix.decide(v);
        return {results.begin(), results.end()};
    }

    QueryResponseGenerator query_stream(const py::iterator &reads) {
        std::vector<std::string> ids, seqs;
        for (auto &item: reads) {
            auto req = item.cast<QueryRequest>();
            ids.push_back(std::move(req.id));
            seqs.push_back(std::move(req.seq));
        }
        auto results = ix.query_batch(seqs);
        std::vector<QueryResponse> responses;
        responses.reserve(results.size());
        for (size_t i = 0; i < results.size(); ++i)
            responses.emplace_back(std::move(ids[i]), QueryResult(results[i]));
        return QueryResponseGenerator(std::move(responses));
    }

    // tau < 0 means the index's threshold
    [[nodiscard]] float tau_or_default(float tau) const { return tau < 0 ? ix.dp.threshold : tau; }

    Coverage coverage(const std::string &seq, float tau) { return Coverage(ix.coverage(seq, tau_or_default(tau))); }

    std::vector<Coverage> coverage_batch(const py::list &seqs, float tau) {
        auto v = to_strings(seqs);
        float t = tau_or_default(tau);
        std::vector<dyn_index_t::coverage_t> results;
        {
            py::gil_scoped_release release;
            results = ix.coverage_batch(v, t);
        }
        std::vector<Coverage> out;
        out.reserve(results.size());
        for (auto &r: results) out.emplace_back(std::move(r));
        return out;
    }

    std::vector<Coverage> decide_coverage(const py::list &seqs, float tau) {
        auto v = to_strings(seqs);
        float t = tau_or_default(tau);
        std::vector<dyn_index_t::coverage_t> results;
        {
            py::gil_scoped_release release;
            results = ix.decide_coverage(v, t);
        }
        std::vector<Coverage> out;
        out.reserve(results.size());
        for (auto &r: results) out.emplace_back(std::move(r));
        return out;
    }

    [[nodiscard]] bool is_mapped(const QueryResult &r) const { return r.score > ix.dp.threshold; }
    [[nodiscard]] std::pair<std::string, u8> window_locus(i8 wid) const { return ix.window_locus((u8)wid); }

    [[nodiscard]] std::string repr() const {
        char buf[128];
        snprintf(buf, sizeof(buf), "DynamicIndex(%s, buffer=%zu, ratio=%u) ", dyn_variant_name(ix.dp.variant),
                 ix.dp.buffer, ix.dp.ratio);
        return buf + ix.p.to_string();
    }
};

PYBIND11_MODULE(_core, m) {
    py::class_<SyncmerAnchors>(m, "SyncmerAnchors")
            .def(py::init<>())
            .def_readonly("positions", &SyncmerAnchors::positions)
            .def_readonly("hashes", &SyncmerAnchors::hashes);

    py::class_<ReadAnchors>(m, "ReadAnchors")
            .def(py::init<>())
            .def_readonly("fwd", &ReadAnchors::fwd)
            .def_readonly("rev", &ReadAnchors::rev);

    m.def("syncmer_anchors", &py_syncmer_anchors,
          py::arg("seq"), py::arg("k"), py::arg("s"), py::arg("t"), py::arg("downsample"));

    m.def("read_anchors", &py_read_anchors,
          py::arg("seq"), py::arg("k"), py::arg("s"), py::arg("t"), py::arg("downsample"));

    py::class_<QueryResult>(m, "QueryResult")
            .def(py::init<>())
            .def_readonly("score", &QueryResult::score)
            .def_readonly("window", &QueryResult::window)
            .def_readonly("strand", &QueryResult::strand)
            .def_readonly("n_anchors", &QueryResult::n_anchors);

    py::class_<params_t>(m, "params_t")
            .def(py::init<>())
            .def_readonly("k", &params_t::k)
            .def_readonly("s", &params_t::s)
            .def_readonly("t", &params_t::t)
            .def_readonly("downsample", &params_t::downsample)
            .def_readonly("win", &params_t::win)
            .def_readonly("max_occ_pct", &params_t::max_occ_pct)
            .def_readonly("overlap", &params_t::overlap)
            .def_readonly("low_mem", &params_t::low_mem)
            .def_property_readonly("density", &params_t::density)
            .def("__repr__", &params_t::to_string);

    py::class_<QueryRequest>(m, "QueryRequest")
            .def(py::init<std::string, std::string>(), py::arg("id"), py::arg("seq"))
            .def_readwrite("id", &QueryRequest::id)
            .def_readwrite("seq", &QueryRequest::seq);

    py::class_<QueryResponse>(m, "QueryResponse")
            .def(py::init<std::string, QueryResult>(), py::arg("id"), py::arg("result"))
            .def_readwrite("id", &QueryResponse::id)
            .def_readwrite("result", &QueryResponse::result);

    py::class_<QueryResponseGenerator>(m, "QueryResponseGenerator")
            .def("__iter__", &QueryResponseGenerator::iter)
            .def("__next__", &QueryResponseGenerator::next);

    py::class_<Index>(m, "Index")
            .def(py::init<u4, u4, u4, u4, u4, float, bool, std::string, size_t, size_t, u4>(),
                 py::arg("k") = 15, py::arg("s") = 8, py::arg("t") = 0, py::arg("downsample") = 2,
                 py::arg("win") = 4000, py::arg("max_occ_pct") = 99.9f, py::arg("low_mem") = true,
                 py::arg("tmpdir") = "/tmp", py::arg("batch") = 20'000'000, py::arg("chunk") = 32'000'000,
                 py::arg("overlap") = 2)
            .def("add_record", &Index::add_record, py::arg("name"), py::arg("seq"))
            .def("build", &Index::build, py::arg("sample_buckets") = 16)
            .def("save", &Index::save, py::arg("path"))
            .def("load", &Index::load, py::arg("path"))
            .def("query", &Index::query, py::arg("seq"))
            .def("query_batch", &Index::query_batch, py::arg("seqs"))
            .def("query_stream", &Index::query_stream, py::arg("reads"))
            .def("window_locus", &Index::window_locus, py::arg("wid"))
            .def("nbytes", &Index::nbytes)
            .def_property_readonly("n_entries", &Index::n_entries)
            .def_property_readonly("n_dropped", &Index::n_dropped)
            .def_property_readonly("occ_cutoff", &Index::occ_cutoff)
            .def_property_readonly("n_keys", &Index::n_keys)
            .def_property_readonly("n_windows", &Index::n_windows)
            .def_property_readonly("p", &Index::params)
            .def("__repr__", &Index::params_str);

    py::class_<Coverage>(m, "Coverage")
            .def(py::init<>())
            .def_readonly("n_records", &Coverage::n_records)
            .def_readonly("best_score", &Coverage::best_score)
            .def_readonly("best_window", &Coverage::best_window)
            .def_readonly("strand", &Coverage::strand)
            .def_readonly("n_anchors", &Coverage::n_anchors)
            .def_readonly("records", &Coverage::records)
            .def_readonly("scores", &Coverage::scores)
            .def_readonly("windows", &Coverage::windows)
            .def_readonly("counts", &Coverage::counts)
            .def_readonly("depth_max", &Coverage::depth_max)
            .def_readonly("depth_best", &Coverage::depth_best)
            .def_readonly("repeat_pairs", &Coverage::repeat_pairs)
            .def_readonly("depth_repeat_min", &Coverage::depth_repeat_min)
            .def("__repr__", [](const Coverage &c) {
                char buf[128];
                snprintf(buf, sizeof(buf), "Coverage(n_records=%u, depth_max=%u, best_score=%.3f, strand=%c)",
                         c.n_records, c.depth_max, c.best_score, c.strand);
                return std::string(buf);
            });

    py::class_<DynamicIndex>(m, "DynamicIndex")
            .def(py::init<u4, u4, u4, u4, u4, u4, std::string, size_t, u4, u4, float, u4, bool, size_t, bool, float, u4, u4, bool>(),
                 py::arg("k") = 15, py::arg("s") = 8, py::arg("t") = 0, py::arg("downsample") = 2,
                 py::arg("win") = 4000, py::arg("overlap") = 2, py::arg("variant") = "lsm",
                 py::arg("buffer") = 1 << 20, py::arg("ratio") = 2, py::arg("max_occ") = 0,
                 py::arg("threshold") = 0.15f, py::arg("check_bp") = 360, py::arg("skip_mapped") = true,
                 py::arg("chunk") = 32'000'000, py::arg("counters") = false, py::arg("count_tau") = 0.15f,
                 py::arg("count_mode") = 1, py::arg("min_votes") = 0, py::arg("repeat_aware") = false)
            .def("add_record", &DynamicIndex::add_record, py::arg("name"), py::arg("seq"),
                 py::arg("skip_mapped") = py::none(),
                 "Add a sequence; returns whether it was added. skip_mapped=None uses the index default.")
            .def("query", &DynamicIndex::query, py::arg("seq"))
            .def("query_batch", &DynamicIndex::query_batch, py::arg("seqs"))
            .def("decide", &DynamicIndex::decide, py::arg("seqs"),
                 "query_batch over each sequence's first check_bp bases")
            .def("is_mapped", &DynamicIndex::is_mapped, py::arg("result"))
            .def("coverage", &DynamicIndex::coverage, py::arg("seq"), py::arg("tau") = -1.0f,
                 "Distinct indexed records with a window scoring > tau (default: the index threshold)")
            .def("coverage_batch", &DynamicIndex::coverage_batch, py::arg("seqs"), py::arg("tau") = -1.0f)
            .def("decide_coverage", &DynamicIndex::decide_coverage, py::arg("seqs"), py::arg("tau") = -1.0f,
                 "coverage_batch over each sequence's first check_bp bases")
            .def("record_name", [](const DynamicIndex &d, u4 r) { return d.ix.record_name(r); }, py::arg("record"))
            .def("window_count", [](const DynamicIndex &d, u8 w) { return d.ix.window_count(w); }, py::arg("window"))
            .def_property_readonly("count_s", [](const DynamicIndex &d) { return d.ix.count_s; })
            .def("repeat_partners", [](const DynamicIndex &d, u4 r) { return d.ix.repeat_partners(r); }, py::arg("record"))
            .def_property_readonly("n_repeat_matches", [](const DynamicIndex &d) { return d.ix.n_repeat_matches; })
            .def("query_stream", &DynamicIndex::query_stream, py::arg("reads"))
            .def("window_locus", &DynamicIndex::window_locus, py::arg("wid"))
            .def("nbytes", [](const DynamicIndex &d) { return d.ix.nbytes(); })
            .def_property_readonly("n_records", [](const DynamicIndex &d) { return d.ix.n_records(); })
            .def_property_readonly("n_windows", [](const DynamicIndex &d) { return d.ix.n_windows(); })
            .def_property_readonly("n_entries", [](const DynamicIndex &d) { return d.ix.n_entries(); })
            .def_property_readonly("n_runs", [](const DynamicIndex &d) { return d.ix.n_runs(); })
            .def_property_readonly("run_sizes", [](const DynamicIndex &d) { return d.ix.run_sizes(); })
            .def_property_readonly("buffer_size", [](const DynamicIndex &d) { return d.ix.buffer_size(); })
            .def_property_readonly("n_blocked", [](const DynamicIndex &d) { return d.ix.n_blocked(); })
            .def_property_readonly("n_flushes", [](const DynamicIndex &d) { return d.ix.n_flushes; })
            .def_property_readonly("n_merges", [](const DynamicIndex &d) { return d.ix.n_merges; })
            .def_property_readonly("worst_flush_s", [](const DynamicIndex &d) { return d.ix.worst_flush_s; })
            .def_property_readonly("threshold", [](const DynamicIndex &d) { return d.ix.dp.threshold; })
            .def_property_readonly("check_bp", [](const DynamicIndex &d) { return d.ix.dp.check_bp; })
            .def_property_readonly("p", [](const DynamicIndex &d) { return d.ix.p; })
            .def("__repr__", &DynamicIndex::repr);
}
