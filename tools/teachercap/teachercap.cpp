// teachercap: teacher probabilities for distillation (phase 2).
//
// Reads groups of token sequences: one prefix (the privileged context, e.g. system + user message with the docs)
// followed by one or more continuations (the training texts). For every continuation token it saves the teacher's
// log-probability of that token and the teacher's top-K tokens with their log-probabilities (log-softmax over the
// full vocabulary, in float32). The prefix is processed once per group; the continuations then read it through
// llama_memory_seq_cp (shared KV cells and a copy of the short-conv state), so a group of 3 texts costs one prefix.
// --noshare re-processes prefix + text for every text, the reference path for checking the shared one.
//
// Only llama.h / ggml-backend.h are used (no llama.cpp "common"), so it builds in seconds against the official
// llama.cpp release libraries (Kaggle) as well as against a source checkout (CMakeLists.txt here).
// Written for this project; llama.cpp (MIT) is used as a library.
//
// usage: teachercap -m MODEL.gguf -i INPUT.txt -o OUTPREFIX [options]
//   -c N        context size (default 16384)       -b N   batch size (default = context size)
//   -ub N       micro-batch size (default 512)     -t N   CPU threads (default 4)
//   -ngl N      layers on GPU (default 999)        -ts A,B,...  tensor split
//   -ot PAT=DEV tensor override (repeatable), DEV is a backend device name such as CUDA0 or CPU
//   -fa on|off|auto (default auto)                 -ctk / -ctv TYPE  KV cache type (f16, q8_0, f32; default f16)
//   -k N        top-K (default 32)                 -par N  texts decoded together (default 1)
//   --noshare   process prefix + text per text     --cpu   hide every GPU (no devices)
//   --deadline S  stop cleanly after S seconds (between groups)
//   --limit N   process at most N groups          --lora FILE  a LoRA adapter GGUF at scale 1
//
// input (text): a line "G <group-id>", then one line of prefix token ids; then for each text a line "T <text-id>"
//   and one line of token ids. Ids are separated by spaces. Groups follow each other.
// output (appended, so a run can resume; groups already in OUT.index.txt are skipped):
//   OUT.rec.bin    per target token, a record of (1 + 2K) 4-byte words: float target_logprob, int32 ids[K],
//                  float logprobs[K] (descending). Target token j of a text is predicted at the position before it.
//   OUT.index.txt  one line per text: group-id text-id record-offset n-records sum-target-logprob
//   OUT.log.txt    progress lines (tokens, seconds)
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

struct text_item { std::string id; std::vector<llama_token> toks; };
struct group_item { std::string id; std::vector<llama_token> prefix; std::vector<text_item> texts; };

static std::vector<llama_token> parse_ids(const std::string & line) {
    std::vector<llama_token> v;
    std::stringstream ss(line);
    long x;
    while (ss >> x) v.push_back((llama_token) x);
    return v;
}

static bool read_groups(const char * path, std::vector<group_item> & out) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (line[0] == 'G' && line.size() > 2) {
            group_item g; g.id = line.substr(2);
            if (!std::getline(in, line)) return false;
            g.prefix = parse_ids(line);
            out.push_back(std::move(g));
        } else if (line[0] == 'T' && line.size() > 2 && !out.empty()) {
            text_item t; t.id = line.substr(2);
            if (!std::getline(in, line)) return false;
            t.toks = parse_ids(line);
            out.back().texts.push_back(std::move(t));
        } else {
            fprintf(stderr, "teachercap: bad input line: %.60s\n", line.c_str());
            return false;
        }
    }
    return true;
}

static ggml_type parse_type(const std::string & s) {
    if (s == "f32") return GGML_TYPE_F32;
    if (s == "f16") return GGML_TYPE_F16;
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    fprintf(stderr, "teachercap: unknown cache type %s\n", s.c_str());
    exit(1);
}

// log-softmax of one logits row: target logprob and the top-K (descending)
static void row_topk(const float * lg, int n_vocab, int k, llama_token target, float * rec) {
    float mx = lg[0];
    for (int i = 1; i < n_vocab; ++i) mx = lg[i] > mx ? lg[i] : mx;
    double s = 0.0;
    for (int i = 0; i < n_vocab; ++i) s += std::exp((double) (lg[i] - mx));
    const float lse = mx + (float) std::log(s);
    // min-heap of (value, id) of size k
    std::vector<std::pair<float, int>> h;
    h.reserve(k + 1);
    auto cmp = [](const std::pair<float, int> & a, const std::pair<float, int> & b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    for (int i = 0; i < n_vocab; ++i) {
        if ((int) h.size() < k) { h.emplace_back(lg[i], i); std::push_heap(h.begin(), h.end(), cmp); }
        else if (lg[i] > h.front().first) {
            std::pop_heap(h.begin(), h.end(), cmp); h.back() = {lg[i], i}; std::push_heap(h.begin(), h.end(), cmp);
        }
    }
    std::sort_heap(h.begin(), h.end(), cmp);   // ascending under cmp = descending values
    rec[0] = lg[target] - lse;
    int32_t * ids = (int32_t *) (rec + 1);
    float * lps = rec + 1 + k;
    for (int j = 0; j < k; ++j) { ids[j] = h[j].second; lps[j] = h[j].first - lse; }
}

static void rows_topk(const std::vector<const float *> & rows, const std::vector<llama_token> & targets, int n_vocab,
                      int k, int n_threads, std::vector<float> & recs) {
    const size_t n = rows.size(), w = 1 + 2 * (size_t) k;
    recs.assign(n * w, 0.0f);
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (size_t i; (i = next.fetch_add(1)) < n;) row_topk(rows[i], n_vocab, k, targets[i], recs.data() + i * w);
    };
    std::vector<std::thread> th;
    for (int t = 0; t < std::max(1, n_threads); ++t) th.emplace_back(work);
    for (auto & t : th) t.join();
}

struct batch_entry { llama_token tok; llama_pos pos; llama_seq_id seq; bool out; };

static int decode(llama_context * ctx, llama_batch_ext * b, const std::vector<batch_entry> & es) {
    llama_batch_ext_clear(b);
    for (const auto & e : es) {
        const int32_t idx = llama_batch_ext_add_token(b, e.seq, e.tok);
        if (idx < 0) { fprintf(stderr, "teachercap: batch add failed (%d)\n", idx); return -100; }
        llama_batch_ext_set_pos(b, idx, &e.pos);
        if (e.out) llama_batch_ext_set_output_logits(b, idx, true);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    std::string model, input, out, ts, fa = "auto", ctk = "f16", ctv = "f16", lora;
    std::vector<std::string> ots;
    int n_ctx = 16384, n_batch = 0, n_ubatch = 512, n_threads = 4, ngl = 999, K = 32, par = 1;
    long limit = -1;
    double deadline = -1;
    bool share = true, cpu = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "teachercap: missing value for %s\n", a.c_str()); exit(1); }
            return argv[++i];
        };
        if (a == "-m") model = next();
        else if (a == "-i") input = next();
        else if (a == "-o") out = next();
        else if (a == "-c") n_ctx = std::stoi(next());
        else if (a == "-b") n_batch = std::stoi(next());
        else if (a == "-ub") n_ubatch = std::stoi(next());
        else if (a == "-t") n_threads = std::stoi(next());
        else if (a == "-ngl") ngl = std::stoi(next());
        else if (a == "-ts") ts = next();
        else if (a == "-ot") ots.push_back(next());
        else if (a == "-fa") fa = next();
        else if (a == "-ctk") ctk = next();
        else if (a == "-ctv") ctv = next();
        else if (a == "-k") K = std::stoi(next());
        else if (a == "-par") par = std::stoi(next());
        else if (a == "--noshare") share = false;
        else if (a == "--cpu") cpu = true;
        else if (a == "--deadline") deadline = std::stod(next());
        else if (a == "--limit") limit = std::stol(next());
        else if (a == "--lora") lora = next();
        else { fprintf(stderr, "teachercap: unknown argument %s\n", a.c_str()); return 1; }
    }
    if (model.empty() || input.empty() || out.empty()) { fprintf(stderr, "usage: see the head of teachercap.cpp\n"); return 1; }
    if (n_batch <= 0) n_batch = n_ctx;
    if (par < 1) par = 1;
    if (!share) par = 1;
    auto t0 = std::chrono::steady_clock::now();
    auto secs = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    std::vector<group_item> groups;
    if (!read_groups(input.c_str(), groups)) { fprintf(stderr, "teachercap: cannot read %s\n", input.c_str()); return 1; }

    // resume: skip groups already in the index (a group is written to the index only when all its texts are done)
    std::set<std::string> done;
    long long rec_off = 0;
    {
        std::ifstream idx(out + ".index.txt");
        std::string g, t; long long off, n; double s;
        while (idx >> g >> t >> off >> n >> s) { done.insert(g); rec_off = std::max(rec_off, off + n); }
    }
    {   // cut the record file back to the last indexed record (a run stopped mid-group leaves extra records)
        FILE * f = fopen((out + ".rec.bin").c_str(), "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            const long long have = ftell(f) / (long long) ((1 + 2 * K) * 4);
            fclose(f);
            if (have != rec_off) {
                fprintf(stderr, "teachercap: record file has %lld records, index says %lld; truncating\n", have, rec_off);
                std::vector<char> buf((size_t) rec_off * (1 + 2 * K) * 4);
                f = fopen((out + ".rec.bin").c_str(), "rb");
                if (fread(buf.data(), 1, buf.size(), f) != buf.size()) { fprintf(stderr, "short read\n"); return 1; }
                fclose(f);
                f = fopen((out + ".rec.bin").c_str(), "wb");
                fwrite(buf.data(), 1, buf.size(), f);
                fclose(f);
            }
        }
    }

    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = cpu ? 0 : ngl;
    std::vector<ggml_backend_dev_t> no_devs = {nullptr};
    if (cpu) mp.devices = no_devs.data();
    std::vector<float> split(llama_max_devices(), 0.0f);
    if (!ts.empty()) {
        std::stringstream ss(ts); std::string x; size_t j = 0;
        while (std::getline(ss, x, ',') && j < split.size()) split[j++] = std::stof(x);
        mp.tensor_split = split.data();
    }
    std::vector<std::string> ot_pat;
    std::vector<llama_model_tensor_buft_override> ot;
    ot_pat.reserve(ots.size());
    for (const auto & s : ots) {
        const size_t eq = s.rfind('=');
        if (eq == std::string::npos) { fprintf(stderr, "teachercap: bad -ot %s\n", s.c_str()); return 1; }
        const std::string dev = s.substr(eq + 1);
        ggml_backend_dev_t d = ggml_backend_dev_by_name(dev.c_str());
        if (!d) { fprintf(stderr, "teachercap: unknown device %s\n", dev.c_str()); return 1; }
        ot_pat.push_back(s.substr(0, eq));
        ot.push_back({ot_pat.back().c_str(), ggml_backend_dev_buffer_type(d)});
    }
    if (!ot.empty()) { ot.push_back({nullptr, nullptr}); mp.tensor_buft_overrides = ot.data(); }

    llama_model * mdl = llama_model_load_from_file(model.c_str(), mp);
    if (!mdl) { fprintf(stderr, "teachercap: model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(mdl);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_ubatch;
    cp.n_seq_max = share ? par + 1 : 1;
    cp.kv_unified = true;
    cp.swa_full = true;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.flash_attn_type = fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : fa == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                                                                  : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.type_k = parse_type(ctk);
    cp.type_v = parse_type(ctv);
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(mdl, cp);
    if (!ctx) { fprintf(stderr, "teachercap: context init failed\n"); return 1; }
    if (!lora.empty()) {   // a LoRA adapter at scale 1 (as llama-server --lora)
        llama_adapter_lora * ad = llama_adapter_lora_init(mdl, lora.c_str());
        if (!ad) { fprintf(stderr, "teachercap: cannot load LoRA %s\n", lora.c_str()); return 1; }
        float scale = 1.0f;
        if (llama_set_adapters_lora(ctx, &ad, 1, &scale) != 0) { fprintf(stderr, "teachercap: cannot set LoRA\n"); return 1; }
    }
    llama_memory_t mem = llama_get_memory(ctx);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    FILE * frec = fopen((out + ".rec.bin").c_str(), "ab");
    FILE * fidx = fopen((out + ".index.txt").c_str(), "a");
    FILE * flog = fopen((out + ".log.txt").c_str(), "a");
    if (!frec || !fidx || !flog) { fprintf(stderr, "teachercap: cannot open output files\n"); return 1; }
    const double t_load = secs();
    t0 = std::chrono::steady_clock::now();   // throughput and the deadline count from here (after the model load)
    fprintf(flog, "load_seconds %.1f\n", t_load);
    fprintf(flog, "start groups=%zu done=%zu share=%d par=%d n_ctx=%d n_ubatch=%d n_vocab=%d k=%d\n", groups.size(),
            done.size(), (int) share, par, n_ctx, n_ubatch, n_vocab, K);
    fflush(flog);

    const size_t W = 1 + 2 * (size_t) K;
    long n_groups = 0;
    long long tok_proc = 0, tok_tgt = 0;
    std::vector<float> recs;
    std::vector<float> prefix_last(n_vocab);
    double t_dec_prefix = 0.0, t_dec_text = 0.0, t_topk = 0.0;
    int rc_all = 0;
    for (const auto & g : groups) {
        if (done.count(g.id)) continue;
        if (limit >= 0 && n_groups >= limit) break;
        if (deadline > 0 && secs() > deadline) { fprintf(flog, "deadline reached\n"); break; }
        const llama_pos P = (llama_pos) g.prefix.size();
        if (P < 1) { fprintf(stderr, "teachercap: empty prefix in %s\n", g.id.c_str()); return 1; }
        {   // cells needed: the prefix plus the longest run of `par` texts held at the same time (conservative)
            std::vector<size_t> lens;
            for (const auto & t : g.texts) lens.push_back(t.toks.size());
            std::sort(lens.rbegin(), lens.rend());
            size_t need = (size_t) P;
            for (size_t q = 0; q < lens.size() && q < (size_t) par; ++q) need += lens[q];
            if (need > (size_t) n_ctx) {
                fprintf(stderr, "teachercap: group %s needs %zu cells, -c is %d\n", g.id.c_str(), need, n_ctx);
                return 1;
            }
            for (const auto & t : g.texts) {
                if (t.toks.empty()) { fprintf(stderr, "teachercap: empty text in %s\n", g.id.c_str()); return 1; }
            }
        }
        // per text: records and the target logprob sum, written when the group is complete
        std::vector<std::vector<float>> text_recs(g.texts.size());
        std::vector<batch_entry> es;
        auto run_prefix = [&](llama_seq_id seq) -> int {
            es.clear();
            for (llama_pos j = 0; j < P; ++j) es.push_back({g.prefix[j], j, seq, j == P - 1});
            const double td = secs();
            const int rc = decode(ctx, batch, es);
            if (rc) return rc;
            const float * lg = llama_get_logits_ith(ctx, P - 1);
            t_dec_prefix += secs() - td;
            if (!lg) return -101;
            std::memcpy(prefix_last.data(), lg, sizeof(float) * n_vocab);
            tok_proc += P;
            return 0;
        };
        // decode texts [a, a + m) on seqs 1..m (share) or seq 0 after its own prefix (noshare)
        auto run_texts = [&](size_t a, size_t m) -> int {
            es.clear();
            std::vector<std::pair<size_t, int>> first_idx;   // (text, batch index of its first token)
            for (size_t q = 0; q < m; ++q) {
                const auto & t = g.texts[a + q];
                const llama_seq_id seq = share ? (llama_seq_id) (q + 1) : 0;
                first_idx.emplace_back(a + q, (int) es.size());
                // tokens t[0..n-2] are inputs; t[n-1] is only a target
                for (size_t j = 0; j + 1 < t.toks.size(); ++j) es.push_back({t.toks[j], P + (llama_pos) j, seq, true});
            }
            if (!es.empty()) {
                const double td = secs();
                const int rc = decode(ctx, batch, es);
                if (rc) return rc;
                llama_get_logits_ith(ctx, 0);   // waits for the decode to finish (timing)
                t_dec_text += secs() - td;
                tok_proc += (long long) es.size();
            }
            for (const auto & fi : first_idx) {
                const auto & t = g.texts[fi.first];
                std::vector<const float *> rows;
                std::vector<llama_token> tg;
                rows.push_back(prefix_last.data());
                tg.push_back(t.toks[0]);
                for (size_t j = 0; j + 1 < t.toks.size(); ++j) {
                    const float * lg = llama_get_logits_ith(ctx, fi.second + (int) j);
                    if (!lg) return -102;
                    rows.push_back(lg);
                    tg.push_back(t.toks[j + 1]);
                }
                const double tk = secs();
                rows_topk(rows, tg, n_vocab, K, n_threads, text_recs[fi.first]);
                t_topk += secs() - tk;
                tok_tgt += (long long) rows.size();
            }
            return 0;
        };
        int rc = 0;
        if (share) {
            llama_memory_clear(mem, true);
            rc = run_prefix(0);
            for (size_t a = 0; !rc && a < g.texts.size(); a += par) {
                const size_t m = std::min((size_t) par, g.texts.size() - a);
                for (size_t q = 0; q < m; ++q) llama_memory_seq_cp(mem, 0, (llama_seq_id) (q + 1), -1, -1);
                rc = run_texts(a, m);
                for (size_t q = 0; q < m; ++q) llama_memory_seq_rm(mem, (llama_seq_id) (q + 1), -1, -1);
            }
        } else {
            for (size_t a = 0; !rc && a < g.texts.size(); ++a) {
                llama_memory_clear(mem, true);
                rc = run_prefix(0);
                if (!rc) rc = run_texts(a, 1);
            }
        }
        if (rc) { fprintf(stderr, "teachercap: decode failed in group %s (%d)\n", g.id.c_str(), rc); rc_all = 1; break; }
        for (size_t q = 0; q < g.texts.size(); ++q) {
            const auto & r = text_recs[q];
            const long long n = (long long) (r.size() / W);
            double s = 0.0;
            for (long long j = 0; j < n; ++j) s += r[j * W];
            fwrite(r.data(), sizeof(float), r.size(), frec);
            fprintf(fidx, "%s %s %lld %lld %.6f\n", g.id.c_str(), g.texts[q].id.c_str(), rec_off, n, s);
            rec_off += n;
        }
        fflush(frec);
        fflush(fidx);
        ++n_groups;
        if (n_groups % 10 == 0) {
            fprintf(flog, "groups %ld tokens_processed %lld targets %lld seconds %.1f tok/s %.1f\n", n_groups, tok_proc,
                    tok_tgt, secs(), tok_proc / std::max(secs(), 1e-9));
            fflush(flog);
        }
    }
    fprintf(flog, "timing prefix_decode_s %.1f text_decode_s %.1f topk_s %.1f\n", t_dec_prefix, t_dec_text, t_topk);
    fprintf(flog, "end groups %ld tokens_processed %lld targets %lld seconds %.1f rc %d\n", n_groups, tok_proc, tok_tgt,
            secs(), rc_all);
    fclose(flog);
    fclose(fidx);
    fclose(frec);
    fprintf(stderr, "teachercap: %ld groups, %lld tokens processed, %lld targets, %.1f s\n", n_groups, tok_proc, tok_tgt,
            secs());
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(mdl);
    llama_backend_free();
    return rc_all;
}
