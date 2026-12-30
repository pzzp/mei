#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <omp.h>
#include <sstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
static double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}
static void silent_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) std::fprintf(stderr, "%s", text);
}
static double get_rss_mb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0; iss >> kb;
            return kb / 1024.0;
        }
    }
    return -1.0;
}
static long get_vram_mb() {
    FILE * p = popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!p) return -1;
    long v = -1;
    if (std::fscanf(p, "%ld", &v) != 1) v = -1;
    pclose(p);
    return v;
}
static std::vector<llama_token> tokenize(const llama_vocab * v, const std::string & s) {
    int32_t cap = static_cast<int32_t>(s.size()) + 16;
    std::vector<llama_token> o(cap);
    int32_t n = llama_tokenize(v, s.c_str(), static_cast<int32_t>(s.size()), o.data(), cap, false, false);
    if (n < 0) {
        o.resize(-n);
        n = llama_tokenize(v, s.c_str(), static_cast<int32_t>(s.size()), o.data(), -n, false, false);
    }
    o.resize(std::max(0, n));
    return o;
}
static double lse_fast(const float * x, int32_t n) {
    float m = x[0];
    #pragma omp parallel for reduction(max:m) num_threads(4) if(n > 20000)
    for (int32_t i = 0; i < n; ++i) if (x[i] > m) m = x[i];
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) num_threads(4) if(n > 20000)
    for (int32_t i = 0; i < n; ++i) {
        float d = x[i] - m;
        if (d > -20.0f) s += std::exp(d);
    }
    return static_cast<double>(m) + std::log(s);
}
static double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1)))];
}

static int32_t decode_seq(llama_context * ctx, llama_batch_ext * batch,
                          llama_seq_id sid, const std::vector<llama_token> & toks,
                          llama_pos start_pos, bool all_logits) {
    llama_batch_ext_clear(batch);
    int32_t li = -1;
    for (size_t i = 0; i < toks.size(); ++i) {
        int32_t idx = llama_batch_ext_add_token(batch, sid, toks[i]);
        llama_pos pos = start_pos + static_cast<llama_pos>(i);
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, all_logits || (i + 1 == toks.size()));
        li = idx;
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return -1;
    llama_synchronize(ctx);
    return li;
}

// Optimized Trie-Collapsed Prefix-Shared Scorer:
// - Compresses any shared linear prefix (LCP) into ONE multi-token forward pass (skipping
//   intermediate LCP logits if score_lcp_constant=false for pure ranking!).
// - Evaluates branching internal Trie nodes level-by-level in batched llama_process calls.
// - Leaf tokens are scored with 0 forwards from their parent's cached logits!
// - Works on Transformers, LFM2, AND RWKV-7 (uses whole-seq copy (-1, -1)).
struct TrieNode {
    llama_token tok = -1;
    int parent = -1;
    int depth = 0;
    std::map<llama_token, int> children;
    std::vector<size_t> end_cands;
    llama_seq_id seq_id = -1;
    double cum_logp = 0.0;
};

static std::pair<std::vector<double>, int> score_trie(
    llama_context * ctx, llama_batch_ext * batch, int32_t nv,
    llama_pos prefix_len, const float * root_lg, double root_lz,
    const std::vector<std::vector<llama_token>> & cands,
    bool skip_lcp_inner_logits = true)
{
    const size_t K = cands.size();
    std::vector<double> scores(K, -1e9);
    if (K == 0) return {scores, 0};

    // Compress common linear prefix across ALL candidates into one fast multi-token forward!
    size_t lcp = 0;
    if (K >= 2) {
        size_t min_len = cands[0].size();
        for (const auto & c : cands) min_len = std::min(min_len, c.size());
        while (lcp < min_len) {
            llama_token t = cands[0][lcp];
            bool same = true;
            for (size_t k = 1; k < K; ++k) if (cands[k][lcp] != t) { same = false; break; }
            if (!same) break;
            ++lcp;
        }
        // Only treat as pure internal LCP if every candidate has >= lcp+1 tokens
        bool all_longer = true;
        for (const auto & c : cands) if (c.size() <= lcp) { all_longer = false; break; }
        if (!all_longer && lcp > 0) --lcp;
    }

    auto mem = llama_get_memory(ctx);
    int total_decoded = 0;
    std::vector<llama_seq_id> used_sids;

    llama_seq_id base_sid = 0;
    llama_pos base_len = prefix_len;
    std::vector<float> lcp_lg;
    const float * cur_lg = root_lg;
    double cur_lz = root_lz;
    double lcp_bonus = 0.0;
    llama_seq_id next_sid = 1;

    if (lcp > 0) {
        llama_seq_id sid = next_sid++;
        llama_memory_seq_rm(mem, sid, -1, -1);
        llama_memory_seq_cp(mem, 0, sid, -1, -1);
        used_sids.push_back(sid);

        llama_batch_ext_clear(batch);
        std::vector<int32_t> idxs;
        for (size_t i = 0; i < lcp; ++i) {
            int32_t bidx = llama_batch_ext_add_token(batch, sid, cands[0][i]);
            llama_pos pos = prefix_len + static_cast<llama_pos>(i);
            llama_batch_ext_set_pos(batch, bidx, &pos);
            bool need = (!skip_lcp_inner_logits) || (i + 1 == lcp);
            llama_batch_ext_set_output_logits(batch, bidx, need);
            idxs.push_back(bidx);
            ++total_decoded;
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            for (auto s : used_sids) llama_memory_seq_rm(mem, s, -1, -1);
            return {scores, total_decoded};
        }
        llama_synchronize(ctx);
        if (!skip_lcp_inner_logits) {
            lcp_bonus = static_cast<double>(root_lg[cands[0][0]]) - root_lz;
            for (size_t i = 0; i + 1 < lcp; ++i) {
                const float * lg = llama_get_logits_ith(ctx, idxs[i]);
                lcp_bonus += static_cast<double>(lg[cands[0][i + 1]]) - lse_fast(lg, nv);
            }
        }
        const float * end_lg = llama_get_logits_ith(ctx, idxs.back());
        lcp_lg.assign(end_lg, end_lg + nv);
        cur_lg = lcp_lg.data();
        cur_lz = lse_fast(cur_lg, nv);
        base_sid = sid;
        base_len = prefix_len + static_cast<llama_pos>(lcp);
    }

    // Build Trie on suffixes cands[k][lcp..]
    std::vector<TrieNode> nodes(1);
    nodes[0].seq_id = base_sid;
    nodes[0].cum_logp = lcp_bonus;
    int max_depth = 0;
    for (size_t k = 0; k < K; ++k) {
        int cur = 0;
        for (size_t j = lcp; j < cands[k].size(); ++j) {
            llama_token tk = cands[k][j];
            auto it = nodes[cur].children.find(tk);
            if (it == nodes[cur].children.end()) {
                int nid = static_cast<int>(nodes.size());
                nodes[cur].children[tk] = nid;
                TrieNode nd;
                nd.tok = tk;
                nd.parent = cur;
                nd.depth = static_cast<int>(j - lcp) + 1;
                nodes.push_back(nd);
                cur = nid;
            } else {
                cur = it->second;
            }
            max_depth = std::max(max_depth, nodes[cur].depth);
        }
        nodes[cur].end_cands.push_back(k);
    }

    // Depth 1 from cur_lg (0 forward!)
    for (auto & [tk, nid] : nodes[0].children) {
        nodes[nid].cum_logp = nodes[0].cum_logp + (static_cast<double>(cur_lg[tk]) - cur_lz);
        for (size_t k : nodes[nid].end_cands) scores[k] = nodes[nid].cum_logp;
    }

    // BFS level-by-level for internal nodes (depth 1 .. max_depth - 1)
    for (int d = 1; d < max_depth; ++d) {
        std::vector<int> level_internal;
        for (int nid = 1; nid < static_cast<int>(nodes.size()); ++nid) {
            if (nodes[nid].depth == d && !nodes[nid].children.empty()) {
                level_internal.push_back(nid);
            }
        }
        if (level_internal.empty()) break;

        llama_batch_ext_clear(batch);
        std::vector<int32_t> batch_idxs;
        for (int nid : level_internal) {
            int p = nodes[nid].parent;
            llama_seq_id psid = nodes[p].seq_id;
            // Count how many children of p are internal; if 1 and psid != base_sid (and != 0), reuse psid!
            int p_int_children = 0;
            for (auto & [_, cid] : nodes[p].children) if (!nodes[cid].children.empty()) ++p_int_children;
            llama_seq_id sid;
            if (p_int_children == 1 && psid != 0 && psid != base_sid) {
                sid = psid;
            } else {
                sid = next_sid++;
                llama_memory_seq_rm(mem, sid, -1, -1);
                llama_memory_seq_cp(mem, psid, sid, -1, -1);
                used_sids.push_back(sid);
            }
            nodes[nid].seq_id = sid;

            int32_t bidx = llama_batch_ext_add_token(batch, sid, nodes[nid].tok);
            llama_pos pos = base_len + (d - 1);
            llama_batch_ext_set_pos(batch, bidx, &pos);
            llama_batch_ext_set_output_logits(batch, bidx, true);
            batch_idxs.push_back(bidx);
            ++total_decoded;
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) break;
        llama_synchronize(ctx);

        for (size_t i = 0; i < level_internal.size(); ++i) {
            int nid = level_internal[i];
            const float * lg = llama_get_logits_ith(ctx, batch_idxs[i]);
            double lz = lse_fast(lg, nv);
            for (auto & [ctk, cnid] : nodes[nid].children) {
                nodes[cnid].cum_logp = nodes[nid].cum_logp + (static_cast<double>(lg[ctk]) - lz);
                for (size_t k : nodes[cnid].end_cands) scores[k] = nodes[cnid].cum_logp;
            }
        }
    }

    for (auto sid : used_sids) llama_memory_seq_rm(mem, sid, -1, -1);
    return {scores, total_decoded};
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.gguf> [--gpu 0|99] [--threads 4] [--top3000 <file>] [--json <out.json>] [--verbose]\n", argv[0]);
        return 1;
    }
    std::string model_path = argv[1];
    int32_t n_gpu = 0;
    int32_t n_threads = 4;
    std::string top3000_path;
    std::string json_out;
    bool verbose = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--gpu" && i + 1 < argc) n_gpu = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) n_threads = std::atoi(argv[++i]);
        else if (a == "--top3000" && i + 1 < argc) top3000_path = argv[++i];
        else if (a == "--json" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--verbose") verbose = true;
    }

    llama_log_set(silent_log, nullptr);
    llama_backend_init();

    double rss0 = get_rss_mb();
    long vram0 = get_vram_mb();
    auto t0 = Clock::now();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::fprintf(stderr, "LOAD_FAILED: %s\n", model_path.c_str()); return 2; }

    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 256;
    cp.n_ubatch = 256;
    cp.n_seq_max = 32;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.kv_unified = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.offload_kqv = (n_gpu > 0);
    cp.op_offload = (n_gpu > 0);
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); return 3; }

    double load_ms = ms_since(t0);
    double rss1 = get_rss_mb();
    long vram1 = get_vram_mb();

    const auto * vocab = llama_model_get_vocab(model);
    int32_t nv = llama_vocab_n_tokens(vocab);
    llama_token bos = llama_vocab_bos(vocab);
    llama_token eos = llama_vocab_eos(vocab);
    // RWKV-7 World uses token 0 (<|endoftext|>) as start token; Qwen3/Gemma3/Mei use bos
    llama_token start_tok = (llama_model_is_recurrent(model)) ? 0 : ((bos >= 0) ? bos : (eos >= 0 ? eos : 0));

    auto * batch = llama_batch_ext_init(ctx);
    auto mem = llama_get_memory(ctx);

    // Optional Top-3000 Hanzi single-token check
    int cov3000 = -1;
    if (!top3000_path.empty()) {
        std::ifstream tf(top3000_path);
        std::string ch;
        cov3000 = 0;
        int seen = 0;
        while (std::getline(tf, ch) && seen < 3000) {
            if (ch.empty()) continue;
            ++seen;
            if (tokenize(vocab, ch).size() == 1) ++cov3000;
        }
    }

    auto eval_ctx_case = [&](const std::string & prefix, const std::vector<std::string> & cands) {
        llama_memory_clear(mem, true);
        std::vector<llama_token> toks = {start_tok};
        if (!prefix.empty()) {
            auto b = tokenize(vocab, prefix);
            toks.insert(toks.end(), b.begin(), b.end());
        }
        int32_t li = decode_seq(ctx, batch, 0, toks, 0, false);
        const float * raw = llama_get_logits_ith(ctx, li);
        std::vector<float> lg(raw, raw + nv);
        double lz = lse_fast(lg.data(), nv);

        std::vector<std::vector<llama_token>> tcs;
        for (const auto & c : cands) tcs.push_back(tokenize(vocab, c));
        auto [sc, ntok] = score_trie(ctx, batch, nv, static_cast<llama_pos>(toks.size()), lg.data(), lz, tcs, true);
        std::vector<size_t> ord(cands.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return sc[a] > sc[b]; });
        return std::make_tuple(ord, sc, ntok);
    };

    std::vector<std::string> m_pool = {"吗","每","没","名","买","卖","米","美","满","某","门","面","马","明","目"};
    std::vector<std::string> n_pool = {"呢","你","能","那","年","内","难","拿"};
    std::vector<std::string> b_pool = {"吧","不","把","被","比","别","本","白"};

    // Suite A: 20 Single-Char Context Cases (15 Interrog+Part incl. 7 hard 3g-miss + 5 Ctrl)
    struct Case { std::string ctx; std::string exp; std::vector<std::string> cands; bool special; };
    std::vector<Case> suite_a = {
        {"有办法改进", "吗", m_pool, true},
        {"我经常打疑问句，最后输入一个字，有办法改进", "吗", m_pool, true},
        {"你明天去", "吗", m_pool, false},
        {"今天会下雨", "吗", m_pool, true},
        {"这个方案的延迟能压到一毫秒以内", "吗", m_pool, true},
        {"我觉得这样做真的", "吗", m_pool, false},
        {"这样行", "吗", m_pool, false},
        {"这个问题你能帮我看看", "吗", m_pool, false},
        {"最近工作还顺利", "吗", m_pool, false},
        {"这个输入法真的好用", "吗", m_pool, false},
        {"那我们明天怎么办", "呢", n_pool, false},
        {"为什么我今天编译了这么久还没好", "呢", n_pool, true},
        {"那我们就先这样", "吧", b_pool, false},
        {"这个功能我们先放到下个版本再做", "吧", b_pool, true},
        {"这个模型在纯CPU上能跑起来", "吗", m_pool, true},
        // 5 Controls (index 15..19)
        {"我明天去超市", "买", m_pool, false},
        {"他今天", "没", m_pool, false},
        {"我们公司", "每", m_pool, false},
        {"这件衣服很", "美", m_pool, false},
        {"请帮我把这扇", "门", m_pool, false},
    };
    int a_interrog = 0, a_hard7 = 0, a_ctrl = 0;
    for (size_t i = 0; i < suite_a.size(); ++i) {
        const auto & tc = suite_a[i];
        auto [ord, sc, _] = eval_ctx_case(tc.ctx, tc.cands);
        std::string got = tc.cands[ord[0]];
        bool hit = (got == tc.exp) || (tc.ctx == "我们公司" && got != "吗");
        if (i < 15) {
            if (got == tc.exp) { ++a_interrog; if (tc.special) ++a_hard7; }
        } else {
            if (hit) ++a_ctrl;
        }
        if (verbose) std::printf("  [A%02zu] %-36s exp=%s got=%s%s (2:%s)\n", i, tc.ctx.c_str(), tc.exp.c_str(), got.c_str(), hit?"OK":"!!", tc.cands[ord[1]].c_str());
    }

    // Suite B: 12 Full-Sentence Reranks (incl. ALL 4 mei-cli eval misses at index 6..9)
    std::vector<Case> suite_b = {
        {"", "有办法改吗", {"有办法改吗", "有办法改名", "有办法该买", "有办法改买"}, false},
        {"", "你明天去吗", {"你明天去吗", "你明天去买", "你明天去卖", "你明天去每"}, false},
        {"", "今天会下雨吗", {"今天会下雨吗", "今天会下雨没", "今天会下雨买", "今天会下雨每"}, false},
        {"", "真的吗", {"真的吗", "真的没", "真的美", "真的买"}, false},
        {"", "去超市买", {"去超市买", "去超市吗", "去超市卖", "去超市门"}, false},
        {"", "他今天没", {"他今天没", "他今天买", "他今天吗", "他今天明"}, false},
        {"", "我已经完成了这个任务", {"我已经完成了这个任务", "我已经完成了这个人物"}, true},
        {"", "苍茫的天涯是我的爱", {"苍茫的天涯是我的爱", "苍茫的填鸭式我的爱"}, true},
        {"", "祝你工作顺利身体健康", {"祝你工作顺利身体健康", "助你工作顺利身体健康"}, true},
        {"", "用rust写一个输入法", {"用rust写一个输入法", "用Rust写一个输入法", "用rust协议个输入法"}, true},
        {"", "这个bug怎么解决", {"这个bug怎么解决", "这个不够怎么解决", "这个不敢怎么解决"}, false},
        {"", "他去了北京吗", {"他去了北京吗", "他去了北京买", "他去了北京没", "他去了北京每"}, false},
    };
    int b_ok = 0, b_eval4 = 0;
    for (size_t i = 0; i < suite_b.size(); ++i) {
        const auto & tc = suite_b[i];
        auto [ord, sc, _] = eval_ctx_case("", tc.cands);
        std::string got = tc.cands[ord[0]];
        bool hit = (got == tc.exp) || (i == 9 && (got == "用rust写一个输入法" || got == "用Rust写一个输入法"));
        if (hit) { ++b_ok; if (tc.special) ++b_eval4; }
        if (verbose) std::printf("  [B%02zu] exp=%-22s got=%-22s%s (d=%+.2f)\n", i, tc.exp.c_str(), got.c_str(), hit?"OK":"!!", sc[ord[0]]-sc[ord[1]]);
    }

    // Suite C: 10 2-Char Context Homophone Disambiguation
    std::vector<Case> suite_c = {
        {"我用Rust开了一个新", "线程", {"县城", "线程", "现成", "仙城"}, false},
        {"我们老家那个小", "县城", {"县城", "线程", "现成", "仙城"}, false},
        {"有没有直接能用的", "现成", {"县城", "线程", "现成", "仙城"}, false},
        {"我已经完成了这个", "任务", {"人物", "任务", "忍辱"}, false},
        {"这本小说里的主角是一个很复杂的", "人物", {"人物", "任务"}, false},
        {"今天下午坐高铁去", "西安", {"先", "县", "现", "线", "西安"}, false},
        {"这个算法的数学", "公式", {"公司", "公式", "攻势", "共识"}, false},
        {"我们达成了一致", "共识", {"公司", "公式", "攻势", "共识"}, false},
        {"这种做法让人非常", "反感", {"方案", "反感"}, false},
        {"我们来评审一下这个技术", "方案", {"方案", "反感"}, false},
    };
    int c_ok = 0;
    for (size_t i = 0; i < suite_c.size(); ++i) {
        const auto & tc = suite_c[i];
        auto [ord, sc, _] = eval_ctx_case(tc.ctx, tc.cands);
        bool hit = (tc.cands[ord[0]] == tc.exp);
        if (hit) ++c_ok;
        if (verbose) std::printf("  [C%02zu] %-30s exp=%s got=%s%s (d=%+.2f)\n", i, tc.ctx.c_str(), tc.exp.c_str(), tc.cands[ord[0]].c_str(), hit?"OK":"!!", sc[ord[0]]-sc[ord[1]]);
    }

    // Suite D: 9 User-Real Trailing-Prefix & Jianpin Cases
    std::vector<Case> suite_d = {
        {"遇到同音字导致短期内优先级反复", "翻转", {"犯罪", "繁殖", "反正", "反之", "反转", "烦躁", "翻转"}, false},
        {"遇到同音字导致短期内优先级", "反复翻转", {"反复犯罪", "反复繁殖", "反复反正", "反复反转", "反复翻转"}, false},
        {"这部电影结尾剧情突然", "反转", {"犯罪", "繁殖", "反正", "反之", "反转", "烦躁", "翻转"}, false},
        {"这个悬疑剧的剧情最后来了个大", "反转", {"犯罪", "繁殖", "反正", "反之", "反转", "烦躁", "翻转"}, false},
        {"我用Rust开了一个新", "线程", {"现场", "县城", "线程", "显出", "现成", "献出"}, false},
        {"我已经完成了这个", "任务", {"人物", "任务", "认为", "人文", "人为"}, false},
        {"同一个场景中，同音高频词", "都被使用", {"都被使用", "都被实用", "都被实验", "都被适应"}, false},
        {"这个方案延迟太高了，有办法", "改进", {"改进", "改建", "改嫁", "改卷"}, false},
        {"我先发给你，", "你看看", {"你看看", "你开口", "你靠靠"}, false},
    };
    int d_ok = 0;
    for (size_t i = 0; i < suite_d.size(); ++i) {
        const auto & tc = suite_d[i];
        auto [ord, sc, _] = eval_ctx_case(tc.ctx, tc.cands);
        bool hit = (tc.cands[ord[0]] == tc.exp);
        if (hit) ++d_ok;
        if (verbose) std::printf("  [D%02zu] %-30s exp=%-8s got=%-8s%s (d=%+.2f)\n", i, tc.ctx.c_str(), tc.exp.c_str(), tc.cands[ord[0]].c_str(), hit?"OK":"!!", sc[ord[0]]-sc[ord[1]]);
    }

    // Suite E: 20 Strictly Unseen Generalization Cases (never used in training probes!)
    std::vector<Case> suite_e = {
        {"我们需要先做个简单的", "测试", {"测试", "侧室", "策士", "厕所"}, false},
        {"这个问题主要是因为网络", "延迟", {"延迟", "演唱", "严查", "延长"}, false},
        {"把会议时间稍微", "延长", {"延迟", "演唱", "严查", "延长"}, false},
        {"每个人都有发表意见的", "权利", {"权利", "权力", "全力"}, false},
        {"他把公司所有的管理", "权力", {"权利", "权力", "全力"}, false},
        {"这个项目我们必须", "全力", {"权利", "权力", "全力"}, false},
        {"请把大家的问题如实向上级", "反映", {"反映", "反应", "翻译", "繁衍"}, false},
        {"这个化学", "反应", {"反映", "反应", "翻译", "繁衍"}, false},
        {"帮我把这段英文", "翻译", {"反映", "反应", "翻译", "繁衍"}, false},
        {"这是我们最早写的一个引擎", "原型", {"原型", "原形", "圆形", "远行"}, false},
        {"这个程序在后台一直稳定", "运行", {"运行", "允许", "云霄"}, false},
        {"系统安全策略默认不", "允许", {"运行", "允许", "云霄"}, false},
        {"今天晚上记得按时", "休息", {"休息", "修仙", "羞羞", "袖珍"}, false},
        {"这段代码逻辑有明显的安全", "漏洞", {"漏洞", "楼道", "漏掉"}, false},
        {"千万不要把重要参数", "漏掉", {"漏洞", "楼道", "漏掉"}, false},
        {"明天早上的会你参加", "吗", m_pool, false},
        {"这台电脑开机怎么这么慢", "呢", n_pool, false},
        {"既然大家没意见，那就定在周五下午", "吧", b_pool, false},
        {"你确定刚才已经提交到远程分支了", "吗", m_pool, false},
        {"下班顺路去药店", "买", m_pool, false},
    };
    int e_ok = 0;
    for (size_t i = 0; i < suite_e.size(); ++i) {
        const auto & tc = suite_e[i];
        auto [ord, sc, _] = eval_ctx_case(tc.ctx, tc.cands);
        bool hit = (tc.cands[ord[0]] == tc.exp);
        if (hit) ++e_ok;
        if (verbose) std::printf("  [E%02zu] %-30s exp=%-4s got=%-4s%s (d=%+.2f)\n", i, tc.ctx.c_str(), tc.exp.c_str(), tc.cands[ord[0]].c_str(), hit?"OK":"!!", sc[ord[0]]-sc[ord[1]]);
    }

    // Latency Benchmarks (after warmup) on realistic 35-char context
    std::string ctx_str = "我最近在用Rust写一个高性能中文输入法，现在核心引擎延迟不到一毫秒，但是长距离语义还是不够强，有办法改进";
    std::vector<llama_token> ctx_toks = {start_tok};
    { auto b = tokenize(vocab, ctx_str); ctx_toks.insert(ctx_toks.end(), b.begin(), b.end()); }
    llama_pos P = static_cast<llama_pos>(ctx_toks.size());
    llama_memory_clear(mem, true);
    int32_t cli = decode_seq(ctx, batch, 0, ctx_toks, 0, false);
    const float * clg_r = llama_get_logits_ith(ctx, cli);
    std::vector<float> clg(clg_r, clg_r + nv);
    double clz = lse_fast(clg.data(), nv);

    // 1. 0-forward logits lookup (15 cands)
    std::vector<llama_token> m_toks;
    for (const auto & ch : m_pool) { auto t = tokenize(vocab, ch); m_toks.push_back(t.size()==1 ? t[0] : -1); }
    std::vector<double> d_0fwd;
    volatile double sink = 0;
    for (int it = 0; it < 30; ++it) {
        auto s0 = Clock::now();
        double best = -1e30;
        for (auto tk : m_toks) if (tk >= 0 && clg[tk] > best) best = clg[tk];
        double dt = us_since(s0);
        sink += best;
        if (it >= 5) d_0fwd.push_back(dt);
    }
    (void)sink;

    // 2. Incremental KV prefill (+1, +2, +4 toks)
    auto inc_all = tokenize(vocab, "确实可以这样优化一下效果非常好");
    double p50_inc1 = 0, p50_inc2 = 0, p50_inc4 = 0;
    for (int inc_n : {1, 2, 4}) {
        std::vector<llama_token> sub(inc_all.begin(), inc_all.begin() + std::min<size_t>(inc_n, inc_all.size()));
        std::vector<double> d;
        for (int it = 0; it < 20; ++it) {
            llama_memory_seq_rm(mem, 1, -1, -1);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            auto s0 = Clock::now();
            decode_seq(ctx, batch, 1, sub, P, false);
            if (it >= 4) d.push_back(ms_since(s0));
        }
        llama_memory_seq_rm(mem, 1, -1, -1);
        double m = pct(d, 0.50);
        if (inc_n == 1) p50_inc1 = m;
        else if (inc_n == 2) p50_inc2 = m;
        else p50_inc4 = m;
    }

    // 3. Trie-collapsed rerank latencies: fanz (7 cands), fanfufanz (5 cands), xianch (6 cands), K=4 divergent sentences
    auto bench_trie = [&](const std::vector<std::string> & cands) -> std::pair<double, int> {
        std::vector<std::vector<llama_token>> tcs;
        for (const auto & s : cands) tcs.push_back(tokenize(vocab, s));
        int ntok = 0;
        std::vector<double> d;
        for (int it = 0; it < 16; ++it) {
            auto s0 = Clock::now();
            auto [sc, nt] = score_trie(ctx, batch, nv, P, clg.data(), clz, tcs, true);
            ntok = nt;
            (void)sc;
            if (it >= 4) d.push_back(ms_since(s0));
        }
        return {pct(d, 0.50), ntok};
    };

    auto [ms_fanz, nt_fanz] = bench_trie({"犯罪", "繁殖", "反正", "反之", "反转", "烦躁", "翻转"});
    auto [ms_fanfu, nt_fanfu] = bench_trie({"反复犯罪", "反复繁殖", "反复反正", "反复反转", "反复翻转"});
    auto [ms_xianch, nt_xianch] = bench_trie({"现场", "县城", "线程", "显出", "现成", "献出"});
    auto [ms_div4, nt_div4] = bench_trie({"苍茫的天涯是我的爱", "苍茫的填鸭式我的爱", "苍莽的天涯是我的爱", "藏忙的天涯是我的爱"});

    int total_ok = a_interrog + a_ctrl + b_ok + c_ok + d_ok + e_ok;
    int total_n = 20 + 12 + 10 + 9 + 20; // 71

    std::string mname = model_path;
    auto sl = mname.rfind('/');
    if (sl != std::string::npos) mname = mname.substr(sl + 1);

    std::printf("==========================================================================\n");
    std::printf("MODEL: %-34s | MODE: %s (t=%d)\n", mname.c_str(), n_gpu ? "CUDA GPU" : "CPU AVX2", n_threads);
    std::printf("Spec : params=%.1fM | size=%.1fMB | L=%d D=%d V=%d | top3000_1tok=%d/3000\n",
                llama_model_n_params(model)/1e6, llama_model_size(model)/(1024.0*1024.0),
                llama_model_n_layer(model), llama_model_n_embd(model), nv, cov3000);
    std::printf("Mem  : load=%.0fms | RSS +%.0fMB (%.0fMB) | VRAM +%ldMB\n",
                load_ms, rss1 - rss0, rss1, (vram0>=0 && vram1>=0) ? (vram1-vram0) : -1L);
    std::printf("ACC  : TOTAL=%d/%d (%.1f%%) | A:Hard7=%d/7 Int=%d/15 Ctrl=%d/5 | B:Eval4=%d/4 RR=%d/12 | C:2ch=%d/10 | D:Prefix=%d/9 | E:Unseen=%d/20\n",
                total_ok, total_n, 100.0 * total_ok / total_n,
                a_hard7, a_interrog, a_ctrl, b_eval4, b_ok, c_ok, d_ok, e_ok);
    std::printf("LAT  : 0fwd=%.2fus | inc(+1/+2/+4)=%.2f/%.2f/%.2fms | fanz(%dt)=%.2fms | fanfufanz(%dt)=%.2fms | xianch(%dt)=%.2fms | K4div(%dt)=%.2fms\n",
                pct(d_0fwd, 0.50), p50_inc1, p50_inc2, p50_inc4,
                nt_fanz, ms_fanz, nt_fanfu, ms_fanfu, nt_xianch, ms_xianch, nt_div4, ms_div4);

    if (!json_out.empty()) {
        std::ofstream jf(json_out);
        jf << "{\n"
           << "  \"model\": \"" << mname << "\",\n"
           << "  \"mode\": \"" << (n_gpu ? "gpu" : "cpu") << "\",\n"
           << "  \"threads\": " << n_threads << ",\n"
           << "  \"params_m\": " << (llama_model_n_params(model)/1e6) << ",\n"
           << "  \"size_mb\": " << (llama_model_size(model)/(1024.0*1024.0)) << ",\n"
           << "  \"n_layers\": " << llama_model_n_layer(model) << ",\n"
           << "  \"n_embd\": " << llama_model_n_embd(model) << ",\n"
           << "  \"n_vocab\": " << nv << ",\n"
           << "  \"top3000_single_tok\": " << cov3000 << ",\n"
           << "  \"load_ms\": " << load_ms << ",\n"
           << "  \"rss_delta_mb\": " << (rss1 - rss0) << ",\n"
           << "  \"vram_delta_mb\": " << ((vram0>=0 && vram1>=0) ? (vram1-vram0) : -1L) << ",\n"
           << "  \"total_ok\": " << total_ok << ", \"total_n\": " << total_n << ",\n"
           << "  \"a_hard7\": " << a_hard7 << ", \"a_interrog\": " << a_interrog << ", \"a_ctrl\": " << a_ctrl << ",\n"
           << "  \"b_eval4\": " << b_eval4 << ", \"b_rerank\": " << b_ok << ",\n"
           << "  \"c_homophone10\": " << c_ok << ", \"d_prefix9\": " << d_ok << ", \"e_unseen20\": " << e_ok << ",\n"
           << "  \"lat_0fwd_us\": " << pct(d_0fwd, 0.50) << ",\n"
           << "  \"lat_inc1_ms\": " << p50_inc1 << ", \"lat_inc2_ms\": " << p50_inc2 << ", \"lat_inc4_ms\": " << p50_inc4 << ",\n"
           << "  \"lat_fanz_ms\": " << ms_fanz << ", \"ntok_fanz\": " << nt_fanz << ",\n"
           << "  \"lat_fanfufanz_ms\": " << ms_fanfu << ", \"ntok_fanfufanz\": " << nt_fanfu << ",\n"
           << "  \"lat_xianch_ms\": " << ms_xianch << ", \"ntok_xianch\": " << nt_xianch << ",\n"
           << "  \"lat_k4div_ms\": " << ms_div4 << ", \"ntok_k4div\": " << nt_div4 << "\n"
           << "}\n";
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
