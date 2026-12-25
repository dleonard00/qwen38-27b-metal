// ============================================================================
// qwen38-http — Native C++20 Bare-Metal HTTP/1.1 Keep-Alive + SSE Server
// for ddalcu/Qwen3.8-27B-MLX-Serve-8bit + Q4_0 DFlash2 + SoloSpec + 5-Gram
//
// Zero Python on the hot decode path / Zero GIL / Zero ctypes / O(1) Native
// ByteLevel BPE Detokenizer / Parallel Tokenizer + Engine Cold-Start /
// Dedicated QOS_CLASS_USER_INTERACTIVE C++ GPU Worker Thread / Hardware-
// Adaptive Online tok/s Bandit Router (DFlash2 <-> SoloSpec) + c2..c4 Batch.
// 100% OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health,
// /stats) + Anthropic (/v1/messages NS+SSE) API compatible.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"
#include "mm_sidecar_client.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/sysctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace qwen38;

static constexpr int32_t TOK_EOS         = 248044;
static constexpr int32_t TOK_IM_END      = 248046;
static constexpr int32_t TOK_THINK_OPEN  = 248068;
static constexpr int32_t TOK_THINK_CLOSE = 248069;

static inline bool is_stop_id(int32_t t) {
    return t == TOK_EOS || t == TOK_IM_END;
}

static bool dir_exists(const std::string& p) {
    if (p.empty()) return false;
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool in_thinking = false;
    bool stream = false;
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::string req_model;
    std::vector<std::string> stop_strings;
};

class TokenizerClient {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
            execv(py_bin.c_str(), (char* const*)argv);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            fprintf(stderr, "[qwen38-http] tokenizer_helper failed to become READY\n");
            return false;
        }
        fprintf(stderr, "[qwen38-http] Prompt tokenizer helper READY (pid=%d)\n", (int)pid_);
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 40);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (to_child_ < 0 || !from_fp_) { res.error = "tokenizer helper unavailable"; return res; }
            if (!write_all(to_child_, line.data(), line.size())) { res.error = "pipe write failed"; return res; }
            char* lbuf = nullptr;
            size_t cap = 0;
            ssize_t n = getline(&lbuf, &cap, from_fp_);
            if (n > 0) resp.assign(lbuf, (size_t)n);
            free(lbuf);
        }
        if (resp.empty()) { res.error = "empty tokenizer response"; return res; }
        if (resp.rfind("{\"error\":", 0) == 0) {
            res.error = resp;
            return res;
        }

        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        while (p < resp.size()) {
            BpeDetokenizer::skip_ws(resp, p);
            if (p >= resp.size() || resp[p] == ']') break;
            if (resp[p] == ',') { ++p; continue; }
            char* endp = nullptr;
            long v = std::strtol(resp.c_str() + p, &endp, 10);
            if (!endp || endp == resp.c_str() + p) break;
            res.ids.push_back((int32_t)v);
            p = (size_t)(endp - resp.c_str());
        }
        if ((p = find_val("in_thinking")) != std::string::npos) res.in_thinking = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("model")) != std::string::npos && resp[p] == '"') {
            std::string m;
            if (BpeDetokenizer::parse_json_string(resp, p, m)) res.req_model = std::move(m);
        }
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
        } else {
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        return res;
    }
};

// ============================================================================
// Request / Event Queue & C++ GPU Worker with Online tok/s Bandit Router
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    int32_t toks[32] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<int32_t> prompt_ids;
    int max_tokens = 2048;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    bool in_thinking = false;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    // Optional Qwen3.8-VL multimodal payload (populated only when has_multimodal_content() == true)
    bool is_multimodal = false;
    std::vector<int32_t>  mm_positions;
    std::vector<uint16_t> mm_embeds_bf16;
    std::vector<int32_t>  position_ids_3d;
    int32_t mrope_delta = 0;

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }

    bool pop_event_timeout(StreamEvent& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(q_mu);
        if (!q_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return !q.empty(); })) {
            return false;
        }
        out = q.front();
        q.pop_front();
        return true;
    }
};

struct ActiveSlot {
    uint32_t slot_id = 0;
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    int32_t cur_tok = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    bool in_think = false;
    bool solo_active = false;
    uint32_t df_full_streak = 0;
    uint32_t solo_cooldown = 0;
    float df_emit_ema = 5.5f;
    float solo_emit_ema = 11.0f;
};

class NativeEngineWorker {
public:
    Qwen38Engine* eng = nullptr;
    uint32_t max_slots = Qwen38Engine::MAX_SLOTS;

    // Move 37 R5: Hardware-Adaptive Online Cycle-Time EMAs (auto-scales M5 Max 40C <-> M5 Ultra 80C!)
    double df_ms_ema_ = 64.0;
    double solo_ms_ema_ = 122.0;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<uint32_t> inflight_tok{0};
    std::atomic<uint32_t> open_conns{0};
    std::atomic<bool> stop_flag{false};

    struct TokGuard {
        NativeEngineWorker* w;
        explicit TokGuard(NativeEngineWorker* w_) : w(w_) {
            w->inflight_tok.fetch_add(1, std::memory_order_relaxed);
        }
        ~TokGuard() {
            w->inflight_tok.fetch_sub(1, std::memory_order_release);
            w->pend_cv.notify_one();
        }
    };

    std::map<uint32_t, ActiveSlot> active;
    std::vector<uint32_t> free_slots;
    std::thread worker_thread;

    std::atomic<uint64_t> st_cycles{0}, st_proposed{0}, st_accepted{0}, st_emitted{0};

    void start(Qwen38Engine* e, uint32_t slots) {
        eng = e;
        max_slots = std::min(slots, (uint32_t)Qwen38Engine::MAX_SLOTS);
        // Hardware-aware prior from GPU core count (split_k>=6 on >=60-core M5 Ultra), self-calibrates online!
        df_ms_ema_   = (eng->split_k() >= 6u) ? 44.0 : 64.0;
        solo_ms_ema_ = (eng->split_k() >= 6u) ? 72.0 : 122.0;
        free_slots.clear();
        for (uint32_t i = 0; i < max_slots; ++i) free_slots.push_back(i);
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        const auto& st = eng->dflash_stats();
        st_cycles.store(st.cycles, std::memory_order_relaxed);
        st_proposed.store(st.proposed, std::memory_order_relaxed);
        st_accepted.store(st.accepted, std::memory_order_relaxed);
        st_emitted.store(st.emitted, std::memory_order_relaxed);
    }

    bool handle_tokens(ActiveSlot& sl, const int32_t* toks, int n) {
        if (sl.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = false;
            sl.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = sl.prompt_tokens;
        ev.cached_tokens = sl.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            int32_t t = toks[i];
            if (is_stop_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            sl.gen_tokens++;
            ev.toks[ev.n_toks++] = t;
            if ((int)sl.gen_tokens >= sl.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = sl.gen_tokens;
        if (ev.n_toks > 0) sl.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = fin_len;
            sl.req->push_event(done);
            return true;
        }
        return false;
    }

    void release_slot_id(uint32_t sid) {
        eng->release_slot_kv((int)sid);
        active.erase(sid);
        free_slots.push_back(sid);
    }

    uint32_t init_need_for(const GenRequest& req) const {
        uint32_t plen = (uint32_t)req.prompt_ids.size();
        uint32_t extra = std::min<uint32_t>((uint32_t)std::max(1, req.max_tokens) + 64u, 4096u);
        return std::min(eng->max_ctx(), plen + extra);
    }

    void admit_pending() {
        while (!free_slots.empty()) {
            struct AdmittedItem {
                uint32_t sid;
                uint32_t init_need;
                std::shared_ptr<GenRequest> req;
            };
            std::vector<AdmittedItem> to_admit;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty()) {
                    pend_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                        return !pending.empty() || stop_flag.load();
                    });
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;

                // Zero-penalty burst coalescing: ONLY wait if sibling HTTP threads are tokenizing OR >1 client socket is open!
                // On c1 (single client connection): open_conns <= 1 & inflight_tok == 0 -> 0.00 ms added latency!
                uint32_t oc = open_conns.load(std::memory_order_acquire);
                uint32_t target_bat = std::min((uint32_t)free_slots.size(), std::max(oc, 1u));
                if (pending.size() < free_slots.size() &&
                    (inflight_tok.load(std::memory_order_acquire) > 0u || (active.empty() && pending.size() < target_bat))) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                        inflight_tok.load(std::memory_order_acquire) > 0u ? 14 : 4);
                    while (!stop_flag.load() && pending.size() < free_slots.size()) {
                        uint32_t itok = inflight_tok.load(std::memory_order_acquire);
                        uint32_t cur_oc = open_conns.load(std::memory_order_acquire);
                        uint32_t cur_tgt = std::min((uint32_t)free_slots.size(), std::max(cur_oc, 1u));
                        if (itok == 0u && pending.size() >= cur_tgt) break;
                        if (pend_cv.wait_until(lk, deadline) == std::cv_status::timeout) break;
                    }
                }
                if (stop_flag.load()) return;
                while (!pending.empty() && !free_slots.empty()) {
                    auto req = pending.front();
                    if (req->cancelled.load(std::memory_order_relaxed)) {
                        pending.pop_front();
                        continue;
                    }
                    uint32_t plen = (uint32_t)req->prompt_ids.size();
                    if (plen == 0u || plen >= eng->max_ctx()) {
                        pending.pop_front();
                        StreamEvent done;
                        done.type = StreamEvent::DONE;
                        done.prompt_tokens = plen;
                        req->push_event(done);
                        continue;
                    }
                    uint32_t need = init_need_for(*req);
                    if (!eng->can_alloc_slot_kv(need)) {
                        // Head of queue needs more contiguous elastic KV sub-slots than currently free;
                        // wait for active requests to finish so long 262K requests never starve!
                        break;
                    }
                    pending.pop_front();
                    uint32_t sid = free_slots.front();
                    free_slots.erase(free_slots.begin());
                    eng->alloc_slot_kv((int)sid, need);
                    to_admit.push_back(AdmittedItem{sid, need, std::move(req)});
                }
            }
            if (to_admit.empty()) break;

            // Partition into batchable cold short text prompts (<= 256 tok, sum <= PREFILL_CHUNK) vs individual prefills
            std::vector<AdmittedItem> bat_items;
            std::vector<AdmittedItem> single_items;
            uint32_t bat_toks = 0u;
            for (auto& item : to_admit) {
                uint32_t plen = (uint32_t)item.req->prompt_ids.size();
                if (!item.req->is_multimodal && plen <= 256u && bat_toks + plen <= Qwen38Engine::PREFILL_CHUNK &&
                    !eng->has_prefix_hit(item.req->prompt_ids)) {
                    bat_items.push_back(std::move(item));
                    bat_toks += plen;
                } else {
                    single_items.push_back(std::move(item));
                }
            }
            if (bat_items.size() == 1u) {
                single_items.insert(single_items.begin(), std::move(bat_items[0]));
                bat_items.clear();
            }

            if (bat_items.size() >= 2u) {
                uint32_t n_bat = (uint32_t)bat_items.size();
                int32_t  sids[Qwen38Engine::MAX_SLOTS];
                float    temps[Qwen38Engine::MAX_SLOTS];
                int32_t  top_ks[Qwen38Engine::MAX_SLOTS];
                float    top_ps[Qwen38Engine::MAX_SLOTS];
                uint64_t rngs[Qwen38Engine::MAX_SLOTS];
                int32_t  first_toks[Qwen38Engine::MAX_SLOTS];
                std::vector<const std::vector<int32_t>*> prompts(n_bat);
                std::vector<ActiveSlot> sls(n_bat);

                for (uint32_t i = 0; i < n_bat; ++i) {
                    uint32_t sid = bat_items[i].sid;
                    auto& req = bat_items[i].req;
                    uint32_t plen = (uint32_t)req->prompt_ids.size();
                    ActiveSlot& sl = sls[i];
                    sl.slot_id = sid;
                    sl.req = req;
                    sl.prompt_tokens = plen;
                    sl.rng = req->seed ? req->seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)plen);
                    sl.in_think = req->in_thinking;
                    for (uint32_t k = (plen > 8u ? plen - 8u : 0u); k < plen; ++k) {
                        if (req->prompt_ids[k] == TOK_THINK_OPEN) sl.in_think = true;
                        else if (req->prompt_ids[k] == TOK_THINK_CLOSE) sl.in_think = false;
                    }
                    sids[i] = (int32_t)sid;
                    prompts[i] = &req->prompt_ids;
                    temps[i] = req->temperature;
                    top_ks[i] = req->top_k;
                    top_ps[i] = req->top_p;
                    rngs[i] = sl.rng;
                }

                eng->prefill_batch_cold(sids, prompts, eng->dflash_enabled(), temps, top_ks, top_ps, rngs, first_toks);

                std::vector<uint32_t> snap_sids;
                for (uint32_t i = 0; i < n_bat; ++i) {
                    ActiveSlot& sl = sls[i];
                    sl.rng = rngs[i];
                    sl.cached_tokens = 0;
                    int32_t ft = first_toks[i];
                    if (ft == TOK_THINK_OPEN) sl.in_think = true;
                    else if (ft == TOK_THINK_CLOSE) sl.in_think = false;
                    sl.cur_tok = ft;
                    bool done_now = handle_tokens(sl, &ft, 1);
                    if (sl.prompt_tokens >= 128u) snap_sids.push_back(sl.slot_id);
                    if (done_now) {
                        eng->release_slot_kv((int)sl.slot_id);
                        free_slots.push_back(sl.slot_id);
                    } else {
                        active[sl.slot_id] = std::move(sl);
                    }
                }
                for (uint32_t sid : snap_sids) eng->commit_pending_prefix_snapshot((int)sid);
                sync_stats();
            }

            for (auto& item : single_items) {
                uint32_t sid = item.sid;
                auto& req = item.req;
                uint32_t plen = (uint32_t)req->prompt_ids.size();

                ActiveSlot sl;
                sl.slot_id = sid;
                sl.req = req;
                sl.prompt_tokens = plen;
                sl.rng = req->seed ? req->seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)plen);
                sl.in_think = req->in_thinking;
                for (uint32_t i = (plen > 8u ? plen - 8u : 0u); i < plen; ++i) {
                    if (req->prompt_ids[i] == TOK_THINK_OPEN) sl.in_think = true;
                    else if (req->prompt_ids[i] == TOK_THINK_CLOSE) sl.in_think = false;
                }

                uint32_t cached = 0;
                double pf_ms = 0.0;
                int32_t first_tok = TOK_EOS;
                if (req->is_multimodal) {
                    first_tok = eng->prefill_slot_multimodal(
                        (int)sid, req->prompt_ids,
                        req->mm_positions, req->mm_embeds_bf16,
                        req->position_ids_3d, req->mrope_delta,
                        eng->dflash_enabled(),
                        req->temperature, req->top_k, req->top_p, sl.rng,
                        item.init_need, &req->cancelled, &pf_ms
                    );
                    // Free transient multimodal embeddings immediately after prefill to minimize host RSS!
                    std::vector<uint16_t>().swap(req->mm_embeds_bf16);
                    std::vector<int32_t>().swap(req->mm_positions);
                    std::vector<int32_t>().swap(req->position_ids_3d);
                } else {
                    first_tok = eng->prefill_slot_cached(
                        (int)sid, req->prompt_ids, eng->dflash_enabled(),
                        req->temperature, req->top_k, req->top_p, sl.rng,
                        &cached, &pf_ms, item.init_need, &req->cancelled
                    );
                }
                sl.cached_tokens = cached;
                if (req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = sl.prompt_tokens;
                    done.cached_tokens = sl.cached_tokens;
                    done.gen_tokens = 0;
                    req->push_event(done);
                    eng->release_slot_kv((int)sid);
                    free_slots.push_back(sid);
                    continue;
                }
                if (first_tok == TOK_THINK_OPEN) sl.in_think = true;
                else if (first_tok == TOK_THINK_CLOSE) sl.in_think = false;
                sl.cur_tok = first_tok;

                // Emit first token to SSE stream BEFORE prefix snapshot save (zero TTFT stall)!
                bool done_now = handle_tokens(sl, &first_tok, 1);
                if (!req->is_multimodal && plen >= 128u) {
                    eng->commit_pending_prefix_snapshot((int)sid);
                }
                sync_stats();
                if (done_now) {
                    eng->release_slot_kv((int)sid);
                    free_slots.push_back(sid);
                } else {
                    active[sid] = std::move(sl);
                }
            }
        }
    }

    int step_c1_slot(ActiveSlot& sl, int rem_tokens, int32_t* out_buf, int* out_cnt) {
        *out_cnt = 0;
        if (rem_tokens <= 0) return 0;
        int slot = (int)sl.slot_id;
        uint32_t slen = eng->seq_len(slot);
        uint32_t cap  = eng->slot_kv_cap(slot);
        if (slen + 64u >= cap && cap < eng->max_ctx()) {
            eng->ensure_slot_kv_room(slot, std::min(eng->max_ctx(), slen + 4096u));
            cap = eng->slot_kv_cap(slot);
        }
        uint32_t room = (slen + 1u < cap) ? (cap - slen - 1u) : 0u;
        if (room == 0u) return -3;

        // 1. Zero-Cost Prompt-Lookup 5-Gram Hybrid (0.00ms draft on file edits/refactors; 100% lossless!)
        if ((eng->solospec_enabled() || eng->dflash_enabled()) && eng->ngram_enabled() && rem_tokens >= 6 && room >= 34u) {
            std::vector<int32_t> em;
            em.reserve(32);
            int32_t bonus = 0;
            if (eng->ngram_try_step_slot(slot, sl.cur_tok, sl.req->temperature, sl.req->top_k, sl.req->top_p, sl.rng, em, bonus)) {
                for (int32_t t : em) {
                    if (t == TOK_THINK_OPEN) sl.in_think = true;
                    else if (t == TOK_THINK_CLOSE) sl.in_think = false;
                }
                int cnt = std::min<int>((int)em.size(), rem_tokens);
                for (int i = 0; i < cnt; ++i) out_buf[i] = em[i];
                *out_cnt = cnt;
                sl.cur_tok = bonus;
                return 0;
            }
        }

        // 2. Move 37 R5 Hardware-Adaptive Online tok/s Bandit Router (DFlash2 <-> SoloSpec)
        bool can_solo = eng->solospec_enabled() && rem_tokens >= 2 && room >= 34u;
        bool can_df   = eng->dflash_enabled()   && rem_tokens >= 2 && room >= 10u;
        double ratio = solo_ms_ema_ / std::max(df_ms_ema_, 1.0);
        bool ultra_think_solo = sl.in_think && (eng->split_k() >= 6u) && (ratio < 1.75) && (sl.solo_cooldown == 0u);
        bool pick_solo = can_solo && (!can_df || sl.solo_active || ultra_think_solo);

        if (pick_solo) {
            std::vector<int32_t> em;
            em.reserve(32);
            auto t0 = std::chrono::steady_clock::now();
            int32_t bonus = eng->solospec_step_slot(
                slot, sl.cur_tok, sl.req->temperature, sl.req->top_k, sl.req->top_p, sl.rng, em
            );
            double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (dt_ms > 5.0 && dt_ms < 500.0) solo_ms_ema_ = 0.85 * solo_ms_ema_ + 0.15 * dt_ms;
            for (int32_t t : em) {
                if (t == TOK_THINK_OPEN) sl.in_think = true;
                else if (t == TOK_THINK_CLOSE) sl.in_think = false;
            }
            sl.solo_emit_ema = 0.60f * sl.solo_emit_ema + 0.40f * (float)em.size();
            if (can_df) {
                double solo_tps_cur = (double)em.size() / std::max(solo_ms_ema_, 1.0);
                double solo_tps_ema = (double)sl.solo_emit_ema / std::max(solo_ms_ema_, 1.0);
                double df_tps_ref   = (double)std::max(sl.df_emit_ema, 6.2f) / std::max(df_ms_ema_, 1.0);
                if (solo_tps_cur < df_tps_ref * 0.98 && solo_tps_ema < df_tps_ref * 0.98) {
                    sl.solo_active = false;
                    sl.df_full_streak = 0u;
                    sl.solo_cooldown = 6u;
                }
            }
            int cnt = std::min<int>((int)em.size(), rem_tokens);
            for (int i = 0; i < cnt; ++i) out_buf[i] = em[i];
            *out_cnt = cnt;
            sl.cur_tok = bonus;
            return 0;
        }

        // 3. DFlash2 (4-Branch Adaptive Tree + Exact GPU Batched Top-K!)
        if (can_df) {
            std::vector<int32_t> em;
            em.reserve(64);
            auto t0 = std::chrono::steady_clock::now();
            int32_t bonus = eng->dflash2_step_slot(
                slot, sl.cur_tok, sl.req->temperature, sl.req->top_k, sl.req->top_p, sl.rng, em
            );
            double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (dt_ms > 2.0 && dt_ms < 500.0) df_ms_ema_ = 0.85 * df_ms_ema_ + 0.15 * dt_ms;
            for (int32_t t : em) {
                if (t == TOK_THINK_OPEN) sl.in_think = true;
                else if (t == TOK_THINK_CLOSE) sl.in_think = false;
            }
            sl.df_emit_ema = 0.65f * sl.df_emit_ema + 0.35f * (float)em.size();
            if (sl.solo_cooldown > 0u) --sl.solo_cooldown;
            if (em.size() >= 8u) {
                if (++sl.df_full_streak >= 2u && can_solo && sl.solo_cooldown == 0u) {
                    sl.solo_active = true;
                    sl.solo_emit_ema = (float)(ratio * 7.5);
                }
            } else {
                sl.df_full_streak = 0u;
            }
            int cnt = std::min<int>((int)em.size(), rem_tokens);
            for (int i = 0; i < cnt; ++i) out_buf[i] = em[i];
            *out_cnt = cnt;
            sl.cur_tok = bonus;
            return 0;
        }

        // 4. Pure AR fallback (--draft-mode none or near max_ctx)
        int32_t sid = slot, nxt = 0;
        eng->forward_batch_decode(&sid, &sl.cur_tok, 1u, &nxt);
        if (sl.req->temperature > 0.0f) {
            auto dist = Qwen38Engine::build_filtered_dist(
                eng->last_logits(0), Qwen38Config::VOCAB_SIZE, sl.req->temperature, sl.req->top_k, sl.req->top_p
            );
            nxt = Qwen38Engine::sample_dist(dist, sl.rng);
        }
        sl.cur_tok = nxt;
        out_buf[0] = nxt;
        *out_cnt = 1;
        return 0;
    }

    void run() {
        mm_set_qos_interactive();
        int32_t sids[Qwen38Engine::MAX_SLOTS];
        int32_t anchors[Qwen38Engine::MAX_SLOTS];
        float   temps[Qwen38Engine::MAX_SLOTS];
        int32_t top_ks[Qwen38Engine::MAX_SLOTS];
        float   top_ps[Qwen38Engine::MAX_SLOTS];
        uint64_t rngs[Qwen38Engine::MAX_SLOTS];
        int32_t out_batch[Qwen38Engine::MAX_SLOTS * 8];
        int32_t cnts[Qwen38Engine::MAX_SLOTS];

        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            std::vector<uint32_t> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (uint32_t sid : drop) release_slot_id(sid);
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                uint32_t sid = it->first;
                ActiveSlot& sl = it->second;
                int rem = sl.req->max_tokens - (int)sl.gen_tokens;
                int32_t out_buf[32];
                int n_em = 0;
                int rc = step_c1_slot(sl, rem, out_buf, &n_em);
                sync_stats();
                if (rc != 0 || n_em <= 0) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = sl.prompt_tokens;
                    done.cached_tokens = sl.cached_tokens;
                    done.gen_tokens = sl.gen_tokens;
                    done.finish_length = (rc == -3 || rem <= 0);
                    sl.req->push_event(done);
                    release_slot_id(sid);
                } else if (handle_tokens(sl, out_buf, n_em)) {
                    release_slot_id(sid);
                }
            } else {
                uint32_t n_act = 0;
                bool all_df_room = eng->dflash_enabled();
                std::vector<uint32_t> oom_sids;
                for (auto& kv : active) {
                    if (n_act >= max_slots) break;
                    uint32_t sid = kv.first;
                    auto& sl = kv.second;
                    uint32_t slen = eng->seq_len((int)sid);
                    uint32_t cap  = eng->slot_kv_cap((int)sid);
                    if (slen + 64u >= cap && cap < eng->max_ctx()) {
                        eng->ensure_slot_kv_room((int)sid, std::min(eng->max_ctx(), slen + 4096u));
                        cap = eng->slot_kv_cap((int)sid);
                    }
                    if (slen + 1u >= cap) {
                        oom_sids.push_back(sid);
                        continue;
                    }
                    if (slen + 10u >= cap || eng->df_len((int)sid) != slen) all_df_room = false;
                    sids[n_act]    = (int32_t)sid;
                    anchors[n_act] = sl.cur_tok;
                    temps[n_act]   = sl.req->temperature;
                    top_ks[n_act]  = sl.req->top_k;
                    top_ps[n_act]  = sl.req->top_p;
                    rngs[n_act]    = sl.rng;
                    ++n_act;
                }
                for (uint32_t sid : oom_sids) {
                    auto& sl = active[sid];
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = sl.prompt_tokens;
                    done.cached_tokens = sl.cached_tokens;
                    done.gen_tokens = sl.gen_tokens;
                    done.finish_length = true;
                    sl.req->push_event(done);
                    release_slot_id(sid);
                }
                if (n_act == 0u) continue;
                if (n_act == 1u) continue; // Let the fast c1 path run on next iteration!
                if (all_df_room) {
                    eng->dflash2_batch_step_k7(sids, anchors, temps, top_ks, top_ps, rngs, n_act, out_batch, cnts);
                    sync_stats();
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = (uint32_t)sids[i];
                        auto& sl = active[sid];
                        sl.rng = rngs[i];
                        int cnt = cnts[i];
                        if (cnt > 0) sl.cur_tok = out_batch[i * 8u + (uint32_t)(cnt - 1)];
                        if (handle_tokens(sl, out_batch + i * 8u, cnt)) {
                            release_slot_id(sid);
                        }
                    }
                } else {
                    int32_t argmax_ids[Qwen38Engine::MAX_SLOTS] = {};
                    eng->forward_batch_decode(sids, anchors, n_act, argmax_ids);
                    sync_stats();
                    for (uint32_t i = 0; i < n_act; ++i) {
                        uint32_t sid = (uint32_t)sids[i];
                        auto& sl = active[sid];
                        int32_t nxt = argmax_ids[i];
                        if (sl.req->temperature > 0.0f) {
                            auto dist = Qwen38Engine::build_filtered_dist(
                                eng->last_logits(i), Qwen38Config::VOCAB_SIZE,
                                sl.req->temperature, sl.req->top_k, sl.req->top_p
                            );
                            nxt = Qwen38Engine::sample_dist(dist, sl.rng);
                        }
                        sl.cur_tok = nxt;
                        if (handle_tokens(sl, &nxt, 1)) {
                            release_slot_id(sid);
                        }
                    }
                }
            }
        }
    }
};

// ============================================================================
// High-Performance HTTP/1.1 Keep-Alive + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    Qwen38Engine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    std::unique_ptr<mm_sidecar::Client> mm_client;
    std::string model_name = "qwen3.8-27b";
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

static constexpr size_t MAX_HTTP_BODY_BYTES = 256ull * 1024ull * 1024ull; // 256 MiB (10+ base64 images + 262K prompts)

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
    bool payload_too_large = false;
};

static bool read_http_request(int fd, std::string& buf, HttpRequest& req) {
    size_t hdr_end = std::string::npos;
    char tmp[65536];
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        if (buf.size() > 256 * 1024) return false;
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;
    req.payload_too_large = false;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (r <= 0) return false;
                    buf.append(tmp, (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            if (req.body.size() + csz > MAX_HTTP_BODY_BYTES) {
                req.payload_too_large = true;
                req.keep_alive = false;
                return true;
            }
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        if (content_length > MAX_HTTP_BODY_BYTES) {
            req.payload_too_large = true;
            req.keep_alive = false;
            return true;
        }
        if (content_length > buf.capacity()) buf.reserve(std::min<size_t>(content_length, MAX_HTTP_BODY_BYTES));
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) return false;
            buf.append(tmp, (size_t)r);
        }
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc, bool include_status) {
    uint64_t cyc  = sc->worker->st_cycles.load(std::memory_order_relaxed);
    uint64_t prop = sc->worker->st_proposed.load(std::memory_order_relaxed);
    uint64_t acc  = sc->worker->st_accepted.load(std::memory_order_relaxed);
    uint64_t emit = sc->worker->st_emitted.load(std::memory_order_relaxed);
    double mean_em = cyc ? ((double)emit / (double)cyc) : 0.0;
    double acc_pct = prop ? (100.0 * (double)acc / (double)prop) : 0.0;
    bool mm_running = (sc->mm_client && sc->mm_client->is_running());
    char buf[768];
    if (include_status) {
        snprintf(buf, sizeof(buf),
            "{\"status\":\"ok\",\"engine\":\"qwen38-27b-metal\",\"slots\":%u,"
            "\"max_ctx\":%u,\"kv_pool_tokens\":%u,\"kv_sub_ctx\":%u,"
            "\"multimodal\":true,\"mm_sidecar_running\":%s,"
            "\"dflash2\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
            "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
            sc->worker->max_slots,
            sc->eng->max_ctx(), sc->eng->kv_pool_tokens(), sc->eng->kv_sub_ctx(),
            mm_running ? "true" : "false",
            (unsigned long long)cyc, (unsigned long long)prop,
            (unsigned long long)acc, (unsigned long long)emit,
            mean_em, acc_pct);
    } else {
        snprintf(buf, sizeof(buf),
            "{\"engine\":\"qwen38-27b-metal\",\"slots\":%u,"
            "\"max_ctx\":%u,\"kv_pool_tokens\":%u,\"kv_sub_ctx\":%u,"
            "\"multimodal\":true,\"mm_sidecar_running\":%s,"
            "\"dflash2\":{\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
            "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
            sc->worker->max_slots,
            sc->eng->max_ctx(), sc->eng->kv_pool_tokens(), sc->eng->kv_sub_ctx(),
            mm_running ? "true" : "false",
            (unsigned long long)cyc, (unsigned long long)prop,
            (unsigned long long)acc, (unsigned long long)emit,
            mean_em, acc_pct);
    }
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[640];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":["
        "{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"qwen38-27b-metal\"},"
        "{\"id\":\"ddalcu/Qwen3.8-27B-MLX-Serve-8bit\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"qwen38-27b-metal\"}"
        "]}",
        json_escape(sc->model_name).c_str(), now, now);
    return std::string(buf);
}

// ============================================================================
// Qwen-XML & JSON <tool_call> Parser -> OpenAI structured tool_calls
// ============================================================================
struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

static std::string tc_trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

static std::string tc_strip_edge_newline(const std::string& s) {
    size_t a = 0, b = s.size();
    if (a + 1 < b && s[a] == '\r' && s[a + 1] == '\n') a += 2;
    else if (a < b && s[a] == '\n') a += 1;
    if (b >= a + 2 && s[b - 2] == '\r' && s[b - 1] == '\n') b -= 2;
    else if (b > a && s[b - 1] == '\n') b -= 1;
    return s.substr(a, b - a);
}

static void tc_skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
}

static bool tc_parse_json_string(const std::string& s, size_t& p, std::string& out) {
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    out.clear();
    while (p < s.size()) {
        char c = s[p++];
        if (c == '"') return true;
        if (c == '\\') {
            if (p >= s.size()) return false;
            char e = s[p++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (p + 4 > s.size()) return false;
                    unsigned cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[p++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80u) {
                        out.push_back((char)cp);
                    } else if (cp < 0x800u) {
                        out.push_back((char)(0xC0u | (cp >> 6)));
                        out.push_back((char)(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back((char)(0xE0u | (cp >> 12)));
                        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back((char)(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default: return false;
            }
        } else {
            if ((unsigned char)c < 0x20u) return false;
            out.push_back(c);
        }
    }
    return false;
}

static bool tc_validate_json_value(const std::string& s, size_t& p, int depth) {
    if (depth > 64) return false;
    tc_skip_ws(s, p);
    if (p >= s.size()) return false;
    char c = s[p];
    if (c == '"') { std::string tmp; return tc_parse_json_string(s, p, tmp); }
    if (c == '{') {
        ++p; tc_skip_ws(s, p);
        if (p < s.size() && s[p] == '}') { ++p; return true; }
        while (true) {
            tc_skip_ws(s, p);
            std::string k;
            if (!tc_parse_json_string(s, p, k)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size() || s[p] != ':') return false;
            ++p;
            if (!tc_validate_json_value(s, p, depth + 1)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size()) return false;
            if (s[p] == '}') { ++p; return true; }
            if (s[p] != ',') return false;
            ++p;
        }
    }
    if (c == '[') {
        ++p; tc_skip_ws(s, p);
        if (p < s.size() && s[p] == ']') { ++p; return true; }
        while (true) {
            if (!tc_validate_json_value(s, p, depth + 1)) return false;
            tc_skip_ws(s, p);
            if (p >= s.size()) return false;
            if (s[p] == ']') { ++p; return true; }
            if (s[p] != ',') return false;
            ++p;
        }
    }
    if (s.compare(p, 4, "true") == 0)  { p += 4; return true; }
    if (s.compare(p, 5, "false") == 0) { p += 5; return true; }
    if (s.compare(p, 4, "null") == 0)  { p += 4; return true; }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (s[p] == '-') ++p;
        if (p >= s.size()) return false;
        if (s[p] == '0') ++p;
        else if (s[p] >= '1' && s[p] <= '9') { while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p; }
        else return false;
        if (p < s.size() && s[p] == '.') {
            ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
            ++p;
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
            if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
            while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        }
        return true;
    }
    return false;
}

static bool tc_is_valid_json(const std::string& s) {
    size_t p = 0;
    if (!tc_validate_json_value(s, p, 0)) return false;
    tc_skip_ws(s, p);
    return p == s.size();
}

static std::string tc_encode_param_value(const std::string& raw) {
    if (!raw.empty()) {
        std::string trimmed = tc_trim(raw);
        if (!trimmed.empty() && trimmed[0] != '"' && tc_is_valid_json(trimmed)) return trimmed;
    }
    return "\"" + json_escape(raw) + "\"";
}

static bool tc_parse_function_xml(const std::string& body, bool allow_unclosed, ParsedToolCall& out) {
    size_t fpos = body.find("<function=");
    if (fpos == std::string::npos) return false;
    size_t fgt = body.find('>', fpos + 10);
    if (fgt == std::string::npos) return false;
    std::string fname = tc_trim(body.substr(fpos + 10, fgt - (fpos + 10)));
    if (fname.empty()) return false;
    size_t fend = body.find("</function>", fgt + 1);
    if (fend == std::string::npos) {
        if (!allow_unclosed) return false;
        fend = body.size();
    }
    std::string inner = body.substr(fgt + 1, fend - (fgt + 1));
    std::string args = "{";
    bool first = true;
    size_t pos = 0;
    while (pos < inner.size()) {
        size_t ppos = inner.find("<parameter=", pos);
        if (ppos == std::string::npos) break;
        size_t pgt = inner.find('>', ppos + 11);
        if (pgt == std::string::npos) break;
        std::string key = tc_trim(inner.substr(ppos + 11, pgt - (ppos + 11)));
        size_t pend = inner.find("</parameter>", pgt + 1);
        size_t val_end = (pend != std::string::npos) ? pend : inner.size();
        std::string raw_val = tc_strip_edge_newline(inner.substr(pgt + 1, val_end - (pgt + 1)));
        if (!key.empty()) {
            if (!first) args.push_back(',');
            first = false;
            args.push_back('"');
            args.append(json_escape(key));
            args.append("\":");
            args.append(tc_encode_param_value(raw_val));
        }
        pos = (pend != std::string::npos) ? (pend + 12) : inner.size();
    }
    args.push_back('}');
    out.name = std::move(fname);
    out.arguments_json = std::move(args);
    return true;
}

static bool tc_parse_json_call(const std::string& body, ParsedToolCall& out) {
    std::string s = tc_trim(body);
    if (s.empty() || s[0] != '{') return false;
    size_t p = 1;
    std::string name;
    std::string args = "{}";
    while (p < s.size()) {
        tc_skip_ws(s, p);
        if (p >= s.size() || s[p] == '}') break;
        if (s[p] == ',') { ++p; continue; }
        std::string key;
        if (!tc_parse_json_string(s, p, key)) return false;
        tc_skip_ws(s, p);
        if (p >= s.size() || s[p] != ':') return false;
        ++p;
        tc_skip_ws(s, p);
        size_t vstart = p;
        if (!tc_validate_json_value(s, p, 0)) return false;
        size_t vend = p;
        if (key == "name") {
            size_t sp = vstart;
            tc_parse_json_string(s, sp, name);
        } else if (key == "arguments" || key == "args") {
            if (vstart < vend && s[vstart] == '{') {
                args = s.substr(vstart, vend - vstart);
            } else if (vstart < vend && s[vstart] == '"') {
                size_t sp = vstart;
                std::string unesc;
                if (tc_parse_json_string(s, sp, unesc)) {
                    std::string tr = tc_trim(unesc);
                    if (!tr.empty() && tr[0] == '{' && tc_is_valid_json(tr)) args = std::move(tr);
                }
            }
        }
    }
    if (name.empty()) return false;
    out.name = std::move(name);
    out.arguments_json = std::move(args);
    return true;
}

static void extract_qwen_tool_calls(
    const std::string& text,
    std::string& clean_content,
    std::vector<ParsedToolCall>& calls
) {
    calls.clear();
    std::vector<std::pair<size_t, size_t>> spans;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t op = text.find("<tool_call>", pos);
        if (op == std::string::npos) break;
        size_t cl = text.find("</tool_call>", op + 11);
        size_t body_end = (cl != std::string::npos) ? cl : text.size();
        size_t span_end = (cl != std::string::npos) ? (cl + 12) : text.size();
        std::string inner = text.substr(op + 11, body_end - (op + 11));
        ParsedToolCall tc;
        if (tc_parse_function_xml(inner, true, tc) || tc_parse_json_call(inner, tc)) {
            calls.push_back(std::move(tc));
            spans.emplace_back(op, span_end);
            pos = span_end;
        } else {
            pos = op + 11;
        }
    }
    std::string rem;
    rem.reserve(text.size());
    size_t cur = 0;
    for (const auto& sp : spans) {
        if (sp.first > cur) rem.append(text, cur, sp.first - cur);
        cur = sp.second;
    }
    if (cur < text.size()) rem.append(text, cur, text.size() - cur);

    std::vector<std::pair<size_t, size_t>> fspans;
    pos = 0;
    while (pos < rem.size()) {
        size_t op = rem.find("<function=", pos);
        if (op == std::string::npos) break;
        size_t cl = rem.find("</function>", op + 10);
        if (cl == std::string::npos) break;
        size_t span_end = cl + 11;
        std::string block = rem.substr(op, span_end - op);
        ParsedToolCall tc;
        if (tc_parse_function_xml(block, false, tc)) {
            calls.push_back(std::move(tc));
            fspans.emplace_back(op, span_end);
            pos = span_end;
        } else {
            pos = op + 10;
        }
    }
    if (calls.empty()) { clean_content = text; return; }
    clean_content.clear();
    clean_content.reserve(rem.size());
    cur = 0;
    for (const auto& sp : fspans) {
        if (sp.first > cur) clean_content.append(rem, cur, sp.first - cur);
        cur = sp.second;
    }
    if (cur < rem.size()) clean_content.append(rem, cur, rem.size() - cur);
    size_t b = clean_content.size();
    while (b > 0 && (clean_content[b - 1] == ' ' || clean_content[b - 1] == '\t' ||
                     clean_content[b - 1] == '\r' || clean_content[b - 1] == '\n')) --b;
    clean_content.resize(b);
    bool all_ws = true;
    for (char c : clean_content) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { all_ws = false; break; }
    }
    if (all_ws) clean_content.clear();
}

static std::string format_tool_calls_json(const std::vector<ParsedToolCall>& calls, bool streaming) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('{');
        if (streaming) out.append("\"index\":").append(std::to_string(i)).append(",");
        out.append("\"id\":\"call_").append(std::to_string(i))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(calls[i].name)).append("\",\"arguments\":\"")
           .append(json_escape(calls[i].arguments_json)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct ToolStreamFilter {
    bool in_tool = false;
    bool saw_non_ws = false;
    std::string pending;
    std::string tool_buf;

    static size_t partial_tag_suffix(const std::string& s) {
        static constexpr const char* TAGS[2] = {"<tool_call>", "<function="};
        static constexpr size_t LENS[2] = {11, 10};
        size_t best = 0;
        for (int t = 0; t < 2; ++t) {
            size_t max_k = s.size() < (LENS[t] - 1) ? s.size() : (LENS[t] - 1);
            for (size_t k = max_k; k > best; --k) {
                if (s.compare(s.size() - k, k, TAGS[t], k) == 0) { best = k; break; }
            }
        }
        return best;
    }

    std::string push(const std::string& chunk) {
        if (chunk.empty()) return {};
        if (in_tool) { tool_buf.append(chunk); return {}; }
        pending.append(chunk);
        size_t p1 = pending.find("<tool_call>");
        size_t p2 = pending.find("<function=");
        size_t pos = p1 < p2 ? p1 : p2;
        if (pos != std::string::npos) {
            std::string pre = pending.substr(0, pos);
            tool_buf.append(pending, pos, std::string::npos);
            pending.clear();
            in_tool = true;
            if (!saw_non_ws) {
                bool pre_all_ws = true;
                for (char c : pre) {
                    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { pre_all_ws = false; break; }
                }
                if (pre_all_ws) return {};
                saw_non_ws = true;
            }
            return pre;
        }
        if (!saw_non_ws) {
            size_t first_non_ws = 0;
            while (first_non_ws < pending.size() &&
                   (pending[first_non_ws] == ' ' || pending[first_non_ws] == '\t' ||
                    pending[first_non_ws] == '\r' || pending[first_non_ws] == '\n')) ++first_non_ws;
            if (first_non_ws == pending.size()) return {};
            size_t hold = partial_tag_suffix(pending);
            if (pending.size() - hold <= first_non_ws) return {};
            saw_non_ws = true;
        }
        size_t hold = partial_tag_suffix(pending);
        size_t emit_len = pending.size() - hold;
        if (emit_len == 0) return {};
        std::string out = pending.substr(0, emit_len);
        pending.erase(0, emit_len);
        return out;
    }

    void finish(std::string& tail_content, std::vector<ParsedToolCall>& calls) {
        tail_content.clear();
        calls.clear();
        if (!in_tool) {
            tail_content = std::move(pending);
            pending.clear();
            return;
        }
        extract_qwen_tool_calls(tool_buf, tail_content, calls);
        tool_buf.clear();
    }
};

// Returns: 1 = submitted greq_out, 0 = HTTP error sent cleanly (respect keep_alive), -1 = socket error (close conn)
static int build_gen_request(
    int fd, ServerCtx* sc, const HttpRequest& req, const char* tok_endpoint, const char* mm_endpoint,
    bool allow_multimodal, std::shared_ptr<GenRequest>& greq_out, bool& stream_out, std::string& req_model_out
) {
    if (allow_multimodal && sc->mm_client && mm_sidecar::has_multimodal_content(req.body)) {
        mm_sidecar::MMResult mm = sc->mm_client->encode_raw_request(req.body, mm_endpoint);
        if (!mm.ok) {
            bool sent = send_http_json(fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"" + json_escape(mm.error) + "\",\"type\":\"invalid_request_error\"}}",
                req.keep_alive);
            return sent ? 0 : -1;
        }
        if (mm.seq_len == 0u || mm.seq_len >= sc->eng->max_ctx()) {
            bool sent = send_http_json(fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"Prompt length (" + std::to_string(mm.seq_len) +
                ") exceeds or equals max_ctx (" + std::to_string(sc->eng->max_ctx()) +
                ")\",\"type\":\"invalid_request_error\"}}", req.keep_alive);
            return sent ? 0 : -1;
        }
        if (mm.num_mm_tokens > 0u && mm.hidden_size != Qwen38Config::H) {
            bool sent = send_http_json(fd, 500, "Internal Server Error",
                "{\"error\":{\"message\":\"Multimodal hidden_size mismatch\"}}", req.keep_alive);
            return sent ? 0 : -1;
        }
        int max_avail = std::max(1, (int)(sc->eng->max_ctx() - mm.seq_len - 1u));
        auto greq = std::make_shared<GenRequest>();
        greq->prompt_ids = std::move(mm.input_ids);
        greq->max_tokens = std::clamp(mm.parsed.max_tokens, 1, max_avail);
        greq->temperature = mm.parsed.temperature;
        greq->top_p = mm.parsed.top_p;
        greq->top_k = mm.parsed.top_k;
        greq->seed = mm.parsed.has_seed
            ? mm.parsed.seed
            : ((mm.parsed.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
                : 42ull);
        greq->in_thinking = mm.parsed.in_thinking;
        greq->stop_strings = std::move(mm.parsed.stop_strings);
        if (mm.num_mm_tokens > 0u) {
            greq->is_multimodal = true;
            greq->mm_positions = std::move(mm.mm_positions);
            greq->mm_embeds_bf16 = std::move(mm.mm_embeds_bf16);
            if (mm.has_position_ids_3d) {
                greq->position_ids_3d = std::move(mm.position_ids_3d);
                greq->mrope_delta = mm.mrope_delta;
            }
        }
        stream_out = mm.parsed.stream;
        req_model_out = std::move(mm.parsed.model);
        greq_out = std::move(greq);
        sc->worker->submit(greq_out);
        return 1;
    }

    ParsedPrompt pp;
    {
        NativeEngineWorker::TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(req.body, tok_endpoint);
        if (!pp.ok) {
            bool sent = send_http_json(fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"" + json_escape(pp.error) + "\",\"type\":\"invalid_request_error\"}}",
                req.keep_alive);
            return sent ? 0 : -1;
        }
        if (pp.ids.empty() || pp.ids.size() >= sc->eng->max_ctx()) {
            bool sent = send_http_json(fd, 400, "Bad Request",
                "{\"error\":{\"message\":\"Prompt length (" + std::to_string(pp.ids.size()) +
                ") exceeds or equals max_ctx (" + std::to_string(sc->eng->max_ctx()) +
                ")\",\"type\":\"invalid_request_error\"}}", req.keep_alive);
            return sent ? 0 : -1;
        }
        int max_avail = std::max(1, (int)(sc->eng->max_ctx() - pp.ids.size() - 1u));
        auto greq = std::make_shared<GenRequest>();
        greq->prompt_ids = std::move(pp.ids);
        greq->max_tokens = std::clamp(pp.max_tokens, 1, max_avail);
        greq->temperature = pp.temperature;
        greq->top_p = pp.top_p;
        greq->top_k = pp.top_k;
        greq->seed = pp.seed;
        greq->in_thinking = (std::strcmp(tok_endpoint, "completions") == 0) ? false : pp.in_thinking;
        greq->stop_strings = std::move(pp.stop_strings);
        stream_out = pp.stream;
        req_model_out = std::move(pp.req_model);
        greq_out = std::move(greq);
        sc->worker->submit(greq_out);
    }
    return 1;
}

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req) {
    std::shared_ptr<GenRequest> greq;
    bool stream = false;
    std::string req_model;
    int brc = build_gen_request(fd, sc, req, "openai", "/v1/chat/completions", true, greq, stream, req_model);
    if (brc <= 0) return (brc == 0) && req.keep_alive;

    std::string req_id = gen_hex_id("chatcmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(req_model.empty() ? sc->model_name : req_model);

    bool in_think = greq->in_thinking;
    StreamDetok detok;
    std::string content_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        bool first_delta = true;
        ToolStreamFilter tool_filter;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_timeout(ev, 5000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                bool cur_is_reason = in_think;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    std::string esc = json_escape(cur_delta);
                    sse_batch.append("data: {\"id\":\"");
                    sse_batch.append(req_id);
                    sse_batch.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
                    sse_batch.append(std::to_string(created));
                    sse_batch.append(",\"model\":\"");
                    sse_batch.append(esc_model);
                    sse_batch.append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) {
                        sse_batch.append("\"role\":\"assistant\",");
                        first_delta = false;
                    }
                    sse_batch.append(cur_is_reason ? "\"reasoning_content\":\"" : "\"content\":\"");
                    sse_batch.append(esc);
                    sse_batch.append("\"},\"finish_reason\":null}]}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    int32_t tid = ev.toks[i];
                    if (tid == TOK_THINK_CLOSE && in_think) {
                        std::string tail = detok.flush();
                        if (!tail.empty()) cur_delta.append(tail);
                        flush_delta();
                        detok.clear();
                        in_think = false;
                        cur_is_reason = false;
                        continue;
                    }
                    if (tid == TOK_THINK_OPEN) {
                        if (!in_think) {
                            std::string tail = detok.flush();
                            if (!tail.empty()) {
                                std::string ft = tool_filter.push(tail);
                                if (!ft.empty()) cur_delta.append(ft);
                            }
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            cur_is_reason = true;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        if (in_think) {
                            cur_delta.append(d);
                        } else {
                            if (!greq->stop_strings.empty()) {
                                content_tail.append(d);
                                if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                                for (const auto& st : greq->stop_strings) {
                                    if (content_tail.size() >= st.size() &&
                                        content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                        greq->cancelled.store(true);
                                        hit_stop = true;
                                        break;
                                    }
                                }
                            }
                            std::string fd_out = tool_filter.push(d);
                            if (!fd_out.empty()) cur_delta.append(fd_out);
                            if (hit_stop) break;
                        }
                    }
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string emit_t = in_think ? tail : tool_filter.push(tail);
                    if (!emit_t.empty()) {
                        std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created) + ",\"model\":\"" + esc_model +
                            "\",\"choices\":[{\"index\":0,\"delta\":{";
                        if (first_delta) { f.append("\"role\":\"assistant\","); first_delta = false; }
                        f.append(in_think ? "\"reasoning_content\":\"" : "\"content\":\"")
                         .append(json_escape(emit_t)).append("\"},\"finish_reason\":null}]}\n\n");
                        if (!send_chunk(fd, f)) return false;
                    }
                }
                break;
            }
        }
        std::string tail_content;
        std::vector<ParsedToolCall> parsed_calls;
        tool_filter.finish(tail_content, parsed_calls);
        if (!tail_content.empty()) {
            std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{";
            if (first_delta) { f.append("\"role\":\"assistant\","); first_delta = false; }
            f.append("\"content\":\"").append(json_escape(tail_content)).append("\"},\"finish_reason\":null}]}\n\n");
            if (!send_chunk(fd, f)) return false;
        }
        if (!parsed_calls.empty()) {
            finish_reason = "tool_calls";
            std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{";
            if (first_delta) { tc_chunk.append("\"role\":\"assistant\","); first_delta = false; }
            tc_chunk.append("\"tool_calls\":").append(format_tool_calls_json(parsed_calls, true))
                    .append("},\"finish_reason\":null}]}\n\n");
            if (!send_chunk(fd, tc_chunk)) return false;
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                int32_t tid = ev.toks[i];
                if (tid == TOK_THINK_CLOSE && in_think) {
                    reasoning_acc.append(detok.flush()); detok.clear(); in_think = false; continue;
                }
                if (tid == TOK_THINK_OPEN) {
                    if (!in_think) { content_acc.append(detok.flush()); detok.clear(); in_think = true; }
                    continue;
                }
                std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                if (!d.empty()) {
                    if (in_think) reasoning_acc.append(d);
                    else {
                        content_acc.append(d);
                        for (const auto& st : greq->stop_strings) {
                            if (content_acc.size() >= st.size() &&
                                content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                        if (hit_stop) break;
                    }
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            std::string tail = detok.flush();
            if (!tail.empty()) (in_think ? reasoning_acc : content_acc).append(tail);
            break;
        }
    }
    std::string clean_content;
    std::vector<ParsedToolCall> parsed_calls;
    extract_qwen_tool_calls(content_acc, clean_content, parsed_calls);
    if (!parsed_calls.empty()) finish_reason = "tool_calls";
    std::string body;
    body.reserve(clean_content.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(clean_content)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!parsed_calls.empty()) {
        body.append(",\"tool_calls\":").append(format_tool_calls_json(parsed_calls, false));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req) {
    std::shared_ptr<GenRequest> greq;
    bool stream = false;
    std::string req_model;
    int brc = build_gen_request(fd, sc, req, "completions", "/v1/completions", false, greq, stream, req_model);
    if (brc <= 0) return (brc == 0) && req.keep_alive;

    std::string req_id = gen_hex_id("cmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(req_model.empty() ? sc->model_name : req_model);
    StreamDetok detok;
    std::string text_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_timeout(ev, 5000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string delta;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        delta.append(d);
                        if (!greq->stop_strings.empty()) {
                            text_tail.append(d);
                            if (text_tail.size() > 256) text_tail.erase(0, text_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (text_tail.size() >= st.size() &&
                                    text_tail.compare(text_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                if (!delta.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(delta) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(tail) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) return false;
                }
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                if (!d.empty()) {
                    text_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (text_acc.size() >= st.size() &&
                            text_acc.compare(text_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body;
    body.reserve(text_acc.size() + 320);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"text_completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"text\":\"").append(json_escape(text_acc))
        .append("\",\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req) {
    std::shared_ptr<GenRequest> greq;
    bool stream = false;
    std::string req_model;
    int brc = build_gen_request(fd, sc, req, "anthropic", "/v1/messages", true, greq, stream, req_model);
    if (brc <= 0) return (brc == 0) && req.keep_alive;

    std::string msg_id = gen_hex_id("msg_", 20);
    std::string esc_model = json_escape(req_model.empty() ? sc->model_name : req_model);
    bool in_think = greq->in_thinking;
    StreamDetok detok;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"usage\":{\"input_tokens\":" + std::to_string((uint32_t)greq->prompt_ids.size()) +
            ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1;
        std::string content_tail;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_timeout(ev, 5000)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                int delta_btype = in_think ? 0 : 1;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (delta_btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = delta_btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(cur_delta)).append("\"}}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    int32_t tid = ev.toks[i];
                    if (tid == TOK_THINK_CLOSE && in_think) {
                        cur_delta.append(detok.flush());
                        flush_delta();
                        detok.clear();
                        in_think = false;
                        delta_btype = 1;
                        continue;
                    }
                    if (tid == TOK_THINK_OPEN) {
                        if (!in_think) {
                            cur_delta.append(detok.flush());
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            delta_btype = 0;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        cur_delta.append(d);
                        if (!in_think && !greq->stop_strings.empty()) {
                            content_tail.append(d);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (content_tail.size() >= st.size() &&
                                    content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\"},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                int32_t tid = ev.toks[i];
                if (tid == TOK_THINK_CLOSE && in_think) {
                    reasoning_acc.append(detok.flush()); detok.clear(); in_think = false; continue;
                }
                if (tid == TOK_THINK_OPEN) {
                    if (!in_think) { content_acc.append(detok.flush()); detok.clear(); in_think = true; }
                    continue;
                }
                std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                if (!d.empty()) {
                    if (in_think) reasoning_acc.append(d);
                    else {
                        content_acc.append(d);
                        for (const auto& st : greq->stop_strings) {
                            if (content_acc.size() >= st.size() &&
                                content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                        if (hit_stop) break;
                    }
                }
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            std::string tail = detok.flush();
            if (!tail.empty()) (in_think ? reasoning_acc : content_acc).append(tail);
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    struct ConnGuard {
        NativeEngineWorker* w;
        explicit ConnGuard(NativeEngineWorker* w_) : w(w_) { w->open_conns.fetch_add(1, std::memory_order_relaxed); }
        ~ConnGuard() { w->open_conns.fetch_sub(1, std::memory_order_release); w->pend_cv.notify_one(); }
    } cg(sc->worker);
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        if (!read_http_request(fd, rbuf, req)) break;
        bool ok = false;
        if (req.payload_too_large) {
            send_http_json(fd, 413, "Payload Too Large",
                "{\"error\":{\"message\":\"Request body exceeds 256 MiB limit\",\"type\":\"invalid_request_error\"}}", false);
            break;
        }
        if (req.method == "GET" && req.path == "/health") {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc, true), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/stats") {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc, false), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            ok = handle_openai_chat(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            ok = handle_openai_completions(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            ok = handle_anthropic_messages(fd, sc, req);
        } else {
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::string model_dir    = getenv("QWEN38_MODEL_DIR")    ? getenv("QWEN38_MODEL_DIR")    : (getenv("MODEL_DIR") ? getenv("MODEL_DIR") : "");
    std::string dflash_dir   = getenv("QWEN38_DFLASH_DIR")   ? getenv("QWEN38_DFLASH_DIR")   : (getenv("DRAFT_DIR") ? getenv("DRAFT_DIR") : "");
    std::string solospec_dir = getenv("QWEN38_SOLOSPEC_DIR") ? getenv("QWEN38_SOLOSPEC_DIR") : "";
    std::string draft_mode   = getenv("QWEN38_DRAFT_MODE")   ? getenv("QWEN38_DRAFT_MODE")   : "auto";
    std::string model_name   = getenv("QWEN38_MODEL_NAME")   ? getenv("QWEN38_MODEL_NAME")   : "qwen3.8-27b";
    std::string host         = getenv("QWEN38_HOST")         ? getenv("QWEN38_HOST")         : (getenv("HOST") ? getenv("HOST") : "0.0.0.0");
    int port                 = getenv("QWEN38_PORT")         ? atoi(getenv("QWEN38_PORT"))   : (getenv("PORT") ? atoi(getenv("PORT")) : 8111);
    uint32_t max_ctx         = getenv("QWEN38_MAX_CTX")      ? (uint32_t)atoi(getenv("QWEN38_MAX_CTX")) : (getenv("MAX_CTX") ? (uint32_t)atoi(getenv("MAX_CTX")) : 262144u);
    uint32_t default_slots   = 8u;
    {
        char brand[128] = {};
        size_t blen = sizeof(brand) - 1;
        if (::sysctlbyname("machdep.cpu.brand_string", brand, &blen, nullptr, 0) == 0 &&
            std::strstr(brand, "Ultra") != nullptr) {
            default_slots = (uint32_t)Qwen38Engine::MAX_SLOTS;
        }
    }
    uint32_t slots           = getenv("QWEN38_SLOTS")        ? (uint32_t)atoi(getenv("QWEN38_SLOTS"))   : default_slots;
    std::string shader_path;
    std::string repo_dir = ".";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--dflash-dir" || a == "--draft-dir") dflash_dir = next();
        else if (a == "--solospec-dir") solospec_dir = next();
        else if (a == "--draft-mode") draft_mode = next();
        else if (a == "--model-name") model_name = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--max-ctx") max_ctx = (uint32_t)atoi(next().c_str());
        else if (a == "--slots") slots = (uint32_t)atoi(next().c_str());
        else if (a == "--shader" || a == "--metallib") shader_path = next();
        else if (a == "--repo-dir") repo_dir = next();
    }

    setenv("QWEN38_DRAFT_MODE", draft_mode.c_str(), 1);
    if (shader_path.empty()) {
        std::string cand_lib = repo_dir + "/build/qwen38.metallib";
        std::string cand_src = repo_dir + "/metal/kernels_qwen38.metal";
        shader_path = (access(cand_lib.c_str(), R_OK) == 0) ? cand_lib : cand_src;
    }

    std::string eff_df   = (dir_exists(dflash_dir) && (draft_mode == "auto" || draft_mode == "dflash2")) ? dflash_dir : "";
    std::string eff_solo = (dir_exists(solospec_dir) && (draft_mode == "auto" || draft_mode == "solospec")) ? solospec_dir : "";

    auto t0 = std::chrono::steady_clock::now();

    // Move 37 R6: 3-Way Parallel Cold-Start (BPE detok || tokenizer_helper.py || Metal engine weight load)!
    BpeDetokenizer detok;
    TokenizerClient tok_client;
    std::atomic<bool> detok_ok{false}, tok_ok{false};
    std::string py_bin = getenv("QWEN38_PYTHON") ? getenv("QWEN38_PYTHON") : (repo_dir + "/.venv/bin/python");
    if (access(py_bin.c_str(), X_OK) != 0) py_bin = "/usr/bin/python3";
    std::string helper_py = repo_dir + "/tokenizer_helper.py";

    std::thread detok_thr([&]() { detok_ok.store(detok.load(model_dir + "/tokenizer.json")); });
    std::thread tok_thr([&]() { tok_ok.store(tok_client.start(py_bin, helper_py, model_dir)); });

    Qwen38Engine eng;
    bool eng_ok = eng.init(model_dir, shader_path, eff_df, max_ctx, slots, eff_solo);
    detok_thr.join();
    tok_thr.join();

    if (!eng_ok) {
        fprintf(stderr, "[qwen38-http] FATAL: engine init failed\n");
        tok_client.stop();
        return 1;
    }
    if (!detok_ok.load() || !tok_ok.load()) {
        fprintf(stderr, "[qwen38-http] FATAL: tokenizer init failed (detok=%d, helper=%d, model_dir=%s)\n",
                (int)detok_ok.load(), (int)tok_ok.load(), model_dir.c_str());
        tok_client.stop();
        return 1;
    }

    NativeEngineWorker worker;
    worker.start(&eng, slots);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    {
        mm_sidecar::Config mm_cfg;
        mm_cfg.model_dir = model_dir;
        sc.mm_client = std::make_unique<mm_sidecar::Client>(mm_cfg);
    }
    sc.model_name = model_name;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 256) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[qwen38-http] Ready on http://%s:%d in %.2fs (slots=%u, max_ctx=%u, mode=%s, df=%d, solo=%d)\n",
            host.c_str(), port, ready_s, worker.max_slots, max_ctx, draft_mode.c_str(),
            eng.dflash_enabled() ? 1 : 0, eng.solospec_enabled() ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &sc).detach();
    }

    if (sc.mm_client) sc.mm_client->stop();
    worker.shutdown();
    tok_client.stop();
    return 0;
}
