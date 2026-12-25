#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "engine.hpp"

namespace {

struct SlotRuntime {
    bool active = false;
    int32_t cur_tok = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    float temp = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    bool in_think = false;
    bool solo_active = false;
    uint32_t df_full_streak = 0;
    uint32_t solo_cooldown = 0;
    float df_emit_ema = 5.5f;
    float solo_emit_ema = 11.0f;
};

struct Qwen38Handle {
    qwen38::Qwen38Engine eng;
    SlotRuntime rt[qwen38::Qwen38Engine::MAX_SLOTS];
    double df_ms_ema = 64.0;
    double solo_ms_ema = 122.0;
};

} // namespace

extern "C" {

void qwen38_set_qos_interactive(void) {
    mm_set_qos_interactive();
}

void* qwen38_create_v2(const char* model_dir, const char* metallib_path,
                       const char* dflash_dir, const char* solospec_dir, uint32_t max_ctx) {
    auto* h = new Qwen38Handle();
    std::string df = (dflash_dir && dflash_dir[0]) ? std::string(dflash_dir) : std::string();
    std::string ss = (solospec_dir && solospec_dir[0]) ? std::string(solospec_dir) : std::string();
    if (!h->eng.init(model_dir, metallib_path, df, max_ctx, qwen38::Qwen38Engine::MAX_SLOTS, ss)) {
        delete h;
        return nullptr;
    }
    h->df_ms_ema   = (h->eng.split_k() >= 6u) ? 44.0 : 64.0;
    h->solo_ms_ema = (h->eng.split_k() >= 6u) ? 72.0 : 122.0;
    return h;
}

void* qwen38_create(const char* model_dir, const char* metallib_path, const char* dflash_dir, uint32_t max_ctx) {
    return qwen38_create_v2(model_dir, metallib_path, dflash_dir, "", max_ctx);
}

void qwen38_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<Qwen38Handle*>(handle);
}

int32_t qwen38_slot_prefill(
    void* handle, int32_t slot,
    const int32_t* prompt_ids, uint32_t prompt_len,
    float temp, int32_t top_k, float top_p, uint64_t seed,
    uint32_t* cached_tokens_out, double* prefill_ms_out, int32_t* first_tok_out
) {
    if (!handle || slot < 0 || slot >= (int32_t)qwen38::Qwen38Engine::MAX_SLOTS || prompt_len == 0) return -1;
    auto* h = static_cast<Qwen38Handle*>(handle);
    if (prompt_len >= h->eng.max_ctx()) return -2;

    auto& r = h->rt[slot];
    r.active = true; r.temp = temp; r.top_k = top_k; r.top_p = top_p;
    r.rng = seed ? seed : (0x9E3779B97F4A7C15ull ^ (uint64_t)prompt_len);
    r.in_think = false;
    for (uint32_t i = (prompt_len > 8u ? prompt_len - 8u : 0u); i < prompt_len; ++i) {
        if (prompt_ids[i] == 248068) r.in_think = true;
        else if (prompt_ids[i] == 248069) r.in_think = false;
    }
    r.solo_active = false; r.df_full_streak = 0; r.solo_cooldown = 0; r.df_emit_ema = 5.5f; r.solo_emit_ema = 11.0f;

    std::vector<int32_t> prompt(prompt_ids, prompt_ids + prompt_len);
    uint32_t cached = 0;
    double pms = 0.0;
    int32_t first_tok = h->eng.prefill_slot_cached(
        slot, prompt, h->eng.dflash_enabled(), temp, top_k, top_p, r.rng, &cached, &pms
    );
    if (first_tok == 248068) r.in_think = true;
    else if (first_tok == 248069) r.in_think = false;
    r.cur_tok = first_tok;
    if (cached_tokens_out) *cached_tokens_out = cached;
    if (prefill_ms_out) *prefill_ms_out = pms;
    if (first_tok_out) *first_tok_out = first_tok;
    return 0;
}

void qwen38_slot_save_prefix(void* handle, int32_t slot) {
    if (!handle || slot < 0 || slot >= (int32_t)qwen38::Qwen38Engine::MAX_SLOTS) return;
    static_cast<Qwen38Handle*>(handle)->eng.commit_pending_prefix_snapshot(slot);
}

void qwen38_slot_release(void* handle, int32_t slot) {
    if (!handle || slot < 0 || slot >= (int32_t)qwen38::Qwen38Engine::MAX_SLOTS) return;
    auto* h = static_cast<Qwen38Handle*>(handle);
    h->rt[slot].active = false;
    h->eng.release_slot_kv(slot);
}

int32_t qwen38_step_c1(void* handle, int32_t slot, int32_t rem_tokens,
                       int32_t* emitted_out, int32_t* emitted_cnt_out) {
    if (!handle || slot < 0 || slot >= (int32_t)qwen38::Qwen38Engine::MAX_SLOTS) return -1;
    auto* h = static_cast<Qwen38Handle*>(handle);
    auto& eng = h->eng;
    auto& r = h->rt[slot];
    *emitted_cnt_out = 0;
    if (rem_tokens <= 0) return 0;

    uint32_t slen = eng.seq_len(slot);
    uint32_t cap  = eng.slot_kv_cap(slot);
    if (slen + 64u >= cap && cap < eng.max_ctx()) {
        eng.ensure_slot_kv_room(slot, std::min(eng.max_ctx(), slen + 4096u));
        cap = eng.slot_kv_cap(slot);
    }
    uint32_t room = (slen + 1u < cap) ? (cap - slen - 1u) : 0u;
    if (room == 0u) return -3;

    // 1. Zero-Cost Prompt-Lookup N-Gram Hybrid (0.00ms draft on file edits/refactors; 100% lossless!)
    if ((eng.solospec_enabled() || eng.dflash_enabled()) && eng.ngram_enabled() && rem_tokens >= 6 && room >= 34u) {
        std::vector<int32_t> em;
        em.reserve(32);
        int32_t bonus = 0;
        if (eng.ngram_try_step_slot(slot, r.cur_tok, r.temp, r.top_k, r.top_p, r.rng, em, bonus)) {
            int cnt = std::min<int>((int)em.size(), rem_tokens);
            for (int i = 0; i < cnt; ++i) emitted_out[i] = em[i];
            *emitted_cnt_out = cnt;
            r.cur_tok = bonus;
            return 0;
        }
    }

    // 2. Move 37 R5 Hardware-Adaptive Online tok/s Bandit Router (DFlash2 <-> SoloSpec)
    bool can_solo = eng.solospec_enabled() && rem_tokens >= 2 && room >= 34u;
    bool can_df   = eng.dflash_enabled()   && rem_tokens >= 2 && room >= 10u;
    double ratio = h->solo_ms_ema / std::max(h->df_ms_ema, 1.0);
    bool ultra_think_solo = r.in_think && (eng.split_k() >= 6u) && (ratio < 1.75) && (r.solo_cooldown == 0u);
    bool pick_solo = can_solo && (!can_df || r.solo_active || ultra_think_solo);

    if (pick_solo) {
        std::vector<int32_t> em;
        em.reserve(32);
        auto t0 = std::chrono::steady_clock::now();
        int32_t bonus = eng.solospec_step_slot(slot, r.cur_tok, r.temp, r.top_k, r.top_p, r.rng, em);
        double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (dt_ms > 5.0 && dt_ms < 500.0) h->solo_ms_ema = 0.85 * h->solo_ms_ema + 0.15 * dt_ms;
        for (int32_t t : em) {
            if (t == 248068) r.in_think = true;
            else if (t == 248069) r.in_think = false;
        }
        r.solo_emit_ema = 0.60f * r.solo_emit_ema + 0.40f * (float)em.size();
        if (can_df) {
            double solo_tps_cur = (double)em.size() / std::max(h->solo_ms_ema, 1.0);
            double solo_tps_ema = (double)r.solo_emit_ema / std::max(h->solo_ms_ema, 1.0);
            double df_tps_ref   = (double)std::max(r.df_emit_ema, 6.2f) / std::max(h->df_ms_ema, 1.0);
            if (solo_tps_cur < df_tps_ref * 0.98 && solo_tps_ema < df_tps_ref * 0.98) {
                r.solo_active = false;
                r.df_full_streak = 0u;
                r.solo_cooldown = 6u;
            }
        }
        int cnt = std::min<int>((int)em.size(), rem_tokens);
        for (int i = 0; i < cnt; ++i) emitted_out[i] = em[i];
        *emitted_cnt_out = cnt;
        r.cur_tok = bonus;
        return 0;
    }

    // 3. DFlash2 (4-Branch Adaptive Tree)
    if (can_df) {
        std::vector<int32_t> em;
        em.reserve(8);
        auto t0 = std::chrono::steady_clock::now();
        int32_t bonus = eng.dflash2_step_slot(slot, r.cur_tok, r.temp, r.top_k, r.top_p, r.rng, em);
        double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (dt_ms > 2.0 && dt_ms < 500.0) h->df_ms_ema = 0.85 * h->df_ms_ema + 0.15 * dt_ms;
        for (int32_t t : em) {
            if (t == 248068) r.in_think = true;
            else if (t == 248069) r.in_think = false;
        }
        r.df_emit_ema = 0.65f * r.df_emit_ema + 0.35f * (float)em.size();
        if (r.solo_cooldown > 0u) --r.solo_cooldown;
        if (em.size() >= 8u) {
            if (++r.df_full_streak >= 2u && can_solo && r.solo_cooldown == 0u) {
                r.solo_active = true;
                r.solo_emit_ema = (float)(ratio * 7.5);
            }
        } else {
            r.df_full_streak = 0u;
        }
        int cnt = std::min<int>((int)em.size(), rem_tokens);
        for (int i = 0; i < cnt; ++i) emitted_out[i] = em[i];
        *emitted_cnt_out = cnt;
        r.cur_tok = bonus;
        return 0;
    }

    int32_t sid = slot, nxt = 0;
    eng.forward_batch_decode(&sid, &r.cur_tok, 1u, &nxt);
    if (r.temp > 0.0f) {
        auto dist = qwen38::Qwen38Engine::build_filtered_dist(
            eng.last_logits(0), qwen38::Qwen38Config::VOCAB_SIZE, r.temp, r.top_k, r.top_p
        );
        nxt = qwen38::Qwen38Engine::sample_dist(dist, r.rng);
    }
    r.cur_tok = nxt;
    emitted_out[0] = nxt;
    *emitted_cnt_out = 1;
    return 0;
}

int32_t qwen38_step_batch(void* handle, const int32_t* slot_ids, int32_t B,
                          int32_t* emitted_out, int32_t* cnts_out) {
    if (!handle || B <= 0 || B > (int32_t)qwen38::Qwen38Engine::MAX_SLOTS) return -1;
    auto* h = static_cast<Qwen38Handle*>(handle);
    auto& eng = h->eng;

    int32_t anchors[qwen38::Qwen38Engine::MAX_SLOTS];
    float temps[qwen38::Qwen38Engine::MAX_SLOTS];
    int32_t top_ks[qwen38::Qwen38Engine::MAX_SLOTS];
    float top_ps[qwen38::Qwen38Engine::MAX_SLOTS];
    uint64_t rngs[qwen38::Qwen38Engine::MAX_SLOTS];
    bool all_df_room = eng.dflash_enabled();

    for (int i = 0; i < B; ++i) {
        int s = slot_ids[i];
        if (s < 0 || s >= (int32_t)qwen38::Qwen38Engine::MAX_SLOTS) return -1;
        uint32_t slen = eng.seq_len(s);
        uint32_t cap  = eng.slot_kv_cap(s);
        if (slen + 64u >= cap && cap < eng.max_ctx()) {
            eng.ensure_slot_kv_room(s, std::min(eng.max_ctx(), slen + 4096u));
            cap = eng.slot_kv_cap(s);
        }
        if (slen + 1u >= cap) return -3;
        if (slen + 10u >= cap) all_df_room = false;
        if (eng.df_len(s) != slen) all_df_room = false;
        anchors[i] = h->rt[s].cur_tok;
        temps[i]   = h->rt[s].temp;
        top_ks[i]  = h->rt[s].top_k;
        top_ps[i]  = h->rt[s].top_p;
        rngs[i]    = h->rt[s].rng;
    }

    if (all_df_room) {
        eng.dflash2_batch_step_k7(slot_ids, anchors, temps, top_ks, top_ps, rngs, (uint32_t)B, emitted_out, cnts_out);
        for (int i = 0; i < B; ++i) {
            int s = slot_ids[i];
            h->rt[s].rng = rngs[i];
            int cnt = cnts_out[i];
            if (cnt > 0) h->rt[s].cur_tok = emitted_out[i * 8 + (cnt - 1)];
        }
        return 0;
    }

    int32_t argmax_ids[qwen38::Qwen38Engine::MAX_SLOTS] = {};
    eng.forward_batch_decode(slot_ids, anchors, (uint32_t)B, argmax_ids);
    for (int i = 0; i < B; ++i) {
        int s = slot_ids[i];
        auto& r = h->rt[s];
        int32_t nxt = argmax_ids[i];
        if (r.temp > 0.0f) {
            auto dist = qwen38::Qwen38Engine::build_filtered_dist(
                eng.last_logits((uint32_t)i), qwen38::Qwen38Config::VOCAB_SIZE, r.temp, r.top_k, r.top_p
            );
            nxt = qwen38::Qwen38Engine::sample_dist(dist, r.rng);
        }
        r.cur_tok = nxt;
        emitted_out[i * 8] = nxt;
        cnts_out[i] = 1;
    }
    return 0;
}

void qwen38_get_dflash_stats(void* handle, uint64_t* cycles, uint64_t* proposed, uint64_t* accepted, uint64_t* emitted) {
    if (!handle) return;
    const auto& st = static_cast<Qwen38Handle*>(handle)->eng.dflash_stats();
    if (cycles) *cycles = st.cycles;
    if (proposed) *proposed = st.proposed;
    if (accepted) *accepted = st.accepted;
    if (emitted) *emitted = st.emitted;
}

} // extern "C"
