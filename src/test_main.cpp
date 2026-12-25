#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "engine.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model_dir> <metallib> [dflash_dir] [--profile]\n", argv[0]);
        return 1;
    }
    std::string model_dir = argv[1];
    std::string metallib  = argv[2];
    std::string dflash_dir;
    std::string solospec_dir;
    bool do_profile = false;
    bool do_solo_test = false;
    uint32_t max_ctx = 262144;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--profile") == 0) do_profile = true;
        else if (std::strcmp(argv[i], "--solospec") == 0) do_solo_test = true;
        else if (std::strcmp(argv[i], "--solospec-dir") == 0 && i + 1 < argc) solospec_dir = argv[++i];
        else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)std::atoi(argv[++i]);
        else dflash_dir = argv[i];
    }

    qwen38::Qwen38Engine eng;
    if (!eng.init(model_dir, metallib, dflash_dir, max_ctx, 1, solospec_dir)) return 1;

    std::vector<int32_t> prompt = {
        248045, 846, 198, 3710, 369, 220, 16, 22, 348, 220, 17, 18, 30,
        17308, 440, 1066, 279, 1324, 13, 248046, 198, 248045, 74455, 198,
        248068, 271, 248069, 271
    };
    eng.run_debug_trace(prompt);

    uint64_t rng = 42;
    uint32_t cached = 0;
    double pf_ms = 0;
    int32_t tok = eng.prefill_slot_cached(0, prompt, eng.dflash_enabled(), 0.0f, 0, 1.0f, rng, &cached, &pf_ms);
    printf("PREFILL: len=%zu pf_ms=%.2f first_tok=%d\n", prompt.size(), pf_ms, tok);

    if (do_profile) {
        eng.profile_breakdown(0, tok);
        return 0;
    }

    if (do_solo_test && eng.solospec_enabled()) {
        eng.profile_solospec();
        // Real tokenized prompt: "Write a clean Python implementation of quicksort and mergesort with unit tests."
        std::vector<int32_t> code_prompt = {
            248045, 846, 198, 7734, 264, 4101, 12654, 7873, 314, 3841, 6646, 321,
            78161, 366, 440, 4821, 6813, 13, 248046, 198, 248045, 74455, 198,
            248068, 271, 248069, 271
        };
        const size_t N_GEN = 128;
        // 1. Pure AR baseline (B=1)
        uint32_t c0 = 0;
        int32_t ar_cur = eng.prefill_slot_cached(0, code_prompt, false, 0.0f, 0, 1.0f, rng, &c0, &pf_ms);
        std::vector<int32_t> ar_toks = {ar_cur};
        auto ta0 = std::chrono::steady_clock::now();
        while (ar_toks.size() < N_GEN && ar_cur != 248044 && ar_cur != 248046) {
            int32_t sid = 0, nxt = 0;
            eng.forward_batch_decode(&sid, &ar_cur, 1u, &nxt);
            ar_cur = nxt;
            ar_toks.push_back(ar_cur);
        }
        double ar_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta0).count();
        printf("AR      (%zu toks, %.2f tok/s)\n", ar_toks.size(), (ar_toks.size() - 1) / std::max(ar_s, 1e-6));

        // 2. SoloSpec (100% lossless tree verify!)
        int32_t sp_cur = eng.prefill_slot_cached(0, code_prompt, false, 0.0f, 0, 1.0f, rng, &c0, &pf_ms);
        std::vector<int32_t> sp_toks = {sp_cur};
        auto ts0 = std::chrono::steady_clock::now();
        while (sp_toks.size() < N_GEN && sp_cur != 248044 && sp_cur != 248046) {
            std::vector<int32_t> em;
            sp_cur = eng.solospec_step_slot(0, sp_cur, 0.0f, 0, 1.0f, rng, em);
            for (auto x : em) {
                sp_toks.push_back(x);
                if (x == 248044 || x == 248046 || sp_toks.size() >= N_GEN) break;
            }
        }
        double sp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
        const auto& st = eng.dflash_stats();
        bool match = (ar_toks == sp_toks);
        size_t first_diff = 0;
        while (first_diff < std::min(ar_toks.size(), sp_toks.size()) && ar_toks[first_diff] == sp_toks[first_diff]) ++first_diff;
        printf("SOLOSPEC(%zu toks, %.2f tok/s, cycles=%llu, mean_emit=%.2f, parity=%s first_diff=%zu/%zu)\n",
               sp_toks.size(), (sp_toks.size() - 1) / std::max(sp_s, 1e-6),
               (unsigned long long)st.cycles, st.cycles ? (double)st.emitted / st.cycles : 0.0,
               match ? "EXACT_PASS" : "MISMATCH", first_diff, ar_toks.size());
        if (!match && first_diff < ar_toks.size() && first_diff < sp_toks.size()) {
            printf("  MISMATCH at idx=%zu: AR=%d vs SOLO=%d\n", first_diff, ar_toks[first_diff], sp_toks[first_diff]);
        }
        return match ? 0 : 2;
    }

    if (eng.dflash_enabled()) {
        std::vector<int32_t> df_toks = {tok};
        int32_t cur = tok;
        auto td0 = std::chrono::steady_clock::now();
        while (df_toks.size() < 16 && cur != 248044 && cur != 248046) {
            std::vector<int32_t> em;
            cur = eng.dflash2_step_slot(0, cur, 0.0f, 0, 1.0f, rng, em);
            for (auto x : em) {
                df_toks.push_back(x);
                if (x == 248044 || x == 248046 || df_toks.size() >= 16) break;
            }
        }
        double df_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        const auto& st = eng.dflash_stats();
        printf("DFLASH2 (%zu toks, %.2f tok/s, mean_emit=%.2f, acc=%.1f%%):",
               df_toks.size(), (df_toks.size() - 1) / std::max(df_s, 1e-6),
               st.cycles ? (double)st.emitted / st.cycles : 0.0,
               st.proposed ? 100.0 * st.accepted / st.proposed : 0.0);
        for (auto t : df_toks) printf(" %d", t);
        printf("\n");
    }
    return 0;
}
