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
    bool do_profile = false;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--profile") == 0) do_profile = true;
        else dflash_dir = argv[i];
    }

    qwen38::Qwen38Engine eng;
    if (!eng.init(model_dir, metallib, dflash_dir, 32768, 1)) return 1;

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
