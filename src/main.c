// hexqwen CLI: greedy decode from a text prompt (built-in BPE tokenizer) or token ids.
//   hexqwen -m model-00001-of-00002.gguf -i "id,id,..." [-n 32] [-c 4096] [--dump] [--route-log file]
// HQ_DUMP: --dump prints sum/first values of each named intermediate (compare with llama-eval-callback).
#include <math.h>
#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "model.h"
#include "npu.h"
#include "tokenizer.h"

static int dump_pos = 0;
static int dump_only_pos = -1;

static void dump_cb(const char *name, int layer, const float *x, int n) {
    if (dump_only_pos >= 0 && dump_pos != dump_only_pos) return;
    double s = 0, s2 = 0;
    for (int i = 0; i < n; i++) { s += x[i]; s2 += (double) x[i] * x[i]; }
    char nm[96]; if (layer >= 0) snprintf(nm, sizeof(nm), "%s-%d", name, layer); else snprintf(nm, sizeof(nm), "%s", name);
    printf("DUMP pos=%d %s n=%d sum=%.6f sumsq=%.6f [", dump_pos, nm, n, s, s2);
    for (int i = 0; i < n && i < 6; i++) printf("%s%.5f", i ? ", " : "", x[i]);
    printf("]\n");
}

static FILE *route_f;
static int route_pos;
static void route_cb(void *user, int layer, const int *e, int k) {
    (void) user;
    fprintf(route_f, "%d %d", route_pos, layer);
    for (int i = 0; i < k; i++) fprintf(route_f, " %d", e[i]);
    fputc('\n', route_f);
}

static int argmax(const float *l, int n) {
    int best = 0;
    for (int v = 1; v < n; v++) if (l[v] > l[best]) best = v;
    return best;
}

// temperature + top-k + top-p sampling
static int sample(const float *logits, int n, float temp, int top_k, float top_p, unsigned long long *rng) {
    enum { KMAX = 256 };
    if (top_k <= 0 || top_k > KMAX) top_k = KMAX;
    int idx[KMAX];
    float val[KMAX];
    int k = 0;
    for (int v = 0; v < n; v++) {  // keep the top_k largest logits, sorted descending
        float x = logits[v];
        if (k == top_k && x <= val[k - 1]) continue;
        int j = k < top_k ? k++ : k - 1;
        while (j > 0 && val[j - 1] < x) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--; }
        val[j] = x;
        idx[j] = v;
    }
    double p[KMAX], sum = 0;
    for (int i = 0; i < k; i++) { p[i] = exp((val[i] - val[0]) / temp); sum += p[i]; }
    double cum = 0;
    int cut = k;
    for (int i = 0; i < k; i++) {
        cum += p[i] / sum;
        if (cum >= top_p) { cut = i + 1; break; }
    }
    double tot = 0;
    for (int i = 0; i < cut; i++) tot += p[i];
    *rng ^= *rng << 13; *rng ^= *rng >> 7; *rng ^= *rng << 17;
    double r = (double) (*rng >> 11) / 9007199254740992.0 * tot;
    for (int i = 0; i < cut; i++) {
        r -= p[i];
        if (r <= 0) return idx[i];
    }
    return idx[cut - 1];
}

// FNV-1a of the raw logits (HQ_LOGITS_HASH=1: one line per generated token, to compare code paths bit for bit)
static unsigned long long logits_hash(const float *l, int n) {
    const unsigned char *p = (const unsigned char *) l;
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < (size_t) n * sizeof(float); i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
#ifdef __ANDROID__
    // SM8650: cpu0-1 are little cores; a static split waits on them, so use the 6 big cores
    if (!getenv("OMP_NUM_THREADS")) {
        setenv("OMP_NUM_THREADS", "6", 1);
        setenv("OMP_PLACES", "{2},{3},{4},{5},{6},{7}", 1);
        setenv("OMP_PROC_BIND", "close", 1);
    }
    if (!getenv("OMP_SCHEDULE")) setenv("OMP_SCHEDULE", "dynamic,32", 1);
#endif
    const char *path = NULL, *ids = NULL, *route_path = NULL, *prompt_text = NULL;
    int chat = 0, tokenize_only = 0, top_k = 20, batch = 512, interactive = 0;
    float temp = 0.0f, top_p = 0.95f;
    unsigned long long seed = 0x9E3779B97F4A7C15ull;
    int n_gen = 256, n_ctx = 4096, dump = 0, n_io = 8, dense_ram = 0, no_npu = 0, mtp = 0;
    double ec_gb = -1, npu_min_mb = 4;
    const char *npu_dir = NULL, *npu_ex_log = NULL;
    double npu_ex_gb = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) path = argv[++i];
        else if (!strcmp(argv[i], "-i") && i + 1 < argc) ids = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt_text = argv[++i];
        else if (!strcmp(argv[i], "--chat")) chat = 1;
        else if (!strcmp(argv[i], "-I") || !strcmp(argv[i], "--interactive")) interactive = 1;
        else if (!strcmp(argv[i], "--tokenize-only")) tokenize_only = 1;
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) top_p = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10) | 1;
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) n_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump")) dump = 1;
        else if (!strcmp(argv[i], "--dump-pos") && i + 1 < argc) { dump = 1; dump_only_pos = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--route-log") && i + 1 < argc) route_path = argv[++i];
        else if (!strcmp(argv[i], "--stream-experts") && i + 1 < argc) ec_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--io") && i + 1 < argc) n_io = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dense-ram")) dense_ram = 1;
        else if (!strcmp(argv[i], "--npu") && i + 1 < argc) npu_dir = argv[++i];
        else if (!strcmp(argv[i], "--no-npu")) no_npu = 1;
        else if (!strcmp(argv[i], "--mtp")) mtp = 1;
        else if (!strcmp(argv[i], "--npu-min-mb") && i + 1 < argc) npu_min_mb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--npu-experts") && i + 2 < argc) { npu_ex_log = argv[++i]; npu_ex_gb = atof(argv[++i]); }
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
#ifdef __ANDROID__
    static char model_default[1024];
    if (!path) {
        char exe[1024];
        ssize_t l = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (l > 0) {
            exe[l] = 0;
            char *slash = strrchr(exe, '/');
            if (slash) *slash = 0;
            snprintf(model_default, sizeof(model_default), "%s/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", exe);
            if (access(model_default, R_OK) == 0) path = model_default;
        }
    }
#endif
    if (!path || (!ids && !prompt_text && !interactive)) {
        fprintf(stderr, "usage: hexqwen [-m model.gguf] (-I | -p \"text\" [--chat] | -i \"id,id,...\") [-n N] [-c CTX] [--temp T] [--batch N]\n"
                        "               [--stream-experts GB] [--no-npu] [--npu DIR] [--io N] [--dense-ram] [--dump] [--route-log F]\n"
                        "               [--mtp]  (greedy only: draft the token after next with the MTP block, verify both in one pass)\n");
        return 1;
    }


    if (getenv("HQ_EMULATE_GGML")) hq_emulate_ggml = atoi(getenv("HQ_EMULATE_GGML"));
#ifdef __ANDROID__
    // phone defaults: dense weights in RAM, 3 GB expert cache, NPU library from npu/ next to the binary
    static char npu_default[1024];
    if (ec_gb < 0) ec_gb = 3.0;
    if (ec_gb > 0) dense_ram = 1;
    if (!npu_dir && !no_npu) {
        char exe[1024];
        ssize_t l = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (l > 0) {
            exe[l] = 0;
            char *slash = strrchr(exe, '/');
            if (slash) *slash = 0;
            snprintf(npu_default, sizeof(npu_default), "%s/npu/libhqnpu_skel.so", exe);
            if (access(npu_default, R_OK) == 0) {
                snprintf(npu_default, sizeof(npu_default), "%s/npu", exe);
                npu_dir = npu_default;
            }
        }
    }
#endif
    if (ec_gb < 0) ec_gb = 0;
    if (no_npu) npu_dir = NULL;
    if (mtp && (temp > 0 || interactive || dump || route_path)) {
        fprintf(stderr, "--mtp: greedy one-shot decoding only (no --temp, -I, --dump, --route-log); ignored\n");
        mtp = 0;
    }
    hq_opts o = {n_ctx, ec_gb, n_io, dense_ram, npu_dir, npu_min_mb, npu_ex_log, npu_ex_gb, mtp};
    hq_model *m = hq_load_ex(path, &o);
    if (!m) return 1;

    hq_tokenizer *tok = hq_tok_load(m->g);
    static int32_t prompt[8192];
    int n_prompt = 0;
    if (ids) {
        for (const char *p = ids; *p && n_prompt < 8192;) {
            prompt[n_prompt++] = (int32_t) strtol(p, (char **) &p, 10);
            while (*p == ',' || *p == ' ') p++;
        }
    } else if (prompt_text) {
        static char text[65536];
        if (chat)
            snprintf(text, sizeof(text),
                     "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>",
                     prompt_text);
        else
            snprintf(text, sizeof(text), "%s", prompt_text);
        n_prompt = hq_tok_encode(tok, text, prompt, 8192);
        fprintf(stderr, "prompt tokens (%d):", n_prompt);
        for (int i = 0; i < n_prompt; i++) fprintf(stderr, " %d", prompt[i]);
        fprintf(stderr, "\n");
    }
    if (tokenize_only) {
        for (int i = 0; i < n_prompt; i++) printf("%s%d", i ? ", " : "[", prompt[i]);
        printf("]\n");
        return 0;
    }
    int32_t eos = (int32_t) gguf_get_int(m->g, "tokenizer.ggml.eos_token_id", -1);
    if (interactive) {
        // multi-turn chat: the model state carries over, each turn only processes its new tokens
        static char line[16384], text[20000];
        static int32_t toks[8192];
        char piece[256];
        int turn = 0;
        fprintf(stderr, "interactive chat: type a message, /exit to quit\n");
        for (;;) {
            printf("\n> ");
            fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) break;
            line[strcspn(line, "\r\n")] = 0;
            if (!strcmp(line, "/exit")) break;
            if (!line[0]) continue;
            if (turn++ == 0)
                snprintf(text, sizeof(text), "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>", line);
            else  // the previous answer stopped before its <|im_end|>
                snprintf(text, sizeof(text), "<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>", line);
            int nt = hq_tok_encode(tok, text, toks, 8192);
            if (m->n_past + nt + n_gen >= m->n_ctx) { printf("(context full, restart to continue)\n"); break; }
            double ta = now_s();
            for (int i = 0; i < nt; i += batch) hq_forward_batch(m, toks + i, nt - i < batch ? nt - i : batch);
            double tb = now_s();
            int ng = 0;
            for (; ng < n_gen; ng++) {
                int32_t nx = temp > 0 ? sample(m->logits, m->hp.n_vocab, temp, top_k, top_p, &seed) : argmax(m->logits, m->hp.n_vocab);
                if (nx == eos) break;
                fwrite(piece, 1, hq_tok_piece(tok, nx, piece, sizeof(piece)), stdout);
                fflush(stdout);
                hq_forward(m, nx);
            }
            double tc = now_s();
            fprintf(stderr, "\n[%d prompt tokens %.1f tok/s, %d generated %.1f tok/s, context %d/%d]\n", nt, nt / (tb - ta), ng,
                    ng / (tc - tb + 1e-9), m->n_past, m->n_ctx);
        }
        hq_tok_free(tok);
        hq_free(m);
        return 0;
    }
    if (dump) hq_dump = dump_cb;
    if (route_path) {
        route_f = fopen(route_path, "w");
        m->on_route = route_cb;
    }

    double t0 = now_s();
    if (batch > 1 && !dump && !route_path) {
        for (int i = 0; i < n_prompt; i += batch) hq_forward_batch(m, prompt + i, n_prompt - i < batch ? n_prompt - i : batch);
    } else {
        for (int i = 0; i < n_prompt; i++) {
            dump_pos = route_pos = m->n_past;
            hq_forward(m, prompt[i]);
        }
    }
    double t1 = now_s();
    fprintf(stderr, "prompt: %d tokens in %.2f s (%.2f tok/s)\n", n_prompt, t1 - t0, n_prompt / (t1 - t0));
    if (getenv("HQ_LOGITS_OUT")) {  // raw fp32 logits after the prompt, for comparing code paths
        FILE *lf = fopen(getenv("HQ_LOGITS_OUT"), "wb");
        if (lf) { fwrite(m->logits, sizeof(float), m->hp.n_vocab, lf); fclose(lf); }
    }

    char piece[256];
    if (ids) {
        printf("GEN");
    } else if (!chat) {  // echo the plain-text prompt so the continuation reads naturally
        for (int i = 0; i < n_prompt; i++) fwrite(piece, 1, hq_tok_piece(tok, prompt[i], piece, sizeof(piece)), stdout);
    }
    int32_t next = 0;
    int lhash = getenv("HQ_LOGITS_HASH") != NULL;
    int bad_draft = getenv("HQ_MTP_BADDRAFT") ? atoi(getenv("HQ_MTP_BADDRAFT")) : 0;  // test: spoil every Nth draft
    long n_single = 0, n_draft = 0, n_fwd_tokens = 0;
    double t2 = now_s();
    for (int i = 0; i < n_gen; i++) {
        next = temp > 0 ? sample(m->logits, m->hp.n_vocab, temp, top_k, top_p, &seed) : argmax(m->logits, m->hp.n_vocab);
        if (lhash) fprintf(stderr, "LH %d %d %016llx\n", i, next, logits_hash(m->logits, m->hp.n_vocab));
        if (next == eos) { n_gen = i + 1; break; }
        if (ids) printf(" %d", next);
        else fwrite(piece, 1, hq_tok_piece(tok, next, piece, sizeof(piece)), stdout);
        fflush(stdout);
        if (i + 1 == n_gen) break;
        dump_pos = route_pos = m->n_past;
        if (m->mtp && i + 2 < n_gen && m->n_past + 2 <= m->n_ctx) {
            // two tokens per pass: draft the token after `next` with the MTP block, run [next, draft] through
            // the trunk together; the draft is kept only if it is what the trunk itself predicts after `next`
            int32_t d = hq_mtp_draft(m, next);
            n_draft++;
            if (getenv("HQ_MTP_TRACE")) {  // draft logits, to compare with llama.cpp's MTP context
                int b2 = -1, b3 = -1;
                for (int v = 0; v < m->hp.n_vocab; v++) {
                    if (v == d) continue;
                    if (b2 < 0 || m->mtp_logits[v] > m->mtp_logits[b2]) { b3 = b2; b2 = v; }
                    else if (b3 < 0 || m->mtp_logits[v] > m->mtp_logits[b3]) b3 = v;
                }
                fprintf(stderr, "MTPD pos %d token %d draft %d (%.3f) then %d (%.3f) %d (%.3f)\n", m->n_past, next, d, m->mtp_logits[d], b2,
                        m->mtp_logits[b2], b3, m->mtp_logits[b3]);
            }
            if (bad_draft > 0 && n_draft % bad_draft == 0) d ^= 1;
            if (hq_forward_pair(m, next, d)) {
                n_fwd_tokens += 2;
                i++;
                if (lhash) fprintf(stderr, "LH %d %d %016llx\n", i, d, logits_hash(m->pair_logits, m->hp.n_vocab));
                if (d == eos) { n_gen = i + 1; break; }
                if (ids) printf(" %d", d);
                else fwrite(piece, 1, hq_tok_piece(tok, d, piece, sizeof(piece)), stdout);
                fflush(stdout);
            } else {
                n_fwd_tokens++;
            }
            continue;
        }
        hq_forward(m, next);
        n_single++;
        n_fwd_tokens++;
    }
    double t3 = now_s();
    printf("\n");
    fflush(stdout);
    fprintf(stderr, "gen: %d tokens in %.2f s (%.2f tok/s)\n", n_gen, t3 - t2, (n_gen - 1) / (t3 - t2 + 1e-9));
    if (m->mtp) {
        long passes = (long) hq_mtp_passes + n_single;
        fprintf(stderr, "mtp: %ld trunk passes (%lld two-token, %ld single) advanced %ld tokens = %.2f tokens/pass; drafts accepted %lld/%lld (%.1f%%)\n",
                passes, (long long) hq_mtp_passes, n_single, n_fwd_tokens, passes ? (double) n_fwd_tokens / passes : 0.0,
                (long long) hq_mtp_accepted, (long long) hq_mtp_passes, hq_mtp_passes ? 100.0 * hq_mtp_accepted / hq_mtp_passes : 0.0);
        fprintf(stderr, "mtp: MTP block %.1f ms per draft (%ld drafts), KV fills %.2f s total (prompt + accepted drafts); "
                        "distinct routed experts per layer in two-token passes %.2f (of %d routed)\n",
                n_draft ? 1e3 * hq_mtp_draft_s / n_draft : 0.0, n_draft, hq_mtp_fill_s,
                hq_mtp_pair_layers ? (double) hq_mtp_pair_exp / hq_mtp_pair_layers : 0.0, 2 * m->hp.n_expert_used);
    }
    if (getenv("HQ_REPLAY")) {
        // run the same tokens again, one at a time, with the expert cache as it is now: with a cache
        // large enough for the run this measures the speed without flash waits
        int nt = m->n_past;
        int32_t *toks = malloc(sizeof(int32_t) * nt);
        memcpy(toks, m->tokens, sizeof(int32_t) * nt);
        ec_stats s0 = {0};
        if (m->ec) ec_get_stats(m->ec, &s0);
        hq_reset(m);
        memset(hq_prof, 0, sizeof(double) * 8);
        memset(hq_prof_dn, 0, sizeof(double) * 4);
        memset(hq_prof_hc, 0, sizeof(double) * 4);
        double tr0 = now_s();
        for (int i = 0; i < nt; i++) hq_forward(m, toks[i]);
        double tr1 = now_s();
        fprintf(stderr, "replay: %d tokens one at a time in %.2f s (%.2f tok/s)\n", nt, tr1 - tr0, nt / (tr1 - tr0));
        if (m->ec) {
            ec_stats s1;
            ec_get_stats(m->ec, &s1);
            fprintf(stderr, "replay experts: %llu misses, wait %.2f s\n", (unsigned long long) (s1.misses - s0.misses), s1.wait_s - s0.wait_s);
        }
        free(toks);
    }
    if (m->ec) {
        ec_stats st;
        ec_get_stats(m->ec, &st);
        fprintf(stderr, "experts: hit %.1f%% (%llu/%llu), read %.2f GB, wait %.2f s, evictions %llu, cache %.2f/%.2f GB\n",
                100.0 * st.hits / (st.hits + st.misses + 1e-9), (unsigned long long) st.hits,
                (unsigned long long) (st.hits + st.misses), st.bytes_read / 1e9, st.wait_s,
                (unsigned long long) st.evictions, st.used_bytes / 1e9, st.budget_bytes / 1e9);
        if (st.n_timed)
            fprintf(stderr, "expert misses: %llu; per miss: queued %.3f ms, reading %.3f ms; per wait: resume after data ready %.3f ms (%llu waits); alloc+evict total %.2f s\n",
                    (unsigned long long) st.n_timed, 1e3 * st.t_queue / st.n_timed, 1e3 * st.t_read / st.n_timed,
                    st.n_waited ? 1e3 * st.t_wake / st.n_waited : 0.0, (unsigned long long) st.n_waited, st.t_alloc);
        if (st.spec_loads)
            fprintf(stderr, "speculative loads: %llu issued, %llu used by the next layer (%.1f%%)\n",
                    (unsigned long long) st.spec_loads, (unsigned long long) st.spec_used,
                    100.0 * st.spec_used / st.spec_loads);
        if (hq_xpred[4])
            fprintf(stderr, "cross-layer predictor (dry run): routed experts within the guess's top 8 %.1f%%, 12 %.1f%%, 16 %.1f%%, 24 %.1f%%\n",
                    100.0 * hq_xpred[0] / hq_xpred[4], 100.0 * hq_xpred[1] / hq_xpred[4], 100.0 * hq_xpred[2] / hq_xpred[4],
                    100.0 * hq_xpred[3] / hq_xpred[4]);
        if (hq_pred_total) fprintf(stderr, "expert prediction: %.1f%% of routed experts were prefetched early\n", 100.0 * hq_pred_hits / hq_pred_total);
    }
    {
        double tot = 0;
        for (int i = 0; i < 8; i++) tot += hq_prof[i];
        int nt = m->n_past;
        fprintf(stderr, "profile (%d tokens, ms/token):", nt);
        for (int i = 0; i < 8; i++) if (hq_prof[i] > 0) fprintf(stderr, " %s %.1f", hq_prof_names[i], 1e3 * hq_prof[i] / nt);
        fprintf(stderr, " | total %.1f\n", 1e3 * tot / nt);
        fprintf(stderr, "  deltanet ms/token: in-proj %.1f conv+norm %.1f recurrence %.1f out-proj %.1f\n", 1e3 * hq_prof_dn[0] / nt,
                1e3 * hq_prof_dn[1] / nt, 1e3 * hq_prof_dn[2] / nt, 1e3 * hq_prof_dn[3] / nt);
        fprintf(stderr, "  hc_mix ms/token (per-token path): norms %.1f down %.1f up %.1f mix %.1f\n", 1e3 * hq_prof_hc[0] / nt,
                1e3 * hq_prof_hc[1] / nt, 1e3 * hq_prof_hc[2] / nt, 1e3 * hq_prof_hc[3] / nt);
        if (hq_prof_att[0] + hq_prof_att[1] > 0)
            fprintf(stderr, "  attention ms/token (batched prompt): projections %.1f per-token core %.1f\n", 1e3 * hq_prof_att[0] / nt,
                    1e3 * hq_prof_att[1] / nt);
    }
    {
        double nms;
        long ncalls;
        hq_npu_stats(&nms, &ncalls);
        if (hq_qsa_tokens) fprintf(stderr, "qsa: %lld token-layer attentions used sparse block selection\n", (long long) hq_qsa_tokens);
        if (hq_gpu_routed)
            fprintf(stderr, "gpu experts: %.1f%% of routed experts ran on the GPU (share now %.2f%s), CPU waited %.1f ms/token for it\n",
                    100.0 * hq_gpu_routed / hq_gpu_routed_total, hq_gpu_frac, hq_gpu_fixed ? ", fixed" : ", adaptive",
                    1e3 * hq_gpu_wait_s / m->n_past);
        if (hq_npu_routed_total) fprintf(stderr, "npu experts: %.1f%% of routed experts ran on the NPU\n", 100.0 * hq_npu_routed / hq_npu_routed_total);
        if (ncalls) fprintf(stderr, "npu: %ld calls, %.1f ms/token (%.0f us/call incl. quantize+RPC)\n", ncalls, nms / m->n_past, 1e3 * nms / ncalls);
        double dsp_s, dsp_a;
        hq_npu_dsp_stats(&dsp_s, &dsp_a);
        if (dsp_s + dsp_a > 0)
            fprintf(stderr, "npu: DSP busy %.1f ms/token in blocking calls (host saw %.1f), %.1f ms/token in async packets\n",
                    dsp_s / m->n_past, nms / m->n_past, dsp_a / m->n_past);
    }
    if (route_f) fclose(route_f);
    hq_tok_free(tok);
    hq_free(m);
    return 0;
}
