// Qwen4-35B-A3B ("qwen4exp") CPU reference forward pass, one token at a time.
#pragma once
#include <stdint.h>

#include "expert_cache.h"
#include "gguf.h"
#include "npu.h"

#define HQ_MAX_LAYERS 64
#define HQ_MAX_PLE_HEADS 32

typedef struct {
    const gguf_tensor *hc_attn_norm, *hc_attn_up, *hc_attn_down_inject;
    const gguf_tensor *hc_ffn_norm, *hc_ffn_up, *hc_ffn_down_inject;
    // DeltaNet
    const gguf_tensor *qkvz, *ssm_conv1d, *ssm_dt, *ssm_a, *ssm_beta_alpha, *ssm_norm, *ssm_out;
    // full attention (QSA)
    const gguf_tensor *wq, *wk, *wv, *wo, *q_norm, *k_norm;
    const gguf_tensor *idx_q, *idx_k, *idx_q_norm, *idx_k_norm;
    // PLE
    const gguf_tensor *ple_key, *ple_value, *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv1d;
    // MoE
    const gguf_tensor *gate_inp, *gate_exps, *up_exps, *down_exps;
    const gguf_tensor *gate_inp_shexp, *gate_shexp, *up_shexp, *down_shexp;
} hq_layer;

typedef struct {
    int n_layer, n_embd, n_vocab, hc, hc_lr;
    int n_head, n_head_kv, head_dim, n_rot;
    float rope_base, eps;
    int n_expert, n_expert_used, n_ff_exp, n_ff_shexp;
    int ssm_conv, ssm_state, ssm_groups, ssm_vheads, ssm_inner;
    int is_recr[HQ_MAX_LAYERS];
    int idx_heads, idx_dim, idx_top_k, kpool;
    int ple_layer, ple_ngram, ple_per_gram, ple_heads, ple_dim, ple_conv_k, ple_eos;
    uint64_t ple_mult[8];
    int64_t ple_off[HQ_MAX_PLE_HEADS], ple_vocab[HQ_MAX_PLE_HEADS];
} hq_hparams;

typedef struct {
    gguf_ctx *g;
    hq_hparams hp;
    hq_layer L[HQ_MAX_LAYERS];
    const gguf_tensor *tok_embd, *output, *ple_table;
    const gguf_tensor *hc_head_norm, *hc_head_down, *hc_head_up;

    // state
    int n_ctx, n_past;
    int32_t *tokens;          // token history (for PLE n-grams)
    uint16_t *kcache, *vcache;  // fp16 [attn_layer][n_ctx][n_head_kv*head_dim]
    float *idx_kraw, *idx_kpool;  // QSA indexer keys: raw [attn_layer][n_ctx][idx_dim], pooled [attn_layer][n_ctx/QSA_POOL+1][idx_dim]
    int attn_slot[HQ_MAX_LAYERS];
    float *conv_state;        // [recr_layer][ssm_conv-1][conv_ch]
    float *ssm_state;         // [recr_layer][vheads][S][S]
    int recr_slot[HQ_MAX_LAYERS];
    float *ple_hist;          // [(conv_k-1)*ngram][hc*n_embd]

    float *logits;

    // phone mode: experts streamed through a RAM cache, dense weights copied to RAM
    ec_ctx *ec;
    uint8_t *dense_ram;
    size_t dense_ram_bytes;

    // routed experts pinned on the NPU (from a routing profile), and the shared experts there
    hq_npu_expert_loc *npu_ex;  // [n_layer * n_expert]
    hq_npu_expert_loc shexp_loc[HQ_MAX_LAYERS];

    // routed experts on the GPU: expert cache arena in Vulkan memory (host mapping + device address)
    int gpu_on, gpu_chunks;
#define HQ_GPU_MAX_CHUNKS 16
    uint8_t *gpu_host[HQ_GPU_MAX_CHUNKS];
    uint64_t gpu_dev[HQ_GPU_MAX_CHUNKS];
    size_t gpu_size[HQ_GPU_MAX_CHUNKS];

    // routing log for expert-cache studies (optional)
    void (*on_route)(void *user, int layer, const int *experts, int n);
    void *route_user;

    // MTP draft head (hq_opts.mtp): the extra block blk.<n_layer> is L[hp.n_layer], with its own attention
    // KV slot that holds every committed position (input: previous position's trunk residual + this token)
    int mtp;
    const gguf_tensor *mtp_eh_proj, *mtp_enorm, *mtp_hnorm, *mtp_head_norm, *mtp_head_down, *mtp_head_up;
    float *h_last;            // [hc*n_embd] trunk residual (before the head mixer) of position n_past-1; zeros at 0
    float *mtp_logits;        // [n_vocab] draft logits of the last hq_mtp_draft
    float *pair_logits;       // [2][n_vocab] logits of both positions of the last hq_forward_pair
    float *pair_h;            // [2][hc*n_embd] their trunk residuals
    // rollback of a rejected draft token: its DeltaNet state update is written to ssm_alt (swapped with
    // ssm_state on accept); conv state and n-gram history are snapshotted before the draft token
    float *ssm_alt, *conv_snap, *ple_snap;
} hq_model;

typedef struct {
    int n_ctx;
    double expert_cache_gb;  // > 0: stream experts through a cache of this size
    int n_io;                // reader threads for the expert cache
    int dense_in_ram;        // copy non-expert weights (except embedding tables) into RAM
    const char *npu_libdir;  // non-NULL: offload large dense matvecs to the NPU (Android, HQ_NPU builds)
    double npu_min_mb;       // only tensors at least this large go to the NPU
    const char *npu_experts_log;  // routing log (--route-log output) used to pick experts to pin on the NPU
    double npu_experts_gb;        // NPU tile budget for pinned routed experts
    int mtp;                      // load the MTP block (blk.<n_layer>) for draft + verify decoding
} hq_opts;

hq_model *hq_load(const char *path, int n_ctx);
hq_model *hq_load_ex(const char *path, const hq_opts *o);
void hq_free(hq_model *m);
void hq_reset(hq_model *m);
// runs one token at position m->n_past, fills m->logits, advances n_past
void hq_forward(hq_model *m, int32_t token);
// prompt chunk: same result as calling hq_forward on each token, but weights are read once per chunk;
// only the last token's logits are computed
void hq_forward_batch(hq_model *m, const int32_t *tokens, int nt);

// ---- MTP draft + verify (greedy), only with hq_opts.mtp
// Draft of the token after `token`: `token` is the next token to be processed (position n_past, not yet
// run through the trunk). Runs the MTP block on (h_last, token), fills m->mtp_logits, returns their argmax.
int32_t hq_mtp_draft(hq_model *m, int32_t token);
// One trunk pass over [token, draft] at positions n_past, n_past+1. If the argmax of position n_past's
// logits equals `draft`, both are kept (returns 1, n_past += 2, m->logits = logits after the draft token);
// otherwise the draft token's effects are rolled back (returns 0, n_past += 1, m->logits = logits after
// `token`). m->pair_logits[0] always holds the logits after `token`.
int hq_forward_pair(hq_model *m, int32_t token, int32_t draft);
extern int64_t hq_mtp_passes, hq_mtp_accepted;         // pair passes, accepted drafts
extern int64_t hq_mtp_pair_exp, hq_mtp_pair_layers;    // distinct routed experts summed over (pair pass, layer)
extern double hq_mtp_draft_s, hq_mtp_fill_s;           // seconds in the MTP block: full drafts, KV-only fills

// debug dump hook: if set, called with named intermediate vectors
extern double hq_prof[8];
extern double hq_prof_dn[4];
extern double hq_prof_att[2];
extern double hq_prof_hc[4];
extern const char *hq_prof_names[8];
extern int64_t hq_pred_hits, hq_pred_total;
extern int64_t hq_npu_routed, hq_npu_routed_total;
extern int64_t hq_gpu_routed, hq_gpu_routed_total;
extern int64_t hq_qsa_tokens;
#define QSA_POOL 4  // attention.compress_ratios of the attention layers
extern float hq_gpu_frac;
extern int hq_gpu_fixed;
extern double hq_gpu_wait_s;
extern int64_t hq_xpred[5];
extern int hq_emulate_ggml;  // round activations like ggml CPU vec_dot (validation)
extern void (*hq_dump)(const char *name, int layer, const float *x, int n);
