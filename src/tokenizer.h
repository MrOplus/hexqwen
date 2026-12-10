// GPT-2 style byte-level BPE tokenizer driven by the GGUF vocab and merges (Qwen 3.5 / 4 pre-tokenizer).
#pragma once
#include <stdint.h>

#include "gguf.h"

typedef struct hq_tokenizer hq_tokenizer;

hq_tokenizer *hq_tok_load(const gguf_ctx *g);
void hq_tok_free(hq_tokenizer *t);
// returns number of ids written (at most max); special tokens like <|im_start|> are recognised
int hq_tok_encode(const hq_tokenizer *t, const char *text, int32_t *ids, int max);
// decoded bytes of one token (not NUL-terminated); returns length
int hq_tok_piece(const hq_tokenizer *t, int32_t id, char *out, int max);
int hq_tok_n_vocab(const hq_tokenizer *t);
int32_t hq_tok_find(const hq_tokenizer *t, const char *token_text);  // exact vocab entry, -1 if absent
