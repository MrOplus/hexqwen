// Minimal GGUF v3 reader: mmap one or more split files, expose metadata and tensors.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { GGUF_MAX_DIMS = 4 };

typedef struct {
    char name[96];
    int type;                  // hq_type
    int n_dims;
    int64_t ne[GGUF_MAX_DIMS]; // ne[0] = row length (fastest)
    const uint8_t *data;       // points into the mmap
    size_t nbytes;
    int file;                  // which split file
    uint64_t file_offset;      // absolute byte offset in that file
    int npu_kind;              // NPU tile kind if placed on the NPU, else -1
    int64_t npu_off;           // offset of its tiles in the NPU buffer
} gguf_tensor;

typedef enum { GV_INT, GV_FLOAT, GV_BOOL, GV_STR, GV_ARR } gguf_vkind;

typedef struct {
    char key[96];
    gguf_vkind kind;
    int64_t i;      // integer / bool
    double f;       // float
    const char *s;  // string (not NUL-terminated in the file; copied here)
    int arr_type;   // gguf value type of array elements
    uint64_t arr_n;
    const uint8_t *arr_data; // raw pointer into mmap (for numeric arrays)
} gguf_kv;

typedef struct {
    int n_files;
    int fds[8];
    const uint8_t *maps[8];
    size_t map_sizes[8];
    char paths[8][1024];

    gguf_kv *kv;
    int n_kv;
    gguf_tensor *tensors;
    int n_tensors;
} gguf_ctx;

// path: the first split; further splits are found by the -0000N-of-0000M pattern
gguf_ctx *gguf_open(const char *path);
void gguf_close(gguf_ctx *g);

const gguf_kv *gguf_find_kv(const gguf_ctx *g, const char *key);
int64_t gguf_get_int(const gguf_ctx *g, const char *key, int64_t def);
double gguf_get_float(const gguf_ctx *g, const char *key, double def);
// copy a numeric array (any int type) into out as int64; returns count
int gguf_get_arr_i64(const gguf_ctx *g, const char *key, int64_t *out, int max);
int gguf_get_arr_bool(const gguf_ctx *g, const char *key, int *out, int max);

const gguf_tensor *gguf_find_tensor(const gguf_ctx *g, const char *name);
// printf-style name lookup, NULL if absent
const gguf_tensor *gguf_tensorf(const gguf_ctx *g, const char *fmt, ...);
