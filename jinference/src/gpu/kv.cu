
__device__ __forceinline__ unsigned char* kv_page(const unsigned long long* table, int pos, int recent_pages) {
    int page = pos / PAGE_TOKENS;
    if (recent_pages && page) page = 1 + (page - 1) % recent_pages;
    return (unsigned char*)table[page];
}

__device__ __forceinline__ float read_kv(const unsigned long long* table, int type, int pos, int head, int kv_heads, int recent_pages, int i) {
    const unsigned char* base = kv_page(table, pos, recent_pages);
    size_t row = (size_t)head * PAGE_TOKENS + pos % PAGE_TOKENS;
    if (type == KV_F32) return ((const float*)base)[row * HEAD_DIM + i];
    if (type == KV_F16) return half_value(((const unsigned short*)base)[row * HEAD_DIM + i]);
    const unsigned short* scales = (const unsigned short*)(base + (size_t)kv_heads * PAGE_TOKENS * HEAD_DIM);
    return half_value(scales[row * (HEAD_DIM / 32) + i / 32]) * ((const signed char*)base)[row * HEAD_DIM + i];
}

__device__ __forceinline__ void write_kv(const unsigned long long* table, int type, int pos, int head, int kv_heads, int recent_pages, int i, float value) {
    unsigned char* base = kv_page(table, pos, recent_pages);
    size_t row = (size_t)head * PAGE_TOKENS + pos % PAGE_TOKENS;
    if (type == KV_F32) { ((float*)base)[row * HEAD_DIM + i] = value; return; }
    if (type == KV_F16) { ((unsigned short*)base)[row * HEAD_DIM + i] = half_bits(value); return; }
    float max_abs = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(fabsf(value))));
    float scale = max_abs / 127.0f;
    unsigned short* scales = (unsigned short*)(base + (size_t)kv_heads * PAGE_TOKENS * HEAD_DIM);
    unsigned short stored_scale = half_bits(scale);
    if (i % 32 == 0) scales[row * (HEAD_DIM / 32) + i / 32] = stored_scale;
    float inverse = stored_scale == 0 ? 0.0f : 1.0f / scale;
    int code = max(-127, min(127, (int)roundf(value * inverse)));
    ((signed char*)base)[row * HEAD_DIM + i] = (signed char)code;
}
