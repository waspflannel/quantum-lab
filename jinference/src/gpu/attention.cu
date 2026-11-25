
#define KEY_TILE 32
#define ROW_STRIDE (HEAD_DIM + 8)
#define PART (HEAD_DIM + 2)

__device__ __forceinline__ unsigned int pack_half2(float low, float high) {
    return half_bits(low) | ((unsigned int)half_bits(high) << 16);
}

__device__ __forceinline__ void mma_f16(float* c, const unsigned int* a, unsigned int b0, unsigned int b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void load_transposed(unsigned int* b, const unsigned short* row) {
    unsigned int address = __cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(address) : "memory");
}

__device__ __forceinline__ uint4 load_eight(const unsigned long long* table, int type, int key, int kv_head, int kv_heads, int dim) {
    const unsigned char* base = kv_page(table, key, 0);
    size_t row = (size_t)kv_head * PAGE_TOKENS + key % PAGE_TOKENS;
    if (type == KV_F16) return *(const uint4*)(base + (row * HEAD_DIM + dim) * 2);
    uint4 bits;
    unsigned short* halves = (unsigned short*)&bits;
    if (type == KV_F32) {
        const float* values = (const float*)base + row * HEAD_DIM + dim;
#pragma unroll
        for (int j = 0; j < 8; j++) halves[j] = half_bits(values[j]);
        return bits;
    }
    const unsigned short* scales = (const unsigned short*)(base + (size_t)kv_heads * PAGE_TOKENS * HEAD_DIM);
    float scale = half_value(scales[row * (HEAD_DIM / 32) + dim / 32]);
    uint2 packed = *(const uint2*)(base + row * HEAD_DIM + dim);
    unsigned int words[2] = {packed.x, packed.y};
#pragma unroll
    for (int w = 0; w < 2; w++) {
        unsigned int word = words[w];
        halves[4 * w + 0] = half_bits(scale * (signed char)(word & 0xFF));
        halves[4 * w + 1] = half_bits(scale * (signed char)((word >> 8) & 0xFF));
        halves[4 * w + 2] = half_bits(scale * (signed char)((word >> 16) & 0xFF));
        halves[4 * w + 3] = half_bits(scale * (signed char)((word >> 24) & 0xFF));
    }
    return bits;
}

__device__ void stage_tile(unsigned short* keys, unsigned short* values, const unsigned long long* k_cache, const unsigned long long* v_cache, int key_type, int value_type, int kv_head, int kv_heads, int first, int cached) {
    for (int i = threadIdx.x; i < KEY_TILE * HEAD_DIM / 8; i += blockDim.x) {
        int slot = i / (HEAD_DIM / 8);
        int dim = i % (HEAD_DIM / 8) * 8;
        int key = first + slot;
        uint4 k_bits = {0, 0, 0, 0}, v_bits = {0, 0, 0, 0};
        if (key < cached) {
            k_bits = load_eight(k_cache, key_type, key, kv_head, kv_heads, dim);
            v_bits = load_eight(v_cache, value_type, key, kv_head, kv_heads, dim);
        }
        *(uint4*)(keys + slot * ROW_STRIDE + dim) = k_bits;
        *(uint4*)(values + slot * ROW_STRIDE + dim) = v_bits;
    }
}

__device__ void prefetch_rows(const unsigned long long* cache, int type, int kv_head, int kv_heads, int begin, int end) {
    int lines = type == KV_F32 ? 4 : type == KV_F16 ? 2 : 1;
    int row_bytes = lines * 128;
    for (int i = threadIdx.x; i < (end - begin) * lines; i += blockDim.x) {
        int key = begin + i / lines;
        const unsigned char* base = kv_page(cache, key, 0);
        size_t row = (size_t)kv_head * PAGE_TOKENS + key % PAGE_TOKENS;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(base + row * row_bytes + (i % lines) * 128));
    }
    if (type != KV_F32 && type != KV_F16) {
        int first_page = begin / PAGE_TOKENS;
        int last_page = (end - 1) / PAGE_TOKENS;
        size_t scale_offset = (size_t)kv_heads * PAGE_TOKENS * HEAD_DIM + (size_t)kv_head * PAGE_TOKENS * (HEAD_DIM / 32) * 2;
        for (int p = first_page + threadIdx.x; p <= last_page; p += blockDim.x) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"((const unsigned char*)cache[p] + scale_offset));
        }
    }
}

__device__ __forceinline__ bool tile_row(int tile, int r, int group, int tokens, bool own_tile, int* t, int* h) {
    int row = own_tile ? tile * group + r : tile * 16 + r;
    *t = row / group;
    *h = row % group;
    return (own_tile ? r < group : true) && *t < tokens;
}

extern "C" __global__ void __launch_bounds__(ATTENTION_WARPS * WARP) attention(const float* q, const unsigned long long* k_cache, const unsigned long long* v_cache, int key_type, int value_type, int q_heads, int kv_heads, const int* start_pos, int tokens, int split_keys, int max_splits, float* parts, signed char* q8, float* q8_scales, int whole_pass, const unsigned long long* lane_tables) {
    wait_inputs_only();
    __shared__ __align__(16) unsigned short keys[KEY_TILE * ROW_STRIDE];
    __shared__ __align__(16) unsigned short values[KEY_TILE * ROW_STRIDE];
    int tile_block = blockIdx.z;
    if (lane_tables) {
        int row = blockIdx.z;
        size_t row_offset = (size_t)row * q_heads * HEAD_DIM;
        q += row_offset;
        q8 += row_offset;
        q8_scales += row_offset / 32 * 2;
        parts += (size_t)row * q_heads * max_splits * PART;
        start_pos += row;
        k_cache = (const unsigned long long*)lane_tables[2 * row];
        v_cache = (const unsigned long long*)lane_tables[2 * row + 1];
        tokens = 1;
        tile_block = 0;
    }
    int kv_head = blockIdx.x;
    int warp = threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
    int group = q_heads / kv_heads;
    bool own_tile = split_keys != 0;
    int tile = tile_block * ATTENTION_WARPS + warp;
    int start = *start_pos;
    int last_token = whole_pass ? tokens - 1
        : own_tile ? min(tokens, (tile_block + 1) * ATTENTION_WARPS) - 1
        : (min(tokens * group, (tile_block + 1) * ATTENTION_WARPS * 16) - 1) / group;
    int key_end = start + last_token + 1;
    int t0, h0;
    bool active = tile_row(tile, 0, group, tokens, own_tile, &t0, &h0);

    int row_token[2], row_head[2], row_position[2];
    bool row_valid[2];
    for (int i = 0; i < 2; i++) {
        int h;
        row_valid[i] = tile_row(tile, lane / 4 + i * 8, group, tokens, own_tile, &row_token[i], &h);
        row_head[i] = kv_head * group + h;
        if (!row_valid[i]) row_token[i] = 0;
        row_position[i] = whole_pass ? start + tokens - 1 : start + row_token[i];
    }
    unsigned int query[8][4];
    for (int step = 0; step < 8; step++) {
        for (int i = 0; i < 4; i++) {
            int r = i % 2;
            int dim = step * 16 + 2 * (lane % 4) + (i / 2) * 8;
            const float* x = q + ((size_t)row_token[r] * q_heads + row_head[r]) * HEAD_DIM + dim;
            query[step][i] = row_valid[r] ? pack_half2(x[0], x[1]) : 0;
        }
    }
    const float scale = 1.44269504f * rsqrtf((float)HEAD_DIM);
    int split_count = split_keys ? max_splits : 1;
    for (int split = blockIdx.y; split < split_count; split += gridDim.y) {
        int begin = split_keys ? split * split_keys : 0;
        int end = split_keys ? min(key_end, begin + split_keys) : key_end;
        if (begin >= end) return;
        float acc[HEAD_DIM / 8][4] = {{0.0f}};
        float maximum[2] = {NEG_INF, NEG_INF};
        float total[2] = {0.0f, 0.0f};
        if (split_keys) {
            int prefetch_end = min(end, start + tokens);
            if (begin < prefetch_end) {
                prefetch_rows(k_cache, key_type, kv_head, kv_heads, begin, prefetch_end);
                prefetch_rows(v_cache, value_type, kv_head, kv_heads, begin, prefetch_end);
            }
        }
        for (int first = begin; first < end; first += KEY_TILE) {
            __syncthreads();
            stage_tile(keys, values, k_cache, v_cache, key_type, value_type, kv_head, kv_heads, first, start + tokens);
            __syncthreads();
            if (!active) continue;
            float score[KEY_TILE / 8][4] = {{0.0f}};
            for (int n = 0; n < KEY_TILE / 8; n++) {
                for (int step = 0; step < 8; step++) {
                    const unsigned short* k = keys + (n * 8 + lane / 4) * ROW_STRIDE + step * 16 + 2 * (lane % 4);
                    mma_f16(score[n], query[step], *(const unsigned int*)k, *(const unsigned int*)(k + 8));
                }
            }
            float tile_max[2] = {NEG_INF, NEG_INF};
            bool unmasked = first + KEY_TILE <= min(end, start);
            for (int n = 0; n < KEY_TILE / 8; n++) {
                for (int e = 0; e < 4; e++) {
                    int i = e / 2;
                    int key = first + n * 8 + 2 * (lane % 4) + e % 2;
                    bool visible = unmasked || (row_valid[i] && key < end && key <= row_position[i]);
                    score[n][e] = visible ? score[n][e] * scale : NEG_INF;
                    tile_max[i] = fmaxf(tile_max[i], score[n][e]);
                }
            }
            float correction[2];
            for (int i = 0; i < 2; i++) {
                tile_max[i] = fmaxf(tile_max[i], __shfl_xor_sync(0xffffffff, tile_max[i], 1));
                tile_max[i] = fmaxf(tile_max[i], __shfl_xor_sync(0xffffffff, tile_max[i], 2));
                float next = fmaxf(maximum[i], tile_max[i]);
                correction[i] = next == NEG_INF ? 1.0f : exp2f(maximum[i] - next);
                maximum[i] = next;
                total[i] *= correction[i];
            }
            for (int n = 0; n < HEAD_DIM / 8; n++) {
                for (int e = 0; e < 4; e++) acc[n][e] *= correction[e / 2];
            }
            for (int n = 0; n < KEY_TILE / 8; n++) {
                for (int e = 0; e < 4; e++) {
                    float p = score[n][e] == NEG_INF ? 0.0f : exp2f(score[n][e] - maximum[e / 2]);
                    score[n][e] = p;
                    total[e / 2] += p;
                }
            }
            for (int step = 0; step < KEY_TILE / 16; step++) {
                unsigned int p[4] = {
                    pack_half2(score[2 * step][0], score[2 * step][1]),
                    pack_half2(score[2 * step][2], score[2 * step][3]),
                    pack_half2(score[2 * step + 1][0], score[2 * step + 1][1]),
                    pack_half2(score[2 * step + 1][2], score[2 * step + 1][3]),
                };
                for (int n = 0; n < HEAD_DIM / 8; n += 2) {
                    unsigned int v[4];
                    load_transposed(v, values + (step * 16 + lane % 16) * ROW_STRIDE + (n + lane / 16) * 8);
                    mma_f16(acc[n], p, v[0], v[1]);
                    mma_f16(acc[n + 1], p, v[2], v[3]);
                }
            }
        }
        trigger_dependents();
        if (split == 0) __syncthreads();
        if (!active) continue;
        for (int i = 0; i < 2; i++) {
            total[i] += __shfl_xor_sync(0xffffffff, total[i], 1);
            total[i] += __shfl_xor_sync(0xffffffff, total[i], 2);
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int splits = split_keys ? (row_position[i] + split_keys) / split_keys : 1;
            if (!row_valid[i] || splits == 1 || split >= splits) continue;
            float* part = parts + (((size_t)row_token[i] * q_heads + row_head[i]) * max_splits + split) * PART;
#pragma unroll
            for (int n = 0; n < HEAD_DIM / 8; n++) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    int dim = n * 8 + 2 * (lane % 4) + e;
                    part[dim] = acc[n][i * 2 + e];
                }
            }
            if (lane % 4 == 0) {
                part[HEAD_DIM] = maximum[i];
                part[HEAD_DIM + 1] = total[i];
            }
        }
        if (split > 0) continue;
        float* warp_buf = (float*)keys + warp * 256;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int splits = split_keys ? (row_position[i] + split_keys) / split_keys : 1;
            bool finish = row_valid[i] && splits == 1;
#pragma unroll
            for (int g = 0; g < HEAD_DIM / WARP; g++) {
                if (finish) {
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        int n = g * 4 + k;
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            warp_buf[(lane / 4) * WARP + k * 8 + 2 * (lane % 4) + e] = acc[n][i * 2 + e] / total[i];
                        }
                    }
                }
                __syncwarp();
                for (int sub = 0; sub < 8; sub++) {
                    int r = i * 8 + sub;
                    int t, h;
                    if (!tile_row(tile, r, group, tokens, own_tile, &t, &h)) continue;
                    if (split_keys && ((whole_pass ? tokens - 1 : t) + start + split_keys) / split_keys > 1) continue;
                    size_t row_out = ((size_t)t * q_heads + kv_head * group + h) * HEAD_DIM;
                    store_q8(q8, q8_scales, row_out + g * WARP + lane, warp_buf[sub * WARP + lane]);
                }
                __syncwarp();
            }
        }
    }
}

extern "C" __global__ void merge_attention(const float* parts, const int* start_pos, int q_heads, int split_keys, int max_splits, signed char* q8, float* q8_scales, int whole_pass, int lanes) {
    wait_for_inputs();
    int head = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int pos = lanes ? start_pos[t] : *start_pos + (whole_pass ? gridDim.y - 1 : t);
    int splits = (pos + split_keys) / split_keys;
    if (splits == 1) return;
    const float* row = parts + ((size_t)t * q_heads + head) * max_splits * PART;
    float maximum = NEG_INF;
    for (int split = 0; split < splits; split++) maximum = fmaxf(maximum, row[split * PART + HEAD_DIM]);
    float total = 0.0f, weighted = 0.0f;
    for (int split = 0; split < splits; split++) {
        float correction = exp2f(row[split * PART + HEAD_DIM] - maximum);
        total += row[split * PART + HEAD_DIM + 1] * correction;
        weighted += row[split * PART + d] * correction;
    }
    size_t index = ((size_t)t * q_heads + head) * HEAD_DIM + d;
    store_q8(q8, q8_scales, index, weighted / total);
}

__device__ float reposition(float first, float second, int d, int delta) {
    if (!delta) return first;
    int pair = d % (HEAD_DIM / 2);
    float angle = delta * powf(ROPE_THETA, -2.0f * pair / HEAD_DIM);
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    return first * cosine + (d < HEAD_DIM / 2 ? -second : second) * sine;
}

__device__ float read_key(const unsigned long long* k_cache, int type, int pos, int head, int kv_heads, int recent_pages, int i, int delta) {
    float value = read_kv(k_cache, type, pos, head, kv_heads, recent_pages, i);
    if (!delta) return value;
    return reposition(value, read_kv(k_cache, type, pos, head, kv_heads, recent_pages, (i + HEAD_DIM / 2) % HEAD_DIM), i, delta);
}

extern "C" __global__ void attention_window(const float* q, const unsigned long long* k_cache, const unsigned long long* v_cache, int key_type, int value_type, int recent_pages, int q_heads, int kv_heads, const int* start_pos, signed char* q8, float* q8_scales, const unsigned long long* lane_tables) {
    wait_for_inputs();
    __shared__ float scores[32];
    __shared__ float query[HEAD_DIM];
    int head = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int lane = d % WARP;
    int kv_head = head / (q_heads / kv_heads);
    int pos = *start_pos + t;
    if (lane_tables) {
        pos = start_pos[t];
        k_cache = (const unsigned long long*)lane_tables[2 * t];
        v_cache = (const unsigned long long*)lane_tables[2 * t + 1];
    }
    int recent_start = recent_pages && pos >= PAGE_TOKENS ? max(1, pos / PAGE_TOKENS - recent_pages + 1) * PAGE_TOKENS : 0;
    int sinks = min(PAGE_TOKENS, recent_start);
    int keys = sinks + pos - recent_start + 1;
    const float* input = q + ((size_t)t * q_heads + head) * HEAD_DIM;
    query[d] = reposition(input[d], input[(d + HEAD_DIM / 2) % HEAD_DIM], d, keys - 1 - pos);
    __syncthreads();
    float maximum = NEG_INF, total = 0.0f, weighted = 0.0f;
    for (int first = 0; first < keys; first += 32) {
        int count = min(32, keys - first);
        for (int slot = d / WARP; slot < count; slot += 4) {
            int s = first + slot;
            int original = s < sinks ? s : recent_start + s - sinks;
            float dot = 0.0f;
            for (int i = lane; i < HEAD_DIM; i += WARP) dot += query[i] * read_key(k_cache, key_type, original, kv_head, kv_heads, recent_pages, i, s - original);
            dot = warp_sum(dot);
            if (lane == 0) scores[slot] = dot * rsqrtf((float)HEAD_DIM);
        }
        __syncthreads();
        float next_max = maximum;
        for (int slot = 0; slot < count; slot++) next_max = fmaxf(next_max, scores[slot]);
        float correction = next_max == NEG_INF ? 1.0f : expf(maximum - next_max);
        total *= correction;
        weighted *= correction;
        for (int slot = 0; slot < count; slot++) {
            float probability = scores[slot] == NEG_INF ? 0.0f : expf(scores[slot] - next_max);
            int s = first + slot;
            int original = s < sinks ? s : recent_start + s - sinks;
            total += probability;
            weighted += probability * read_kv(v_cache, value_type, original, kv_head, kv_heads, recent_pages, d);
        }
        maximum = next_max;
        __syncthreads();
    }
    size_t index = ((size_t)t * q_heads + head) * HEAD_DIM + d;
    store_q8(q8, q8_scales, index, weighted / total);
}
