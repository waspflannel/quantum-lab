
#define MMQ_TOKENS 16
#define MMQ_ROWS 16

struct WarpTile {
    const unsigned char* weights;
    size_t total;
    size_t rows[2];
    int cols;
    const signed char* xq;
    const float* xs;
    int tokens;
    int first;
    int first_unit;
    int stride;
};

__device__ __forceinline__ size_t b_token(const WarpTile& tile, int n) {
    return min(tile.first + n * 8 + (int)(threadIdx.x % WARP) / 4, tile.tokens - 1);
}

__device__ __forceinline__ size_t c_token(const WarpTile& tile, int n, int e) {
    return min(tile.first + n * 8 + 2 * (int)(threadIdx.x % 4) + e, tile.tokens - 1);
}

__device__ __forceinline__ unsigned int quad_word(unsigned int word, int k) {
    return __shfl_sync(0xffffffff, word, (threadIdx.x % WARP & ~3) + k);
}

template<bool Cached, typename T>
__device__ __forceinline__ T load_mmq(const T* ptr) {
    return Cached ? __ldg(ptr) : __ldcs(ptr);
}

template<bool Cached>
struct Q4Half {
    static const int PER_BLOCK = 2;
    unsigned int header[2];
    uint2 codes[2][2];

    __device__ __forceinline__ static Q4Half load(const WarpTile& tile, int unit) {
        int c = threadIdx.x % 4;
        int blocks = tile.cols / SUPER_BLOCK;
        Q4Half w;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const unsigned char* block = tile.weights + (tile.rows[i] * blocks + unit / 2) * 144;
            w.header[i] = load_mmq<Cached>((const unsigned int*)block + c);
#pragma unroll
            for (int j = 0; j < 2; j++) w.codes[i][j] = load_mmq<Cached>((const uint2*)(block + 16 + 32 * (2 * (unit % 2) + j) + 8 * c));
        }
        return w;
    }

    __device__ __forceinline__ void add(float (&sums)[2][4], const WarpTile& tile, int unit) const {
        int c = threadIdx.x % 4;
        int groups = tile.cols / 32;
        int h = unit % 2;
        float d[2], dmin[2];
        unsigned int scales[2], mins[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            unsigned int words[4];
#pragma unroll
            for (int k = 0; k < 4; k++) words[k] = quad_word(header[i], k);
            d[i] = half_value(words[0] & 0xFFFF);
            dmin[i] = half_value(words[0] >> 16);
            scales[i] = h ? (words[3] & 0x0F0F0F0F) | ((words[1] >> 2) & 0x30303030) : words[1] & 0x3F3F3F3F;
            mins[i] = h ? ((words[3] >> 4) & 0x0F0F0F0F) | ((words[2] >> 2) & 0x30303030) : words[2] & 0x3F3F3F3F;
        }
#pragma unroll
        for (int pair = 0; pair < 2; pair++) {
            int first_group = (unit / 2) * 8 + 4 * h + 2 * pair;
#pragma unroll
            for (int n = 0; n < 2; n++) {
                float4 pair_scales[2];
#pragma unroll
                for (int e = 0; e < 2; e++) pair_scales[e] = __ldg((const float4*)(tile.xs + 2 * (c_token(tile, n, e) * groups + first_group)));
#pragma unroll
                for (int g = 0; g < 2; g++) {
                    int k = 2 * pair + g;
                    uint2 chunk[2] = {codes[0][pair], codes[1][pair]};
                    int shift = g * 4;
                    unsigned int a[4] = {(chunk[0].x >> shift) & 0x0F0F0F0F, (chunk[1].x >> shift) & 0x0F0F0F0F, (chunk[0].y >> shift) & 0x0F0F0F0F, (chunk[1].y >> shift) & 0x0F0F0F0F};
                    uint2 x = __ldg((const uint2*)(tile.xq + b_token(tile, n) * tile.cols + (first_group + g) * 32 + 8 * c));
                    int dots[4];
                    mma_s8_k32(dots, a, x.x, x.y);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        float4 pair_scale = pair_scales[i % 2];
                        float2 s = g ? make_float2(pair_scale.z, pair_scale.w) : make_float2(pair_scale.x, pair_scale.y);
                        float step = d[i / 2] * exact_float(scales[i / 2] >> (8 * k) & 0xFF);
                        float offset = dmin[i / 2] * exact_float(mins[i / 2] >> (8 * k) & 0xFF);
                        sums[n][i] = fmaf(s.x * step, exact_float(dots[i]), sums[n][i]);
                        sums[n][i] = fmaf(-offset, s.y, sums[n][i]);
                    }
                }
            }
        }
    }
};

template<bool Cached>
struct Q6Quarter {
    static const int PER_BLOCK = 4;
    unsigned int ql[2][2];
    unsigned int qh[2][2];
    unsigned int extra[2];

    __device__ __forceinline__ static Q6Quarter load(const WarpTile& tile, int unit) {
        int c = threadIdx.x % 4;
        int blocks = tile.cols / SUPER_BLOCK;
        int h = unit / 2 % 2;
        int p = unit % 2;
        const unsigned char* weights = tile.weights;
        Q6Quarter w;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            size_t index = tile.rows[i] * blocks + unit / 4;
#pragma unroll
            for (int s = 0; s < 2; s++) {
                w.ql[i][s] = load_mmq<Cached>((const unsigned int*)(weights + index * 128 + h * 64 + p * 32 + s * 16 + 4 * c));
                w.qh[i][s] = load_mmq<Cached>((const unsigned int*)(weights + tile.total * 128 + index * 64 + h * 32 + s * 16 + 4 * c));
            }
            if (c < 2) w.extra[i] = load_mmq<Cached>((const unsigned int*)(weights + tile.total * 192 + index * 16 + h * 8) + c);
            else w.extra[i] = load_mmq<Cached>((const unsigned short*)(weights + tile.total * 208 + index * 2));
        }
        return w;
    }

    __device__ __forceinline__ void add(float (&sums)[2][4], const WarpTile& tile, int unit) const {
        int c = threadIdx.x % 4;
        int groups = tile.cols / 32;
        int h = unit / 2 % 2;
        int p = unit % 2;
        float step[2];
        unsigned int scale_words[2][2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            scale_words[i][0] = quad_word(extra[i], 0);
            scale_words[i][1] = quad_word(extra[i], 1);
            step[i] = half_value(quad_word(extra[i], 2) & 0xFFFF);
        }
#pragma unroll
        for (int k = 0; k < 2; k++) {
            int q = p + 2 * k;
            int group = (unit / 4) * 8 + h * 4 + q;
            unsigned int a[2][2];
#pragma unroll
            for (int s = 0; s < 2; s++)
#pragma unroll
                for (int i = 0; i < 2; i++) a[s][i] = q6_signed(((ql[i][s] >> (4 * k)) & 0x0F0F0F0F) | (((qh[i][s] >> (2 * q)) & 0x03030303) << 4));
#pragma unroll
            for (int n = 0; n < 2; n++) {
                const unsigned char* x = (const unsigned char*)tile.xq + b_token(tile, n) * tile.cols + group * 32 + 4 * c;
                int dots[2][4];
#pragma unroll
                for (int s = 0; s < 2; s++) mma_s8_k16(dots[s], a[s][0], a[s][1], load_u32(x + s * 16));
                float token_scale[2];
#pragma unroll
                for (int e = 0; e < 2; e++) token_scale[e] = __ldg(tile.xs + 2 * (c_token(tile, n, e) * groups + group));
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    unsigned int word = scale_words[i / 2][k];
                    int dot = (signed char)(word >> (16 * p)) * dots[0][i] + (signed char)(word >> (16 * p + 8)) * dots[1][i];
                    sums[n][i] = fmaf(token_scale[i % 2] * step[i / 2], __int2float_rn(dot), sums[n][i]);
                }
            }
        }
    }
};

template<typename Unit>
__device__ __forceinline__ void warp_tile(float (&sums)[2][4], const WarpTile& tile) {
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
        for (int i = 0; i < 4; i++) sums[n][i] = 0.0f;
    int units = Unit::PER_BLOCK * (tile.cols / SUPER_BLOCK);
    Unit current = Unit::load(tile, tile.first_unit);
    for (int unit = tile.first_unit; unit < units; unit += tile.stride) {
        Unit next = current;
        if (unit + tile.stride < units) next = Unit::load(tile, unit + tile.stride);
        current.add(sums, tile, unit);
        current = next;
    }
}

__device__ __forceinline__ int warp_group(int tiles) {
    return threadIdx.x / WARP / (blockDim.x / WARP / tiles);
}

__device__ __forceinline__ WarpTile start_tile(int tiles, const unsigned char* weights, size_t total, size_t row, size_t last_row, int cols, const signed char* xq, const float* xs, int tokens) {
    int tile_warps = blockDim.x / WARP / tiles;
    size_t lane_row = row + threadIdx.x % WARP / 4;
    WarpTile tile = {weights, total, {min(lane_row, last_row), min(lane_row + 8, last_row)}, cols, xq, xs, tokens, (int)blockIdx.x * MMQ_TOKENS, (int)(threadIdx.x / WARP) % tile_warps, tile_warps};
    return tile;
}

__device__ __forceinline__ int tile_slot(int index) {
    int row = index / MMQ_TOKENS;
    return index ^ ((row >> 1) & 1) ^ ((row & 4) << 1);
}

__device__ __forceinline__ void finish_tile(float* shared, int type, const WarpTile& tile) {
    float sums[2][4];
    if (type == TYPE_Q4_K) {
        if (gridDim.x > 1) warp_tile<Q4Half<true>>(sums, tile);
        else warp_tile<Q4Half<false>>(sums, tile);
    } else {
        if (gridDim.x > 1) warp_tile<Q6Quarter<true>>(sums, tile);
        else warp_tile<Q6Quarter<false>>(sums, tile);
    }
    int warp = threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
#pragma unroll
    for (int n = 0; n < 2; n++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int row = lane / 4 + (i / 2) * 8;
            int token = n * 8 + 2 * (lane % 4) + i % 2;
            shared[warp * MMQ_ROWS * MMQ_TOKENS + tile_slot(row * MMQ_TOKENS + token)] = sums[n][i];
        }
    __syncthreads();
}

__device__ __forceinline__ float tile_total(const float* shared, int tiles, int t, int index) {
    int tile_warps = blockDim.x / WARP / tiles;
    const float* result = shared + t * tile_warps * MMQ_ROWS * MMQ_TOKENS + tile_slot(index);
    float total = 0.0f;
    for (int w = 0; w < tile_warps; w++) total += result[w * MMQ_ROWS * MMQ_TOKENS];
    return total;
}

extern "C" __global__ void __launch_bounds__(640) mmq_matvec(const unsigned char* weights, int type, int rows, int cols, const signed char* xq, const float* xs, int tokens, float* y, int operation, int groups) {
    wait_for_inputs();
    extern __shared__ __align__(16) float mmq_shared[];
    size_t first_row = (size_t)blockIdx.y * MMQ_ROWS * groups;
    size_t total = (size_t)rows * (cols / SUPER_BLOCK);
    WarpTile tile = start_tile(groups, weights, total, first_row + MMQ_ROWS * warp_group(groups), rows - 1, cols, xq, xs, tokens);
    finish_tile(mmq_shared, type, tile);
    for (int index = threadIdx.x; index < groups * MMQ_ROWS * MMQ_TOKENS; index += blockDim.x) {
        int local = index % (MMQ_ROWS * MMQ_TOKENS);
        size_t out_row = first_row + index / MMQ_TOKENS;
        int token = tile.first + local % MMQ_TOKENS;
        if (out_row < (size_t)rows && token < tokens) store_output(y + (size_t)token * rows + out_row, tile_total(mmq_shared, groups, index / (MMQ_ROWS * MMQ_TOKENS), local), operation);
    }
}

extern "C" __global__ void __launch_bounds__(640) mmq_qkv(const unsigned char* qk, const unsigned char* v, int v_type, int q_rows, int kv_rows, int cols, const signed char* xq, const float* xs, int tokens, float* q, float* k, float* v_out, int groups) {
    wait_for_inputs();
    extern __shared__ __align__(16) float mmq_shared[];
    int first_row = blockIdx.y * MMQ_ROWS * groups;
    bool is_v = first_row >= q_rows + kv_rows;
    size_t weight_row = is_v ? first_row - q_rows - kv_rows : first_row;
    float* out = is_v ? v_out : first_row < q_rows ? q : k;
    size_t out_row = is_v ? weight_row : first_row < q_rows ? first_row : first_row - q_rows;
    int out_rows = first_row < q_rows ? q_rows : kv_rows;
    size_t total = (size_t)kv_rows * (cols / SUPER_BLOCK);
    size_t row = weight_row + MMQ_ROWS * warp_group(groups);
    WarpTile tile = start_tile(groups, is_v ? v : qk, total, row, row + MMQ_ROWS - 1, cols, xq, xs, tokens);
    finish_tile(mmq_shared, is_v ? v_type : TYPE_Q4_K, tile);
    for (int index = threadIdx.x; index < groups * MMQ_ROWS * MMQ_TOKENS; index += blockDim.x) {
        int local = index % (MMQ_ROWS * MMQ_TOKENS);
        int token = tile.first + local % MMQ_TOKENS;
        if (token < tokens) out[(size_t)token * out_rows + out_row + index / MMQ_TOKENS] = tile_total(mmq_shared, groups, index / (MMQ_ROWS * MMQ_TOKENS), local);
    }
}

extern "C" __global__ void __launch_bounds__(640) mmq_gate_up(const unsigned char* gate_up, int rows, int cols, const signed char* xq, const float* xs, int tokens, float* y, int groups) {
    wait_for_inputs();
    extern __shared__ __align__(16) float mmq_shared[];
    size_t first_row = (size_t)blockIdx.y * MMQ_ROWS * groups;
    int group = warp_group(2 * groups);
    size_t row = (group < groups ? 0 : rows) + first_row + MMQ_ROWS * (group % groups);
    WarpTile tile = start_tile(2 * groups, gate_up, 0, row, row + MMQ_ROWS - 1, cols, xq, xs, tokens);
    finish_tile(mmq_shared, TYPE_Q4_K, tile);
    for (int index = threadIdx.x; index < groups * MMQ_ROWS * MMQ_TOKENS; index += blockDim.x) {
        int local = index % (MMQ_ROWS * MMQ_TOKENS);
        int token = tile.first + local % MMQ_TOKENS;
        int out_group = index / (MMQ_ROWS * MMQ_TOKENS);
        float gate = tile_total(mmq_shared, 2 * groups, out_group, local);
        float up = tile_total(mmq_shared, 2 * groups, groups + out_group, local);
        if (token < tokens) y[(size_t)token * rows + first_row + index / MMQ_TOKENS] = swiglu(gate, up);
    }
}
