
#define GEMM_WARPS 8
#define GEMM_ROWS (16 * GEMM_WARPS)
#define GEMM_TOKENS 64
#define X_STRIDE (SUPER_BLOCK + 16)

template<int Bytes>
__device__ __forceinline__ void cp_async(void* shared, const void* global, bool valid) {
    unsigned int address = __cvta_generic_to_shared(shared);
    if (Bytes == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(address), "l"(global), "r"(valid ? 16 : 0));
    else asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(address), "l"(global), "r"(valid ? 8 : 0));
}

__device__ __forceinline__ int q6_scale(uint4 scales, int k) {
    unsigned int word = k < 4 ? scales.x : k < 8 ? scales.y : k < 12 ? scales.z : scales.w;
    return (signed char)(word >> (8 * (k % 4)));
}

__device__ void stage_inputs(signed char* x_tile, float2* x_groups, const signed char* xq, const float* xs, int cols, int tokens, int first, int b) {
    for (int i = threadIdx.x; i < GEMM_TOKENS * SUPER_BLOCK / 16; i += blockDim.x) {
        int token = i / (SUPER_BLOCK / 16);
        int chunk = i % (SUPER_BLOCK / 16) * 16;
        uint4 bytes = {0, 0, 0, 0};
        if (first + token < tokens) bytes = *(const uint4*)(xq + (size_t)(first + token) * cols + b * SUPER_BLOCK + chunk);
        *(uint4*)(x_tile + token * X_STRIDE + chunk) = bytes;
    }
    for (int i = threadIdx.x; i < GEMM_TOKENS * 8; i += blockDim.x) {
        int token = i % GEMM_TOKENS;
        int group = i / GEMM_TOKENS;
        float2 pair = {0.0f, 0.0f};
        if (first + token < tokens) pair = *(const float2*)(xs + 2 * ((size_t)(first + token) * (cols / 32) + b * 8 + group));
        x_groups[i] = pair;
    }
}

__device__ void issue_inputs(signed char* x_tile, float2* x_groups, const signed char* xq, const float* xs, int cols, int tokens, int first, int b) {
    for (int i = threadIdx.x; i < GEMM_TOKENS * SUPER_BLOCK / 16; i += blockDim.x) {
        int token = i / (SUPER_BLOCK / 16);
        int chunk = i % (SUPER_BLOCK / 16) * 16;
        bool valid = first + token < tokens;
        cp_async<16>(x_tile + token * X_STRIDE + chunk, xq + (size_t)(valid ? first + token : 0) * cols + b * SUPER_BLOCK + chunk, valid);
    }
    for (int i = threadIdx.x; i < GEMM_TOKENS * 8; i += blockDim.x) {
        int token = i % GEMM_TOKENS;
        int group = i / GEMM_TOKENS;
        bool valid = first + token < tokens;
        cp_async<8>(x_groups + i, xs + 2 * ((size_t)(valid ? first + token : 0) * (cols / 32) + b * 8 + group), valid);
    }
    asm volatile("cp.async.commit_group;");
}

__device__ __forceinline__ float4 token_pairs(const float2* x_groups, int group, int n, int lane) {
    return *(const float4*)(x_groups + group * GEMM_TOKENS + n * 8 + 2 * (lane % 4));
}

__device__ __forceinline__ void q4_group(float (*acc)[4], const unsigned int* a, const float* scale, const float* offset, const signed char* x_tile, const float2* x_groups, int group, int lane) {
    for (int n = 0; n < GEMM_TOKENS / 8; n++) {
        const signed char* x = x_tile + (n * 8 + lane / 4) * X_STRIDE + group * 32 + 4 * (lane % 4);
        int dot[4];
        mma_s8_k32(dot, a, *(const unsigned int*)x, *(const unsigned int*)(x + 16));
        float4 pairs = token_pairs(x_groups, group, n, lane);
        float x_scale[2] = {pairs.x, pairs.z};
        float x_sum[2] = {pairs.y, pairs.w};
        for (int e = 0; e < 4; e++) {
            acc[n][e] += x_scale[e % 2] * scale[e / 2] * exact_float(dot[e]) - x_sum[e % 2] * offset[e / 2];
        }
    }
}

__device__ __forceinline__ void q6_block(float (*acc)[4], const unsigned char* weights, size_t total, const int* row, int blocks, int b, const signed char* x_tile, const float2* x_groups) {
    int lane = threadIdx.x % WARP;
    int c = 4 * (lane % 4);
    float d[2];
    uint4 sc[2];
    for (int i = 0; i < 2; i++) {
        size_t index = (size_t)row[i] * blocks + b;
        d[i] = half_value(*(const unsigned short*)(weights + total * 208 + index * 2));
        sc[i] = *(const uint4*)(weights + total * 192 + index * 16);
    }
#pragma unroll
    for (int half = 0; half < 2; half++) {
        unsigned int ql[2][4], qh[2][2];
        for (int i = 0; i < 2; i++) {
            size_t index = (size_t)row[i] * blocks + b;
            for (int w = 0; w < 4; w++) ql[i][w] = load_u32(weights + index * 128 + half * 64 + w * 16 + c);
            for (int w = 0; w < 2; w++) qh[i][w] = load_u32(weights + total * 128 + index * 64 + half * 32 + w * 16 + c);
        }
#pragma unroll
        for (int quarter = 0; quarter < 4; quarter++) {
            int group = half * 4 + quarter;
            unsigned int a[2][2];
            float scale[2][2];
            for (int i = 0; i < 2; i++) {
                for (int part = 0; part < 2; part++) {
                    unsigned int low = (ql[i][(quarter % 2) * 2 + part] >> (4 * (quarter / 2))) & 0x0F0F0F0F;
                    unsigned int top = ((qh[i][part] >> (2 * quarter)) & 0x03030303) << 4;
                    a[part][i] = q6_signed(low | top);
                    scale[part][i] = d[i] * q6_scale(sc[i], half * 8 + quarter * 2 + part);
                }
            }
#pragma unroll
            for (int n = 0; n < GEMM_TOKENS / 8; n++) {
                const signed char* x = x_tile + (n * 8 + lane / 4) * X_STRIDE + group * 32 + c;
                int dot[2][4];
                for (int part = 0; part < 2; part++) mma_s8_k16(dot[part], a[part][0], a[part][1], *(const unsigned int*)(x + part * 16));
                float4 pairs = token_pairs(x_groups, group, n, lane);
                float x_scale[2] = {pairs.x, pairs.z};
                for (int e = 0; e < 4; e++) {
                    acc[n][e] += x_scale[e % 2] * (scale[0][e / 2] * exact_float(dot[0][e]) + scale[1][e / 2] * exact_float(dot[1][e]));
                }
            }
        }
    }
}

__device__ __forceinline__ float swiglu_unpinned(float gate, float up) {
    return gate / (1.0f + expf(-gate)) * up;
}

__device__ __forceinline__ void tile_rows(int rows, int* row) {
    int warp = threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
    for (int i = 0; i < 2; i++) row[i] = min(blockIdx.y * GEMM_ROWS + warp * 16 + lane / 4 + i * 8, rows - 1);
}

__device__ __forceinline__ void store_tile(const float (*acc)[4], int rows, int tokens, float* y, int operation) {
    int warp = threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
#pragma unroll
    for (int n = 0; n < GEMM_TOKENS / 8; n++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int out_row = blockIdx.y * GEMM_ROWS + warp * 16 + lane / 4 + (e / 2) * 8;
            int token = blockIdx.x * GEMM_TOKENS + n * 8 + 2 * (lane % 4) + e % 2;
            if (out_row >= rows || token >= tokens) continue;
            float* out = y + (size_t)token * rows + out_row;
            float sum = acc[n][e];
            *out = operation == 1 ? *out + sum : operation == 2 ? swiglu_unpinned(*out, sum) : sum;
        }
    }
}

__device__ __forceinline__ void q4_rows(float (*acc)[4], const unsigned char* weights, const int* row, int cols, const signed char* xq, const float* xs, int tokens, int first_token, signed char* x_tile, float2* x_groups) {
    int lane = threadIdx.x % WARP;
    int blocks = cols / SUPER_BLOCK;
    int c = 4 * (lane % 4);
    for (int b = 0; b < blocks; b++) {
        __syncthreads();
        stage_inputs(x_tile, x_groups, xq, xs, cols, tokens, first_token, b);
        __syncthreads();
        const unsigned char* block[2];
        float d[2], dmin[2];
        PackedScales packed[2];
        for (int i = 0; i < 2; i++) {
            block[i] = weights + ((size_t)row[i] * blocks + b) * 144;
            packed[i].header = *(const uint4*)block[i];
            d[i] = half_value(packed[i].header.x & 0xFFFF);
            dmin[i] = half_value(packed[i].header.x >> 16);
        }
        for (int pair = 0; pair < 4; pair++) {
            unsigned int front[2], back[2];
            for (int i = 0; i < 2; i++) {
                front[i] = load_u32(block[i] + 16 + pair * 32 + c);
                back[i] = load_u32(block[i] + 16 + pair * 32 + 16 + c);
            }
            for (int half = 0; half < 2; half++) {
                int group = pair * 2 + half;
                int shift = half * 4;
                unsigned int a[4] = {
                    (front[0] >> shift) & 0x0F0F0F0F, (front[1] >> shift) & 0x0F0F0F0F,
                    (back[0] >> shift) & 0x0F0F0F0F, (back[1] >> shift) & 0x0F0F0F0F,
                };
                float scale[2], offset[2];
                for (int i = 0; i < 2; i++) {
                    int sc, m;
                    q4k_scale_min(group, packed[i], &sc, &m);
                    scale[i] = d[i] * sc;
                    offset[i] = dmin[i] * m;
                }
                q4_group(acc, a, scale, offset, x_tile, x_groups, group, lane);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(GEMM_WARPS * WARP) gemm_q4(const unsigned char* weights, int rows, int cols, const signed char* xq, const float* xs, int tokens, float* y, int operation) {
    wait_for_inputs();
    __shared__ __align__(16) signed char x_tile[GEMM_TOKENS * X_STRIDE];
    __shared__ __align__(16) float2 x_groups[GEMM_TOKENS * 8];
    int row[2];
    tile_rows(rows, row);
    float acc[GEMM_TOKENS / 8][4] = {{0.0f}};
    q4_rows(acc, weights, row, cols, xq, xs, tokens, blockIdx.x * GEMM_TOKENS, x_tile, x_groups);
    store_tile(acc, rows, tokens, y, operation);
}

extern "C" __global__ void __launch_bounds__(GEMM_WARPS * WARP) gemm_q4_qkv(const unsigned char* qk, const unsigned char* v, int q_rows, int kv_rows, int cols, const signed char* xq, const float* xs, int tokens, float* q, float* k, float* v_out) {
    wait_for_inputs();
    __shared__ __align__(16) signed char x_tile[GEMM_TOKENS * X_STRIDE];
    __shared__ __align__(16) float2 x_groups[GEMM_TOKENS * 8];
    int first_row = blockIdx.y * GEMM_ROWS;
    bool is_v = first_row >= q_rows + kv_rows;
    const unsigned char* weights = is_v ? v : qk;
    int weight_first = is_v ? first_row - q_rows - kv_rows : first_row;
    float* out = is_v ? v_out : first_row < q_rows ? q : k;
    int out_first = is_v ? weight_first : first_row < q_rows ? first_row : first_row - q_rows;
    int out_rows = first_row < q_rows ? q_rows : kv_rows;
    int warp = threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
    int row[2];
    for (int i = 0; i < 2; i++) row[i] = weight_first + warp * 16 + lane / 4 + i * 8;
    float acc[GEMM_TOKENS / 8][4] = {{0.0f}};
    q4_rows(acc, weights, row, cols, xq, xs, tokens, blockIdx.x * GEMM_TOKENS, x_tile, x_groups);
#pragma unroll
    for (int n = 0; n < GEMM_TOKENS / 8; n++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int out_row = out_first + warp * 16 + lane / 4 + (e / 2) * 8;
            int token = blockIdx.x * GEMM_TOKENS + n * 8 + 2 * (lane % 4) + e % 2;
            if (token < tokens) out[(size_t)token * out_rows + out_row] = acc[n][e];
        }
    }
}

#define SWIGLU_ROWS (GEMM_ROWS / 2)
#define OUT_STRIDE (GEMM_TOKENS + 1)

extern "C" __global__ void __launch_bounds__(GEMM_WARPS * WARP) gemm_q4_swiglu(const unsigned char* gate_up, int rows, int cols, const signed char* xq, const float* xs, int tokens, signed char* q, float* q_scales) {
    wait_for_inputs();
    __shared__ __align__(16) unsigned char shared[2 * SWIGLU_ROWS * OUT_STRIDE * 4];
    signed char* x_tile = (signed char*)shared;
    float2* x_groups = (float2*)(shared + GEMM_TOKENS * X_STRIDE);
    float* outputs = (float*)shared;
    int warp = threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
    int half = warp / 4;
    int first_token = blockIdx.x * GEMM_TOKENS;
    int row[2];
    for (int i = 0; i < 2; i++) row[i] = half * rows + blockIdx.y * SWIGLU_ROWS + (warp % 4) * 16 + lane / 4 + i * 8;
    float acc[GEMM_TOKENS / 8][4] = {{0.0f}};
    q4_rows(acc, gate_up, row, cols, xq, xs, tokens, first_token, x_tile, x_groups);
    __syncthreads();
#pragma unroll
    for (int n = 0; n < GEMM_TOKENS / 8; n++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int local_row = (warp % 4) * 16 + lane / 4 + (e / 2) * 8;
            int token = n * 8 + 2 * (lane % 4) + e % 2;
            outputs[(half * SWIGLU_ROWS + local_row) * OUT_STRIDE + token] = acc[n][e];
        }
    }
    __syncthreads();
    for (int item = warp; item < GEMM_TOKENS * (SWIGLU_ROWS / WARP); item += GEMM_WARPS) {
        int token = item / (SWIGLU_ROWS / WARP);
        int local_row = item % (SWIGLU_ROWS / WARP) * WARP + lane;
        if (first_token + token >= tokens) continue;
        float gate = outputs[local_row * OUT_STRIDE + token];
        float up = outputs[(SWIGLU_ROWS + local_row) * OUT_STRIDE + token];
        float value = swiglu_unpinned(gate, up);
        store_q8(q, q_scales, (size_t)(first_token + token) * rows + blockIdx.y * SWIGLU_ROWS + local_row, value);
    }
}

extern "C" __global__ void __launch_bounds__(GEMM_WARPS * WARP) gemm_q6(const unsigned char* weights, int rows, int cols, const signed char* xq, const float* xs, int tokens, float* y, int operation) {
    wait_for_inputs();
    __shared__ __align__(16) signed char x_tiles[2][GEMM_TOKENS * X_STRIDE];
    __shared__ __align__(16) float2 x_group_stages[2][GEMM_TOKENS * 8];
    int row[2];
    tile_rows(rows, row);
    int blocks = cols / SUPER_BLOCK;
    int first = blockIdx.x * GEMM_TOKENS;
    float acc[GEMM_TOKENS / 8][4] = {{0.0f}};
    issue_inputs(x_tiles[0], x_group_stages[0], xq, xs, cols, tokens, first, 0);
    for (int b = 0; b < blocks; b++) {
        if (b + 1 < blocks) {
            issue_inputs(x_tiles[(b + 1) % 2], x_group_stages[(b + 1) % 2], xq, xs, cols, tokens, first, b + 1);
            asm volatile("cp.async.wait_group 1;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();
        q6_block(acc, weights, (size_t)rows * blocks, row, blocks, b, x_tiles[b % 2], x_group_stages[b % 2]);
        __syncthreads();
    }
    store_tile(acc, rows, tokens, y, operation);
}
