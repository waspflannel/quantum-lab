
#define MATVEC_THREADS 256
#define SLOTS 8

__device__ __forceinline__ uint4 load_weights(const unsigned char* address) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(address));
    return v;
}

__device__ __forceinline__ int dot4(int a, int b, int sum) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sum));
    return out;
}

__device__ __forceinline__ int dot16(const unsigned int* codes, int4 x) {
    return dot4(codes[0], x.x, dot4(codes[1], x.y, dot4(codes[2], x.z, dot4(codes[3], x.w, 0))));
}

__device__ __forceinline__ int sum16(int4 x) {
    return dot4(0x01010101, x.x, dot4(0x01010101, x.y, dot4(0x01010101, x.z, dot4(0x01010101, x.w, 0))));
}

struct SlotInput {
    int4 low, high;
    int low_sum, high_sum;
    float low_scale, high_scale;
};

template<bool NeedSum>
__device__ __forceinline__ SlotInput load_input(const signed char* xq, const float* xs, int slot) {
    SlotInput in;
    int group = NeedSum ? (slot / 2) * 2 : (slot / 4) * 4 + (slot % 4) / 2;
    int gap = NeedSum ? 1 : 2;
    const signed char* x = xq + group * 32 + (slot % 2) * 16;
    in.low = *(const int4*)x;
    in.high = *(const int4*)(x + gap * 32);
    if (NeedSum) {
        in.low_sum = sum16(in.low);
        in.high_sum = sum16(in.high);
    }
    in.low_scale = xs[2 * group];
    in.high_scale = xs[2 * (group + gap)];
    return in;
}

struct Q4Slot {
    unsigned int low[4], high[4];
    float scale[2], offset[2];
};

__device__ __forceinline__ Q4Slot load_q4(const unsigned char* block, int slot) {
    PackedScales packed = {load_weights(block)};
    uint4 bytes = load_weights(block + 16 + slot * 16);
    float d = half_value(packed.header.x & 0xFFFF);
    float dmin = half_value(packed.header.x >> 16);
    unsigned int words[4] = {bytes.x, bytes.y, bytes.z, bytes.w};
    Q4Slot w;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        w.low[i] = words[i] & 0x0F0F0F0F;
        w.high[i] = (words[i] >> 4) & 0x0F0F0F0F;
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int scale, minimum;
        q4k_scale_min((slot / 2) * 2 + i, packed, &scale, &minimum);
        w.scale[i] = d * scale;
        w.offset[i] = dmin * minimum;
    }
    return w;
}

__device__ __forceinline__ float q4_slot(float low, float high, float low_sum, float high_sum, float low_scale, float high_scale, const float (&scale)[2], const float (&offset)[2]) {
    float low_part = __fmul_rn(low_scale, __fmaf_rn(scale[0], low, -__fmul_rn(offset[0], low_sum)));
    return __fmaf_rn(high_scale, __fmaf_rn(scale[1], high, -__fmul_rn(offset[1], high_sum)), low_part);
}

__device__ __forceinline__ float slot_dot(const Q4Slot& w, const SlotInput& in) {
    int low = dot16(w.low, in.low);
    int high = dot16(w.high, in.high);
    return q4_slot(low, high, in.low_sum, in.high_sum, in.low_scale, in.high_scale, w.scale, w.offset);
}

struct Q6Slot {
    unsigned int low[4], high[4];
    float scale[2];
};

__device__ __forceinline__ Q6Slot load_q6(const unsigned char* weights, size_t blocks, size_t index, int slot) {
    int half = slot / 4;
    int quarter = (slot % 4) / 2;
    uint4 ql = load_weights(weights + index * 128 + slot * 16);
    uint4 qh = load_weights(weights + blocks * 128 + index * 64 + half * 32 + (slot % 2) * 16);
    const signed char* scales = (const signed char*)(weights + blocks * 192 + index * 16) + half * 8 + slot % 2;
    float d = half_value(__ldcs((const unsigned short*)(weights + blocks * 208 + index * 2)));
    unsigned int low_words[4] = {ql.x, ql.y, ql.z, ql.w};
    unsigned int high_words[4] = {qh.x, qh.y, qh.z, qh.w};
    Q6Slot w;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        w.low[i] = q6_signed((low_words[i] & 0x0F0F0F0F) | (((high_words[i] >> (2 * quarter)) & 0x03030303) << 4));
        w.high[i] = q6_signed(((low_words[i] >> 4) & 0x0F0F0F0F) | (((high_words[i] >> (2 * quarter + 4)) & 0x03030303) << 4));
    }
    w.scale[0] = d * scales[quarter * 2];
    w.scale[1] = d * scales[quarter * 2 + 4];
    return w;
}

__device__ __forceinline__ float q6_slot(float low, float high, float low_scale, float high_scale, const float (&scale)[2]) {
    return __fmaf_rn(__fmul_rn(high_scale, scale[1]), high, __fmul_rn(__fmul_rn(low_scale, scale[0]), low));
}

__device__ __forceinline__ float slot_dot(const Q6Slot& w, const SlotInput& in) {
    int low = dot16(w.low, in.low);
    int high = dot16(w.high, in.high);
    return q6_slot(low, high, in.low_scale, in.high_scale, w.scale);
}

__device__ __forceinline__ void prefetch_line(const unsigned char* address) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(address));
}

__device__ __forceinline__ void prefetch_slot(int type, const unsigned char* weights, size_t total, size_t index, int slot) {
    if (type == TYPE_Q4_K) {
        prefetch_line(weights + index * 144);
        prefetch_line(weights + index * 144 + 16 + slot * 16);
        return;
    }
    prefetch_line(weights + index * 128 + slot * 16);
    prefetch_line(weights + total * 128 + index * 64 + (slot / 4) * 32);
    prefetch_line(weights + total * 192 + index * 16);
    prefetch_line(weights + total * 208 + index * 2);
}

template<int Count, int Rows, bool IsQ4, typename Slot>
__device__ __forceinline__ void add_dots(const Slot (&w)[Rows], int cols, int b, int slot, const signed char* xq, const float* xs, int first, int count, float (&sums)[Rows][Count]) {
#pragma unroll
    for (int t = 0; t < Count; t++) {
        size_t token = first + t;
        if (t < count) {
            SlotInput in = load_input<IsQ4>(xq + token * cols + b * SUPER_BLOCK, xs + 2 * (token * cols / 32 + b * 8), slot);
#pragma unroll
            for (int r = 0; r < Rows; r++) sums[r][t] += slot_dot(w[r], in);
        }
    }
}

template<int Rows>
__device__ __forceinline__ void prefetch_last_pass(int type, const unsigned char* weights, size_t total, size_t first_row, int rows, int blocks) {
    int groups = blockDim.x / SLOTS;
    int owners = (blocks % groups) * SLOTS;
    int first_block = blocks - blocks % groups;
    for (int i = threadIdx.x - owners; owners > 0 && i >= 0 && i < owners * Rows; i += blockDim.x - owners) {
        size_t row = min(first_row + i / owners, (size_t)rows - 1);
        int owner = i % owners;
        prefetch_slot(type, weights, total, row * blocks + first_block + owner / SLOTS, owner % SLOTS);
    }
}

template<int Count, int Rows>
__device__ __forceinline__ void tile_dots(int type, const unsigned char* weights, size_t total, const size_t (&rows)[Rows], int cols, const signed char* xq, const float* xs, int first, int count, float (&sums)[Rows][Count], bool wait_inputs) {
    int slot = threadIdx.x % SLOTS;
    int blocks = cols / SUPER_BLOCK;
    int stride = blockDim.x / SLOTS;
    int b0 = threadIdx.x / SLOTS;
    if (b0 >= blocks) {
        if (wait_inputs) wait_for_inputs();
        return;
    }
    if (type == TYPE_Q4_K) {
        for (int b = b0; b < blocks; b += stride) {
            Q4Slot w[Rows];
#pragma unroll
            for (int r = 0; r < Rows; r++) w[r] = load_q4(weights + (rows[r] * blocks + b) * 144, slot);
            if (wait_inputs && b == b0) wait_for_inputs();
            add_dots<Count, Rows, true>(w, cols, b, slot, xq, xs, first, count, sums);
        }
    } else {
        for (int b = b0; b < blocks; b += stride) {
            Q6Slot w[Rows];
#pragma unroll
            for (int r = 0; r < Rows; r++) w[r] = load_q6(weights, total, rows[r] * blocks + b, slot);
            if (wait_inputs && b == b0) wait_for_inputs();
            add_dots<Count, Rows, false>(w, cols, b, slot, xq, xs, first, count, sums);
        }
    }
}

template<int N>
__device__ __forceinline__ float block_total(const float* values) {
    __shared__ float partial[MATVEC_THREADS / WARP][N];
    int lane = threadIdx.x % WARP;
    int warp = threadIdx.x / WARP;
#pragma unroll
    for (int i = 0; i < N; i++) {
        float sum = warp_sum(values[i]);
        if (lane == 0) partial[warp][i] = sum;
    }
    __syncthreads();
    int i = min((int)threadIdx.x, N - 1);
    float total = 0.0f;
    for (int w = 0; w < blockDim.x / WARP; w++) total += partial[w][i];
    __syncthreads();
    return total;
}

template<int Count, int Rows>
__device__ void matvec_rows(const unsigned char* weights, int type, int rows, int cols, const signed char* xq, const float* xs, int tokens, float* y, int operation) {
    size_t first_row = (size_t)blockIdx.x * Rows;
    size_t total = (size_t)rows * (cols / SUPER_BLOCK);
    size_t tile[Rows];
#pragma unroll
    for (int r = 0; r < Rows; r++) tile[r] = min(first_row + r, (size_t)rows - 1);
    if (Rows > 1) prefetch_last_pass<Rows>(type, weights, total, first_row, rows, cols / SUPER_BLOCK);
    int r = threadIdx.x / Count;
    int t = threadIdx.x % Count;
    for (int first = 0; first < tokens; first += Count) {
        int count = min(Count, tokens - first);
        float sums[Rows][Count] = {};
        tile_dots<Count, Rows>(type, weights, total, tile, cols, xq, xs, first, count, sums, first == 0);
        float sum = block_total<Rows * Count>(&sums[0][0]);
        if (r < Rows && t < count && first_row + r < (size_t)rows) store_output(y + (first + t) * (size_t)rows + first_row + r, sum, operation);
    }
}

template<int Count, int Rows>
__device__ void qkv_rows(const unsigned char* qk, const unsigned char* v, int v_type, int q_rows, int kv_rows, int cols, const signed char* xq, const float* xs, int tokens, float* q, float* k, float* v_out) {
    int first_row = blockIdx.x * Rows;
    bool is_v = first_row >= q_rows + kv_rows;
    const unsigned char* weights = is_v ? v : qk;
    int type = is_v ? v_type : TYPE_Q4_K;
    size_t weight_row = is_v ? first_row - q_rows - kv_rows : first_row;
    size_t total = (size_t)kv_rows * (cols / SUPER_BLOCK);
    float* out = is_v ? v_out : first_row < q_rows ? q : k;
    size_t out_row = is_v ? weight_row : first_row < q_rows ? first_row : first_row - q_rows;
    int out_rows = first_row < q_rows ? q_rows : kv_rows;
    size_t tile[Rows];
#pragma unroll
    for (int r = 0; r < Rows; r++) tile[r] = weight_row + r;
    int r = threadIdx.x / Count;
    int t = threadIdx.x % Count;
    for (int first = 0; first < tokens; first += Count) {
        int count = min(Count, tokens - first);
        float sums[Rows][Count] = {};
        tile_dots<Count, Rows>(type, weights, total, tile, cols, xq, xs, first, count, sums, first == 0);
        float sum = block_total<Rows * Count>(&sums[0][0]);
        if (r < Rows && t < count) out[(first + t) * (size_t)out_rows + out_row + r] = sum;
    }
}

template<int Count, int Rows>
__device__ void gate_up_rows(const unsigned char* gate_up, int rows, int cols, const signed char* xq, const float* xs, int tokens, float* y) {
    size_t first_row = (size_t)blockIdx.x * Rows;
    size_t tile[2 * Rows];
#pragma unroll
    for (int r = 0; r < Rows; r++) {
        tile[r] = min(first_row + r, (size_t)rows - 1);
        tile[Rows + r] = rows + tile[r];
    }
    int r = threadIdx.x / Count;
    int t = threadIdx.x % Count;
    for (int first = 0; first < tokens; first += Count) {
        int count = min(Count, tokens - first);
        float sums[2 * Rows][Count] = {};
        tile_dots<Count, 2 * Rows>(TYPE_Q4_K, gate_up, 0, tile, cols, xq, xs, first, count, sums, first == 0);
        float gate_sum = block_total<Rows * Count>(&sums[0][0]);
        float up_sum = block_total<Rows * Count>(&sums[Rows][0]);
        if (r < Rows && t < count && first_row + r < (size_t)rows) y[(first + t) * (size_t)rows + first_row + r] = swiglu(gate_sum, up_sum);
    }
}

#define MATVEC_KERNELS(Count, Rows, GateRows) \
extern "C" __global__ void __launch_bounds__(MATVEC_THREADS) matvec_##Count(const unsigned char* weights, int type, int rows, int cols, const signed char* xq, const float* xs, int tokens, float* y, int operation) { \
    matvec_rows<Count, Rows>(weights, type, rows, cols, xq, xs, tokens, y, operation); \
} \
extern "C" __global__ void __launch_bounds__(MATVEC_THREADS) qkv_##Count(const unsigned char* qk, const unsigned char* v, int v_type, int q_rows, int kv_rows, int cols, const signed char* xq, const float* xs, int tokens, float* q, float* k, float* v_out) { \
    qkv_rows<Count, Rows>(qk, v, v_type, q_rows, kv_rows, cols, xq, xs, tokens, q, k, v_out); \
} \
extern "C" __global__ void __launch_bounds__(MATVEC_THREADS) gate_up_##Count(const unsigned char* gate_up, int rows, int cols, const signed char* xq, const float* xs, int tokens, float* y) { \
    gate_up_rows<Count, GateRows>(gate_up, rows, cols, xq, xs, tokens, y); \
}

#ifndef EAGLE_HEAD
template<int Count, int Rows>
__device__ void output_5120_rows(const unsigned char* weights, const signed char* xq, const float* xs, float* y) {
    constexpr int cols = 5120;
    constexpr int rows = 5120;
    constexpr int blocks = cols / SUPER_BLOCK;
    constexpr int warps = blocks * SLOTS / WARP;
    int first_row = blockIdx.x * Rows;
    int weight_block = threadIdx.x / SLOTS;
    int slot = threadIdx.x % SLOTS;
    Q4Slot packed[Rows];
#pragma unroll
    for (int row = 0; row < Rows; row++) {
        packed[row] = load_q4(weights + ((first_row + row) * blocks + weight_block) * 144, slot);
    }
    wait_for_inputs();
    float sums[Rows][Count] = {};
    add_dots<Count, Rows, true>(packed, cols, weight_block, slot, xq, xs, 0, Count, sums);
    __shared__ float partial[warps][Count][Rows];
#pragma unroll
    for (int row = 0; row < Rows; row++) {
#pragma unroll
        for (int token = 0; token < Count; token++) {
            float sum = warp_sum(sums[row][token]);
            if (threadIdx.x % WARP == 0) partial[threadIdx.x / WARP][token][row] = sum;
        }
    }
    __syncthreads();
    int row = threadIdx.x % Rows;
    int token = threadIdx.x / Rows;
    if (token < Count) {
        float sum = 0.0f;
#pragma unroll
        for (int warp = 0; warp < warps; warp++) sum += partial[warp][token][row];
        y[token * rows + first_row + row] += sum;
    }
}

#define OUTPUT_5120(Count, Rows, Blocks) \
extern "C" __global__ void __launch_bounds__(160, Blocks) output_5120_##Count(const unsigned char* weights, int, int, int, const signed char* xq, const float* xs, int, float* y, int) { \
    output_5120_rows<Count, Rows>(weights, xq, xs, y); \
}

OUTPUT_5120(2, OUTPUT_ROWS_2, 7)
OUTPUT_5120(3, OUTPUT_ROWS_3, 7)
OUTPUT_5120(4, OUTPUT_ROWS_4, 4)
OUTPUT_5120(5, OUTPUT_ROWS_5, 4)
OUTPUT_5120(6, OUTPUT_ROWS_6, 4)
OUTPUT_5120(7, OUTPUT_ROWS_7, 4)
OUTPUT_5120(8, OUTPUT_ROWS_8, 5)

template<int Count, int Pairs>
__device__ void gate_up_5120_rows(const unsigned char* weights, int rows, const signed char* xq, const float* xs, int tokens, float* y) {
    constexpr int cols = 5120;
    constexpr int blocks = cols / SUPER_BLOCK;
    constexpr int warps = blocks * SLOTS / WARP;
    int first_row = blockIdx.x * Pairs;
    int weight_block = threadIdx.x / SLOTS;
    int slot = threadIdx.x % SLOTS;
    Q4Slot packed[2 * Pairs];
#pragma unroll
    for (int pair = 0; pair < Pairs; pair++) {
        size_t row = Pairs == 1 ? first_row : min(first_row + pair, rows - 1);
        packed[2 * pair] = load_q4(weights + (row * blocks + weight_block) * 144, slot);
        packed[2 * pair + 1] = load_q4(weights + ((rows + row) * blocks + weight_block) * 144, slot);
    }
    wait_for_inputs();
    float sums[2 * Pairs][Count] = {};
    add_dots<Count, 2 * Pairs, true>(packed, cols, weight_block, slot, xq, xs, 0, tokens, sums);
    __shared__ float partial[warps][2 * Pairs][Count];
#pragma unroll
    for (int row = 0; row < 2 * Pairs; row++) {
#pragma unroll
        for (int token = 0; token < Count; token++) {
            float sum = warp_sum(sums[row][token]);
            if (threadIdx.x % WARP == 0) partial[threadIdx.x / WARP][row][token] = sum;
        }
    }
    __syncthreads();
    int pair = threadIdx.x / Count;
    int token = threadIdx.x % Count;
    if (pair < Pairs && token < tokens && (Pairs == 1 || first_row + pair < rows)) {
        float gate = 0.0f, up = 0.0f;
#pragma unroll
        for (int warp = 0; warp < warps; warp++) {
            gate += partial[warp][2 * pair][token];
            up += partial[warp][2 * pair + 1][token];
        }
        y[token * (size_t)rows + first_row + pair] = swiglu(gate, up);
    }
}

#define GATE_UP_5120(Count, Pairs, Blocks) \
extern "C" __global__ void __launch_bounds__(160, Blocks) gate_up_5120_##Count(const unsigned char* weights, int rows, int, const signed char* xq, const float* xs, int tokens, float* y) { \
    gate_up_5120_rows<Count, Pairs>(weights, rows, xq, xs, tokens, y); \
}

GATE_UP_5120(4, GATE_ROWS_4, 7)
GATE_UP_5120(5, GATE_ROWS_5, 4)
GATE_UP_5120(6, GATE_ROWS_6, 4)
GATE_UP_5120(7, GATE_ROWS_8, 4)
GATE_UP_5120(8, GATE_ROWS_8, 4)

extern "C" __global__ void __launch_bounds__(160, 5) qkv_5120_4(const unsigned char* qk, const unsigned char* v, int v_type, int q_rows, int kv_rows, int cols, const signed char* xq, const float* xs, int tokens, float* q, float* k, float* v_out) {
    qkv_rows<4, MATVEC_ROWS_4>(qk, v, v_type, q_rows, kv_rows, cols, xq, xs, tokens, q, k, v_out);
}

#define DOWN(Count, Rows) \
extern "C" __global__ void __launch_bounds__(MATVEC_THREADS, 3) down_##Count(const unsigned char* weights, int type, int rows, int cols, const signed char* xq, const float* xs, int tokens, float* y, int operation) { \
    matvec_rows<Count, Rows>(weights, type, rows, cols, xq, xs, tokens, y, operation); \
}

DOWN(4, DOWN_ROWS_4)
DOWN(5, DOWN_ROWS_5)
DOWN(6, DOWN_ROWS_6)
DOWN(7, DOWN_ROWS_7)

MATVEC_KERNELS(1, MATVEC_ROWS_1, GATE_ROWS_1)
MATVEC_KERNELS(2, MATVEC_ROWS_2, GATE_ROWS_2)
MATVEC_KERNELS(4, MATVEC_ROWS_4, GATE_ROWS_4)
MATVEC_KERNELS(5, MATVEC_ROWS_5, GATE_ROWS_5)
MATVEC_KERNELS(6, MATVEC_ROWS_6, GATE_ROWS_6)
MATVEC_KERNELS(8, MATVEC_ROWS_8, GATE_ROWS_8)
MATVEC_KERNELS(16, MATVEC_ROWS_16, GATE_ROWS_16)
#endif
