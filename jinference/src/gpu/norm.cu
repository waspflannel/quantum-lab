
__device__ __forceinline__ void dequant_q4k_eight(const unsigned char* block, int lane, float* out) {
    float d = half_to_float(block);
    float dmin = half_to_float(block + 2);
    int group = lane / 4;
    int scale, min;
    q4k_scale_min(group, block + 4, &scale, &min);
    const unsigned char* codes = block + 16 + (group / 2) * 32 + (lane % 4) * 8;
    int shift = (group % 2) * 4;
    float step = d * scale;
    float offset = dmin * min;
    for (int j = 0; j < 8; j++) {
        out[j] = step * ((codes[j] >> shift) & 0xF) - offset;
    }
}

extern "C" __global__ void embed(const unsigned char* table, const unsigned int* ids, int cols, float* x) {
    wait_for_inputs();
    int warp = threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
    int blocks = cols / SUPER_BLOCK;
    const unsigned char* row = table + (size_t)ids[blockIdx.x] * blocks * 144;
    float* out = x + (size_t)blockIdx.x * cols;
    for (int b = warp; b < blocks; b += blockDim.x / WARP) {
        float values[8];
        dequant_q4k_eight(row + b * 144, lane, values);
        for (int j = 0; j < 8; j++) out[b * SUPER_BLOCK + lane * 8 + j] = values[j];
    }
}

extern "C" __global__ void rmsnorm(const float* x, const float* weight, float eps, int width, float* out, signed char* q, float* scales) {
    wait_for_inputs();
    const float* row = x + (size_t)blockIdx.x * width;
    float squares = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) squares = __fmaf_rn(row[i], row[i], squares);
    float inverse_rms = rsqrtf(block_sum(squares) / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        size_t index = (size_t)blockIdx.x * width + i;
        float normed = row[i] * inverse_rms * weight[i];
        if (out) out[index] = normed;
        store_q8(q, scales, index, normed);
    }
}

extern "C" __global__ void rmsnorm_5120(const float* x, const float* weight, float eps, int width, float* out, signed char* q, float* scales) {
    wait_for_inputs();
    __shared__ float partial[WARP];
    const float* row = x + (size_t)blockIdx.x * width;
    constexpr int threads = 1024;
    constexpr int passes = 5;
    float input[passes];
    float squares = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < passes; pass++) {
        input[pass] = row[threadIdx.x + pass * threads];
        squares = __fmaf_rn(input[pass], input[pass], squares);
    }
    int lane = threadIdx.x % WARP;
    float sum = warp_sum(squares);
    if (lane == 0) partial[threadIdx.x / WARP] = sum;
    __syncthreads();
    float inverse_rms = rsqrtf(warp_sum(partial[lane]) / width + eps);
    #pragma unroll
    for (int pass = 0; pass < passes; pass++) {
        int i = threadIdx.x + pass * threads;
        size_t index = (size_t)blockIdx.x * width + i;
        float normed = input[pass] * inverse_rms * weight[i];
        if (out) out[index] = normed;
        store_q8(q, scales, index, normed);
    }
}

extern "C" __global__ void qk_norm_rope_store(float* q, const float* k, const float* v, const float* q_norm, const float* k_norm, int q_heads, int kv_heads, float eps, float theta, const int* start_pos, const unsigned long long* k_cache, const unsigned long long* v_cache, int key_type, int value_type, int recent_pages, const unsigned long long* lane_tables) {
    wait_for_inputs();
    int t = blockIdx.x;
    int head = blockIdx.y;
    int i = threadIdx.x;
    int pos = *start_pos + t;
    if (lane_tables) {
        pos = start_pos[t];
        k_cache = (const unsigned long long*)lane_tables[2 * t];
        v_cache = (const unsigned long long*)lane_tables[2 * t + 1];
    }
    bool is_query = head < q_heads;
    int kv_head = head - q_heads;
    const float* norm = is_query ? q_norm : k_norm;
    const float* in = is_query ? q + ((size_t)t * q_heads + head) * HEAD_DIM : k + ((size_t)t * kv_heads + kv_head) * HEAD_DIM;
    float first = in[i];
    float second = in[i + HEAD_DIM / 2];
    float inverse_rms = rsqrtf(block_sum(first * first + second * second) / HEAD_DIM + eps);
    first *= inverse_rms * norm[i];
    second *= inverse_rms * norm[i + HEAD_DIM / 2];
    float angle = pos * powf(theta, -2.0f * i / HEAD_DIM);
    float sin_angle, cos_angle;
    sincosf(angle, &sin_angle, &cos_angle);
    float rotated_first = first * cos_angle - second * sin_angle;
    float rotated_second = first * sin_angle + second * cos_angle;
    if (is_query) {
        float* out = q + ((size_t)t * q_heads + head) * HEAD_DIM;
        out[i] = rotated_first;
        out[i + HEAD_DIM / 2] = rotated_second;
    } else {
        write_kv(k_cache, key_type, pos, kv_head, kv_heads, recent_pages, i, rotated_first);
        write_kv(k_cache, key_type, pos, kv_head, kv_heads, recent_pages, i + HEAD_DIM / 2, rotated_second);
        const float* value = v + ((size_t)t * kv_heads + kv_head) * HEAD_DIM;
        write_kv(v_cache, value_type, pos, kv_head, kv_heads, recent_pages, i, value[i]);
        write_kv(v_cache, value_type, pos, kv_head, kv_heads, recent_pages, i + HEAD_DIM / 2, value[i + HEAD_DIM / 2]);
    }
}

extern "C" __global__ void quantize_q8(const float* x, signed char* q, float* scales) {
    wait_for_inputs();
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    store_q8(q, scales, i, x[i]);
}
