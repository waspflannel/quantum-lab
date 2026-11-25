
extern "C" __global__ void capture_hidden(const float* x, int width, int slot, float* features) {
    wait_for_inputs();
    int t = blockIdx.x;
    const float4* src = (const float4*)(x + (size_t)t * width);
    float4* dst = (float4*)(features + ((size_t)t * FEATURE_SLOTS + slot) * width);
    int quads = width / 4;
    for (int i = threadIdx.x; i < quads; i += blockDim.x) dst[i] = src[i];
}

extern "C" __global__ void gather_features(const float* features, const int* rows, int width, signed char* q, float* scales) {
    wait_for_inputs();
    int t = blockIdx.x;
    int i = blockIdx.y * SUPER_BLOCK + threadIdx.x;
    store_q8(q, scales, (size_t)t * width + i, features[(size_t)rows[t] * width + i]);
}

extern "C" __global__ void markov_bias_argmax(const unsigned char* w2, int rows, const signed char* xq, const float* xs, const float* logits, float* partial_values, int* partial_indices) {
    wait_for_inputs();
    __shared__ float best_values[32];
    __shared__ int best_indices[32];
    int group = threadIdx.x / SLOTS;
    int row = blockIdx.x * (blockDim.x / SLOTS) + group;
    int slot = threadIdx.x % SLOTS;
    const unsigned char* weights = w2 + (size_t)min(row, rows - 1) * (SUPER_BLOCK + SUPER_BLOCK / 16);
    uint4 front = __ldg((const uint4*)(weights + slot * 32));
    uint4 back = __ldg((const uint4*)(weights + slot * 32 + 16));
    unsigned int codes[8] = {front.x, front.y, front.z, front.w, back.x, back.y, back.z, back.w};
    float scale = half_value(__ldg((const unsigned short*)(weights + SUPER_BLOCK) + slot));
    int4 low = *(const int4*)(xq + slot * 32);
    int4 high = *(const int4*)(xq + slot * 32 + 16);
    float sum = xs[2 * slot] * scale * (dot16(codes, low) + dot16(codes + 4, high));
    for (int offset = SLOTS / 2; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffff, sum, offset);
    if (slot == 0) {
        best_values[group] = row < rows ? fmaxf(logits[row] + sum, NEG_INF) : NEG_INF;
        best_indices[group] = row < rows ? row : 0x7fffffff;
    }
    __syncthreads();
    if (threadIdx.x < WARP) {
        float value = best_values[threadIdx.x];
        int index = best_indices[threadIdx.x];
        warp_argmax(value, index);
        if (threadIdx.x == 0) {
            partial_values[blockIdx.x] = value;
            partial_indices[blockIdx.x] = index;
        }
    }
}

__device__ __forceinline__ void markov_step_token(const unsigned char* markov_w1, int rank, unsigned int token, const float* hidden, int width, const float* confidence, float bias, int slot, float* confidences, signed char* q, float* scales) {
    int i = threadIdx.x;
    const unsigned char* row = markov_w1 + (size_t)token * (rank + rank / 32 * 2);
    float value = (float)(signed char)row[i] * half_value(((const unsigned short*)(row + rank))[i / 32]);
    store_q8(q, scales, i, value);
    float dot = value * confidence[width + i];
    const float* own = hidden + (size_t)slot * width;
    for (int j = i; j < width; j += blockDim.x) dot += own[j] * confidence[j];
    dot = block_sum(dot);
    if (i == 0) confidences[slot] = dot + bias;
}

extern "C" __global__ void markov_step(const unsigned char* markov_w1, int rank, const unsigned int* previous, const float* hidden, int width, const float* confidence, float bias, int slot, float* confidences, signed char* q, float* scales) {
    wait_for_inputs();
    markov_step_token(markov_w1, rank, *previous, hidden, width, confidence, bias, slot, confidences, q, scales);
}

extern "C" __global__ void markov_finish_step(const float* partial_values, const int* partial_indices, int partials, const unsigned int* row_tokens, unsigned int* tokens, int slot, int next_slot, const unsigned char* markov_w1, int rank, const float* hidden, int width, const float* confidence, float bias, float* confidences, signed char* q, float* scales) {
    wait_for_inputs();
    float value = NEG_INF;
    int index = 0;
    for (int i = threadIdx.x; i < partials; i += blockDim.x) {
        float v = partial_values[i];
        int idx = partial_indices[i];
        if (v > value || (v == value && idx < index)) {
            value = v;
            index = idx;
        }
    }
    int best = block_argmax(value, index);
    unsigned int token = row_tokens ? row_tokens[best] : (unsigned int)best;
    if (threadIdx.x == 0) tokens[slot] = token;
    if (next_slot >= 0) {
        markov_step_token(markov_w1, rank, token, hidden, width, confidence, bias, next_slot, confidences, q, scales);
    }
}
