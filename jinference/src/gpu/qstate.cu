
__device__ __forceinline__ double warp_sum_double(double value) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffff, value, offset);
    }
    return value;
}

__device__ __forceinline__ void store_block_weights(double zero, double one, double* out) {
    __shared__ double warp_zero[WARP];
    __shared__ double warp_one[WARP];
    zero = warp_sum_double(zero);
    one = warp_sum_double(one);
    if (threadIdx.x % WARP == 0) {
        warp_zero[threadIdx.x / WARP] = zero;
        warp_one[threadIdx.x / WARP] = one;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    zero = 0.0;
    one = 0.0;
    for (int warp = 0; warp < blockDim.x / WARP; warp++) {
        zero += warp_zero[warp];
        one += warp_one[warp];
    }
    out[0] = zero;
    out[1] = one;
}

extern "C" __global__ void branch_weights(const float2* amplitudes, unsigned long long dimension, unsigned long long mask, double* partial) {
    wait_for_inputs();
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    double zero = 0.0;
    double one = 0.0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < dimension; i += stride) {
        float2 amplitude = amplitudes[i];
        double re = amplitude.x;
        double im = amplitude.y;
        double weight = re * re + im * im;
        if (i & mask) one += weight;
        else zero += weight;
    }
    store_block_weights(zero, one, partial + 2 * blockIdx.x);
}

extern "C" __global__ void finish_weights(double* partial, int blocks) {
    wait_for_inputs();
    double zero = 0.0;
    double one = 0.0;
    if (threadIdx.x < blocks) {
        zero = partial[2 * threadIdx.x];
        one = partial[2 * threadIdx.x + 1];
    }
    store_block_weights(zero, one, partial);
}

extern "C" __global__ void scale_branch(float2* amplitudes, unsigned long long dimension, unsigned long long mask, unsigned long long kept, double factor) {
    wait_for_inputs();
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dimension) return;
    float2 amplitude = amplitudes[i];
    if ((i & mask) == kept) {
        amplitudes[i] = make_float2((float)(amplitude.x * factor), (float)(amplitude.y * factor));
    } else {
        amplitudes[i] = make_float2(0.0f, 0.0f);
    }
}

extern "C" __global__ void reset_token(float2* amplitudes, unsigned long long memory_dimension, unsigned long long token_id) {
    wait_for_inputs();
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= memory_dimension) return;
    float2* measured = amplitudes + token_id * memory_dimension;
    amplitudes[i] = measured[i];
    measured[i] = make_float2(0.0f, 0.0f);
}
