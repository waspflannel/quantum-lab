
__device__ __forceinline__ unsigned long long insert_zero_bit(unsigned long long index, unsigned long long mask) {
    unsigned long long below = index & (mask - 1);
    return below | ((index ^ below) << 1);
}

extern "C" __global__ void rx(float2* amplitudes, unsigned long long pairs, unsigned long long mask, float cosine, float sine) {
    wait_for_inputs();
    unsigned long long pair = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= pairs) return;
    unsigned long long zero = insert_zero_bit(pair, mask);
    unsigned long long one = zero | mask;
    float2 at_zero = amplitudes[zero];
    float2 at_one = amplitudes[one];
    amplitudes[zero] = make_float2(cosine * at_zero.x + sine * at_one.y, cosine * at_zero.y - sine * at_one.x);
    amplitudes[one] = make_float2(cosine * at_one.x + sine * at_zero.y, cosine * at_one.y - sine * at_zero.x);
}

extern "C" __global__ void ry(float2* amplitudes, unsigned long long pairs, unsigned long long mask, float cosine, float sine) {
    wait_for_inputs();
    unsigned long long pair = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= pairs) return;
    unsigned long long zero = insert_zero_bit(pair, mask);
    unsigned long long one = zero | mask;
    float2 at_zero = amplitudes[zero];
    float2 at_one = amplitudes[one];
    amplitudes[zero] = make_float2(cosine * at_zero.x - sine * at_one.x, cosine * at_zero.y - sine * at_one.y);
    amplitudes[one] = make_float2(sine * at_zero.x + cosine * at_one.x, sine * at_zero.y + cosine * at_one.y);
}

extern "C" __global__ void rz_parity(float2* amplitudes, unsigned long long dimension, unsigned long long mask, float cosine, float sine) {
    wait_for_inputs();
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dimension) return;
    float2 amplitude = amplitudes[i];
    float signed_sine = __popcll(i & mask) & 1 ? sine : -sine;
    amplitudes[i] = make_float2(cosine * amplitude.x - signed_sine * amplitude.y, cosine * amplitude.y + signed_sine * amplitude.x);
}

extern "C" __global__ void cz(float2* amplitudes, unsigned long long both_set, unsigned long long low, unsigned long long high) {
    wait_for_inputs();
    unsigned long long affected = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (affected >= both_set) return;
    unsigned long long i = insert_zero_bit(insert_zero_bit(affected, low), high) | low | high;
    float2 amplitude = amplitudes[i];
    amplitudes[i] = make_float2(-amplitude.x, -amplitude.y);
}
