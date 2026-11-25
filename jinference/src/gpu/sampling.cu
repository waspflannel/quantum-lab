
extern "C" __global__ void argmax(const float* logits, int n, unsigned int* out) {
    wait_for_inputs();
    logits += (size_t)blockIdx.x * n;
    out += blockIdx.x;
    int i = threadIdx.x;
    float value = NEG_INF;
    int index = 0;
    int quads = n / 4;
    const float4* rows = (const float4*)logits;
    for (int q = i; q < quads; q += blockDim.x) {
        float4 v = rows[q];
        int base = q * 4;
        if (v.x > value) { value = v.x; index = base; }
        if (v.y > value) { value = v.y; index = base + 1; }
        if (v.z > value) { value = v.z; index = base + 2; }
        if (v.w > value) { value = v.w; index = base + 3; }
    }
    for (int j = quads * 4 + i; j < n; j += blockDim.x) {
        if (logits[j] > value) {
            value = logits[j];
            index = j;
        }
    }
    int best = block_argmax(value, index);
    if (i == 0) *out = (unsigned int)best;
}
