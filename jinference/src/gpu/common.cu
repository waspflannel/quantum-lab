
#define WARP 32
#define SUPER_BLOCK 256

#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float half_value(unsigned short bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ __forceinline__ float half_to_float(const unsigned char* bytes) {
    return half_value(bytes[0] | (bytes[1] << 8));
}

__device__ __forceinline__ void wait_inputs_only() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void trigger_dependents() {
    asm volatile("griddepcontrol.launch_dependents;");
}

__device__ __forceinline__ void wait_for_inputs() {
    wait_inputs_only();
    trigger_dependents();
}

__device__ __forceinline__ float exact_float(int i) {
    return __int_as_float(0x4B400000 + i) - 12582912.0f;
}


__device__ __forceinline__ unsigned short half_bits(float value) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

__device__ __forceinline__ void mma_s8_k32(int* c, const unsigned int* a, unsigned int b0, unsigned int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void mma_s8_k16(int* c, unsigned int a0, unsigned int a1, unsigned int b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

__device__ __forceinline__ unsigned int load_u32(const unsigned char* address) {
    unsigned int v;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(address));
    return v;
}

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffff, value, offset);
    }
    return value;
}

__device__ __forceinline__ float warp_max(float value) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, offset));
    }
    return value;
}

__device__ __forceinline__ void store_q8(signed char* q, float* groups, size_t i, float value) {
    float max_abs = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(fabsf(value))));
    float scale = max_abs / 127.0f;
    int code = scale == 0.0f ? 0 : max(-127, min(127, __float2int_rn(value / scale)));
    q[i] = (signed char)code;
    int sum = __reduce_add_sync(0xffffffff, code);
    if (i % WARP == 0) {
        groups[i / WARP * 2] = scale;
        groups[i / WARP * 2 + 1] = scale * (float)sum;
    }
}

__device__ float block_sum(float value) {
    __shared__ float partial[WARP];
    int lane = threadIdx.x % WARP;
    value = warp_sum(value);
    if (lane == 0) partial[threadIdx.x / WARP] = value;
    __syncthreads();
    value = lane < blockDim.x / WARP ? partial[lane] : 0.0f;
    value = warp_sum(value);
    __syncthreads();
    return value;
}

__device__ __forceinline__ void warp_argmax(float& value, int& index) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        float other = __shfl_xor_sync(0xffffffff, value, offset);
        int other_index = __shfl_xor_sync(0xffffffff, index, offset);
        if (other > value || (other == value && other_index < index)) {
            value = other;
            index = other_index;
        }
    }
}

__device__ int block_argmax(float value, int index) {
    __shared__ float best_value[WARP];
    __shared__ int best_index[WARP];
    int lane = threadIdx.x % WARP;
    int warps = blockDim.x / WARP;
    warp_argmax(value, index);
    if (lane == 0) {
        best_value[threadIdx.x / WARP] = value;
        best_index[threadIdx.x / WARP] = index;
    }
    __syncthreads();
    value = lane < warps ? best_value[lane] : NEG_INF;
    index = lane < warps ? best_index[lane] : 0x7fffffff;
    warp_argmax(value, index);
    __syncthreads();
    return index;
}

template<typename Bytes>
__device__ __forceinline__ void q4k_scale_min(int j, Bytes packed, int* scale, int* min) {
    if (j < 4) {
        *scale = packed[j] & 63;
        *min = packed[j + 4] & 63;
    } else {
        *scale = (packed[j + 4] & 0xF) | ((packed[j - 4] >> 6) << 4);
        *min = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4);
    }
}

struct PackedScales {
    uint4 header;
    __device__ __forceinline__ int operator[](int i) const {
        unsigned int word = i < 4 ? header.y : i < 8 ? header.z : header.w;
        return (word >> (8 * (i % 4))) & 0xFF;
    }
};

__device__ __forceinline__ unsigned int q6_signed(unsigned int codes) {
    unsigned int flipped = codes ^ 0x20202020;
    return flipped | ((flipped & 0x20202020) * 6);
}

__device__ __forceinline__ float swiglu(float gate, float up) {
    return gate / __fadd_rn(1.0f, expf(-gate)) * up;
}

__device__ __forceinline__ void store_output(float* out, float sum, int operation) {
    *out = operation == 1 ? *out + sum : operation == 2 ? swiglu(*out, sum) : sum;
}
