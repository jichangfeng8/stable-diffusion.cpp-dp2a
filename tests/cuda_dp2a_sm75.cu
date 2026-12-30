#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

static __device__ __forceinline__ int32_t dp2a_i8x4(int32_t a, int32_t b, int32_t acc) {
    int a_lo, a_hi;
    asm volatile("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(a_lo) : "r"(a));
    asm volatile("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(a_hi) : "r"(a));
    int result = acc;
    asm volatile("dp2a.lo.s32.s32 %0, %1, %2, %0;" : "+r"(result) : "r"(a_lo), "r"(b));
    asm volatile("dp2a.hi.s32.s32 %0, %1, %2, %0;" : "+r"(result) : "r"(a_hi), "r"(b));
    return result;
}

__global__ void check_dp2a(const int32_t* a, const int32_t* b, const int32_t* acc, int32_t* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = dp2a_i8x4(a[i], b[i], acc[i]);
}

static int signed_byte(uint32_t word, int byte) {
    int value = int((word >> (byte * 8)) & 0xffu);
    return value >= 128 ? value - 256 : value;
}

static int32_t reference(int32_t a, int32_t b, int32_t acc) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    for (int i = 0; i < 4; ++i)
        acc += signed_byte(ua, i) * signed_byte(ub, i);
    return acc;
}

int main() {
    cudaDeviceProp properties = {};
    if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess) {
        std::fprintf(stderr, "Cannot query CUDA device.\n");
        return 1;
    }
    std::printf("Device: %s (SM %d.%d)\n", properties.name, properties.major, properties.minor);
    if (properties.major != 7 || properties.minor != 5) {
        std::fprintf(stderr, "This test must run on an SM75 GPU.\n");
        return 77;
    }

    constexpr int count = 1 << 20;
    std::mt19937 rng(0x30A5);
    std::uniform_int_distribution<int> byte_dist(-128, 127);
    std::uniform_int_distribution<int> acc_dist(-1000000, 1000000);
    std::vector<int32_t> a(count), b(count), acc(count), out(count);

    auto pack = [](int x0, int x1, int x2, int x3) {
        return int32_t(uint32_t(uint8_t(x0)) |
                       (uint32_t(uint8_t(x1)) << 8) |
                       (uint32_t(uint8_t(x2)) << 16) |
                       (uint32_t(uint8_t(x3)) << 24));
    };
    for (int i = 0; i < count; ++i) {
        a[i] = pack(byte_dist(rng), byte_dist(rng), byte_dist(rng), byte_dist(rng));
        b[i] = pack(byte_dist(rng), byte_dist(rng), byte_dist(rng), byte_dist(rng));
        acc[i] = acc_dist(rng);
    }

    int32_t *da = nullptr, *db = nullptr, *dc = nullptr, *dout = nullptr;
    if (cudaMalloc(&da, count * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&db, count * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&dc, count * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&dout, count * sizeof(int32_t)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed.\n");
        return 1;
    }
    cudaMemcpy(da, a.data(), count * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(db, b.data(), count * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dc, acc.data(), count * sizeof(int32_t), cudaMemcpyHostToDevice);

    check_dp2a<<<(count + 255) / 256, 256>>>(da, db, dc, dout, count);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "DP2A kernel launch failed.\n");
        return 1;
    }
    cudaMemcpy(out.data(), dout, count * sizeof(int32_t), cudaMemcpyDeviceToHost);

    for (int i = 0; i < count; ++i) {
        const int32_t expected = reference(a[i], b[i], acc[i]);
        if (out[i] != expected) {
            std::fprintf(stderr, "Mismatch at %d: got %d, expected %d\n", i, out[i], expected);
            return 2;
        }
    }

    std::printf("PASS: %d signed INT8x4 dot products match the CPU reference.\n", count);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
    cudaFree(dout);
    return 0;
}
