// STBL_DS_ABLATE's kernel (ablate.h): a compile unit of its own, added beside the existing kernels, which it leaves as they are.
#include "ops/common.cuh"
#include "models/deepseek_v41/ablate.h"

#include <cstdio>

namespace {

constexpr int kAblateThreads = 256;
constexpr int kAblateMaxK = 8;

// One block per row: c = Q^T y (k sums over dim, each in a fixed order: per thread a strided partial sum, then a shared-memory
// tree of fixed shape), then y -= s Q c, the result rounded to BF16.
__global__ void k_ds_ablate_rows(float *y, const float *__restrict__ q, int k, float s, int dim) {
    pdl_wait();  // y is the writer's output, from the kernel before this one
    __shared__ float part[kAblateMaxK][kAblateThreads];
    __shared__ float coef[kAblateMaxK];
    float *row = y + (size_t)blockIdx.x * dim;
    float acc[kAblateMaxK];
#pragma unroll
    for (int j = 0; j < kAblateMaxK; j++) acc[j] = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = row[i];
#pragma unroll
        for (int j = 0; j < kAblateMaxK; j++)
            if (j < k) acc[j] = fmaf(q[(size_t)i * k + j], v, acc[j]);
    }
#pragma unroll
    for (int j = 0; j < kAblateMaxK; j++) part[j][threadIdx.x] = acc[j];
    __syncthreads();
    for (int w = kAblateThreads / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w)
#pragma unroll
            for (int j = 0; j < kAblateMaxK; j++) part[j][threadIdx.x] += part[j][threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x < kAblateMaxK) coef[threadIdx.x] = threadIdx.x < k ? s * part[threadIdx.x][0] : 0.f;
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < kAblateMaxK; j++)
            if (j < k) d = fmaf(q[(size_t)i * k + j], coef[j], d);
        row[i] = bf16r(row[i] - d);
    }
}

}  // namespace

void ds_ablate_rows(float *y, const float *q, int k, float s, int n, int dim, cudaStream_t st) {
    if (n <= 0 || s == 0.f) return;
    if (k < 1 || k > kAblateMaxK) throw std::runtime_error("STBL_DS_ABLATE: a subspace of rank " + std::to_string(k) + " (1 to 8 supported)");
    launch(k_ds_ablate_rows, dim3(n), dim3(kAblateThreads), 0, st, y, q, k, s, dim);
}

// For test_ds_ablate.py --gpu: y [n][dim] and q [dim][k] on the host, the kernel run on them; 0, or -1 with the reason on stderr.
extern "C" int stbl_ds_ablate_rows_host(float *y, const float *q, int k, float s, int n, int dim) {
    float *dy = nullptr, *dq = nullptr;
    int rc = 0;
    try {
        if (cudaMalloc(&dy, (size_t)n * dim * 4) != cudaSuccess || cudaMalloc(&dq, (size_t)dim * k * 4) != cudaSuccess)
            throw std::runtime_error("cudaMalloc failed");
        if (cudaMemcpy(dy, y, (size_t)n * dim * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(dq, q, (size_t)dim * k * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy to the device failed");
        ds_ablate_rows(dy, dq, k, s, n, dim, 0);
        if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(y, dy, (size_t)n * dim * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error(std::string("the kernel or the copy back failed: ") + cudaGetErrorString(cudaGetLastError()));
    } catch (const std::exception &e) {
        fprintf(stderr, "stbl_ds_ablate_rows_host: %s\n", e.what());
        rc = -1;
    }
    cudaFree(dy), cudaFree(dq);
    return rc;
}
