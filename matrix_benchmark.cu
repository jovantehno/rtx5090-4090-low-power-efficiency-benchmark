#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <iostream>
#include <chrono>
#include <vector>
#include <iomanip>
#include <functional>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl; \
            exit(1); \
        } \
    } while(0)

// Shared memory matrix multiplication (using SRAM)
__global__ void sram_matrix_mult(float* A, float* B, float* C, int N) {
    __shared__ float As[32][32];
    __shared__ float Bs[32][32];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;

    int row = by * 32 + ty;
    int col = bx * 32 + tx;

    float sum = 0.0f;

    for (int k = 0; k < (N + 31) / 32; k++) {
        // Load tiles into shared memory (SRAM)
        if (row < N && k * 32 + tx < N)
            As[ty][tx] = A[row * N + k * 32 + tx];
        else
            As[ty][tx] = 0.0f;

        if (col < N && k * 32 + ty < N)
            Bs[ty][tx] = B[(k * 32 + ty) * N + col];
        else
            Bs[ty][tx] = 0.0f;

        __syncthreads();

        // Compute using SRAM data
        for (int i = 0; i < 32; i++) {
            sum += As[ty][i] * Bs[i][tx];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

// Global memory matrix multiplication (using GDDR7)
__global__ void gddr7_matrix_mult(float* A, float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) {
            // Direct global memory access (GDDR7)
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// Tensor core simulation (using mixed precision)
__global__ void tensor_core_mult(half* A, half* B, float* C, int N) {
    __shared__ half As[32][32];
    __shared__ half Bs[32][32];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;

    int row = by * 32 + ty;
    int col = bx * 32 + tx;

    float sum = 0.0f;

    for (int k = 0; k < (N + 31) / 32; k++) {
        // Load into shared memory
        if (row < N && k * 32 + tx < N)
            As[ty][tx] = A[row * N + k * 32 + tx];
        else
            As[ty][tx] = __float2half(0.0f);

        if (col < N && k * 32 + ty < N)
            Bs[ty][tx] = B[(k * 32 + ty) * N + col];
        else
            Bs[ty][tx] = __float2half(0.0f);

        __syncthreads();

        // Simulate tensor core computation with half precision
        for (int i = 0; i < 32; i++) {
            sum += __half2float(As[ty][i]) * __half2float(Bs[i][tx]);
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

double benchmark_matrix_kernel(std::function<void()> kernel_launch,
                              const std::string& name, int N) {
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // Warmup
    kernel_launch();
    CHECK_CUDA(cudaDeviceSynchronize());

    // Benchmark
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < 5; i++) {
        kernel_launch();
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
    milliseconds /= 5; // Average over 5 runs

    // Calculate FLOPS
    double flops = 2.0 * N * N * N; // N^3 multiply-adds
    double gflops = flops / (milliseconds / 1000.0) / 1e9;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << name << " (" << N << "x" << N << "): "
              << milliseconds << " ms, " << gflops << " GFLOPS" << std::endl;

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    return gflops;
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));

    std::cout << "=== Matrix Multiplication Benchmarks ===" << std::endl;
    std::cout << "Comparing SRAM vs GDDR7 performance on RTX 5090" << std::endl << std::endl;

    // Test different matrix sizes
    std::vector<int> sizes = {512, 1024, 2048, 4096};

    for (int N : sizes) {
        std::cout << "Matrix size: " << N << "x" << N << std::endl;

        // Allocate memory
        float *d_A, *d_B, *d_C_sram, *d_C_gddr7, *d_C_tensor;
        half *d_A_half, *d_B_half;

        size_t size_float = N * N * sizeof(float);
        size_t size_half = N * N * sizeof(half);

        CHECK_CUDA(cudaMalloc(&d_A, size_float));
        CHECK_CUDA(cudaMalloc(&d_B, size_float));
        CHECK_CUDA(cudaMalloc(&d_C_sram, size_float));
        CHECK_CUDA(cudaMalloc(&d_C_gddr7, size_float));
        CHECK_CUDA(cudaMalloc(&d_C_tensor, size_float));
        CHECK_CUDA(cudaMalloc(&d_A_half, size_half));
        CHECK_CUDA(cudaMalloc(&d_B_half, size_half));

        // Initialize matrices
        std::vector<float> h_A(N * N, 1.0f);
        std::vector<float> h_B(N * N, 1.0f);
        std::vector<half> h_A_half(N * N, __float2half(1.0f));
        std::vector<half> h_B_half(N * N, __float2half(1.0f));

        CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), size_float, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), size_float, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_A_half, h_A_half.data(), size_half, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B_half, h_B_half.data(), size_half, cudaMemcpyHostToDevice));

        dim3 block_size(32, 32);
        dim3 grid_size((N + 31) / 32, (N + 31) / 32);

        // SRAM benchmark
        auto sram_test = [&]() {
            sram_matrix_mult<<<grid_size, block_size>>>(d_A, d_B, d_C_sram, N);
        };

        // GDDR7 benchmark
        auto gddr7_test = [&]() {
            gddr7_matrix_mult<<<grid_size, block_size>>>(d_A, d_B, d_C_gddr7, N);
        };

        // Tensor core simulation
        auto tensor_test = [&]() {
            tensor_core_mult<<<grid_size, block_size>>>(d_A_half, d_B_half, d_C_tensor, N);
        };

        double sram_gflops = benchmark_matrix_kernel(sram_test, "SRAM (Shared Mem)", N);
        double gddr7_gflops = benchmark_matrix_kernel(gddr7_test, "GDDR7 (Global Mem)", N);
        double tensor_gflops = benchmark_matrix_kernel(tensor_test, "Mixed Precision", N);

        std::cout << "SRAM vs GDDR7 speedup: " << (sram_gflops / gddr7_gflops) << "x" << std::endl;
        std::cout << "Mixed vs FP32 speedup: " << (tensor_gflops / sram_gflops) << "x" << std::endl;
        std::cout << std::endl;

        // Cleanup
        CHECK_CUDA(cudaFree(d_A));
        CHECK_CUDA(cudaFree(d_B));
        CHECK_CUDA(cudaFree(d_C_sram));
        CHECK_CUDA(cudaFree(d_C_gddr7));
        CHECK_CUDA(cudaFree(d_C_tensor));
        CHECK_CUDA(cudaFree(d_A_half));
        CHECK_CUDA(cudaFree(d_B_half));
    }

    return 0;
}