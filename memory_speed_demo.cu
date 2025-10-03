#include <cuda_runtime.h>
#include <iostream>
#include <iomanip>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl; \
            exit(1); \
        } \
    } while(0)

// SRAM (Shared Memory) - On-chip cache demonstration
__global__ void sram_speed_test(float* data, int size, int iterations) {
    __shared__ float sram_cache[256]; // On-chip SRAM
    int tid = threadIdx.x + blockIdx.x * blockDim.x;

    // Load data into SRAM
    if (tid < size) {
        sram_cache[threadIdx.x] = data[tid];
    }
    __syncthreads();

    // Intensive SRAM operations - data stays on-chip
    for (int i = 0; i < iterations; i++) {
        sram_cache[threadIdx.x] = sram_cache[threadIdx.x] * 1.1f + 0.01f;
        sram_cache[threadIdx.x] = __expf(sram_cache[threadIdx.x] * 0.001f);
        __syncthreads();
    }

    // Write back to GDDR7
    if (tid < size) {
        data[tid] = sram_cache[threadIdx.x];
    }
}

// GDDR7 (Global Memory) - Off-chip memory demonstration
__global__ void gddr7_speed_test(float* input, float* output, int size) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    // Every operation goes to GDDR7 memory
    for (int i = tid; i < size; i += stride) {
        float val = input[i];           // GDDR7 read
        val = val * 1.1f + 0.01f;       // Compute
        val = __expf(val * 0.001f);     // Compute
        output[i] = val;                // GDDR7 write
    }
}

template<typename KernelFunc>
double time_kernel(KernelFunc kernel_func) {
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // Warmup
    kernel_func();
    CHECK_CUDA(cudaDeviceSynchronize());

    // Time the kernel
    CHECK_CUDA(cudaEventRecord(start));
    kernel_func();
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    return milliseconds;
}

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    std::cout << "=== RTX 5090 SRAM vs GDDR7 Speed Demo ===" << std::endl;
    std::cout << "Device: " << prop.name << std::endl;
    std::cout << "GDDR7 Memory: " << prop.totalGlobalMem / (1024*1024*1024) << " GB" << std::endl;
    std::cout << "SRAM per Block: " << prop.sharedMemPerBlock / 1024 << " KB" << std::endl;
    std::cout << "Memory Bus: " << prop.memoryBusWidth << " bits" << std::endl;
    std::cout << std::endl;

    // Test with 16M elements (64MB total)
    const int size = 16 * 1024 * 1024;
    const int iterations = 1000;

    float *d_data, *d_input, *d_output;
    CHECK_CUDA(cudaMalloc(&d_data, size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_input, size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_output, size * sizeof(float)));

    // Initialize with small values
    CHECK_CUDA(cudaMemset(d_data, 0, size * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_input, 0, size * sizeof(float)));

    dim3 block(256);
    dim3 grid((size + 255) / 256);

    std::cout << "Running " << iterations << " iterations on " << size << " elements..." << std::endl;
    std::cout << std::endl;

    // Test SRAM speed
    auto sram_test = [&]() {
        sram_speed_test<<<grid, block>>>(d_data, size, iterations);
        CHECK_CUDA(cudaGetLastError());
    };
    double sram_time = time_kernel(sram_test);

    // Test GDDR7 speed
    auto gddr7_test = [&]() {
        gddr7_speed_test<<<grid, block>>>(d_input, d_output, size);
        CHECK_CUDA(cudaGetLastError());
    };
    double gddr7_time = time_kernel(gddr7_test);

    // Calculate meaningful metrics for both
    double total_ops = (double)size * iterations * 4; // 4 operations per element
    double gddr7_ops = (double)size * 4; // Same operations but per iteration
    double gddr7_bytes = (double)size * sizeof(float) * 2; // read + write

    double sram_gflops = total_ops / sram_time / 1e6;
    double gddr7_gflops = gddr7_ops / gddr7_time / 1e6;
    double gddr7_bandwidth = gddr7_bytes / gddr7_time / 1e6;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== RESULTS ===" << std::endl;
    std::cout << "SRAM Test:   " << sram_time << " ms (1000 iterations)" << std::endl;
    std::cout << "  -> " << sram_gflops << " GFLOPS compute performance" << std::endl;
    std::cout << "  -> " << (sram_time / iterations) << " ms per iteration" << std::endl;
    std::cout << std::endl;

    std::cout << "GDDR7 Test:  " << gddr7_time << " ms (1 iteration)" << std::endl;
    std::cout << "  -> " << gddr7_gflops << " GFLOPS compute performance" << std::endl;
    std::cout << "  -> " << gddr7_bandwidth << " GB/s memory bandwidth" << std::endl;
    std::cout << std::endl;

    std::cout << "=== ANALYSIS ===" << std::endl;
    std::cout << "Time per iteration comparison:" << std::endl;
    std::cout << "  SRAM: " << (sram_time / iterations) << " ms per iteration" << std::endl;
    std::cout << "  GDDR7: " << gddr7_time << " ms per iteration" << std::endl;

    double speedup = gddr7_time / (sram_time / iterations);
    std::cout << "  SRAM is " << speedup << "x FASTER per iteration" << std::endl;

    std::cout << std::endl;
    std::cout << "Key Insight: SRAM keeps data on-chip for ultra-fast access," << std::endl;
    std::cout << "while GDDR7 must transfer data from off-chip memory." << std::endl;

    CHECK_CUDA(cudaFree(d_data));
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));
    return 0;
}