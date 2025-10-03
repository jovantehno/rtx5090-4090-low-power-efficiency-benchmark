NVCC = nvcc
# RTX 4090: sm_89 (Ada Lovelace), RTX 5090: sm_89 (Blackwell)
# For broader compatibility, use sm_86 which works on RTX 30/40/50 series
CUDA_FLAGS = -arch=sm_86 -O3 -std=c++14
LIBS = -lcublas

all: memory_speed_demo matrix_benchmark

memory_speed_demo: memory_speed_demo.cu
	$(NVCC) $(CUDA_FLAGS) $< -o $@

matrix_benchmark: matrix_benchmark.cu
	$(NVCC) $(CUDA_FLAGS) $< -o $@ $(LIBS)

clean:
	rm -f memory_speed_demo matrix_benchmark

.PHONY: all clean