# SM75 DP2A path for stable-diffusion.cpp

This branch adds an NVIDIA Turing (SM75) DP2A implementation for the INT8 dot-product
kernels used by stable-diffusion.cpp. It does not change HIP or MUSA builds.

## What changes

- `runtime.h`: on SM75, `cuda_dot_i8x4` sign-extends four packed INT8 values into
  two INT16 pairs with `prmt.b32`, then accumulates the four products with two
  `dp2a` instructions.
- `int8.cu`: the tiled INT8 GEMM kernel packs each weight word once and reuses
  the packed pair for two activation rows, reducing repeated PRMT work.
- On SM75, INT8 GEMM planning bypasses the cuBLAS route so the DP2A kernel is
  actually selected. Set `GGML_CUDA_I8_DISABLE_DP2A=1` to restore the regular
  cuBLAS selection for an A/B comparison.
- `w4.cu`: the internal kernel name is changed from `dp4a` to `i8_dot`, since
  the shared helper now selects DP2A on SM75 and DP4A on other supported NVIDIA
  architectures.

This does not convert every SD.cpp operation to DP2A. Direct DP4A instructions
in unrelated kernels (for example SageAttention) are unchanged. CUTLASS INT8
GEMM kernels in this source tree target SM80 and newer; SM75 uses the custom
INT8 dot-product fallback.

## Build

Configure for the CMP 30HX architecture:

```bash
cmake -B build-dp2a -S . \
  -DSD_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-dp2a --config Release -j1
```

If using CUTLASS, keep the same `SD_CUDA_CUTLASS_PATH` setting used by your
existing build. The SM75 path intentionally does not instantiate the SM80
CUTLASS INT8 GEMM.

## Instruction correctness test

The standalone test checks one million random signed INT8x4 dot products against
a CPU reference. It needs only the CUDA toolkit:

```bash
nvcc -O3 -std=c++17 -arch=sm_75 tests/cuda_dp2a_sm75.cu \
  -o build-dp2a/cuda_dp2a_sm75
./build-dp2a/cuda_dp2a_sm75
```

Expected output ends with `PASS`.

## A/B comparison

Run the same model, prompt, dimensions, seed, sampler, and step count twice:
once with the default SM75 DP2A route, then with:

```bash
GGML_CUDA_I8_DISABLE_DP2A=1 ./build-dp2a/bin/sd-cli [your usual arguments]
```

Compare end-to-end generation time and, where possible, the INT8 GEMM kernel
time separately. DP2A correctness does not by itself guarantee a faster full
image-generation workload.

## SageAttention INT8 mode on SM75

SageAttention has a separate INT8 attention implementation that uses SM75 MMA
instructions (Tensor Core operations); it is not the DP2A GEMM path above.
Some SM75 products, including CMP 30HX, do not have Tensor Cores. If SageAttention
INT8 mode is explicitly requested on such a GPU, disable that path so the graph
can fall back to the regular attention implementation:

```bash
GGML_CUDA_DISABLE_SAGE_INT8=1 ./build-dp2a/bin/sd-cli [your usual arguments]
```

This switch only disables SageAttention's INT8/MMA implementation. It does not
disable the DP2A INT8 GEMM kernels. SageAttention's automatic mode on this
source tree selects its FP16 path on SM75.
