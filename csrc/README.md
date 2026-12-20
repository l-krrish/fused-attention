# CUDA C++ kernel

`attn_fwd.cu` is a hand-written CUDA C++ version of the fused attention forward pass:
the same tiling and online softmax as the Triton kernel, written without Triton.

- One block handles 32 query rows of one (batch, head); each row is owned by a group of
  8 threads that split the head dimension and combine their partial dot products with
  warp shuffles (`__shfl_xor_sync`).
- K and V tiles are staged in shared memory (32 KiB per block); the N x N scores never
  leave registers. Causal attention skips fully masked tiles.
- fp32 / fp16 / bf16 inputs, head dims 32 / 64 / 128, fp32 accumulation. No register
  spills on sm_120 (`nvcc -Xptxas -v`).
- Dot products run on CUDA cores, not tensor cores, so it is expected to be slower
  than the Triton kernel; it is here to show the algorithm without Triton's help.

It is built as a plain shared library (no PyTorch headers, static CUDA runtime) and
called through `ctypes` by `src/fattn/cuda_ext.py`, which compiles it with `nvcc` on
first use. Any nvcc that supports the GPU works (12.8+ for Blackwell), independent of
the CUDA version PyTorch was built with.
