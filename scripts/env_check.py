"""Print the GPU and software versions; run this first on a new node."""

import os

import torch

print(f"torch        {torch.__version__}")
print(f"torch CUDA   {torch.version.cuda}")

try:
    import triton

    print(f"triton       {triton.__version__}")
except ImportError:
    print("triton       NOT INSTALLED")

# nvcc is only needed for the CUDA C++ kernel (csrc/); it must support this GPU.
import shutil, subprocess  # noqa: E401, E402

nvcc = shutil.which("nvcc")
if nvcc:
    out = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
    print(f"nvcc         {out.strip().splitlines()[-1]} ({nvcc})")
else:
    print("nvcc         not found (needed only for the CUDA C++ kernel; try: module load cuda)")

if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU visible.")

props = torch.cuda.get_device_properties(0)
cc = f"sm_{props.major}{props.minor}"
print(f"GPU          {props.name}")
print(f"compute cap  {cc}")
print(f"memory       {props.total_memory / 2**30:.1f} GiB")
print(f"SMs          {props.multi_processor_count}")
mps = os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
print(f"MPS share    {mps + '%' if mps else 'not set (no MPS limit, or the server default)'}")
print(f"bf16         {torch.cuda.is_bf16_supported()}")

arch_list = torch.cuda.get_arch_list()
if cc not in arch_list:
    print(f"\nWARNING: this torch build targets {arch_list} and does not include {cc}.")
    print("Install a PyTorch build for CUDA 12.8 or newer for Blackwell support.")

# Smoke test: one tiny matmul on the GPU.
x = torch.randn(256, 256, device="cuda")
torch.cuda.synchronize()
print(f"\nsmoke test   ok ({(x @ x).sum().item():.2f})")
