"""Fused softmax(x * scale + bias) in Triton versus eager and compiled PyTorch.

Requires an NVIDIA GPU, torch, triton and nvidia-ml-py.
"""
import time

import pynvml
import torch
import triton
import triton.language as tl


@triton.jit
def fused_kernel(X_ptr, Bias_ptr, Y_ptr, scale, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    idx = row * n_cols + cols
    mask = cols < n_cols
    x = tl.load(X_ptr + idx, mask=mask, other=-float('inf'))
    bias = tl.load(Bias_ptr + cols, mask=mask, other=0.0)
    x = x * scale + bias              # Stays in registers; never written to DRAM.
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    y = e / tl.sum(e, axis=0)
    tl.store(Y_ptr + idx, y, mask=mask)


rows, cols = 4096, 4096
scale = 1.25                          # Temperature 0.8
torch.manual_seed(0)
x = torch.randn(rows, cols, device='cuda')
bias = torch.randn(cols, device='cuda')
out = torch.empty_like(x)


def torch_3_steps():
    return torch.softmax(x * scale + bias, dim=-1)


def torch_2_steps():
    return torch.softmax(torch.add(bias, x, alpha=scale), dim=-1)


def triton_fused():
    fused_kernel[(rows,)](x, bias, out, scale, cols, BLOCK_SIZE=4096, num_warps=4)
    return out


tests = {
    'torch, 3 steps': torch_3_steps,
    'torch, 2 steps': torch_2_steps,
    'torch.compile': torch.compile(torch_3_steps),
    'triton, fused': triton_fused,
}

expected = torch.softmax(x.double() * scale + bias.double(), dim=-1)
for name, fn in tests.items():
    error = (fn().double() - expected).abs().max().item()
    print(name, 'PASS' if error < 1e-6 else 'FAIL', f'max error = {error:.2e}')
del expected

pynvml.nvmlInit()
gpu = pynvml.nvmlDeviceGetHandleByIndex(0)


def measure(fn, warmup=500, repeats=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    sm = pynvml.nvmlDeviceGetClockInfo(gpu, pynvml.NVML_CLOCK_SM)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / repeats, sm


names = list(tests)
for r in range(3):
    print(f'\nRound {r + 1}')
    for name in names[r:] + names[:r]:   # Rotate the order each round.
        ms, sm = measure(tests[name])
        print(f'  {name}  {ms:.4f} ms   SM {sm} MHz')
